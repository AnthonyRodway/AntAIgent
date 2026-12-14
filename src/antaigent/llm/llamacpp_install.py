"""`antai setup` for the llama.cpp backend: get llama.cpp, and get the model files without
Hugging Face or the Ollama app.

- llama.cpp comes from its official GitHub releases (github.com/ggml-org/llama.cpp): the
  newest build that has been out for a day, CUDA for NVIDIA GPUs, Vulkan otherwise, each
  file checked against the SHA-256 GitHub publishes for it.
- Model files are copied from Ollama's model store if Ollama is (or was) installed on this
  PC, or from a folder named in ANTAI_MODEL_SOURCE (a network share, say). The default
  models are checked against SHA-256 sums recorded here, wherever they come from.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import ssl
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from .backend import ModelError
from .llamacpp import SERVER_EXE, model_path

RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=50"
# Builds come out several times a day; one that has been out this long is less likely to be broken.
MIN_BUILD_AGE = timedelta(days=1)

Progress = Callable[[str, int, int], None]  # (what, bytes done, bytes in total)


@dataclass(frozen=True)
class KnownModel:
    sha256: str
    size: int
    ollama: str  # its name in Ollama, whose model store may already have it


KNOWN_MODELS = {
    "gpt-oss-20b": KnownModel(
        "8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716", 13_793_422_816, "gpt-oss:20b"),
    "nomic-embed-text": KnownModel(
        "970aa74c0a90ef7482477cf803618e776e173c007bf957f635f1015bfcfef0e6", 274_290_656, "nomic-embed-text:latest"),
}


# --- llama.cpp ---------------------------------------------------------------------------


def _client() -> httpx.Client:
    """GitHub over the Windows certificate store when truststore is installed, so downloads
    work behind a proxy that inspects TLS. Proxy settings apply: this is the internet."""
    verify: ssl.SSLContext | bool = True
    try:
        import truststore

        verify = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    return httpx.Client(verify=verify, follow_redirects=True, timeout=httpx.Timeout(60.0, connect=15.0),
                        headers={"User-Agent": "antaigent-setup"})


def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def pick_build(releases: list[dict], nvidia: bool, now: datetime | None = None) -> tuple[str, list[dict]]:
    """The release tag and files to download: the newest build at least MIN_BUILD_AGE old."""
    now = now or datetime.now(timezone.utc)
    if os.name != "nt":
        raise ModelError("antai setup only downloads llama.cpp for Windows. Install llama-server yourself and "
                         "set ANTAI_LLAMA_SERVER to it.")
    for release in releases:
        published = datetime.fromisoformat(release["published_at"].replace("Z", "+00:00"))
        if not re.fullmatch(r"b\d+", release["tag_name"]) or now - published < MIN_BUILD_AGE:
            continue
        assets = {a["name"]: a for a in release["assets"]}
        if nvidia:
            program = sorted(n for n in assets if re.fullmatch(r"llama-b\d+-bin-win-cuda-12\.\d+-x64\.zip", n))
            runtime = sorted(n for n in assets if re.fullmatch(r"cudart-llama-bin-win-cuda-12\.\d+-x64\.zip", n))
            if program and runtime:
                return release["tag_name"], [assets[program[-1]], assets[runtime[-1]]]
        else:
            program = [n for n in assets if re.fullmatch(r"llama-b\d+-bin-win-vulkan-x64\.zip", n)]
            if program:
                return release["tag_name"], [assets[program[0]]]
    raise ModelError("Couldn't find a llama.cpp build for this PC on GitHub.")


def install_llamacpp(home: Path, progress: Progress | None = None) -> Path:
    """Download and unpack llama.cpp into ANTAI_HOME/llama.cpp/<build>. Returns llama-server."""
    with _client() as client:
        try:
            releases = client.get(RELEASES, headers={"Accept": "application/vnd.github+json"}).raise_for_status().json()
        except httpx.HTTPError as exc:
            raise ModelError(f"Couldn't reach GitHub for llama.cpp: {exc}") from exc
        tag, assets = pick_build(releases, has_nvidia_gpu())
        target = home / "llama.cpp" / tag
        if (target / SERVER_EXE).is_file():
            return target / SERVER_EXE
        downloads = home / "llama.cpp" / "downloads" / tag
        downloads.mkdir(parents=True, exist_ok=True)
        for asset in assets:
            expected = (asset.get("digest") or "").removeprefix("sha256:")
            if not expected:
                raise ModelError(f"GitHub publishes no SHA-256 for {asset['name']}, so it can't be checked.")
            _download(client, asset["browser_download_url"], downloads / asset["name"], expected, asset["size"],
                      progress)
    unpacking = target.with_name(tag + ".part")
    shutil.rmtree(unpacking, ignore_errors=True)
    for asset in assets:
        _unzip(downloads / asset["name"], unpacking)
    if not (unpacking / SERVER_EXE).is_file():
        raise ModelError(f"The llama.cpp download has no {SERVER_EXE}.")
    unpacking.replace(target)
    shutil.rmtree(downloads, ignore_errors=True)
    return target / SERVER_EXE


def _download(client: httpx.Client, url: str, path: Path, sha256: str, size: int, progress: Progress | None) -> None:
    if path.is_file() and path.stat().st_size == size and _sha256(path) == sha256:
        return
    partial = path.with_name(path.name + ".part")
    digest, done = hashlib.sha256(), 0
    try:
        with client.stream("GET", url) as response, partial.open("wb") as out:
            response.raise_for_status()
            for block in response.iter_bytes(1 << 20):
                out.write(block)
                digest.update(block)
                done += len(block)
                if progress:
                    progress(path.name, done, size)
    except httpx.HTTPError as exc:
        partial.unlink(missing_ok=True)
        raise ModelError(f"Couldn't download {path.name}: {exc}") from exc
    if digest.hexdigest() != sha256:
        partial.unlink(missing_ok=True)
        raise ModelError(f"The download of {path.name} was corrupt (wrong SHA-256).")
    partial.replace(path)


def _unzip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if member.startswith(("/", "\\")) or ".." in Path(member).parts or ":" in member:
                raise ModelError(f"{archive.name} has a file outside its folder ({member}), so it wasn't unpacked.")
        z.extractall(target)


# --- Model files -------------------------------------------------------------------------


def ollama_models_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def find_in_ollama(name: str, models_dir: Path | None = None) -> Path | None:
    """The file Ollama's model store holds for one of KNOWN_MODELS, if it has it."""
    known = KNOWN_MODELS.get(name)
    if known is None:
        return None
    root = models_dir or ollama_models_dir()
    model, _, tag = known.ollama.partition(":")
    try:
        manifest = json.loads((root / "manifests" / "registry.ollama.ai" / "library" / model / tag).read_text())
    except (OSError, ValueError):
        return None
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            blob = root / "blobs" / layer["digest"].replace(":", "-")
            return blob if blob.is_file() else None
    return None


def get_model(name: str, models_dir: Path, source: str = "", progress: Progress | None = None) -> str:
    """Copy model `name` into models_dir from Ollama's store or the `source` folder, checking
    it. Returns where it came from; raises ModelError saying how to get it otherwise."""
    dest = model_path(models_dir, name)
    known = KNOWN_MODELS.get(name)
    candidates: list[tuple[Path, str]] = []
    if source:
        candidates.append((Path(source).expanduser() / dest.name, f"the folder {source}"))
    ollama = find_in_ollama(name)
    if ollama is not None:
        candidates.append((ollama, "Ollama's model store"))
    for path, where in candidates:
        if path.is_file():
            copy_model(path, dest, known.sha256 if known else None, progress)
            return where
    hint = (f" Copy {dest.name} there from a PC that has it (it's in .antai\\models on one that ran this setup), "
            f"or set ANTAI_MODEL_SOURCE to a folder that has it, then run antai setup again.")
    raise ModelError(f"{name} isn't in {models_dir}.{hint}")


def copy_model(source: Path, dest: Path, sha256: str | None, progress: Progress | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    digest, done, size = hashlib.sha256(), 0, source.stat().st_size
    with source.open("rb") as src, partial.open("wb") as out:
        for block in iter(lambda: src.read(8 << 20), b""):
            out.write(block)
            digest.update(block)
            done += len(block)
            if progress:
                progress(dest.name, done, size)
    if sha256 and digest.hexdigest() != sha256:
        partial.unlink(missing_ok=True)
        raise ModelError(f"{source} isn't the expected {dest.stem} model (wrong SHA-256), so it wasn't used.")
    partial.replace(dest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
