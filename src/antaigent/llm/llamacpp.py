"""Run the models with llama.cpp's llama-server, which AntAIgent starts itself.

For machines where the Ollama app isn't allowed. llama-server reads the same GGUF model files
Ollama uses (ANTAI_HOME/models/<name>.gguf), so it gives the same embeddings, and indexes
built with Ollama keep working.

AntAIgent starts one server per model, listening only on 127.0.0.1, with a random access key
and --offline, so it never uses the network. Servers outlive the command that started them,
so the next command doesn't wait for a 13 GB model to load. After ANTAI_KEEP_ALIVE without
requests they free the GPU (llama-server's --sleep-idle-seconds), and the next request loads
the model again. ANTAI_HOME/llama.cpp holds the llama.cpp builds `antai setup` downloads,
servers.json (which servers are running where) and the servers' logs.

gpt-oss models need OpenAI's chat template, which Ollama's model files don't include. The copy
in templates/gpt-oss.jinja (from the gpt-oss release, Apache-2.0) is used unless a <name>.jinja
file sits next to the model.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .backend import Backend, Check, LoadedModel, ModelError

SERVER_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"
STATE_FILE = "servers.json"
KEY_FILE = "api-key.txt"
START_TIMEOUT = 300.0
# Room for the longest chunk AntAIgent embeds (8,000 characters) in one batch.
EMBED_CONTEXT = 8192
TEMPLATES = Path(__file__).with_name("templates")
FAMILY_TEMPLATES = {"gpt-oss": "gpt-oss.jinja"}
EFFORTS = ("low", "medium", "high")

_lock = threading.Lock()  # one thread at a time checks and starts servers
# `llama-server --version` and `--list-devices` output per program: the app asks every 30 s.
_asked: dict[tuple[str, str], str] = {}


def find_server(home: Path, override: str = "") -> Path | None:
    """llama-server: `override` if given, else the newest build `antai setup` put in ANTAI_HOME/llama.cpp."""
    if override:
        path = Path(override).expanduser()
        return path if path.is_file() else None
    builds = []
    for exe in (home / "llama.cpp").glob(f"b*/{SERVER_EXE}"):
        match = re.fullmatch(r"b(\d+)", exe.parent.name)
        if match:
            builds.append((int(match.group(1)), exe))
    return max(builds)[1] if builds else None


def model_path(models_dir: Path, name: str) -> Path:
    """A model's file: `name` itself if it's a .gguf path, else models_dir/<name>.gguf."""
    return Path(name).expanduser() if name.lower().endswith(".gguf") else models_dir / f"{name}.gguf"


def template_path(model: Path, name: str) -> Path | None:
    own = model.with_suffix(".jinja")
    if own.is_file():
        return own
    stem = Path(name).stem.lower()
    family = next((f for prefix, f in FAMILY_TEMPLATES.items() if stem.startswith(prefix)), None)
    return TEMPLATES / family if family else None


def idle_seconds(keep_alive: str) -> int | None:
    """An Ollama-style duration ("30m", "1h30m", "90s", "300") in seconds; None (never) if negative."""
    text = keep_alive.strip().lower()
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        seconds = float(text)
    else:
        parts = re.findall(r"(-?\d+(?:\.\d+)?)([hms])", text)
        if not parts or "".join(n + u for n, u in parts) != text.replace(" ", ""):
            raise ModelError(f"ANTAI_KEEP_ALIVE should look like 30m, 1h or 300, not {keep_alive!r}")
        seconds = sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in parts)
    return None if seconds < 0 else max(int(seconds), 1)


@dataclass(frozen=True)
class _Server:
    url: str
    key: str


class LlamaCpp(Backend):
    name = "llama.cpp"

    def __init__(
        self, home: Path, *, server: str = "", num_ctx: int = 16384, keep_alive: str = "30m", timeout: float = 600.0
    ):
        self.home = home
        self.folder = home / "llama.cpp"
        self.models_dir = home / "models"
        self.server_override = server
        self.server_path = find_server(home, server)
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        # Requests only ever go to 127.0.0.1: proxy settings must not apply to them.
        self._http = httpx.Client(timeout=httpx.Timeout(timeout, connect=5.0), trust_env=False)

    def close(self) -> None:
        self._http.close()

    # --- Models and servers ---------------------------------------------------------

    def _exe(self) -> Path:
        if self.server_path is not None:
            return self.server_path
        if self.server_override:
            raise ModelError(f"ANTAI_LLAMA_SERVER is {self.server_override}, which doesn't exist.")
        raise ModelError("llama.cpp isn't installed yet. Run: antai setup")

    def _model(self, name: str) -> Path:
        path = model_path(self.models_dir, name)
        if not path.is_file():
            raise ModelError(f"{name} isn't in {path.parent} yet. Run: antai setup")
        return path

    def _command(self, role: str, name: str) -> list[str]:
        """The server's command line, without its port. A change (new settings or a new
        llama.cpp) means a new server."""
        model = self._model(name)
        command = [str(self._exe()), "-m", str(model), "--alias", name, "--host", "127.0.0.1", "--offline", "--no-webui"]
        if role == "embed":
            command += ["--embedding", "-c", str(EMBED_CONTEXT), "-b", str(EMBED_CONTEXT), "-ub", str(EMBED_CONTEXT)]
        else:
            command += ["-c", str(self.num_ctx), "--jinja"]
            template = template_path(model, name)
            if template is not None:
                command += ["--chat-template-file", str(template)]
        idle = idle_seconds(self.keep_alive)
        if idle is not None:
            command += ["--sleep-idle-seconds", str(idle)]
        return command

    def _server(self, role: str, name: str) -> _Server:
        """The running server for `name`, started if need be."""
        command = self._command(role, name)
        key = f"{role}:{command[2]}"
        with _lock, _file_lock(self.folder / "servers.lock"):
            state = self._state()
            entry = state.get(key)
            if entry and entry.get("command") == command:
                server = _Server(f"http://127.0.0.1:{entry['port']}", self._api_key())
                if self._serves(server, name):
                    return server
            if entry:  # it stopped, or the settings changed
                _stop(entry.get("pid"), Path(entry.get("command", [""])[0]))
            pid, port = self._start(command, role, name)
            state[key] = {"command": command, "port": port, "pid": pid, "name": name}
            self._save_state(state)
        return _Server(f"http://127.0.0.1:{port}", self._api_key())

    def _start(self, command: list[str], role: str, name: str) -> tuple[int, int]:
        logs = self.folder / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log = logs / f"{role}-{Path(name).stem}.log"
        key_file = self._api_key_file()
        for attempt in range(2):  # another program can take the free port before the server does
            port = _free_port()
            with open(log, "w", encoding="utf-8", errors="replace") as out:
                process = _spawn([*command, "--port", str(port), "--api-key-file", str(key_file)], out)
            deadline = time.monotonic() + START_TIMEOUT
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                try:
                    if self._http.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        return process.pid, port
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)
            else:
                process.kill()
                raise ModelError(f"llama.cpp took over {START_TIMEOUT:.0f} s to load {name}. Its log: {log}")
            if attempt == 1 or "bind" not in _tail(log).lower():
                raise ModelError(f"llama.cpp couldn't load {name}: {_tail(log)} (log: {log})")
        raise AssertionError("unreachable")

    def _serves(self, server: _Server, name: str) -> bool:
        try:
            response = self._http.get(f"{server.url}/v1/models", headers=_auth(server), timeout=3)
            return response.status_code == 200 and any(m.get("id") == name for m in response.json().get("data", []))
        except (httpx.HTTPError, ValueError):
            return False

    def _state(self) -> dict[str, Any]:
        try:
            return json.loads((self.folder / STATE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_state(self, state: dict[str, Any]) -> None:
        path = self.folder / STATE_FILE
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temp.replace(path)

    def _api_key_file(self) -> Path:
        """One random key for all servers, so only AntAIgent can use them."""
        path = self.folder / KEY_FILE
        if not path.is_file():
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(secrets.token_urlsafe(32), encoding="utf-8")
        return path

    def _api_key(self) -> str:
        return self._api_key_file().read_text(encoding="utf-8").strip()

    # --- Backend --------------------------------------------------------------------

    def _ask(self, flag: str, fresh: bool = False) -> str:
        """What llama-server prints for `flag`, remembered for the rest of this process."""
        exe = self._exe()
        key = (str(exe), flag)
        if fresh or key not in _asked:
            try:
                out = subprocess.run([str(exe), flag], capture_output=True, text=True, timeout=60,
                                     creationflags=_NO_WINDOW)
            except (OSError, subprocess.SubprocessError) as exc:
                raise ModelError(f"llama.cpp at {exe} doesn't run: {exc}") from exc
            _asked[key] = out.stdout + out.stderr
        return _asked[key]

    def version(self) -> str:
        match = re.search(r"build (\d+)", self._ask("--version"))
        return f"llama.cpp build {match.group(1)}" if match else "llama.cpp"

    def has_model(self, model: str) -> bool:
        return model_path(self.models_dir, model).is_file()

    def missing(self, models: Iterable[str]) -> list[str]:
        wanted = list(dict.fromkeys(models))
        if wanted:
            self._exe()  # no llama.cpp is worth saying first
        return [m for m in wanted if not self.has_model(m)]

    def download_commands(self, models: Sequence[str]) -> list[str]:
        return ["antai setup"]

    def devices(self, fresh: bool = False) -> list[str]:
        """The GPUs llama.cpp can use, such as "CUDA0: NVIDIA RTX A4000 (16375 MiB, 15261 MiB free)"."""
        try:
            listing = self._ask("--list-devices", fresh)
        except ModelError:
            return []
        return [line.strip() for line in listing.splitlines() if re.match(r"\s+\w+\d+: ", line)]

    def loaded(self) -> list[LoadedModel]:
        out = []
        if not self._state():
            return out
        key = self._api_key()
        devices = self.devices()
        gpu = devices[0].split(" (")[0] if devices else ""
        for entry in self._state().values():
            name = entry.get("name", "?")
            server = _Server(f"http://127.0.0.1:{entry.get('port')}", key)
            if self._serves(server, name) and not self._sleeping(server):
                out.append(LoadedModel(name, f"GPU ({gpu})" if gpu else "CPU", bool(gpu)))
        return out

    def _sleeping(self, server: _Server) -> bool:
        try:
            props = self._http.get(f"{server.url}/props", headers=_auth(server), timeout=3).json()
        except (httpx.HTTPError, ValueError):
            return False
        return bool(props.get("is_sleeping"))

    def checks(self, models: Sequence[str]) -> list[Check]:
        out = [Check("ok", f"llama-server: {self._exe()}")]
        devices = self.devices(fresh=True)
        if devices:
            out += [Check("ok", f"GPU: {d}") for d in devices]
        else:
            out.append(Check("warn", "llama.cpp found no GPU it can use, so models run on the CPU (slowly)."))
        for name in dict.fromkeys(models):
            path = model_path(self.models_dir, name)
            if path.is_file():
                out.append(Check("ok", f"{name}: {path} ({path.stat().st_size / 1e9:.1f} GB)"))
        idle = idle_seconds(self.keep_alive)
        when = f"after {self.keep_alive} without requests" if idle is not None else "never (ANTAI_KEEP_ALIVE is negative)"
        out.append(Check("info", f"Servers listen on 127.0.0.1 only, never use the network, and free the GPU {when}."))
        return out

    def load(self, model: str) -> None:
        """Start the model's server and wake it: a sleeping server loads the model on its next request."""
        server = self._server("chat", model)
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
        self._post(server, "/v1/chat/completions", body)

    def embed(self, model: str, inputs: list[str]) -> list[list[float]]:
        server = self._server("embed", model)
        data = self._post(server, "/v1/embeddings", {"input": inputs or ["."]})["data"]
        if not inputs:
            return []
        if len(data) != len(inputs):
            raise ModelError(f"llama.cpp returned {len(data)} embeddings for {len(inputs)} texts")
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]

    def _post(self, server: _Server, path: str, body: dict[str, Any]) -> Any:
        try:
            response = self._http.post(f"{server.url}{path}", json=body, headers=_auth(server))
        except httpx.HTTPError as exc:
            raise ModelError(f"llama.cpp: {exc}") from exc
        if response.status_code >= 400:
            raise ModelError(f"llama.cpp: {_error_text(response)}")
        return response.json()

    def chat(
        self, model: str, messages: list[dict[str, str]], *, think: str = "", max_tokens: int | None = None
    ) -> Iterator[tuple[str, Any]]:
        server = self._server("chat", model)
        body: dict[str, Any] = {"messages": messages, "stream": True}
        if think.strip().lower() in EFFORTS:
            body["chat_template_kwargs"] = {"reasoning_effort": think.strip().lower()}
        if max_tokens:
            body["max_tokens"] = max_tokens
        started = time.monotonic()
        timings: dict[str, Any] = {}
        reason = ""
        try:
            # Leaving this block early (the generator being closed) drops the connection,
            # which makes llama-server stop generating.
            with self._http.stream("POST", f"{server.url}/v1/chat/completions", json=body, headers=_auth(server)) as r:
                if r.status_code >= 400:
                    r.read()
                    raise ModelError(f"llama.cpp: {_error_text(r)}")
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if event.get("error"):
                        raise ModelError(f"llama.cpp: {event['error'].get('message', event['error'])}")
                    timings = event.get("timings") or timings
                    for choice in event.get("choices", []):
                        delta = choice.get("delta") or {}
                        if delta.get("reasoning_content"):
                            yield "thinking", delta["reasoning_content"]
                        if delta.get("content"):
                            yield "content", delta["content"]
                        reason = choice.get("finish_reason") or reason
        except httpx.HTTPError as exc:
            raise ModelError(f"llama.cpp: {exc}") from exc
        yield "done", {
            "prompt_eval_count": timings.get("prompt_n", 0),
            "eval_count": timings.get("predicted_n", 0),
            "eval_duration": int(timings.get("predicted_ms", 0) * 1e6),
            "total_duration": int((time.monotonic() - started) * 1e9),
            "done_reason": reason,
        }


# --- Helpers ---------------------------------------------------------------------------

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _auth(server: _Server) -> dict[str, str]:
    return {"Authorization": f"Bearer {server.key}"}


def _error_text(response: httpx.Response) -> str:
    try:
        error = response.json().get("error")
        return error.get("message", str(error)) if isinstance(error, dict) else str(error or response.text)
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(command: list[str], out) -> subprocess.Popen:
    """Start a server that outlives this process and ignores its console's Ctrl+C."""
    if os.name != "nt":
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | _NO_WINDOW
    try:  # also leave the console's job, if it allows that, so closing the console doesn't stop it
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, close_fds=True)
    except OSError:
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=flags, close_fds=True)


def _tail(log: Path, lines: int = 3) -> str:
    try:
        text = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return "no log"
    return " | ".join(line.strip() for line in text[-lines:]) or "no output"


def _process_image(pid: int) -> str | None:
    """The program a process is running, or None if there's no such process."""
    if os.name != "nt":
        try:
            return os.readlink(f"/proc/{pid}/exe")
        except OSError:
            return None
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buffer))
        return buffer.value if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)) else None
    finally:
        kernel32.CloseHandle(handle)


def _stop(pid: int | None, exe: Path) -> None:
    """Stop a server AntAIgent started, if it's still running. The process id could belong to
    another program by now (after a restart, say), so it's only stopped if it runs `exe`."""
    if not pid:
        return
    image = _process_image(pid)
    try:
        if image and Path(image).resolve() == exe.resolve():
            os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `path`, so two AntAIgent processes don't start the same server."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        if os.name == "nt":
            import msvcrt

            deadline = time.monotonic() + START_TIMEOUT + 60
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise ModelError(f"Another AntAIgent is still starting llama.cpp (lock: {path})") from None
                    time.sleep(0.2)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
