"""The llama.cpp backend, against a fake llama-server, and `antai setup`'s llama.cpp downloads
and model copies, against fake GitHub and Ollama stores. No real model is loaded."""

import hashlib
import io
import json
import os
import zipfile
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from antaigent.config import Settings
from antaigent.llm import llamacpp, llamacpp_install
from antaigent.llm.backend import LoadedModel, ModelError, open_backend
from antaigent.llm.embed import Embedder
from antaigent.llm.llamacpp import (
    EMBED_CONTEXT,
    SERVER_EXE,
    TEMPLATES,
    LlamaCpp,
    find_server,
    idle_seconds,
    template_path,
)
from antaigent.llm.llamacpp_install import (
    KnownModel,
    get_model,
    install_llamacpp,
    pick_build,
)

GPT, NOMIC = "gpt-oss-20b", "nomic-embed-text"


def make_home(tmp_path, builds=(12680,)):
    home = tmp_path / "home"
    for build in builds:
        exe = home / "llama.cpp" / f"b{build}" / SERVER_EXE
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"fake")
    (home / "models").mkdir(parents=True)
    for name in (GPT, NOMIC):
        (home / "models" / f"{name}.gguf").write_bytes(b"GGUF")
    return home


class FakeProcess:
    pid = 4242

    def __init__(self, exit_code=None):
        self.exit_code, self.killed = exit_code, False

    def poll(self):
        return self.exit_code

    def kill(self):
        self.killed = True


class FakeServers:
    """Stands in for llama-server: records each start, and answers HTTP like it."""

    def __init__(self, monkeypatch, reply=(), exit_with=None):
        self.started, self.requests, self.reply, self.running = [], [], list(reply), {}
        self.exit_with = exit_with
        monkeypatch.setattr(llamacpp, "_spawn", self.spawn)
        monkeypatch.setattr(LlamaCpp, "_ask", lambda self, flag, fresh=False: (
            "version: 1.0.0-dev (build 12680, commit abc)" if flag == "--version"
            else "Available devices:\n  CUDA0: NVIDIA RTX A4000 (16375 MiB, 15000 MiB free)\n"))
        self.stopped = []
        monkeypatch.setattr(llamacpp, "_stop", lambda pid, exe: self.stopped.append(pid))

    def spawn(self, command, out):
        self.started.append(command)
        if self.exit_with:
            out.write(self.exit_with)
            return FakeProcess(exit_code=1)
        port = int(command[command.index("--port") + 1])
        self.running[port] = command[command.index("--alias") + 1]
        return FakeProcess()

    def client(self, home, **kw):
        client = LlamaCpp(home, **kw)
        client._http.close()
        client._http = httpx.Client(transport=httpx.MockTransport(self.handle))
        return client

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        name = self.running.get(request.url.port)
        if name is None:
            raise httpx.ConnectError("connection refused")
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.headers.get("authorization") != f"Bearer {self.key}":
            return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": name}]})
        if path == "/props":
            return httpx.Response(200, json={"is_sleeping": False})
        body = json.loads(request.content)
        if path == "/v1/embeddings":
            data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(body["input"])]
            return httpx.Response(200, json={"data": list(reversed(data))})  # order must come from "index"
        if path == "/v1/chat/completions" and body.get("stream"):
            if body["messages"][-1]["content"] == "fail":
                return httpx.Response(400, json={"error": {"message": "the request exceeds the context size"}})
            lines = [f"data: {json.dumps(event)}" for event in self.reply] + ["data: [DONE]"]
            return httpx.Response(200, content="\n\n".join(lines).encode())
        if path == "/v1/chat/completions":
            return httpx.Response(200, json={"choices": [{"message": {"content": "h"}}]})
        return httpx.Response(404)

    @property
    def key(self):
        return self._key

    def set_key(self, home):
        self._key = (home / "llama.cpp" / "api-key.txt").read_text().strip()


def delta(**fields):
    return {"choices": [{"delta": fields, "finish_reason": None}]}


# --- Settings, files and command lines ----------------------------------------------------


def test_llamacpp_settings_and_files(tmp_path, monkeypatch):
    for name in ("ANTAI_CHAT_MODEL", "ANTAI_EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(backend="llamacpp", home=tmp_path)
    # The same model names as Ollama's, so indexes built with Ollama keep working.
    assert (settings.chat_model, settings.embed_model) == (GPT, NOMIC)
    with open_backend(settings) as client:
        assert isinstance(client, LlamaCpp) and client.models_dir == tmp_path / "models"

    home = make_home(tmp_path, builds=(12500, 12680, 9999))
    assert find_server(home) == home / "llama.cpp" / "b12680" / SERVER_EXE  # the newest build
    assert find_server(home, str(tmp_path / "nowhere.exe")) is None
    model = home / "models" / f"{GPT}.gguf"
    assert template_path(model, GPT) == TEMPLATES / "gpt-oss.jinja" and (TEMPLATES / "gpt-oss.jinja").is_file()
    model.with_suffix(".jinja").write_text("{{ messages }}")
    assert template_path(model, GPT) == model.with_suffix(".jinja")  # a template beside the model wins
    assert template_path(home / "models" / f"{NOMIC}.gguf", NOMIC) is None

    assert [idle_seconds(v) for v in ("30m", "1h30m", "90s", "300", "0", "-1")] == [1800, 5400, 90, 300, 1, None]
    with pytest.raises(ModelError, match="ANTAI_KEEP_ALIVE"):
        idle_seconds("half an hour")


def test_missing_llamacpp_or_models_say_to_run_setup(tmp_path):
    empty = LlamaCpp(tmp_path)
    assert empty.missing([]) == []
    with pytest.raises(ModelError, match="llama.cpp isn't installed yet. Run: antai setup"):
        empty.missing([GPT])
    with pytest.raises(ModelError, match="ANTAI_LLAMA_SERVER is"):
        LlamaCpp(tmp_path, server=str(tmp_path / "llama-server.exe")).version()
    home = make_home(tmp_path)
    (home / "models" / f"{GPT}.gguf").unlink()
    assert LlamaCpp(home).missing([GPT, NOMIC]) == [GPT]
    assert LlamaCpp(home).download_commands([GPT]) == ["antai setup"]


def test_server_command_lines_stay_local(tmp_path):
    home = make_home(tmp_path)
    client = LlamaCpp(home, num_ctx=8192, keep_alive="10m")
    chat = client._command("chat", GPT)
    assert chat[:3] == [str(find_server(home)), "-m", str(home / "models" / f"{GPT}.gguf")]
    for flag in ("--offline", "--no-webui", "--jinja"):
        assert flag in chat
    assert chat[chat.index("--host") + 1] == "127.0.0.1"
    assert chat[chat.index("-c") + 1] == "8192" and chat[chat.index("--sleep-idle-seconds") + 1] == "600"
    assert chat[chat.index("--chat-template-file") + 1] == str(TEMPLATES / "gpt-oss.jinja")
    embed = client._command("embed", NOMIC)
    assert "--embedding" in embed and embed[embed.index("-ub") + 1] == str(EMBED_CONTEXT)
    assert "--chat-template-file" not in embed
    assert "--sleep-idle-seconds" not in LlamaCpp(home, keep_alive="-1")._command("chat", GPT)


# --- Running servers -------------------------------------------------------------------------


def test_servers_are_started_once_and_reused(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    fake = FakeServers(monkeypatch, reply=[
        delta(reasoning_content="Brief."), delta(content="Hello"), delta(content=" there"),
        {"choices": [{"delta": {}, "finish_reason": "stop"}],
         "timings": {"prompt_n": 12, "predicted_n": 5, "predicted_ms": 50.0}},
    ])
    client = fake.client(home)
    client._api_key_file()
    fake.set_key(home)

    events = list(client.chat(GPT, [{"role": "user", "content": "Hi"}], think="low", max_tokens=300))
    assert events[:3] == [("thinking", "Brief."), ("content", "Hello"), ("content", " there")]
    kind, stats = events[3]
    assert kind == "done" and (stats["prompt_eval_count"], stats["eval_count"], stats["done_reason"]) == (12, 5, "stop")
    assert stats["eval_duration"] == 50_000_000
    sent = json.loads(next(r for r in fake.requests if r.url.path == "/v1/chat/completions").content)
    assert sent["chat_template_kwargs"] == {"reasoning_effort": "low"} and sent["max_tokens"] == 300

    assert len(fake.started) == 1
    command = fake.started[0]
    assert command[command.index("--api-key-file") + 1] == str(home / "llama.cpp" / "api-key.txt")
    # Another command (a new client, as in a new process) finds the running server.
    again = fake.client(home)
    assert again.complete(GPT, [{"role": "user", "content": "Hi"}])[0] == "Hello there"
    assert len(fake.started) == 1
    assert again.loaded() == [LoadedModel(GPT, "GPU (CUDA0: NVIDIA RTX A4000)", True)]

    # New settings mean a new server, and the old one is stopped.
    fake.client(home, num_ctx=4096).load(GPT)
    assert len(fake.started) == 2 and fake.stopped == [FakeProcess.pid]


def test_embeddings_come_back_in_input_order(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    fake = FakeServers(monkeypatch)
    client = fake.client(home)
    client._api_key_file()
    fake.set_key(home)
    assert client.embed(NOMIC, ["a", "abc", "ab"]) == [[1.0, 1.0], [3.0, 1.0], [2.0, 1.0]]
    assert client.embed(NOMIC, []) == []  # just wakes the server
    unit = Embedder(client, NOMIC).embed_documents(["abcd"])
    assert unit.shape == (1, 2)
    assert "--embedding" in fake.started[0] and len(fake.started) == 1


def test_server_errors_become_model_errors(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    fake = FakeServers(monkeypatch, reply=[delta(content="x")])
    client = fake.client(home)
    client._api_key_file()
    fake.set_key(home)
    with pytest.raises(ModelError, match="llama.cpp: the request exceeds the context size"):
        list(client.chat(GPT, [{"role": "user", "content": "fail"}]))

    broken = FakeServers(monkeypatch, exit_with="error: failed to load model: file is not a GGUF\n")
    with pytest.raises(ModelError, match="couldn't load gpt-oss-20b: error: failed to load model"):
        broken.client(home).load(GPT)


# --- antai setup: llama.cpp from GitHub --------------------------------------------------------


def _release(tag, age_hours, names):
    published = (datetime.now(timezone.utc) - timedelta(hours=age_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"tag_name": tag, "published_at": published,
            "assets": [{"name": n, "size": 3, "browser_download_url": f"https://dl.example/{n}"} for n in names]}


@pytest.mark.skipif(os.name != "nt", reason="setup downloads llama.cpp for Windows only")
def test_setup_picks_a_build_that_has_been_out_a_day():
    cuda = ["llama-{t}-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "llama-{t}-bin-win-vulkan-x64.zip", "llama-{t}-bin-win-cpu-x64.zip"]
    releases = [
        _release("b300", 2, [n.format(t="b300") for n in cuda]),  # too new
        {"tag_name": "v1.0.0", "published_at": "2026-01-01T00:00:00Z", "assets": []},
        _release("b290", 30, [n.format(t="b290") for n in cuda]),
        _release("b280", 50, [n.format(t="b280") for n in cuda]),
    ]
    tag, assets = pick_build(releases, nvidia=True)
    assert tag == "b290" and [a["name"] for a in assets] == [
        "llama-b290-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]
    assert [a["name"] for a in pick_build(releases, nvidia=False)[1]] == ["llama-b290-bin-win-vulkan-x64.zip"]
    with pytest.raises(ModelError, match="Couldn't find a llama.cpp build"):
        pick_build(releases[:2], nvidia=True)


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.skipif(os.name != "nt", reason="setup downloads llama.cpp for Windows only")
def test_setup_downloads_and_checks_llamacpp(tmp_path, monkeypatch):
    program = _zip({SERVER_EXE: b"exe", "ggml-cuda.dll": b"dll"})
    runtime = _zip({"cudart64_12.dll": b"rt"})
    files = {"llama-b290-bin-win-cuda-12.4-x64.zip": program, "cudart-llama-bin-win-cuda-12.4-x64.zip": runtime}
    tamper = {}

    def handler(request):
        if request.url.host == "api.github.com":
            release = _release("b290", 30, list(files))
            for asset in release["assets"]:
                asset["size"] = len(files[asset["name"]])
                asset["digest"] = "sha256:" + hashlib.sha256(files[asset["name"]]).hexdigest()
            return httpx.Response(200, json=[release])
        name = request.url.path.lstrip("/")
        return httpx.Response(200, content=tamper.get(name, files[name]))

    monkeypatch.setattr(llamacpp_install, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(llamacpp_install, "has_nvidia_gpu", lambda: True)

    tamper["cudart-llama-bin-win-cuda-12.4-x64.zip"] = b"not what GitHub says"
    with pytest.raises(ModelError, match="corrupt"):
        install_llamacpp(tmp_path)
    assert not (tmp_path / "llama.cpp" / "b290").exists()

    tamper.clear()
    exe = install_llamacpp(tmp_path)
    assert exe == tmp_path / "llama.cpp" / "b290" / SERVER_EXE and exe.read_bytes() == b"exe"
    assert (exe.parent / "cudart64_12.dll").is_file() and find_server(tmp_path) == exe
    assert not (tmp_path / "llama.cpp" / "downloads" / "b290").exists()


# --- antai setup: model files without Hugging Face or the Ollama app ----------------------------


def test_setup_copies_models_from_ollama_or_a_folder_and_checks_them(tmp_path, monkeypatch):
    good = b"GGUF the real model"
    sha = hashlib.sha256(good).hexdigest()
    monkeypatch.setattr(llamacpp_install, "KNOWN_MODELS", {NOMIC: KnownModel(sha, len(good), "nomic-embed-text:latest")})
    ollama = tmp_path / "ollama"
    (ollama / "blobs").mkdir(parents=True)
    (ollama / "blobs" / f"sha256-{sha}").write_bytes(good)
    manifest = ollama / "manifests" / "registry.ollama.ai" / "library" / "nomic-embed-text" / "latest"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:0"},
        {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{sha}"},
    ]}))
    monkeypatch.setenv("OLLAMA_MODELS", str(ollama))
    models = tmp_path / "models"

    seen = []
    assert get_model(NOMIC, models, progress=lambda name, done, total: seen.append(done)) == "Ollama's model store"
    assert (models / f"{NOMIC}.gguf").read_bytes() == good and seen[-1] == len(good)

    # From a folder (a network share, say), checked the same way.
    (models / f"{NOMIC}.gguf").unlink()
    share = tmp_path / "share"
    share.mkdir()
    (share / f"{NOMIC}.gguf").write_bytes(b"something else")
    with pytest.raises(ModelError, match="wrong SHA-256"):
        get_model(NOMIC, models, str(share))
    assert list(models.iterdir()) == []  # nothing half-copied left behind
    (share / f"{NOMIC}.gguf").write_bytes(good)
    assert get_model(NOMIC, models, str(share)) == f"the folder {share}"

    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "no-ollama"))
    with pytest.raises(ModelError, match="ANTAI_MODEL_SOURCE"):
        get_model("gpt-oss-20b", models)
