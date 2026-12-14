"""Minimal client for the parts of the Ollama HTTP API that AntAIgent uses."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Iterable, Iterator, Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from .backend import Backend, Check, LoadedModel, ModelError


class OllamaError(ModelError):
    pass


def _error_text(response: httpx.Response) -> str:
    try:
        return f"Ollama: {response.json().get('error', response.text)}"
    except ValueError:
        return f"Ollama returned HTTP {response.status_code}: {response.text[:300]}"


def _think_value(think: str) -> bool | str | None:
    value = think.strip().lower()
    if value in ("", "default", "none"):
        return None
    if value in ("true", "on", "yes"):
        return True
    if value in ("false", "off", "no"):
        return False
    return value


def has_model(available: list[str], name: str) -> bool:
    return name in available or (":" not in name and f"{name}:latest" in available)


def is_loopback(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Ollama(Backend):
    name = "Ollama"

    def __init__(self, base_url: str, timeout: float = 600.0, *, keep_alive: str = "30m", num_ctx: int = 16384):
        """`keep_alive` is how long Ollama keeps a model loaded after a request. `num_ctx` is
        the context size; it should stay the same, as Ollama reloads the model when it changes."""
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        # httpx otherwise honours HTTP(S)_PROXY and, on Windows, the system proxy, even for
        # 127.0.0.1: prompts full of project code would go to the proxy instead of staying local.
        self._http = httpx.Client(
            base_url=self.base_url, timeout=httpx.Timeout(timeout, connect=5.0), trust_env=not is_loopback(self.base_url)
        )

    def close(self) -> None:
        self._http.close()

    def _unreachable(self) -> OllamaError:
        return OllamaError(f"Can't reach Ollama at {self.base_url}. Is it running?")

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise self._unreachable() from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama timed out on {path}") from exc
        if response.status_code >= 400:
            raise OllamaError(_error_text(response))
        return response.json()

    def version(self) -> str:
        return f"Ollama {self._request('GET', '/api/version')['version']}"

    def models(self) -> list[str]:
        return [m["name"] for m in self._request("GET", "/api/tags").get("models", [])]

    def running(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/ps").get("models", [])

    def has_model(self, model: str) -> bool:
        return has_model(self.models(), model)

    def missing(self, models: Iterable[str]) -> list[str]:
        wanted = list(dict.fromkeys(models))
        if not wanted:  # nothing to check, so Ollama needn't be running
            return []
        available = self.models()  # one request for all of them
        return [m for m in wanted if not has_model(available, m)]

    def download_commands(self, models: Sequence[str]) -> list[str]:
        return [f"ollama pull {m}" for m in models]

    def loaded(self) -> list[LoadedModel]:
        out = []
        for m in self.running():
            size = m.get("size") or 0
            on_gpu = 100 * (m.get("size_vram") or 0) / size if size else 0
            out.append(LoadedModel(m["name"], f"{on_gpu:.0f}% GPU", on_gpu >= 99))
        return out

    def checks(self, models: Sequence[str]) -> list[Check]:
        out = []
        if not is_loopback(self.base_url):
            out.append(Check("warn", f"Ollama is on another machine ({self.base_url}): your files and questions are sent there."))
        running = self.running()
        for m in running:
            size = m.get("size") or 0
            on_gpu = 100 * (m.get("size_vram") or 0) / size if size else 0
            out.append(Check(
                "ok" if on_gpu >= 99 else "warn",
                f"{m['name']} loaded, {on_gpu:.0f}% on GPU, context {m.get('context_length', '?')}",
            ))
        if not running:
            out.append(Check("info", "No models loaded right now. The first question loads one, which takes ~20 s."))
        return out

    def load(self, model: str) -> None:
        # The same num_ctx as later requests, or Ollama would load the model again for them.
        self._request(
            "POST", "/api/chat",
            json={"model": model, "messages": [], "keep_alive": self.keep_alive, "options": {"num_ctx": self.num_ctx}},
        )

    def embed(self, model: str, inputs: list[str]) -> list[list[float]]:
        data = self._request(
            "POST", "/api/embed", json={"model": model, "input": inputs, "keep_alive": self.keep_alive, "truncate": True}
        )
        return data["embeddings"]

    def chat(
        self, model: str, messages: list[dict[str, str]], *, think: str = "", max_tokens: int | None = None
    ) -> Iterator[tuple[str, Any]]:
        options: dict[str, Any] = {"num_ctx": self.num_ctx}
        if max_tokens:
            options["num_predict"] = max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        think_value = _think_value(think)
        if think_value is not None:
            payload["think"] = think_value
        try:
            with self._http.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    raise OllamaError(_error_text(response))
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise OllamaError(f"Ollama: {event['error']}")
                    message = event.get("message") or {}
                    if message.get("thinking"):
                        yield "thinking", message["thinking"]
                    if message.get("content"):
                        yield "content", message["content"]
                    if event.get("done"):
                        yield "done", event
        except httpx.ConnectError as exc:
            raise self._unreachable() from exc
        except httpx.TimeoutException as exc:
            raise OllamaError("Ollama timed out while generating a reply") from exc
