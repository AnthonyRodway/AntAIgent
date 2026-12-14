"""Where the models run.

AntAIgent uses one model backend at a time, chosen with ANTAI_BACKEND:

- "llamacpp": llama.cpp's llama-server, which AntAIgent starts itself on this machine.
- "ollama": the Ollama app, reached over HTTP (normally on this machine).

Both offer the same few operations, so the rest of AntAIgent doesn't care which one it has.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import Settings

BACKEND_NAMES = {"ollama": "Ollama", "llamacpp": "llama.cpp"}


class ModelError(RuntimeError):
    """The backend couldn't do what was asked: it isn't running or installed, a model is
    missing, or a request failed. The message is written to be shown as it is."""


@dataclass(frozen=True)
class LoadedModel:
    name: str
    where: str  # e.g. "100% GPU", "GPU, CUDA", "CPU"
    on_gpu: bool  # False is worth a warning: answers come much more slowly


@dataclass(frozen=True)
class Check:
    """One line of `antai doctor` output."""

    level: str  # "ok", "warn", "fail" or "info"
    message: str


class Backend(ABC):
    name = "the model backend"

    def __enter__(self) -> Backend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:  # noqa: B027 - optional for backends that hold nothing open
        """Release what this client holds open."""

    @abstractmethod
    def version(self) -> str:
        """The backend's name and version, such as "Ollama 0.12.3"."""

    @abstractmethod
    def has_model(self, model: str) -> bool:
        """Whether `model` is downloaded and ready to load."""

    def missing(self, models: Iterable[str]) -> list[str]:
        """The models in `models` that aren't downloaded yet, in order, without repeats."""
        return [m for m in dict.fromkeys(models) if not self.has_model(m)]

    @abstractmethod
    def download_commands(self, models: Sequence[str]) -> list[str]:
        """Commands that download `models`."""

    @abstractmethod
    def loaded(self) -> list[LoadedModel]:
        """The models loaded right now."""

    def checks(self, models: Sequence[str]) -> list[Check]:
        """Backend-specific lines for `antai doctor`, about `models`."""
        return []

    @abstractmethod
    def load(self, model: str) -> None:
        """Load a chat model without generating anything, so the next request starts at once."""

    @abstractmethod
    def embed(self, model: str, inputs: list[str]) -> Sequence[Sequence[float]]:
        """One vector per input. An empty list just loads the model."""

    @abstractmethod
    def chat(
        self, model: str, messages: list[dict[str, str]], *, think: str = "", max_tokens: int | None = None
    ) -> Iterator[tuple[str, Any]]:
        """Stream a reply as ("thinking", text), ("content", text) and finally ("done", stats).

        `messages` are {"role": "system" | "user" | "assistant", "content": text}. `max_tokens`
        caps what the model writes, reasoning included. The stats use Ollama's names:
        prompt_eval_count, eval_count, and eval_duration and total_duration in nanoseconds.
        Closing the generator early stops the model generating."""

    def complete(
        self, model: str, messages: list[dict[str, str]], *, think: str = "", max_tokens: int | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Return the whole reply (without reasoning) and the final stats."""
        content: list[str] = []
        stats: dict[str, Any] = {}
        for kind, payload in self.chat(model, messages, think=think, max_tokens=max_tokens):
            if kind == "content":
                content.append(payload)
            elif kind == "done":
                stats = payload
        return "".join(content).strip(), stats


def open_backend(settings: Settings, *, timeout: float | None = None) -> Backend:
    """A client for the configured backend. Use it in a `with` block.

    `timeout` limits each request to Ollama."""
    if settings.backend == "llamacpp":
        from .llamacpp import LlamaCpp

        return LlamaCpp(
            settings.home, server=settings.llama_server, num_ctx=settings.num_ctx, keep_alive=settings.keep_alive
        )
    from .ollama import Ollama

    extra = {"timeout": timeout} if timeout is not None else {}
    return Ollama(settings.ollama_url, keep_alive=settings.keep_alive, num_ctx=settings.num_ctx, **extra)
