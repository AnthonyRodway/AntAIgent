"""Settings, each overridable with an ANTAI_<NAME> environment variable."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path

# ANTAI_EMBED_MODEL value for no embedding model: search then uses keywords only.
NO_EMBEDDINGS = "none"

# The chat and embedding models each backend uses unless ANTAI_CHAT_MODEL / ANTAI_EMBED_MODEL say otherwise.
DEFAULT_MODELS = {
    "ollama": ("gpt-oss:20b", "nomic-embed-text"),
    # Model files in ANTAI_HOME/models: gpt-oss-20b.gguf and nomic-embed-text.gguf, the same
    # files Ollama uses, so indexes built with Ollama keep working.
    "llamacpp": ("gpt-oss-20b", "nomic-embed-text"),
}


@dataclass(frozen=True)
class Settings:
    # Where the models run: "llamacpp" (llama.cpp's server, started by AntAIgent) or "ollama"
    # (the Ollama app). Each backend has its own model names.
    backend: str = "llamacpp"
    ollama_url: str = "http://127.0.0.1:11434"
    # llama.cpp only: the llama-server program; "" means the newest one `antai setup` put in
    # ANTAI_HOME/llama.cpp.
    llama_server: str = ""
    # llama.cpp only: a folder (a network share, say) that `antai setup` copies model files from.
    model_source: str = ""
    # "" means the backend's default, from DEFAULT_MODELS. An embed_model of "none" means no
    # embedding model: search uses keywords only, with the chat model suggesting the keywords.
    chat_model: str = ""
    embed_model: str = ""
    # Model that writes file, folder and project summaries; "" means the chat model.
    summary_model: str = ""
    # Reasoning effort for models that support levels (gpt-oss: low | medium | high).
    # "true"/"false" toggle thinking on other models; "" leaves it to the model's default.
    think: str = "high"
    # Reasoning effort for writing files. At high effort gpt-oss can reason through the whole
    # context window before it starts the file, so writing has its own, lower default.
    write_think: str = "medium"
    num_ctx: int = 16384
    keep_alive: str = "30m"
    home: Path = Path.home() / ".antai"
    max_file_bytes: int = 1_000_000
    max_pdf_bytes: int = 2_000_000
    chunk_chars: int = 2400
    embed_batch: int = 32
    top_k: int = 12
    # Must leave room inside num_ctx for the question, the model's reasoning and its answer.
    context_chars: int = 30_000

    def __post_init__(self) -> None:
        backend = self.backend.strip().lower()
        if backend not in DEFAULT_MODELS:
            raise ValueError(f"ANTAI_BACKEND must be one of {', '.join(DEFAULT_MODELS)}, not {self.backend!r}")
        chat, embed = DEFAULT_MODELS[backend]
        object.__setattr__(self, "backend", backend)  # frozen: set during construction only
        object.__setattr__(self, "chat_model", self.chat_model or chat)
        embed_model = (self.embed_model or embed).strip()
        object.__setattr__(self, "embed_model", NO_EMBEDDINGS if embed_model.lower() == NO_EMBEDDINGS else embed_model)

    @property
    def embedding(self) -> str | None:
        """The embedding model, or None when search uses keywords only."""
        return None if self.embed_model == NO_EMBEDDINGS else self.embed_model

    @classmethod
    def from_env(cls) -> Settings:
        overrides: dict[str, object] = {}
        for f in dataclasses.fields(cls):
            raw = os.environ.get(f"ANTAI_{f.name.upper()}")
            if raw is None:
                continue
            default = f.default
            if isinstance(default, int):
                overrides[f.name] = int(raw)
            elif isinstance(default, Path):
                overrides[f.name] = Path(raw).expanduser()
            else:
                overrides[f.name] = raw
        return cls(**overrides)

    @property
    def summarizer(self) -> str:
        return self.summary_model or self.chat_model
