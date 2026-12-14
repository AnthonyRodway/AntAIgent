"""The model backend is chosen in the settings, and each has its own default models."""

import pytest

from antaigent.config import Settings
from antaigent.llm.backend import open_backend
from antaigent.llm.embed import make_embedder
from antaigent.llm.llamacpp import LlamaCpp
from antaigent.llm.ollama import Ollama


def test_each_backend_has_its_own_default_models(monkeypatch):
    for name in ("ANTAI_BACKEND", "ANTAI_CHAT_MODEL", "ANTAI_EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert (Settings().backend, Settings().think) == ("llamacpp", "high")
    llamacpp = Settings(backend=" LlamaCpp")
    assert (llamacpp.backend, llamacpp.chat_model, llamacpp.embed_model) == ("llamacpp", "gpt-oss-20b", "nomic-embed-text")
    ollama = Settings(backend=" Ollama")
    assert (ollama.backend, ollama.chat_model, ollama.embed_model) == ("ollama", "gpt-oss:20b", "nomic-embed-text")
    assert Settings(backend="ollama", chat_model="llama3").chat_model == "llama3"

    monkeypatch.setenv("ANTAI_BACKEND", "ollama")
    monkeypatch.setenv("ANTAI_EMBED_MODEL", "my-embedder")
    from_env = Settings.from_env()
    assert (from_env.backend, from_env.chat_model, from_env.embed_model) == ("ollama", "gpt-oss:20b", "my-embedder")
    with pytest.raises(ValueError, match="ANTAI_BACKEND must be one of ollama, llamacpp, not 'copilot'"):
        Settings(backend="copilot")


def test_search_can_go_without_an_embedding_model():
    keywords_only = Settings(embed_model=" None ")
    assert (keywords_only.embed_model, keywords_only.embedding) == ("none", None)
    assert make_embedder(object(), keywords_only) is None
    assert Settings().embedding == "nomic-embed-text"


def test_open_backend_gives_the_configured_backend(tmp_path):
    with open_backend(Settings(home=tmp_path, backend="ollama", keep_alive="5m", num_ctx=8192)) as client:
        assert isinstance(client, Ollama) and (client.keep_alive, client.num_ctx) == ("5m", 8192)
    with open_backend(Settings(home=tmp_path, backend="llamacpp", keep_alive="5m", num_ctx=8192)) as client:
        assert isinstance(client, LlamaCpp) and (client.keep_alive, client.num_ctx) == ("5m", 8192)
