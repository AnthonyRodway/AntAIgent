"""`antai doctor`: check the model backend, the models, GPU use, the code parsers and optional extras."""

import importlib.util

import typer

from .. import self_knowledge
from ..config import Settings
from ..index.store import Store
from ..ingest.chunking import CODE_LANGUAGES
from ..llm.backend import BACKEND_NAMES, ModelError, open_backend
from ._common import installed_grammars
from ._common import report as _line


def doctor() -> None:
    """Check that the model backend, the models, the GPU and the code parsers are ready."""
    settings = Settings.from_env()
    healthy = True
    models = tuple(m for m in (settings.chat_model, settings.embedding) if m)
    try:
        with open_backend(settings) as client:
            where = f" at {settings.ollama_url}" if settings.backend == "ollama" else ""
            if settings.backend == "llamacpp":
                where = f", models in {settings.home / 'models'}"
            _line("ok", f"{client.version()}{where} (ANTAI_BACKEND={settings.backend})")
            missing = client.missing(models)
            for role, name in (("chat model", settings.chat_model), ("embedding model", settings.embedding)):
                if name is None:
                    _line("ok", "embedding model: none, so search uses keywords, with the chat model suggesting them")
                elif name in missing:
                    healthy = False
                    _line("fail", f"{role} {name} is missing. Run: {'; '.join(client.download_commands([name]))}")
                else:
                    _line("ok", f"{role}: {name}")
            for check in client.checks(models):
                healthy = healthy and check.level != "fail"
                _line(check.level, check.message)
    except ModelError as exc:
        _line("fail", f"{BACKEND_NAMES[settings.backend]}: {exc}")
        raise typer.Exit(1) from None

    missing_parsers = sorted(set(CODE_LANGUAGES.values()) - installed_grammars())
    if missing_parsers:
        _line("warn", f"Code parsers not installed for: {', '.join(missing_parsers)}. Run: antai setup")
    else:
        _line("ok", "Code parsers installed")

    own = self_knowledge.own_root()
    db = self_knowledge.own_index_path(settings.home)
    if db.exists():
        with Store(db) as store:
            files = store.stats()["files_indexed"]
        _line("ok", f"AntAIgent's own files: {files} learned from {own}, for questions about AntAIgent")
    else:
        _line("info", f"AntAIgent's own files ({own}) are learned the first time you ask about AntAIgent")

    extras = [
        ("duckdb", "data file profiling (CSV, Parquet, Excel)", "uv pip install duckdb"),
        ("openpyxl", "Excel profiling", "uv pip install openpyxl"),
        ("pypdf", "reading PDFs", "uv pip install pypdf"),
        ("watchfiles", "antai watch", "uv pip install watchfiles"),
        ("PySide6", "the desktop app (antai gui)", 'uv pip install -e ".[gui]"'),
    ]
    for module, purpose, hint in extras:
        if importlib.util.find_spec(module) is not None:
            _line("ok", f"{module} for {purpose}")
        else:
            _line("warn", f"{module} isn't installed, so {purpose} is unavailable. Run: {hint}")
    raise typer.Exit(0 if healthy else 1)
