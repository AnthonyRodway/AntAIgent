"""Helpers shared by the commands: console output, errors, and finding the project's index."""

from pathlib import Path
from typing import Annotated, NoReturn, Optional

import typer
from rich.console import Console
from rich.markup import escape

from ..config import NO_EMBEDDINGS, Settings
from ..index.store import Store
from ..llm.backend import Backend, ModelError, open_backend
from ..projects import Registry, index_path

console = Console()
err_console = Console(stderr=True)

ProjectOption = Annotated[
    Optional[Path],
    typer.Option(
        "--path", "-p", file_okay=False,
        help="Project folder. Defaults to the learned project containing the current folder, else the most recently used one.",
    ),
]


def fail(message: str) -> NoReturn:
    # Messages carry paths and error text; "[...]" in them must print as-is, not as markup.
    err_console.print(f"[bold red]Error:[/] {escape(message)}", highlight=False)
    raise typer.Exit(1)


_LEVELS = {"ok": "[green]OK[/]  ", "warn": "[yellow]WARN[/]", "fail": "[red]FAIL[/]", "info": "[dim]--  [/]"}


def report(level: str, message: str) -> None:
    """One `doctor`-style line: level is "ok", "warn", "fail" or "info"."""
    text = f"[dim]{escape(message)}[/]" if level == "info" else escape(message)
    console.print(f"{_LEVELS[level]} {text}", highlight=False)


def short(path: str, width: int = 60) -> str:
    return path if len(path) <= width else "..." + path[-(width - 3):]


def connect(settings: Settings, *models: str | None) -> Backend:
    """A client for the configured model backend, after checking it has `models` (None,
    for no embedding model, is skipped)."""
    try:
        client = open_backend(settings)
        missing = client.missing([m for m in models if m])
    except ModelError as exc:
        fail(str(exc))
    if missing:
        commands = "\n".join(f"  {c}" for c in client.download_commands(missing))
        fail(f"{client.name} doesn't have {', '.join(missing)} yet. Download with:\n{commands}")
    return client


def open_project(settings: Settings, path: Optional[Path], check_model: bool = True) -> tuple[Path, Store]:
    registry = Registry(settings.home)
    root = registry.resolve(path)
    if root is None:
        fail("No folders learned yet. Run: antai learn <folder>")
    db = index_path(settings.home, root)
    if not db.exists():
        fail(f'{root} hasn\'t been learned yet. Run: antai learn "{root}"')
    registry.touch(root)
    store = Store(db)
    index_model = (store.get_meta("signature") or "").split("|")[0]
    if check_model and index_model and index_model != settings.embed_model:
        store.close()
        fail(
            f"This index was built with {_model(index_model)}, but {_model(settings.embed_model)} is configured. "
            f"Re-run learn, or set ANTAI_EMBED_MODEL={index_model}."
        )
    return root, store


def _model(embed_model: str) -> str:
    return "no embedding model (keyword search only)" if embed_model == NO_EMBEDDINGS else f"the embedding model {embed_model}"


def installed_grammars() -> set[str]:
    try:
        import tree_sitter_language_pack as tslp

        return set(tslp.downloaded_languages())
    except Exception:
        return set()
