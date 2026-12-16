"""Helpers shared by the commands: console output, errors, and finding the project's index."""

from pathlib import Path
from typing import Annotated, Any, NoReturn, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from ..config import NO_EMBEDDINGS, Settings
from ..index.store import Store
from ..llm.backend import Backend, ModelError, open_backend
from ..projects import Registry, index_path
from ..query.retrieval import Hit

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


def print_sources(hits: list[Hit]) -> None:
    """The excerpts given to the model, numbered."""
    table = Table(box=None, show_header=False, padding=(0, 1), title="Sources", title_justify="left", title_style="bold")
    table.add_column(justify="right")
    table.add_column(overflow="fold", ratio=3)
    table.add_column(overflow="fold", ratio=2)
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        table.add_row(Text(f"{n}.", style="dim"), Text(c.location), Text(", ".join(c.symbols[:3]), style="dim"))
    console.print()
    console.print(table)


def print_speed(stats: dict[str, Any]) -> None:
    """Token counts and generation speed from a reply's final stats."""
    if not stats:
        return
    generated = stats.get("eval_count", 0)
    seconds = stats.get("eval_duration", 0) / 1e9
    rate = f" at {generated / seconds:.0f} tok/s" if seconds else ""
    total = stats.get("total_duration", 0) / 1e9
    console.print(
        f"[dim]{stats.get('prompt_eval_count', 0):,} prompt tokens, {generated:,} generated{rate}, {total:.1f}s total[/]"
    )


def _model(embed_model: str) -> str:
    return "no embedding model (keyword search only)" if embed_model == NO_EMBEDDINGS else f"the embedding model {embed_model}"


def installed_grammars() -> set[str]:
    try:
        import tree_sitter_language_pack as tslp

        return set(tslp.downloaded_languages())
    except Exception:
        return set()
