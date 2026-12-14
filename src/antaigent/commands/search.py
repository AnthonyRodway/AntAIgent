"""`antai search`: show what retrieval finds for a query, without calling the chat model."""

from typing import Annotated

import typer
from rich.table import Table
from rich.text import Text

from ..config import Settings
from ..llm.backend import ModelError
from ..llm.embed import make_embedder
from ..query.retrieval import search as hybrid_search
from ._common import ProjectOption, connect, console, fail, open_project


def search(
    query: Annotated[str, typer.Argument(help="Words or a question to search for.")],
    path: ProjectOption = None,
    k: Annotated[int, typer.Option("--k", "-k", min=1, help="How many results to show.")] = 10,
) -> None:
    """Show the excerpts a query retrieves, without asking the model. Handy for checking retrieval."""
    settings = Settings.from_env()
    client = connect(settings, settings.embedding)
    root, store = open_project(settings, path)
    with store:
        try:
            hits = hybrid_search(store, make_embedder(client, settings), query, k)
        except ModelError as exc:
            fail(str(exc))
    caption = (
        "Vector/Keyword: rank in each search before fusion" if settings.embedding
        else "Keyword search only (no embedding model), on the words given"
    )
    table = Table(title=str(root), title_justify="left", caption=caption)
    table.add_column("#", justify="right")
    table.add_column("Location", overflow="fold", ratio=3)
    table.add_column("Symbols", overflow="fold", ratio=2)
    table.add_column("Vector", justify="right")
    table.add_column("Keyword", justify="right")
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        table.add_row(
            str(n),
            Text(c.location),
            Text(", ".join(c.symbols[:2]), style="dim"),
            str(hit.vector_rank or "-"),
            str(hit.keyword_rank or "-"),
        )
    console.print(table)
