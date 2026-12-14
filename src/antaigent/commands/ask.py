"""`antai ask`: answer a question from the project's index, streaming the reply. A question
about AntAIgent itself is also answered from AntAIgent's own files."""

from contextlib import nullcontext
from typing import Annotated, Any, Optional

import typer
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from ..config import Settings
from ..llm.backend import Backend, ModelError
from ..llm.embed import make_embedder
from ..query.context import gather
from ..query.retrieval import Hit
from ..self_knowledge import own_index
from ._common import ProjectOption, connect, console, fail, open_project


def ask(
    question: Annotated[str, typer.Argument(help="Your question, in quotes.")],
    path: ProjectOption = None,
    k: Annotated[Optional[int], typer.Option("--k", "-k", min=1, help="How many excerpts to retrieve.")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="Chat model to answer with.")] = None,
    think: Annotated[Optional[str], typer.Option("--think", help="Reasoning effort: low, medium or high.")] = None,
    show_thinking: Annotated[bool, typer.Option("--show-thinking", help="Print the model's reasoning too.")] = False,
    sources: Annotated[bool, typer.Option("--sources/--no-sources", help="List the excerpts given to the model.")] = True,
) -> None:
    """Answer a question from what was learned about the project."""
    settings = Settings.from_env()
    chat_model = model or settings.chat_model
    client = connect(settings, settings.embedding, chat_model)
    root, store = open_project(settings, path)
    embedder = make_embedder(client, settings)
    with store:
        try:
            with console.status("Searching the index...") as status:

                def learning(done: int, total: int, current: str) -> None:
                    if total:  # only shown when some of AntAIgent's files changed
                        status.update(f"Learning AntAIgent's own files ({done}/{total})...")

                own = own_index(settings, embedder, question, root, learning)
                with nullcontext() if own is None else own:
                    status.update("Searching the index...")
                    context = gather(
                        store, embedder, question,
                        project=root.name, k=k or settings.top_k, context_chars=settings.context_chars,
                        complete=lambda messages, max_tokens: client.complete(
                            chat_model, messages, think=settings.think, max_tokens=max_tokens
                        )[0],
                        own=own,
                    )
        except ModelError as exc:
            fail(str(exc))
    if not context.hits:
        fail("The index is empty, so there's nothing to answer from. Check `antai status`.")

    if context.terms:
        console.print(f"[dim]Searched for: {escape(context.terms)}[/]", highlight=False)
    extras = [f"{len(context.hits)} excerpts"]
    if context.own_excerpts:
        extras[0] += f" ({context.own_excerpts} from AntAIgent's own files)"
    if context.symbols or context.files:
        extras.append("graph: " + ", ".join(context.symbols + context.files))
    if context.summaries:
        extras.append(f"{len(context.summaries)} summaries")
    console.print(f"[dim]{escape(f'{root} | ' + ' | '.join(extras) + f' | {chat_model}')}[/]", highlight=False)
    try:
        stats = _stream_answer(
            client, chat_model, context.messages, think if think is not None else settings.think, show_thinking
        )
    except ModelError as exc:
        fail(str(exc))
    if sources:
        _print_sources(context.hits)
    _print_speed(stats)


def _stream_answer(
    client: Backend, model: str, messages: list[dict[str, str]], think: str, show_thinking: bool
) -> dict[str, Any]:
    answer = ""
    stats: dict[str, Any] = {}
    reasoning_shown = False
    status = console.status("Thinking...")
    status.start()
    live: Optional[Live] = None
    try:
        for kind, payload in client.chat(model, messages, think=think):
            if kind == "thinking" and show_thinking:
                if not reasoning_shown:
                    status.stop()
                    console.rule("[dim]reasoning[/]", style="dim")
                    reasoning_shown = True
                console.print(payload, end="", style="dim", markup=False, highlight=False)
            elif kind == "content":
                if live is None:
                    status.stop()
                    if reasoning_shown:
                        console.print()
                        console.rule(style="dim")
                    live = Live(console=console, refresh_per_second=8, transient=True, vertical_overflow="ellipsis")
                    live.start()
                answer += payload
                live.update(Markdown(answer))
            elif kind == "done":
                stats = payload
    finally:
        status.stop()
        if live is not None:
            live.stop()
    if answer.strip():
        console.print(Markdown(answer))
    else:
        console.print("[yellow]The model returned an empty answer.[/]")
    return stats


def _print_sources(hits: list[Hit]) -> None:
    table = Table(box=None, show_header=False, padding=(0, 1), title="Sources", title_justify="left", title_style="bold")
    table.add_column(justify="right")
    table.add_column(overflow="fold", ratio=3)
    table.add_column(overflow="fold", ratio=2)
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        table.add_row(Text(f"{n}.", style="dim"), Text(c.location), Text(", ".join(c.symbols[:3]), style="dim"))
    console.print()
    console.print(table)


def _print_speed(stats: dict[str, Any]) -> None:
    if not stats:
        return
    generated = stats.get("eval_count", 0)
    seconds = stats.get("eval_duration", 0) / 1e9
    rate = f" at {generated / seconds:.0f} tok/s" if seconds else ""
    total = stats.get("total_duration", 0) / 1e9
    console.print(
        f"[dim]{stats.get('prompt_eval_count', 0):,} prompt tokens, {generated:,} generated{rate}, {total:.1f}s total[/]"
    )
