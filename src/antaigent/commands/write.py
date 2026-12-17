"""`antai write`: write a new file from what was learned, such as a script, a notebook or an
Excel input file. It works like asking for a file in the app, except that the file's name is
given and it's saved straight away. The file is only written, never run."""

from contextlib import closing, nullcontext
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
from rich.markdown import Markdown
from rich.markup import escape

from ..chats import ChatStore, chats_path
from ..config import Settings
from ..llm.backend import Backend, ModelError
from ..llm.embed import make_embedder
from ..self_knowledge import own_index
from ..write.draft import Draft, Work, prepare, produce, save
from ..write.excel import TEMPLATE_EXTENSIONS
from ..write.formats import WriteError, file_format
from ..write.plan import Plan, plan_target
from ._common import ProjectOption, connect, console, fail, open_project, print_sources, print_speed


def write(
    file: Annotated[
        Path,
        typer.Argument(
            help="The file to create, such as run_scenario.py, analysis.ipynb or inputs.xlsx. Its extension sets the format.",
            dir_okay=False, resolve_path=True,
        ),
    ],
    request: Annotated[str, typer.Argument(help="What the file should be, in quotes. A sentence is enough.")],
    path: ProjectOption = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace the file if it already exists.")] = False,
    like: Annotated[
        Optional[Path],
        typer.Option(
            "--like",
            help="For an .xlsx file: an existing workbook to copy, keeping its sheets, columns and formatting. "
            "By default the model picks one from the project when the request calls for it.",
            dir_okay=False, resolve_path=True,
        ),
    ] = None,
    k: Annotated[Optional[int], typer.Option("--k", "-k", min=1, help="How many excerpts to retrieve.")] = None,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="Chat model to write with.")] = None,
    think: Annotated[
        Optional[str], typer.Option("--think", help="Reasoning effort: low, medium or high. Default: ANTAI_WRITE_THINK (medium).")
    ] = None,
    sources: Annotated[bool, typer.Option("--sources/--no-sources", help="List the excerpts given to the model.")] = True,
) -> None:
    """Write a new file from what was learned: a script, notebook, Excel workbook, CSV and so on."""
    try:
        fmt = file_format(file)
        if like is not None:
            _check_like(like, fmt.kind)
    except WriteError as exc:
        fail(str(exc))
    if file.exists() and not overwrite:
        fail(f"{file} already exists. Choose another name, or add --overwrite to replace it.")
    settings = Settings.from_env()
    chat_model = model or settings.chat_model
    client = connect(settings, settings.embedding, chat_model)
    root, store = open_project(settings, path)
    embedder = make_embedder(client, settings)
    with store:
        try:
            with console.status("Choosing which files to read...") as status:

                def learning(done: int, total: int, current: str) -> None:
                    if total:  # only shown when some of AntAIgent's files changed
                        status.update(f"Learning AntAIgent's own files ({done}/{total})...")

                made = _made_files(settings, root)
                plan = plan_target(client, chat_model, store, file.name, request, made)
                if like is not None:
                    inside = like.is_relative_to(root)
                    plan = Plan(plan.name, like.relative_to(root).as_posix() if inside else str(like), plan.read)
                own = own_index(settings, embedder, request, root, learning)
                with nullcontext() if own is None else own:
                    status.update("Searching the index...")
                    work = prepare(
                        store, embedder, request, plan,
                        root=root, k=k or settings.top_k, context_chars=settings.context_chars,
                        complete=lambda messages, max_tokens: client.complete(
                            chat_model, messages, think=settings.think, max_tokens=max_tokens
                        )[0],
                        own=own, made=made,
                    )
        except (ModelError, WriteError) as exc:
            fail(str(exc))
    context = work.context
    if not context.hits and work.template is None:
        fail("The index is empty, so there's nothing to write from. Check `antai status`.")

    excerpts = f"{len(context.hits)} excerpts"
    if context.own_excerpts:
        excerpts += f" ({context.own_excerpts} from AntAIgent's own files)"
    kind = f"{fmt.name}, a copy of {work.template.name}" if work.template is not None else fmt.name
    console.print(f"[dim]{escape(f'{root} | {excerpts} | {kind} | {chat_model}')}[/]", highlight=False)
    try:
        draft, stats = _make(client, chat_model, work, think if think is not None else settings.write_think)
        save(draft, file, overwrite=overwrite)
    except (ModelError, WriteError) as exc:
        fail(f"{exc} Nothing was written.")
    except KeyboardInterrupt:
        fail("Stopped, so nothing was written.")

    console.print(f"[green]Wrote[/] {escape(str(file))} ({fmt.name}, {escape(draft.description)})", highlight=False)
    for problem in draft.problems:
        console.print(f"[yellow]CHECK[/] {escape(problem)}", highlight=False)
    notes = "\n".join(filter(None, [draft.notes, *(f"- {remark}" for remark in draft.remarks)]))
    if notes:
        console.print()
        console.print(Markdown(notes))
    if sources:
        print_sources(context.hits)
    print_speed(stats)
    console.print("[dim]A model wrote this file: read it through before you run or rely on it.[/]")


def _made_files(settings: Settings, root: Path) -> list[str]:
    """The project's files that were made in the app's chats, so aren't examples to follow."""
    db = chats_path(settings.home, root)
    if not db.exists():
        return []
    with ChatStore(db) as chats:
        return chats.made_files(root)


def _check_like(like: Path, kind: str) -> None:
    if kind != "excel":
        raise WriteError("Only an Excel file (.xlsx) can be a copy of a workbook.")
    if like.suffix.lower() not in TEMPLATE_EXTENSIONS:
        raise WriteError(f"{like.name} isn't an Excel workbook (.xlsx or .xlsm), so it can't be copied.")
    if not like.is_file():
        raise WriteError(f"{like} doesn't exist.")


def _make(client: Backend, model: str, work: Work, effort: str) -> tuple[Draft, dict[str, Any]]:
    """Make the file, showing its description and then progress. Returns it and the stats."""
    name = work.plan.name
    brief, lines = "", 0
    draft: Optional[Draft] = None
    stats: dict[str, Any] = {}
    with console.status(f"Planning {name}...") as status, closing(produce(client, model, work, effort)) as events:
        for kind, payload in events:
            if kind == "brief":
                brief += payload
            elif kind == "file":
                if brief.strip():
                    console.print(Markdown(brief))
                    console.print()
                    brief = ""
                lines += payload.count("\n")
                status.update(f"Writing {name}... {lines:,} lines")
            elif kind == "retry":
                lines = 0
                console.print(f"[dim]A check found a problem, so the model is putting it right: {escape(' '.join(payload))}[/]")
            elif kind == "draft":
                draft = payload
            elif kind == "done":
                stats = payload
    if draft is None:
        raise WriteError("The model didn't write the file.")
    return draft, stats
