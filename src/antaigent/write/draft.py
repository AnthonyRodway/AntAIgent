"""Make a new file from what was learned, following a plan (see plan.py).

1. prepare: gather the project's material for the request, with the files the plan names.
2. produce: have the model describe the file from that material, then write it, then check
   it. If something looks wrong, the model gets one chance to put it right.
3. save: write the file where the user says.

Used by the app's Ask tab and `antai write`. The file is only written, never run.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from ..index.store import Store
from ..query.context import Context, Prompt, gather
from ..query.keywords import CompleteFn
from ..query.retrieval import QueryEmbedder
from . import excel
from .formats import FileFormat, WriteError, file_format, render
from .plan import Plan

if TYPE_CHECKING:
    from ..llm.backend import Backend

_MATERIAL = """\
using material retrieved from the project: excerpts of its files, and when available a \
project overview, summaries of files and folders, and code-graph facts found by static \
analysis (where things are defined, what calls them, what imports what)."""

BRIEF_PROMPT = f"""\
You are AntAIgent, a local assistant. You describe a new file for a project, for a colleague \
who will write it from your description, {_MATERIAL}

- Work out from the request and the material what the file should contain, and say it \
concretely: which parts, sheets or steps, and the real names of the modules, functions, \
columns and values to use, exactly as the material shows them.
- Settle what the request leaves open with the simplest choice that fits the project, and \
say in a few words what you assumed. Add nothing the request doesn't call for, and never \
invent names or facts the material doesn't show.
- Don't write the file itself, or any code or JSON. Use at most 120 words of plain \
Markdown, with no heading."""

WRITE_PROMPT = f"""\
You are AntAIgent, a local assistant that writes new files for a project, {_MATERIAL}

- Write the file the request asks for, complete and ready to use. Follow its description, \
which was worked out from the same material. Where the two disagree, the material is right.
- Use the real module, function, file, sheet and column names that the material shows, and \
follow the conventions of the files it resembles.
- Don't invent functions, settings, columns or paths the material doesn't show. Where \
something is missing, put a clearly marked TODO in the file and say so in the notes.
- Reply with the file in one code block, and nothing before it. After it, add a short \
"Notes:" list: any assumptions and TODOs, and what to check before using the file. Cite \
the excerpts you relied on as `path:start-end`."""

CHANGE_PROMPT = """\
This changes a file made earlier in the chat, shown as its current version. Keep everything \
the request doesn't change, and reply with the whole file again, not only the changed part."""

# A file needs room in the model's context that an answer doesn't, so the excerpts get this
# share of ANTAI_CONTEXT_CHARS.
CONTEXT_SHARE = 2 / 3
# Chunks of each file the plan or the request names, such as a script to adapt.
FILE_CHUNKS = 4
# A longer file can't be changed in the chat: it and the new version wouldn't both fit.
MAX_CHANGE_CHARS = 16_000


@dataclass(frozen=True)
class Draft:
    """A file the model wrote, checked but not saved. Plain values only, as chats keep it."""

    name: str
    source: str  # what the model wrote: the file, or the script or JSON a notebook or workbook is made from
    data: bytes  # the file to save
    description: str  # its size, such as "42 lines"
    notes: str = ""  # the model's notes on the file, as Markdown
    problems: list[str] = field(default_factory=list)  # what still looks wrong
    remarks: list[str] = field(default_factory=list)  # what AntAIgent did that the model didn't ask for
    preview: list[dict[str, Any]] = field(default_factory=list)  # a workbook's changed sheets
    copy: str = ""  # the workbook it's a copy of: a path in the project, or a full path
    read: list[str] = field(default_factory=list)  # the project files read for it
    saved_to: str = ""

    @property
    def format(self) -> FileFormat:
        return file_format(Path(self.name))


# --- 1. Prepare ------------------------------------------------------------------------


@dataclass(frozen=True)
class Work:
    """Everything the model needs to make the file."""

    request: str
    plan: Plan
    format: FileFormat
    template: excel.Template | None
    context: Context

    @property
    def _file(self) -> str:
        return f"The file: `{self.plan.name}` ({self.format.name})."

    def brief_messages(self) -> list[dict[str, str]]:
        system = f"{BRIEF_PROMPT}\n\n{self._file}"
        if self.template is not None:
            system += (
                f" It starts as a copy of `{self.template.name}`, and everything you don't mention stays as it is. So "
                "describe only the changes, as few as the request needs: in which sheet, which rows stay (by the "
                "values in a column), which values change, and which rows are new. Never go by row numbers: longer "
                "tables are listed only in part. Choose rows by the column that holds the request's own words, which "
                "the template's listing ends with, over one that only resembles them. Something to add is a new row, "
                "not a change to one that is there. Don't add sheets or columns. When rows are left out or added, "
                "AntAIgent itself updates row numbers, settings that count those rows and matching rows on other "
                "sheets, so say nothing about those. For a test file, change as little as makes it quick to use: a "
                "setting such as fewer years, rather than leaving out rows that others may need."
            )
        if self.plan.change:
            system += " It was made earlier in this chat. Describe only what this request changes in it."
        return [{"role": "system", "content": system}, *self.context.messages[1:]]

    def messages(self, brief: str) -> list[dict[str, str]]:
        *earlier, last = self.context.messages
        if brief.strip():
            last = {**last, "content": f"{last['content']}\n\nDescription of the file:\n{brief.strip()}"}
        return [*earlier, last]


def prepare(
    store: Store,
    embedder: QueryEmbedder | None,
    request: str,
    plan: Plan,
    *,
    root: Path,
    k: int,
    context_chars: int,
    history: Sequence[tuple[str, str]] = (),
    current: Draft | None = None,
    complete: CompleteFn | None = None,
    own: Store | None = None,
) -> Work:
    """Gather the project's material for `request`. `current` is the file it changes, if the
    plan says it changes one."""
    fmt = file_format(Path(plan.name))
    template = excel.Template(Path(plan.copy).name, root / plan.copy) if plan.copy else None  # or a full path
    changing = current if plan.change else None
    if changing is not None and changing.format.kind == "excel":
        # The change is made to the workbook as it is now, so earlier changes can't get lost:
        # asked to repeat them, models leave some out.
        latest = excel.Template(changing.name, changing.data)
        template = latest if fmt.kind == "excel" else None
    notes: list[tuple[str, str]] = []
    instructions = fmt.instructions
    if template is not None:
        instructions = excel.template_instructions(template)
        notes.append((f"Template: {template.name}", excel.describe(template, request)))
    system = f"{WRITE_PROMPT}\n\nThe file to write: `{plan.name}` ({fmt.name}). {instructions}"
    if changing is not None and template is None:
        if changing.format.kind == "excel":
            now = excel.describe(latest)
        elif len(changing.source) <= MAX_CHANGE_CHARS:
            now = f"````{changing.format.language}\n{changing.source}\n````"
        else:
            raise WriteError(f"{changing.name} is too long to change here. Save it and edit it, or ask for a new file.")
        notes.append((f"Current version of {changing.name}", now))
        system += f"\n\n{CHANGE_PROMPT}"
    prompt = Prompt(
        system=system, label="Request", file_chunks=FILE_CHUNKS, files=plan.read, notes=tuple(notes),
        skip=(plan.copy,) if plan.copy else (),  # the listing shows it better than its excerpts
    )
    context = gather(
        store, embedder, request,
        project=root.name, k=k, context_chars=int(context_chars * CONTEXT_SHARE), history=history,
        complete=complete, own=own, prompt=prompt,
    )
    return Work(request, plan, fmt, template, context)


# --- 2. Produce ------------------------------------------------------------------------


def produce(client: Backend, model: str, work: Work, effort: str) -> Iterator[tuple[str, Any]]:
    """Make the file, yielding as it goes: ("thinking", text), ("brief", text) for its
    description, ("file", text) for the reply that holds it, ("retry", problems) when the
    model is asked to fix it, and finally ("draft", Draft) and ("done", stats).

    Closing the generator early stops the model."""
    totals: dict[str, int] = {}

    def stream(messages: list[dict[str, str]], think: str, kind: str) -> Iterator[tuple[str, Any]]:
        reply: list[str] = []
        stats: dict[str, Any] = {}
        with closing(client.chat(model, messages, think=think)) as events:
            for event, payload in events:
                if event == "content":
                    reply.append(payload)
                    yield kind, payload
                elif event == "thinking":
                    yield event, payload
                elif event == "done":
                    stats = payload
        for key in ("prompt_eval_count", "eval_count", "eval_duration", "total_duration"):
            totals[key] = totals.get(key, 0) + int(stats.get(key) or 0)
        return "".join(reply), stats

    brief, _ = yield from stream(work.brief_messages(), effort, "brief")
    messages = work.messages(brief)
    reply, stats = yield from stream(messages, effort, "file")
    draft: Draft | None = None
    failure: WriteError | None = None
    try:
        draft = finish(work, reply, stats)
        problems = draft.problems
    except OutOfRoom:
        raise
    except WriteError as exc:
        failure, problems = exc, [str(exc)]
    if problems:
        yield "retry", problems
        correction = (
            "AntAIgent checked that and found:\n" + "\n".join(f"- {p}" for p in problems)
            + "\n\nReply with the whole file again, put right, and its notes. If one of these is as it should "
            "be, leave it and say why in the notes."
        )
        again = [*messages, {"role": "assistant", "content": reply or "(no reply)"}, {"role": "user", "content": correction}]
        reply, stats = yield from stream(again, effort, "file")
        try:
            second = finish(work, reply, stats)
            if draft is None or len(second.problems) <= len(draft.problems):
                draft = second
        except WriteError as exc:  # the first try, if there was one, is better than nothing
            failure = exc
    if draft is None:
        raise failure or WriteError("The model didn't write the file.")
    yield "draft", draft
    yield "done", totals


class Unfinished(WriteError):
    """The reply's code block never ends."""


class OutOfRoom(WriteError):
    """The model's context was full before the file was finished."""


_OPENING = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")


def parse_reply(reply: str) -> tuple[str, str]:
    """(the file, the notes) from the model's reply: the first code block, and whatever is
    around it. A code block ends, as in CommonMark, at a line of at least as many of the
    same fence characters, so blocks fenced with fewer inside the file don't end it."""
    lines = reply.split("\n")
    for start, line in enumerate(lines):
        opening = _OPENING.match(line)
        if opening and not (opening.group("fence")[0] == "`" and "`" in opening.group("info")):
            break
    else:
        said = reply.strip()
        raise WriteError(
            f"The model didn't write the file. It said:\n\n{said[:2000]}" if said else "The model didn't reply."
        )
    fence = opening.group("fence")
    for end in range(start + 1, len(lines)):
        line = lines[end]
        closing_fence = line.strip()
        if (
            len(line) - len(line.lstrip(" ")) <= 3
            and len(closing_fence) >= len(fence)
            and set(closing_fence) == {fence[0]}
        ):
            body = "\n".join(lines[start + 1 : end])
            notes = "\n\n".join(p for p in ("\n".join(lines[:start]).strip(), "\n".join(lines[end + 1 :]).strip()) if p)
            return body, notes
    raise Unfinished("The model's reply stopped before the end of the file.")


def partial_file(reply: str) -> str:
    """The file as far as the model has written it, for showing while it streams in."""
    try:
        return parse_reply(reply)[0]
    except Unfinished:
        lines = reply.split("\n")
        start = next(i for i, line in enumerate(lines) if _OPENING.match(line))
        return "\n".join(lines[start + 1 :])
    except WriteError:
        return ""


_NOTES_HEADING = re.compile(r"^\W*notes\W*$", re.IGNORECASE)


def finish(work: Work, reply: str, stats: dict[str, Any]) -> Draft:
    """Turn the model's reply into the file. `stats` are the reply's final stats."""
    try:
        body, notes = parse_reply(reply)
    except WriteError:
        # Its reasoning counts against the context window too, and at high effort it can use
        # all of it before the file is finished, or even begun.
        if stats.get("done_reason") == "length":
            raise OutOfRoom(
                "The model ran out of room before finishing the file. Try a lower reasoning effort, a smaller "
                "request, or a larger ANTAI_NUM_CTX."
            ) from None
        raise
    if not body.strip():
        raise WriteError("The model wrote an empty file.")
    rendered = render(work.format, body, work.template, work.request)
    lines = notes.split("\n")
    fences = [i for i, line in enumerate(lines) if _OPENING.match(line)]
    if len(fences) % 2:  # left over from a block closed twice
        del lines[fences[0]]
    if lines and _NOTES_HEADING.match(lines[0]):
        del lines[0]
    notes = "\n".join(lines).strip()
    return Draft(
        work.plan.name, body, rendered.data, rendered.description, notes, rendered.problems, rendered.remarks,
        rendered.preview, work.plan.copy, list(work.plan.read),
    )


# --- 3. Save ---------------------------------------------------------------------------


def save(draft: Draft, target: Path, *, overwrite: bool = False) -> None:
    """Write the file to `target`, creating its folder if need be. Never replaces an existing
    file unless `overwrite`, and never leaves a half-written one."""
    if target.is_dir():
        raise WriteError(f"{target} is a folder.")
    if target.exists() and not overwrite:
        raise WriteError(f"{target} already exists, so it wasn't replaced.")
    partial = target.with_name(f".{target.name}.antai-partial")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(draft.data)
        os.replace(partial, target)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise WriteError(f"Couldn't write {target}: {exc}") from None


def copied_name(draft: Draft) -> str:
    """The name of the workbook the file is a copy of, or ""."""
    return PurePosixPath(draft.copy.replace("\\", "/")).name if draft.copy else ""
