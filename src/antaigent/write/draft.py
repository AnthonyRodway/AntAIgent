"""Make a new file from what was learned, following a plan (see plan.py).

1. prepare: gather the project's material for the request, with the files the plan names.
2. produce: have the model describe the file from that material, then write it, then check
   it. If something looks wrong, the model gets one chance to put it right.
3. save: write the file where the user says.

A change to a file that was saved starts from the file on disk, so it builds on whatever
was done to it since.

Used by the app's Ask tab and `antai write`. The file is only written, never run.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from ..index.indexer import decode_text
from ..index.store import Store
from ..projects import path_in
from ..query.context import Context, Prompt, gather
from ..query.keywords import CompleteFn
from ..query.retrieval import QueryEmbedder
from . import excel
from .formats import FileFormat, Unchanged, WriteError, file_format, keep_form, read_notebook, render
from .plan import Plan, files_not_named, similar_workbooks, typical_workbook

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
- Don't say that the file matches or follows files you aren't shown.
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
- Don't say that the file matches or was checked against files you aren't shown.
- Reply with the file in one code block, and nothing before it. After it, add a short \
"Notes:" list: any assumptions and TODOs, and what to check before using the file. Cite \
the excerpts you relied on as `path:start-end`."""

CHANGE_PROMPT = """\
This changes a file that exists already, shown as its current version. Keep everything the \
request doesn't change, and reply with the whole file again, not only the changed part. If \
the request says something doesn't work, put its cause right, and say in the notes what it was."""

# A file needs room in the model's context that an answer doesn't, so the excerpts get this
# share of ANTAI_CONTEXT_CHARS.
CONTEXT_SHARE = 2 / 3
# Chunks of each file the plan or the request names, such as a script to adapt.
FILE_CHUNKS = 4
# A longer file can't be changed in the chat: it and the new version wouldn't both fit.
MAX_CHANGE_CHARS = 16_000
# The most that is shown of a file to follow, and of the chat's latest file when another is made.
EXAMPLE_CHARS = 10_000
# Of a chat's earlier requests, when a file is made again: the first, and this many of the latest.
MAX_REQUESTS = 5
REQUEST_CHARS = 400
LATEST_CHARS = 5_000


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
    replaces: str = ""  # the saved file it's a new version of

    @property
    def format(self) -> FileFormat:
        return file_format(Path(self.name))


def open_saved(path: Path) -> Draft:
    """A file on disk, to be changed. `problems` are the errors a notebook shows."""
    fmt = file_format(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise WriteError(f"Couldn't read {path}: {exc}") from None
    errors: list[str] = []
    if fmt.kind == "notebook":
        try:
            source, errors = read_notebook(data)
        except WriteError as exc:
            raise WriteError(f"Couldn't read {path.name}. {exc}") from None
    else:
        source = "" if fmt.kind == "excel" else decode_text(data).replace("\r\n", "\n")
    return Draft(path.name, source, data, "", problems=errors, replaces=str(path))


def as_saved(draft: Draft) -> Draft:
    """A file made in a chat as it is now: what is on disk, if it was saved and is still there."""
    path = Path(draft.saved_to)
    if not draft.saved_to or not path.is_file():
        return draft
    return replace(open_saved(path), copy=draft.copy, read=draft.read)


# --- 1. Prepare ------------------------------------------------------------------------


@dataclass(frozen=True)
class Work:
    """Everything the model needs to make the file."""

    request: str
    plan: Plan
    format: FileFormat
    template: excel.Template | None
    context: Context
    before: Draft | None = None  # the version it changes, if that is the same kind of file
    place: str = ""  # where that is, and which file to follow, told to the model
    caution: str = ""  # what to say with a workbook that doesn't follow any of the project's
    words: excel.Vocabulary = field(default_factory=excel.Vocabulary)  # of the project's workbooks of its kind

    def brief_messages(self) -> list[dict[str, str]]:
        system = f"{BRIEF_PROMPT}\n\nThe file: `{self.plan.name}` ({self.format.name}).{self.place}"
        if self.template is not None:
            system += (
                f" It starts as a copy of `{self.template.name}`, and everything you don't mention stays as it is. So "
                "describe only the changes, as few as the request needs: in which sheet, which rows stay (by the "
                "values in a column), which values change, and which rows are new. Never go by row numbers: longer "
                "tables are listed only in part. Choose rows by the column that holds the request's own words, which "
                "the template's listing ends with, over one that only resembles them. Something to add is a new row, "
                "not a change to one that is there. Base it on the row most like it, and change only what the request "
                "needs: values that no row combines may not work together. Don't add sheets or columns. When rows are left out or added, "
                "AntAIgent itself updates row numbers, settings that count those rows and matching rows on other "
                "sheets, so say nothing about those. For a test file, change as little as makes it quick to use: a "
                "setting such as fewer years, rather than leaving out rows that others may need."
            )
        if self.plan.change:
            system += (
                " It exists already, and you are shown it as it is now. Describe only what this request changes in it. If "
                "the request says something doesn't work, say what causes that and how to put it right."
            )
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
    files: Sequence[Draft] = (),
    made: Collection[str] = (),
    requests: Sequence[str] = (),
    complete: CompleteFn | None = None,
    own: Store | None = None,
) -> Work:
    """Gather the project's material for `request`. `files` are those made in the chat, the
    latest first, and `made` the project's files that were made in any chat (see plan.py).
    `requests` are the earlier messages of the chat that asked for a file, the first one first."""
    fmt = file_format(Path(plan.name))
    template = excel.Template(Path(plan.copy).name, root / plan.copy) if plan.copy else None  # or a full path
    changing = None
    if plan.change and (plan.file or files):
        changing = open_saved(root / plan.file) if plan.file else as_saved(files[plan.back])
    if plan.redo:
        # What was said about the first try describes the layout that was wrong.
        history = [(asked, "I made a file for this, but it wasn't laid out as you want.") for asked, _ in history]
    if changing is not None and changing.format.kind == "excel":
        # The change is made to the workbook as it is now, so earlier changes can't get lost:
        # asked to repeat them, models leave some out.
        latest = excel.Template(changing.name, changing.data)
        template = latest if fmt.kind == "excel" else None
    notes: list[tuple[str, str]] = []
    words = excel.Vocabulary()
    instructions = fmt.instructions
    if template is not None:
        instructions = excel.template_instructions(template)
        notes.append((f"Template: {template.name}", excel.describe(template, request)))
        like = plan.copy or plan.file
        words = excel.vocabulary((root / p for p in similar_workbooks(store, like, made)), template) if like else words
        used = excel.describe_vocabulary(words, template)
        if used:
            notes.append(("Words the project's workbooks of this kind use. Choose from them, and don't make up others", used))
    shown = path_in(root, Path(changing.replaces)) if changing is not None and changing.replaces else None
    same_kind = changing is not None and Path(changing.name).suffix.lower() == Path(plan.name).suffix.lower()
    place = ""
    if shown is not None and same_kind:
        # Told nothing, models take a file to be at the top of the project, and "correct" its paths.
        place = f" It is saved as `{shown}` in the project."
        if fmt.kind == "notebook":
            place += " A notebook runs in its own folder, so relative paths in it start from there."
    example = _example(root, plan.example) if plan.example else ""
    if example:
        notes.append((f"Example to follow: {plan.example}", example))
        place += (
            f" Follow `{plan.example}`, shown as the example: the same structure, steps and style, and the same way of "
            "doing each thing. Change only what has to be different in this file."
        )
    caution = ""
    if fmt.kind == "excel" and template is None:
        usual = typical_workbook(store, made)[1]
        if usual:
            caution = (
                "This workbook has a layout of its own. Most of the project's workbooks have the sheets "
                f"{', '.join(f'`{sheet}`' for sheet in usual)}. If it should be like them, say so, or name the one to follow."
            )
    if plan.redo:
        # The request only says what is wrong with the layout, and may come long after what the
        # file is for was said.
        kept = [*requests[:1], *requests[1:][-MAX_REQUESTS:]]
        notes.insert(0, ("What was asked for earlier in this chat", "\n".join(f"- {_shortened(asked)}" for asked in kept)))
        place += (
            " It is made again, as the first try wasn't laid out like the copied workbook. Having the same format means the "
            "same sheets and columns, not the same values: change the copy so that it is what was asked for earlier."
        )
    if files and not plan.change and not plan.redo and template is None:
        notes.append(_latest(root, files[0]))
    system = f"{WRITE_PROMPT}\n\nThe file to write: `{plan.name}` ({fmt.name}).{place} {instructions}"
    if changing is not None and template is None:
        if changing.format.kind == "excel":
            now = excel.describe(latest)
        elif len(changing.source) <= MAX_CHANGE_CHARS:
            now = f"````{changing.format.language}\n{changing.source}\n````"
        else:
            raise WriteError(
                f"{changing.name} is too long to change here. Ask what to change in it instead, and edit it yourself."
            )
        if changing.problems:
            now += "\n\nKnown to be wrong with it:\n" + "\n".join(f"- {problem}" for problem in changing.problems)
        notes.append((f"Current version of {shown or changing.name}", now))
        system += f"\n\n{CHANGE_PROMPT}"
    prompt = Prompt(
        system=system, label="Request", file_chunks=FILE_CHUNKS, files=plan.read, notes=tuple(notes),
        # No excerpts of what is shown in full, or as a listing: they may also be out of date. Nor
        # of files made earlier, which would pass for examples of how the project does things.
        skip=tuple(filter(None, (plan.copy, plan.example if example else "", shown, *files_not_named(made, request)))),
    )
    context = gather(
        store, embedder, request,
        project=root.name, k=k, context_chars=int(context_chars * CONTEXT_SHARE), history=history,
        complete=complete, own=own, prompt=prompt,
    )
    return Work(request, plan, fmt, template, context, changing if same_kind else None, place, caution, words)


def _shortened(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= REQUEST_CHARS else text[: REQUEST_CHARS - 3] + "..."


def _shown(draft: Draft, limit: int) -> str:
    """What is in a file, as the model is shown it."""
    if draft.format.kind == "excel":
        return excel.describe(excel.Template(draft.name, draft.data), max_chars=limit)
    cut = "\n... (the rest isn't shown)" if len(draft.source) > limit else ""
    return f"````{draft.format.language}\n{draft.source[:limit]}{cut}\n````"


def _example(root: Path, path: str) -> str:
    try:
        return _shown(open_saved(root / path), EXAMPLE_CHARS)
    except WriteError:  # gone, or not readable: its excerpts from the index will have to do
        return ""


def _latest(root: Path, draft: Draft) -> tuple[str, str]:
    """The chat's latest file, for another that may use it: it needn't be in the index."""
    try:
        now = as_saved(draft)
    except WriteError:
        now = draft
    place = path_in(root, Path(draft.saved_to)) if draft.saved_to else None
    where = f"saved as {place}" if place else "not saved in the project"
    return f"Made earlier in this chat: {now.name}, {where}", _shown(now, LATEST_CHARS)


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
    if draft is None and isinstance(failure, Unchanged) and work.plan.copy and not work.plan.change and work.template is not None:
        draft = _plain_copy(work)
    if draft is None:
        raise failure or WriteError("The model didn't write the file.")
    if work.caution:  # after the checks: there's nothing in it for the model to put right
        draft = replace(draft, problems=[*draft.problems, work.caution])
    yield "draft", draft
    yield "done", totals


def _plain_copy(work: Work) -> Draft:
    """The workbook just as it was, when the model saw nothing to change. It has the right
    layout to go on from, but it has to be clear that nothing in it is new."""
    template = work.template
    try:
        data = template.source if isinstance(template.source, bytes) else template.source.read_bytes()
    except OSError as exc:
        raise WriteError(f"Couldn't read {template.name} to copy it: {exc}") from None
    told = f"This is {template.name} itself, with nothing changed in it. Say what should be different."
    return Draft(work.plan.name, "{}", data, f"copy of {template.name}", problems=[told], copy=work.plan.copy, read=list(work.plan.read))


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
    rendered = render(work.format, body, work.template, work.request, work.words)
    lines = notes.split("\n")
    fences = [i for i, line in enumerate(lines) if _OPENING.match(line)]
    if len(fences) % 2:  # left over from a block closed twice
        del lines[fences[0]]
    if lines and _NOTES_HEADING.match(lines[0]):
        del lines[0]
    notes = "\n".join(lines).strip()
    before = work.before
    followed = [f"Made to follow `{work.plan.example}`."] if work.plan.example else []
    return Draft(
        work.plan.name, body, keep_form(work.format, rendered.data, before.data) if before is not None else rendered.data,
        rendered.description, notes, rendered.problems, followed + rendered.remarks, rendered.preview, work.plan.copy,
        list(work.plan.read), replaces=before.replaces if before is not None else "",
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
