"""Work out what a message in the chat wants: an answer, or a file. For a file, choose its
name, the workbook it should be a copy of, and the project files to read before writing it.

The model is shown the names of the project's files, not what is in them, so it only picks
files here. What the file should contain is worked out after they have been read (see
draft.py): asked any earlier, the model fills the gaps with guesses.

Files AntAIgent made are never examples to follow, unless the message names them. One that
was made wrong would otherwise become the pattern for the next.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from ..index.store import Store
from .excel import TEMPLATE_EXTENSIONS
from .formats import WriteError, file_format

if TYPE_CHECKING:
    from ..llm.backend import Backend
    from .draft import Draft

PLAN_EFFORT = "low"  # a small decision, made before every reply
PLAN_TOKENS = 700  # a plan is a line or two; without a cap a model can ramble
MAX_READ = 4
MAX_SIMILAR = 60  # workbooks to take the words from that a kind of workbook uses
MAX_MADE = 20  # files made in earlier chats to list
LIST_CHARS = 8_000  # room for the project's file names
HISTORY_CHARS = 600  # of each earlier answer

_FORMATS = (
    "It can be a text file (.py, .md, .csv, .json, .sql, .ps1 and so on), a notebook (.ipynb) or an Excel "
    "workbook (.xlsx). For a Word document or a PDF, choose .md."
)
_COPY = (
    '"laid_out_like" is the file from the list, of the same kind as the new one, that the new one should be laid out '
    "like. It matters most for an .xlsx file, which gets the same sheets and columns: it is the existing input, when the "
    "message asks for an input for the same thing, for a test, smaller or changed version of it, or for one like it or "
    "like the others. For a notebook or script it is one that does the same sort of thing. It is null only when no file "
    'in the list has the layout the new one needs. "read" lists up to 4 other files from the list '
    "that show what the file needs, such as the script or notebook that will use it, or the data it works on."
)
ROUTE_PROMPT = (
    "You decide how an assistant that knows a project folder should respond to a message. Reply with one line of "
    "JSON and nothing else.\n\n"
    'If the message asks a question, or wants something explained, discussed or shown in the chat: {"action": "answer"}\n\n'
    "If it asks for something to be made that is kept as a file (a script, a notebook, a spreadsheet, a document), "
    "even when put as a question (\"can you make...\", \"I need...\"), or for a file to be changed or fixed, which "
    "includes saying that it fails, gives an error, gets something wrong or isn't in the right format: "
    '{"action": "file", '
    '"name": FILE NAME, "laid_out_like": FILE OR null, "read": [FILES], "change": FILE NAME OR null}\n\n'
    f'"name" is a short, fitting file name with its extension, not a path. {_FORMATS} {_COPY} "change" is the name '
    "of the file to change or fix, when the message is about a file that exists already: one made in this chat, or one from the "
    'list, as it is written there. "name" is then its name. "change" is null when the message asks for another file, '
    "even one like a file that exists."
)
TARGET_PROMPT = (
    "You choose which of a project's files to look at before writing a new file for it. Reply with one line of JSON "
    f'and nothing else: {{"laid_out_like": FILE OR null, "read": [FILES]}}\n\n{_COPY}'
)
LAYOUT_PROMPT = (
    "You check one detail of a new Excel file before it is made. Reply with one line of JSON and nothing else: "
    '{"same_layout": true OR false}. It is true when the new file will be used in the same way as the existing workbook, so '
    "it needs the same sheets and columns: another input of the same kind, even for a new and quite different case, a "
    "changed, smaller or test version of it, or a file that should be like the project's others. It is false when the "
    "new file is another kind of thing, such as a summary of it, a table about it or a report."
)
FIX_PROMPT = (
    "You check one detail before an assistant writes a file. Reply with one line of JSON and nothing else: "
    '{"same_file": true OR false}. It is true when the message asks for the existing file itself to be changed, '
    "corrected or added to, or says that it doesn't work. It is false when the message asks for another file: a new "
    "one, a copy, a smaller or test version of it, one like it, or one that uses it."
)

FOLLOW_PROMPT = (
    "You check one detail before an Excel file that an assistant made is changed. Reply with one line of JSON and nothing "
    'else: {"follow_others": true OR false}. It is true when the message says that the file should be like other files, or '
    "have their format, layout, sheets, tables or columns, or that its own format is wrong. It is false when the message "
    "only asks for other values or rows, or says that something fails."
)


@dataclass(frozen=True)
class Plan:
    name: str  # the file's name, with its extension
    copy: str = ""  # the project workbook it's a copy of, if it is one
    read: tuple[str, ...] = ()  # project files to read first
    change: bool = False  # whether it changes a file that exists
    file: str = ""  # that file, if it's one of the project's rather than one made in the chat
    back: int = 0  # otherwise, which of the chat's files: 0 is the latest
    example: str = ""  # for anything but a workbook, the project file to follow
    redo: bool = False  # whether it makes a file of the chat again, laid out like `copy`


def plan_reply(
    client: Backend,
    model: str,
    store: Store,
    message: str,
    history: Sequence[tuple[str, str]] = (),
    files: Sequence[Draft] = (),
    made: Collection[str] = (),
) -> Plan | None:
    """What to make or change for `message`, or None to answer it in the chat. `files` are those
    made in this chat, the latest first, and `made` the project's files that were made in any
    chat. A reply that makes no sense means an answer."""
    every_made, made = made, files_not_named(made, message)
    parts = [_file_list(store, message, made)]
    if made:
        parts.append("Made by the assistant in earlier chats, so not examples to follow:\n" + "\n".join(f"- {p}" for p in made[:MAX_MADE]))
    if history:
        earlier = "\n".join(f"User: {q}\nAssistant: {a[:HISTORY_CHARS]}" for q, a in history)
        parts.append(f"Earlier in the chat:\n{earlier}")
    if files:
        names = dict.fromkeys(
            _name_now(f) + (f" (a copy of {PurePosixPath(f.copy).name})" if f.copy else "") for f in files
        )
        parts.append("Files made in this chat, the latest first: " + ", ".join(names))
    parts.append(f"The message: {message}")
    reply = _ask(client, model, ROUTE_PROMPT, "\n\n".join(parts))
    name = _file_name(reply.get("name"))
    if reply.get("action") != "file" or not name:
        # "That isn't the right format" about a workbook asks for another one, not for an answer.
        if _FORMAT_WRONG.search(message) and not message.rstrip().endswith("?"):
            for draft in (f for f in files if _suffix(f.name) == ".xlsx"):
                return _made_again(client, model, store, message, _name_now(draft), draft.copy, "", (), made)
        return None
    changed = _file_to_change(client, model, store, message, reply, name, files, every_made)
    if changed is None:
        chosen, read = _choices(store, reply, name, made)
        if _suffix(name) != ".xlsx":
            return Plan(name, read=read, example=_example_file(store, message, name, chosen, files, made))
        return Plan(name, _checked_layout(client, model, store, message, name, chosen, made), read)
    draft = files[changed] if isinstance(changed, int) else None
    was = _name_now(draft) if draft is not None else PurePosixPath(str(changed)).name
    if _suffix(name) == _suffix(was) or not _names_format(message, _suffix(name)):
        name = was  # a change stays on the file it changes, unless it asks for another format
    chosen, read = _choices(store, reply, name, made)
    # A workbook made with a layout of its own, or that of another, can't be changed into one
    # like the others: it has to be made again from one of them. Not one of the project's own.
    copied = draft.copy if draft is not None else ""
    ours = draft is not None or changed in every_made
    if ours and _suffix(name) == _suffix(was) == ".xlsx" and (not copied or chosen not in ("", copied)):
        again = _made_again(client, model, store, message, name, copied, chosen, read, every_made if draft is None else made)
        if again is not None:
            return again
    if draft is None:
        example = chosen if _suffix(name) != ".xlsx" and chosen != changed else ""
        return Plan(name, "", tuple(p for p in read if p != changed), True, str(changed), example=example)
    same_kind = _suffix(name) == _suffix(was)
    if _suffix(name) != ".xlsx":
        return Plan(name, read=read or tuple(draft.read), change=True, back=changed, example=chosen)
    return Plan(name, draft.copy if same_kind else "", read or tuple(draft.read), True, back=changed)


_FORMAT_WRONG = re.compile(r"\b(format|layout|laid out|structure|sheets|columns)\b", re.IGNORECASE)


def _made_again(
    client: Backend, model: str, store: Store, message: str, name: str, copied: str, chosen: str,
    read: tuple[str, ...], made: Collection[str],
) -> Plan | None:
    """The plan for making a workbook again from one of the project's, if the message asks for it
    to be like the others. `copied` is the one it's a copy of now."""
    follow = _example_workbook(store, message, chosen, made)
    if not follow or follow == copied:
        return None
    question = f"The message: {message}\n\nThe file: {name}"
    if _ask(client, model, FOLLOW_PROMPT, question).get("follow_others") is not True:
        return None
    return Plan(name, follow, tuple(p for p in read if p != follow), redo=True)


def files_not_named(made: Collection[str], message: str) -> tuple[str, ...]:
    """The files AntAIgent made, apart from those the message names."""
    return tuple(p for p in made if _base(p) not in message.lower() and PurePosixPath(p).stem.lower() not in message.lower())


def _name_now(draft: Draft) -> str:
    """The name of a file made in the chat: it may have been given another when it was saved."""
    return Path(draft.saved_to).name if draft.saved_to else draft.name


def _file_to_change(
    client: Backend, model: str, store: Store, message: str, reply: dict, name: str,
    files: Sequence[Draft], made: Collection[str],
) -> str | int | None:
    """What the message wants changed: one of the chat's files, by its place in `files`, or a
    project file, by its path. None for neither. `made` are the files made in any chat, which
    may not be learned. Saving a changed file can replace it, so the model is asked about a
    project file once more, on its own."""
    change = reply.get("change")
    if files and change is True:
        return 0
    names = [_base(_name_now(f)) for f in files]
    wanted = change if isinstance(change, str) else ""
    if _base(wanted) in names:
        return names.index(_base(wanted))
    file = _named_file(store, wanted, made)
    if not file:
        # Models sometimes give the name of the file they mean and leave "change" empty, or
        # put the new text of the file there.
        if _base(name) in names:
            return names.index(_base(name))
        file = _named_file(store, name, made)
        if file in files_not_named(made, message):
            file = ""  # another chat's, that only happens to have this name
    if not file:
        return None
    try:
        file_format(Path(file))
    except WriteError:  # a kind that can be read but not written, such as a PDF
        return None
    question = f"The message: {message}\n\nThe existing file: {file}"
    return file if _ask(client, model, FIX_PROMPT, question).get("same_file") is True else None


def _base(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _named_file(store: Store, name: str, made: Collection[str] = ()) -> str:
    """The one file of the project with this path or name, or "". Not a near match, as
    store.match_paths allows: a change must be to the very file that is meant."""
    path = name.replace("\\", "/").strip("/")
    paths = dict.fromkeys([*_indexed(store), *made])  # files made in chats may not be learned yet
    same = [p for p in paths if p.lower() == path.lower()] or [p for p in paths if _base(p) == _base(path)]
    return same[0] if path and len(same) == 1 else ""


def _suffix(name: str) -> str:
    return PurePosixPath(name).suffix.lower()


def plan_target(client: Backend, model: str, store: Store, name: str, request: str, made: Collection[str] = ()) -> Plan:
    """Which project files to follow and read for a file already named by the user."""
    made = files_not_named(made, request)
    question = f"{_file_list(store, request, made)}\n\nThe new file: {name}\n\nWhat it should be: {request}"
    chosen, read = _choices(store, _ask(client, model, TARGET_PROMPT, question), name, made)
    if _suffix(name) != ".xlsx":
        return Plan(name, read=read, example=chosen)
    return Plan(name, _checked_layout(client, model, store, request, name, chosen, made), read)


def _checked_layout(
    client: Backend, model: str, store: Store, message: str, name: str, chosen: str, made: Collection[str]
) -> str:
    """The workbook an Excel file should be a copy of, or "". A choice made along with
    everything else in the plan is sometimes wrong either way, so the model is asked about it
    on its own."""
    chosen = _example_workbook(store, message, chosen, made)
    if not chosen:
        return ""
    sheets = ", ".join(_workbooks(store, made).get(chosen, ({},))[0])
    question = (
        f"The request: {message}\n\nThe new file: {name}\nThe existing workbook: {chosen}"
        + (f", with the sheets {sheets}" if sheets else "")
    )
    return chosen if _ask(client, model, LAYOUT_PROMPT, question).get("same_layout") is True else ""


def _example_file(store: Store, message: str, name: str, chosen: str, files: Sequence[Draft], made: Collection[str]) -> str:
    """The project file that a new notebook or script should follow. When the chat has made a
    copy of a workbook, it's the one that goes with that workbook, unless the message singles
    out the one the model chose."""
    kind = [p for p in _indexed(store) if _suffix(p) == _suffix(name) and p not in made]
    if chosen and _singled_out(message, chosen, kind):
        return chosen
    for workbook in dict.fromkeys(f.copy for f in files if f.copy):
        for path in kind:
            beside = PurePosixPath(path).parent == PurePosixPath(workbook).parent
            if beside and any(_base(workbook) in chunk.text.lower() for chunk in store.chunks_for_file(path)):
                return path
    return chosen


def _singled_out(message: str, path: str, others: Sequence[str]) -> bool:
    """Whether the message has a word or number of `path` that most of the `others` don't."""
    telling = {word for word in _words(path) & _words(message) if len(word) > 2 or word.isdigit()}
    return any(sum(word in _words(p) for p in others) <= len(others) / 2 for word in telling)


def _example_workbook(store: Store, message: str, chosen: str, made: Collection[str]) -> str:
    """The workbook to follow, given the one the model chose, if any. The model only sees names,
    so its choice counts when the message says something that singles it out ("project 2", "run
    8.1"). Without such a thing ("like the other inputs"), it's the most typical one."""
    books = [p for p in _indexed(store) if _suffix(p) in TEMPLATE_EXTENSIONS and p not in made]
    said = _words(message)
    if not chosen:  # all of its name's words are in the message: "a project 2 input"
        named = [p for p in books if len(_words(PurePosixPath(p).stem)) > 1 and _words(PurePosixPath(p).stem) <= said]
        chosen = named[0] if len(named) == 1 else ""
    if chosen and _singled_out(message, chosen, books):
        return chosen
    return typical_workbook(store, made)[0] or chosen


_UNNAMED = re.compile(r"\d+|column_?\d+")  # headers that only number the columns
_SHEET = re.compile(r"\(Excel, sheet '(.+?)'\), ([\d,]+) rows")


def _workbooks(store: Store, made: Collection[str]) -> dict[str, tuple[dict[str, int], set[tuple[str, str]]]]:
    """Each workbook the index has, with its sheets' rows, and its named columns."""
    books = {}
    for path in _indexed(store):
        if _suffix(path) not in TEMPLATE_EXTENSIONS or path in made:
            continue
        sheets: dict[str, int] = {}
        columns: set[tuple[str, str]] = set()
        for chunk in store.chunks_for_file(path):
            found = _SHEET.search(chunk.text)
            if found:
                sheets[found.group(1)] = int(found.group(2).replace(",", ""))
                columns |= {(found.group(1), name) for name in chunk.symbols if not _UNNAMED.fullmatch(name)}
        if sheets:
            books[path] = sheets, columns
    return books


def similar_workbooks(store: Store, path: str, made: Collection[str] = ()) -> list[str]:
    """The project's workbooks with at least half of the sheets of the one at `path`, and itself."""
    books = _workbooks(store, made)
    if path not in books:
        return []
    sheets = set(books[path][0])
    return [p for p, (others, _) in books.items() if len(sheets & set(others)) >= len(sheets) / 2][:MAX_SIMILAR]


def typical_workbook(store: Store, made: Collection[str] = ()) -> tuple[str, tuple[str, ...]]:
    """The project's most typical workbook, and the sheets that most of its workbooks have. Of
    those with just these sheets, and the most usual columns, it's the one with the fewest rows,
    which the model can be shown best. ("", ()) if the workbooks have no layout in common."""
    books = _workbooks(store, made)

    def usual(sets: list) -> set:
        counts = Counter(item for items in sets for item in items)
        return {item for item, n in counts.items() if n > len(books) / 2}

    sheets_shared = usual([sheets for sheets, _ in books.values()])
    if len(books) < 3 or len(sheets_shared) < 2:
        return "", ()
    columns_shared = usual([columns for _, columns in books.values()])

    def distance(path: str) -> tuple:
        sheets, columns = books[path]
        return len(set(sheets) ^ sheets_shared), len(columns ^ columns_shared), sum(sheets.values()), path

    best = min(books, key=distance)
    return best, tuple(sorted(sheets_shared, key=lambda s: list(books[best][0]).index(s) if s in books[best][0] else 99))


_FORMAT_WORDS = {
    ".ipynb": {"notebook", "jupyter", "ipynb"}, ".py": {"python", "script", "py"}, ".md": {"markdown", "document", "md"},
    ".xlsx": {"excel", "workbook", "spreadsheet", "xlsx"}, ".ps1": {"powershell", "script", "ps"}, ".txt": {"text", "txt"},
}


def _names_format(message: str, suffix: str) -> bool:
    suffix = suffix.lower()
    return bool(_words(message) & _FORMAT_WORDS.get(suffix, {suffix.lstrip(".")}))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+|[0-9]+", text.lower()))


def _ask(client: Backend, model: str, system: str, content: str) -> dict:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    text, _ = client.complete(model, messages, think=PLAN_EFFORT, max_tokens=PLAN_TOKENS)
    start, end = text.find("{"), text.rfind("}")
    try:
        reply = json.loads(text[start : end + 1]) if start >= 0 else {}
    except json.JSONDecodeError:
        return {}
    return reply if isinstance(reply, dict) else {}


def _file_name(value: object) -> str:
    """A safe file name from the model's, or "" if it isn't one."""
    name = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "", name).strip().rstrip(".")
    return name if PurePosixPath(name).suffix else ""


def _choices(store: Store, reply: dict, name: str, made: Collection[str]) -> tuple[str, tuple[str, ...]]:
    """The file to follow, which has to be of the same kind, and the files to read, keeping only
    files the index really has."""
    def known(value: object) -> str:
        matches = store.match_paths(str(value), limit=2) if value else []
        return matches[0] if len(matches) == 1 and matches[0] not in made else ""

    follow = known(reply.get("laid_out_like"))
    if _suffix(follow) not in (TEMPLATE_EXTENSIONS if _suffix(name) == ".xlsx" else (_suffix(name),)):
        follow = ""
    listed = reply.get("read")
    read = dict.fromkeys(filter(None, (known(v) for v in listed))) if isinstance(listed, list) else {}
    return follow, tuple(path for path in read if path != follow)[:MAX_READ]


def _indexed(store: Store) -> list[str]:
    return sorted(p for p, record in store.files().items() if record.status == "indexed")


def _file_list(store: Store, message: str, made: Collection[str]) -> str:
    """The project's file names, or when they don't all fit, those most like the message
    and then the ones nearest the top of the project. Leaves out those in `made`."""
    paths = [p for p in _indexed(store) if p not in made]
    if sum(len(p) + 3 for p in paths) > LIST_CHARS:
        words = _words(message)
        paths.sort(key=lambda p: (-len(words & _words(p)), p.count("/"), p))
        room, kept = LIST_CHARS, []
        for path in paths:
            room -= len(path) + 3
            if room < 0:
                break
            kept.append(path)
        return "Some of the project's files:\n" + "\n".join(f"- {p}" for p in kept)
    return "The project's files:\n" + "\n".join(f"- {p}" for p in paths)
