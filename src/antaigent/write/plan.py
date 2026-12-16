"""Work out what a message in the chat wants: an answer, or a file. For a file, choose its
name, the workbook it should be a copy of, and the project files to read before writing it.

The model is shown the names of the project's files, not what is in them, so it only picks
files here. What the file should contain is worked out after they have been read (see
draft.py): asked any earlier, the model fills the gaps with guesses.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ..index.store import Store
from .excel import TEMPLATE_EXTENSIONS

if TYPE_CHECKING:
    from ..llm.backend import Backend
    from .draft import Draft

PLAN_EFFORT = "low"  # a small decision, made before every reply
PLAN_TOKENS = 700  # a plan is a line or two; without a cap a model can ramble
MAX_READ = 4
LIST_CHARS = 8_000  # room for the project's file names
HISTORY_CHARS = 600  # of each earlier answer

_FORMATS = (
    "It can be a text file (.py, .md, .csv, .json, .sql, .ps1 and so on), a notebook (.ipynb) or an Excel "
    "workbook (.xlsx). For a Word document or a PDF, choose .md."
)
_COPY = (
    '"laid_out_like" matters most for an .xlsx file. It is the workbook from the list that the new one should be laid '
    "out like, with the same sheets and columns: the existing input, when the message asks for an input for the same "
    "thing, for a test, smaller or changed version of it, or for one like it. It is null only when the new file isn't "
    'an .xlsx file or no workbook in the list has the layout it needs. "read" lists up to 4 other files from the list '
    "that show what the file needs, such as the script or notebook that will use it, or the data it works on."
)
ROUTE_PROMPT = (
    "You decide how an assistant that knows a project folder should respond to a message. Reply with one line of "
    "JSON and nothing else.\n\n"
    'If the message asks a question, or wants something explained, discussed or shown in the chat: {"action": "answer"}\n\n'
    "If it asks for something to be made that is kept as a file (a script, a notebook, a spreadsheet, a document), "
    "even when put as a question (\"can you make...\", \"I need...\"), or for the chat's latest file to be changed: "
    '{"action": "file", '
    '"name": FILE NAME, "laid_out_like": WORKBOOK OR null, "read": [FILES], "change": true OR false}\n\n'
    f'"name" is a short, fitting file name with its extension, not a path. {_FORMATS} {_COPY} "change" is true '
    "when the message changes the chat's latest file instead of asking for another one; keep its name then."
)
TARGET_PROMPT = (
    "You choose which of a project's files to look at before writing a new file for it. Reply with one line of JSON "
    f'and nothing else: {{"laid_out_like": WORKBOOK OR null, "read": [FILES]}}\n\n{_COPY}'
)
LAYOUT_PROMPT = (
    "You check one detail of a new Excel file before it is made. Reply with one line of JSON and nothing else: "
    '{"same_layout": true OR false}. It is true when the new file should have the same sheets and columns as the '
    "existing workbook, as a changed, smaller or test version of it, or another input of the same kind. It is false "
    "when the new file is something else, such as a summary or a table about it."
)


@dataclass(frozen=True)
class Plan:
    name: str  # the file's name, with its extension
    copy: str = ""  # the project workbook it's a copy of, if it is one
    read: tuple[str, ...] = ()  # project files to read first
    change: bool = False  # whether it changes the chat's latest file


def plan_reply(
    client: Backend,
    model: str,
    store: Store,
    message: str,
    history: Sequence[tuple[str, str]] = (),
    current: Draft | None = None,
) -> Plan | None:
    """What to make for `message`, or None to answer it in the chat. `current` is the latest
    file made in this chat. A reply that makes no sense means an answer."""
    parts = [_file_list(store, message)]
    if history:
        earlier = "\n".join(f"User: {q}\nAssistant: {a[:HISTORY_CHARS]}" for q, a in history)
        parts.append(f"Earlier in the chat:\n{earlier}")
    if current is not None:
        made_from = f", a copy of {PurePosixPath(current.copy).name}" if current.copy else ""
        parts.append(f"The chat's latest file: {current.name}{made_from}")
    parts.append(f"The message: {message}")
    reply = _ask(client, model, ROUTE_PROMPT, "\n\n".join(parts))
    name = _file_name(reply.get("name"))
    if reply.get("action") != "file" or not name:
        return None
    change = current is not None and reply.get("change") is True
    if change and current is not None and not _names_format(message, PurePosixPath(name).suffix):
        name = current.name  # a change stays on the file it changes, unless it asks for another format
    copy, read = _choices(store, reply, name)
    if not change:
        copy = _checked_layout(client, model, store, message, name, copy)
    if change and current is not None:
        read = read or tuple(current.read)
        if PurePosixPath(name).suffix.lower() == PurePosixPath(current.name).suffix.lower():
            copy = current.copy  # where it came from
    return Plan(name, copy, read, change)


def plan_target(client: Backend, model: str, store: Store, name: str, request: str) -> Plan:
    """Which project files to follow and read for a file already named by the user."""
    reply = _ask(client, model, TARGET_PROMPT, f"{_file_list(store, request)}\n\nThe new file: {name}\n\nWhat it should be: {request}")
    copy, read = _choices(store, reply, name)
    return Plan(name, _checked_layout(client, model, store, request, name, copy), read)


def _checked_layout(client: Backend, model: str, store: Store, message: str, name: str, chosen: str) -> str:
    """The workbook an Excel file should be a copy of, or "". A choice made along with
    everything else in the plan is sometimes wrong either way, so the model is asked about it
    on its own: for the workbook it chose, or else the one whose name's words are all in the
    message ("a project 2 input" for project_2_input.xlsx)."""
    if PurePosixPath(name).suffix.lower() != ".xlsx":
        return ""
    if not chosen:
        said = _words(message)
        stems = {p: _words(PurePosixPath(p).stem) for p in store.files() if PurePosixPath(p).suffix.lower() in TEMPLATE_EXTENSIONS}
        named = [p for p, words in stems.items() if len(words) > 1 and words <= said]
        if len(named) != 1:
            return ""
        chosen = named[0]
    question = f"The request: {message}\n\nThe new file: {name}\nThe existing workbook: {chosen}"
    return chosen if _ask(client, model, LAYOUT_PROMPT, question).get("same_layout") is True else ""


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


def _choices(store: Store, reply: dict, name: str) -> tuple[str, tuple[str, ...]]:
    """The workbook to copy and the files to read, keeping only files the index really has."""
    def known(value: object) -> str:
        matches = store.match_paths(str(value), limit=2) if value else []
        return matches[0] if len(matches) == 1 else ""

    copy = known(reply.get("laid_out_like"))
    if PurePosixPath(name).suffix.lower() != ".xlsx" or PurePosixPath(copy).suffix.lower() not in TEMPLATE_EXTENSIONS:
        copy = ""
    listed = reply.get("read")
    read = dict.fromkeys(filter(None, (known(v) for v in listed))) if isinstance(listed, list) else {}
    return copy, tuple(path for path in read if path != copy)[:MAX_READ]


def _file_list(store: Store, message: str) -> str:
    """The project's file names, or when they don't all fit, those most like the message
    and then the ones nearest the top of the project."""
    paths = sorted(p for p, record in store.files().items() if record.status == "indexed")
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
