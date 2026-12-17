"""The kinds of file AntAIgent writes, what the model is told about each, and how its reply
becomes the file.

- Text files (code, Markdown, CSV, JSON and so on) are saved as the model writes them.
- Notebooks: the model writes a Python script with `# %%` cell markers, which becomes the
  .ipynb file. That is far more reliable than having a model write notebook JSON.
- Excel workbooks: the model describes the sheets, columns and rows as JSON, and openpyxl
  writes the workbook, either from scratch or as a copy of an existing one (see excel.py).

A saved notebook can be read back as such a script, for the model to change.

Each is checked as far as it can be without running it (Python syntax, valid JSON, one
value per column), and what looks wrong is reported.
"""

from __future__ import annotations

import ast
import codecs
import csv
import io
import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..ingest.walker import SKIP_EXTENSIONS

if TYPE_CHECKING:
    from .excel import Template, Vocabulary


class WriteError(Exception):
    """The file can't be written. The message is written to be shown as it is."""


class Unchanged(WriteError):
    """The model had nothing to change in the workbook that it was given to copy."""


@dataclass(frozen=True)
class FileFormat:
    kind: str  # "text", "notebook" or "excel"
    name: str  # what it is, such as "Python script"
    language: str  # the tag on the code block the model writes it in
    instructions: str  # what the model is told about writing it


@dataclass(frozen=True)
class Rendered:
    data: bytes  # the file
    description: str  # its size, such as "42 lines" or "2 sheets, 30 rows"
    # What is probably wrong with it. The model gets one chance to put these right.
    problems: list[str] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)  # what AntAIgent did that the model didn't ask for
    preview: list[dict[str, Any]] = field(default_factory=list)  # a workbook's sheets (see excel._preview)


def fenced(language: str) -> str:
    # Four backticks, so code blocks inside the file (in Markdown, say) can't end it early.
    return f"Put the whole file in one code block fenced with four backticks and tagged {language} (````{language})."


_TEXT = {
    ".py": ("Python script", "python"),
    ".sql": ("SQL script", "sql"),
    ".ps1": ("PowerShell script", "powershell"),
    ".bat": ("Windows batch file", "batch"),
    ".cmd": ("Windows batch file", "batch"),
    ".sh": ("shell script", "bash"),
    ".js": ("JavaScript file", "javascript"),
    ".ts": ("TypeScript file", "typescript"),
    ".cs": ("C# file", "csharp"),
    ".md": ("Markdown document", "markdown"),
    ".txt": ("text file", "text"),
    ".csv": ("CSV file", "csv"),
    ".tsv": ("tab-separated file", "tsv"),
    ".json": ("JSON file", "json"),
    ".yaml": ("YAML file", "yaml"),
    ".yml": ("YAML file", "yaml"),
    ".toml": ("TOML file", "toml"),
    ".ini": ("INI file", "ini"),
    ".cfg": ("config file", "ini"),
    ".xml": ("XML file", "xml"),
    ".html": ("HTML page", "html"),
}
_TEXT_EXTRA = {
    "csv": "Comma-separated, with a header row. Quote values that contain commas or quotes.",
    "tsv": "Tab-separated, with a header row.",
    "json": "It must be valid JSON: no comments or trailing commas.",
}

NOTEBOOK = FileFormat(
    "notebook", "Jupyter notebook", "python",
    "Write the notebook as a Python script in percent format, which becomes the .ipynb file: "
    "start each code cell with a line `# %%`, and each Markdown cell with a line `# %% [markdown]` "
    "followed by its text with every line commented, as `# text`. Begin with a Markdown cell saying "
    "what the notebook does and what it needs, and keep each cell to one step. " + fenced("python"),
)
# Values in the workbook's JSON, for both ways of writing one.
EXCEL_VALUES = (
    'Use JSON numbers for numbers, true and false, null for empty cells, and "YYYY-MM-DD" for dates. '
    "Write values, not formulas. Keep values that link sheets, such as IDs and classifier values, "
    "consistent between them."
)
# The shape is given with placeholders, never example values: a model given an example
# workbook can hand that back instead of the one asked for.
EXCEL = FileFormat(
    "excel", "Excel workbook", "json",
    "Describe the workbook as JSON, which becomes the .xlsx file, in this shape: "
    '{"sheets": [{"name": SHEET NAME, "columns": [COLUMN NAMES], "rows": [[ONE VALUE PER COLUMN], ...]}, ...]}. '
    "Give each row its values in column order. " + EXCEL_VALUES + " " + fenced("json"),
)
# Formats with no text form, or none AntAIgent can produce.
_UNWRITABLE = SKIP_EXTENSIONS | {".pdf", ".parquet", ".xls", ".xlsm", ".xlsb", ".sqlite", ".db", ".gpkg"}


def file_format(path: Path) -> FileFormat:
    """The format to write `path` in, from its extension."""
    ext = path.suffix.lower()
    if ext == ".ipynb":
        return NOTEBOOK
    if ext == ".xlsx":
        return EXCEL
    if ext in _UNWRITABLE:
        raise WriteError(
            f"AntAIgent can't write {ext} files. It writes text files (such as .py, .md, .csv or .json), "
            "notebooks (.ipynb) and Excel workbooks (.xlsx)."
        )
    name, language = _TEXT.get(ext, (f"{ext} file" if ext else "text file", ext.lstrip(".") or "text"))
    instructions = " ".join(filter(None, [_TEXT_EXTRA.get(language, ""), fenced(language)]))
    return FileFormat("text", name, language, instructions)


def render(
    fmt: FileFormat, body: str, template: Template | None = None, request: str = "", words: Vocabulary | None = None
) -> Rendered:
    """The file, from what the model wrote in its code block. `template` is the workbook an
    Excel file is a copy of, if it is one, `request` what was asked for, and `words` those that
    workbooks of its kind use in each column."""
    if fmt.kind == "notebook":
        return _notebook(body)
    if fmt.kind == "excel":
        from . import excel

        return excel.from_template(template, body, request, words) if template is not None else excel.new_workbook(body)
    text = body if body.endswith("\n") else body + "\n"
    lines = text.count("\n")
    return Rendered(text.encode("utf-8"), f"{lines:,} line{'s' if lines != 1 else ''}", _check_text(fmt.language, text))


# --- Text ------------------------------------------------------------------------------


def _syntax_error(source: str) -> str | None:
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    return None


def _check_text(language: str, text: str) -> list[str]:
    if language == "python":
        error = _syntax_error(text)
        return [f"Python syntax error, {error}."] if error else []
    if language == "json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return [f"Not valid JSON: {exc.msg} at line {exc.lineno}."]
    if language in ("csv", "tsv"):
        rows = [r for r in csv.reader(io.StringIO(text), delimiter="\t" if language == "tsv" else ",") if r]
        uneven = sum(len(r) != len(rows[0]) for r in rows[1:]) if rows else 0
        if uneven:
            return [f"{uneven} row(s) don't have the same number of values as the header ({len(rows[0])})."]
    return []


# --- Notebooks -------------------------------------------------------------------------

_CELL_MARKER = re.compile(r"^#\s*%%(?P<rest>.*)$")
_MARKDOWN_TAG = re.compile(r"\[\s*(markdown|md)\s*\]", re.IGNORECASE)


def notebook_cells(script: str) -> list[tuple[str, str]]:
    """(kind, source) for each cell of a percent-format script: "code" or "markdown"."""
    cells: list[tuple[str, str]] = []
    kind, lines = "code", []

    def flush() -> None:
        text = "\n".join(lines).strip("\n")
        if kind == "markdown":
            text = _uncomment(text)
        if text.strip():
            cells.append((kind, text))

    for line in script.splitlines():
        marker = _CELL_MARKER.match(line)
        if marker is None:
            lines.append(line)
            continue
        flush()
        kind, lines = ("markdown" if _MARKDOWN_TAG.search(marker.group("rest")) else "code"), []
    flush()
    return cells


def _uncomment(text: str) -> str:
    """A Markdown cell's text without its `# ` prefixes (or the quotes around it)."""
    stripped = text.strip()
    if len(stripped) >= 6 and stripped[:3] in ('"""', "'''") and stripped.endswith(stripped[:3]):
        return stripped[3:-3].strip("\n")
    lines = []
    for line in text.split("\n"):
        if line.startswith("# "):
            line = line[2:]
        elif line.startswith("#"):
            line = line[1:]
        lines.append(line)
    return "\n".join(lines)


def _notebook(script: str) -> Rendered:
    cells = notebook_cells(script)
    if not cells:
        raise WriteError("The model's notebook has no cells.")
    problems = []
    if not any(_CELL_MARKER.match(line) for line in script.splitlines()):
        problems.append("It's one long script, not a notebook: it has no `# %%` lines to start its cells.")
    for n, (kind, source) in enumerate(cells, 1):
        # IPython's %magics and !commands aren't Python; blank them to check the rest.
        plain = "\n".join("" if line.lstrip().startswith(("%", "!")) else line for line in source.split("\n"))
        error = _syntax_error(plain) if kind == "code" else None
        if error:
            problems.append(f"Cell {n} has a Python syntax error, {error}.")
    document = {
        "cells": [_cell(kind, source) for kind, source in cells],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    data = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
    return Rendered(data.encode("utf-8"), f"{len(cells)} cell{'s' if len(cells) != 1 else ''}", problems)


def read_notebook(data: bytes) -> tuple[str, list[str]]:
    """A notebook as (the percent-format script it would be made from, the errors its cells
    showed when it was last run)."""
    script, errors = [], []
    try:
        for cell in json.loads(data.decode("utf-8-sig"))["cells"]:
            source = "".join(cell["source"]).strip("\n")
            if not source.strip():
                continue
            if cell["cell_type"] == "code":
                script.append(f"# %%\n{source}")
            else:
                script.append("\n".join(["# %% [markdown]", *(f"# {line}".rstrip() for line in source.split("\n"))]))
            errors += [
                f"Cell {len(script)} failed with {output.get('ename')}: {output.get('evalue')}"
                for output in cell.get("outputs", []) if output.get("output_type") == "error"
            ]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise WriteError("It isn't a valid notebook.") from None
    return "\n\n".join(script), errors


def keep_form(fmt: FileFormat, data: bytes, before: bytes) -> bytes:
    """A new version of the file `before`, with what the model isn't shown as it was: the
    kernel a notebook runs in, or a text file's line endings and byte-order mark."""
    if fmt.kind == "notebook":
        document = json.loads(data)
        document["metadata"] = json.loads(before.decode("utf-8-sig")).get("metadata") or document["metadata"]
        return (json.dumps(document, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    if fmt.kind == "text":
        data = data.replace(b"\n", b"\r\n") if b"\r\n" in before else data
        return codecs.BOM_UTF8 + data if before.startswith(codecs.BOM_UTF8) else data
    return data


def _cell(kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell
