"""Excel workbooks, written from the model's JSON description in one of two ways.

- From scratch: the model gives every sheet's columns and rows.
- As a copy of an existing workbook (the template), which is one of the project's or the
  version made earlier in a chat: the copy keeps the template's sheets, header rows, columns
  and formatting, and the model only says what to change. Rows that are already there are
  selected ("keep the rows where Region is X"), never retyped, so they stay exact, and the
  model needn't see all of them. It is shown each sheet's columns, first rows and the values
  its columns hold, read straight from the file.

Tables that sit side by side on one sheet, with an empty column between them, are handled
separately. When rows are left out or added, the rest of the workbook is kept in line with that:
columns that number the rows are renumbered, a table on another sheet with one numbered row
for each of them loses (or gains) the same rows, a setting that counts them is updated, and
rows that those still there are looked up in are kept. Models get this wrong, and even
argue against it, while the workbook itself shows what belongs together. What can't be
settled that way is reported: the old number of rows somewhere else, a number that points to
nothing, or rows left out although they have what the request asks for.

A table can also be a map: numbered rows and columns of cells, each with the number of the row
beside it that applies there. Its size is fixed, so rows are never added to it or left out.

When the project has several workbooks of a kind, the words they use in each column are known
too (see vocabulary). The model is shown them, and a name it made up instead is reported.

What the model writes is stored as values only: text that looks like a formula stays text,
so a generated workbook can't run anything the template didn't.
"""

from __future__ import annotations

import copy
import datetime as dt
import io
import itertools
import json
import re
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .formats import EXCEL_VALUES, Rendered, Unchanged, WriteError, fenced

TEMPLATE_EXTENSIONS = (".xlsx", ".xlsm")
SHOWN_ROWS = 5  # rows of each template sheet shown to the model, at most
TEMPLATE_CHARS = 12_000  # the most room the template's listing takes in the prompt
SHOWN_CHARS = 80  # longer cells are shown cut short, ending in CUT
CUT = "…"
COUNTED_VALUES = 15  # up to this many different values in a column are listed with counts
LISTED_VALUES = 60  # and up to this many without, if they fit in LISTED_CHARS
LISTED_CHARS = 400
VOCABULARY_ROWS = 500  # rows read of each sheet for the words its columns use
PREVIEW_ROWS = 6
PREVIEW_COLUMNS = 8
NEW_ROWS_TOLD = 5  # new rows of a sheet written out in the remarks
NEW_VALUES_TOLD = 30  # and values of each

_CHANGES = ("keep", "first", "set", "add_rows", "rows")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?$")
_LETTERS = re.compile(r"^[A-Z]{1,3}$")
# A setting that counts something: nrows, n_stands, row_count, number_of_sites...
_COUNTS = re.compile(r"(^|[^a-z])(n|num|no)(?=_|rows|$)|rows|count|number", re.IGNORECASE)
# The size of a map: nrows and ncols.
_ROWS, _COLUMNS = (re.compile(rf"(n|num|number)_?(of_)?{word}", re.IGNORECASE) for word in ("rows", "col(umn)?s"))
_DASHES_AND_QUOTES = str.maketrans({**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"), **dict.fromkeys("\u2018\u2019", "'"), **dict.fromkeys("\u201c\u201d", '"')})
_SHEET_NAME_BAD = re.compile(r"[\[\]:*?/\\]")
MAX_SHEET_NAME = 31  # Excel's limit


@dataclass(frozen=True)
class Template:
    name: str
    source: Path | bytes  # the workbook, or where it is


def template_instructions(template: Template) -> str:
    """What the model is told when the workbook is a copy of `template`. The shapes use
    placeholders, never example values, which a model can hand back as its answer."""
    return (
        f'The new workbook starts as a copy of `{template.name}`, listed under "Template" below, and keeps '
        "its sheets, header rows, columns and formatting. Say only what to change, as JSON: "
        '{"sheets": [{"name": SHEET NAME, one or more of "keep", "first", "set", "add_rows" and "rows"}, ...]}. '
        "Leave out sheets that stay as they are. Each change is written like this:\n"
        '- "keep": {COLUMN: [VALUES]} keeps only the rows with one of those values in that column. Use '
        '{COLUMN: {"min": NUMBER, "max": NUMBER}} for a range. With several columns, all must match.\n'
        '- "first": NUMBER keeps only that many rows from the top.\n'
        '- "set": [{"where": {COLUMN: [VALUES]}, "column": COLUMN, "value": VALUE}, ...] changes cells in '
        'the rows that match, or in every row if "where" is left out.\n'
        '- "add_rows": [{COLUMN: VALUE, ...}, ...] adds rows after the last one, for anything the request wants added: '
        "never turn a row that is there into it. Name every column that gets a "
        "value. On a sheet with separate tables side by side, name only the columns of the table the row is for.\n"
        '- "rows": [[ONE VALUE PER COLUMN], ...] replaces all the rows, for a sheet whose rows are all new. To change a '
        'few values, use "set" instead, which keeps the other rows.\n'
        "A COLUMN is its header, or its letter when it has none. To use rows that are already in the workbook, "
        'always use "keep" or "first", never retype them: the listing shows only the first rows, but every row '
        "is there. When you leave rows out or add some, AntAIgent renumbers them, does the same on other sheets "
        "with one numbered row for each of them, and updates a setting that counts them, so don't do that "
        f"yourself. Values ending in {CUT} are cut short in the "
        "listing: copied exactly as shown, they get their full value back. " + EXCEL_VALUES + " " + fenced("json")
    )


# --- Reading the JSON ------------------------------------------------------------------


def _sheets(spec_text: str) -> list[dict]:
    try:
        spec = json.loads(spec_text)
    except json.JSONDecodeError as exc:
        raise WriteError(
            f"The model's description of the workbook isn't valid JSON ({exc.msg} at line {exc.lineno})."
        ) from None
    sheets = spec.get("sheets") if isinstance(spec, dict) else spec
    if not isinstance(sheets, list) or not sheets or not all(isinstance(s, dict) for s in sheets):
        raise WriteError("The model's description of the workbook has no sheets.")
    return sheets


def _rows(value: object) -> list[list]:
    return [r if isinstance(r, list) else [r] for r in value] if isinstance(value, list) else []


def _in_order(sheet: _Sheet, rows: object) -> list[list]:
    """Rows as lists, from the model's {COLUMN: VALUE} or lists of values in column order."""
    ordered = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict):
            values: list[object] = [None] * sheet.width
            for name, value in row.items():
                if value is None:  # often a column that only separates two tables
                    continue
                table, c = sheet.find(name)
                values[table.first - 1 + c] = value
            row = values
        ordered.append(row if isinstance(row, list) else [row])
    return ordered


def _value(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    text = str(value)
    try:
        if _DATE.match(text):
            return dt.date.fromisoformat(text)
        if _DATETIME.match(text):
            return dt.datetime.fromisoformat(text.replace(" ", "T"))
    except ValueError:
        pass
    return text


def _put(cell, value: object) -> None:
    cell.value = _value(value)
    if cell.data_type == "f":  # values only: "=..." stays text
        cell.data_type = "s"


def _sheet_name(name: object, n: int, used: set[str]) -> str:
    base = _SHEET_NAME_BAD.sub("_", str(name or "")).strip().strip("'")[:MAX_SHEET_NAME] or f"Sheet{n}"
    candidate, i = base, 2
    while candidate.lower() in used:
        suffix = f" ({i})"
        candidate, i = base[: MAX_SHEET_NAME - len(suffix)] + suffix, i + 1
    used.add(candidate.lower())
    return candidate


def _fit_columns(ws) -> None:
    for i, line in enumerate(ws.iter_cols(max_row=200), 1):
        width = max((len(str(c.value)) for c in line if c.value is not None), default=0)
        ws.column_dimensions[_letter(i)].width = min(max(width + 2, 8), 60)


def _letter(column: int) -> str:
    from openpyxl.utils import get_column_letter

    return get_column_letter(column)


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'s' if n != 1 else ''}"


def _saved(book) -> bytes:
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


# --- From scratch ----------------------------------------------------------------------


def _fill(ws, columns: list, rows: list[list]) -> str | None:
    """Write a new sheet: a bold, frozen header row, then the rows. Returns the problem if
    rows don't have one value per column."""
    from openpyxl.styles import Font

    header = ["" if c is None else str(c) for c in columns]
    if header:
        ws.append(header)
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = "A2"
    first = 2 if header else 1
    for r, row in enumerate(rows, first):
        for c, value in enumerate(row, 1):
            _put(ws.cell(row=r, column=c), value)
    _fit_columns(ws)
    uneven = sum(len(row) != len(header) for row in rows) if header else 0
    return f"Sheet {ws.title!r}: {uneven} row(s) don't have one value per column." if uneven else None


def new_workbook(spec_text: str) -> Rendered:
    from openpyxl import Workbook

    sheets = _sheets(spec_text)
    book = Workbook()
    book.remove(book.active)
    used: set[str] = set()
    problems: list[str] = []
    total = 0
    for n, sheet in enumerate(sheets, 1):
        ws = book.create_sheet(_sheet_name(sheet.get("name"), n, used))
        rows = _rows(sheet.get("rows"))
        problems += filter(None, [_fill(ws, sheet.get("columns") or [], rows)])
        total += len(rows)
    size = f"{_plural(len(sheets), 'sheet')}, {_plural(total, 'row')}"
    return Rendered(_saved(book), size, problems, preview=[_preview(ws) for ws in book.worksheets])


# --- Reading a template ----------------------------------------------------------------


class _Cell(NamedTuple):
    value: object
    style: Any = None
    written: bool = False  # by the model, rather than read from the template


@dataclass
class _Table:
    """One table of a sheet. Tables side by side are separated by an empty column."""

    first: int  # its first and last columns, counted from 1
    last: int
    rows: list[list[_Cell]]  # below the header row
    is_map: bool = False  # numbered rows and columns of cells that point to rows beside it

    def numbering(self) -> dict[int, int]:
        """The columns (counted from 0 in this table) that number its rows, and where each
        starts: 0, 1, 2... or 1, 2, 3..."""
        if self.is_map:
            return {0: 0}
        if len(self.rows) < 3:
            return {}
        found = {}
        for c in range(self.last - self.first + 1):
            start = self.rows[0][c].value
            if start in (0, 1) and all(
                isinstance(row[c].value, (int, float)) and not isinstance(row[c].value, bool)
                and row[c].value == start + i
                for i, row in enumerate(self.rows)
            ):
                found[c] = int(start)
        return found


@dataclass
class _Sheet:
    ws: Any
    header: int = 0  # the header's row: the first row with a value, or 0 for an empty sheet
    width: int = 0
    headers: list = field(default_factory=list)
    tables: list[_Table] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.ws.title

    def name_of(self, column: int) -> str:
        header = self.headers[column - 1]
        return f"column {_letter(column)}" if header is None else f"{header}"

    def find(self, name: object) -> tuple[_Table, int]:
        """The table and column (from 0 in it) that `name` means: a header, a column letter,
        or the last part of a dotted header ("Region" for "classifiers.Region")."""
        text = str(name).strip()
        headers = {c: str(h).strip().casefold() for c, h in enumerate(self.headers, 1) if h is not None}
        matches = [c for c, h in headers.items() if h == text.casefold()]
        if not matches and _LETTERS.match(text):
            matches = [c for c in range(1, self.width + 1) if _letter(c) == text]
        if not matches:
            ends = [c for c, h in headers.items() if h.rsplit(".", 1)[-1] == text.casefold()]
            matches = ends if len(ends) == 1 else []
        for table in self.tables:
            if matches and table.first <= matches[0] <= table.last:
                return table, matches[0] - table.first
        known = ", ".join(str(h) for h in self.headers if h is not None)
        raise WriteError(f"Sheet {self.title!r} has no column {text!r}. Its columns are: {known}.")


class _Link(NamedTuple):
    """A numbered table whose other columns say which rows of the table beside it apply to
    each of its rows, by the number those have in their `key` column."""

    grid: _Table
    beside: _Table
    key: int  # counted from 0 in `beside`

    def pointing(self) -> set[int]:
        numbered = min(self.grid.numbering(), default=0)
        return {row[c].value for row in self.grid.rows for c in range(len(row)) if c != numbered}  # type: ignore[misc]

    def keys(self) -> set[object]:
        return {row[self.key].value for row in self.beside.rows}


def _links(sheet: _Sheet) -> list[_Link]:
    links = []
    for grid in sheet.tables:
        if not grid.numbering() or grid.first == grid.last:
            continue
        for beside in sheet.tables:
            for c in range(beside.last - beside.first + 1):
                link = _Link(grid, beside, c)
                pointing = link.pointing()
                nothing = {-1} if grid.is_map else set()
                if beside is not grid and all(type(v) is int for v in pointing) and pointing <= link.keys() | nothing:
                    links.append(link)
                    break
            else:
                continue
            break
    return links


def _followers(sheet: _Sheet) -> set[int]:
    """The first columns of tables that only number the rows of the one beside them. They hold
    nothing to choose or change, so the model isn't shown them, and they follow along."""
    return {
        link.grid.first for link in _links(sheet)
        if len(link.grid.rows) == len(link.beside.rows) and link.key in link.beside.numbering()
        and len(link.grid.numbering()) == link.grid.last - link.grid.first + 1
    }


def _load(template: Template):
    from openpyxl import load_workbook

    try:
        return load_workbook(io.BytesIO(template.source) if isinstance(template.source, bytes) else template.source)
    except Exception as exc:  # openpyxl raises many kinds for files it can't read
        raise WriteError(f"Couldn't read {template.name} to copy it: {exc}") from None


def _read(ws) -> _Sheet:
    lines = [[_Cell(c.value, c._style) for c in row] for row in ws.iter_rows()]
    filled = [i for i, line in enumerate(lines) if any(c.value is not None for c in line)]
    if not filled:
        return _Sheet(ws)
    top, bottom = filled[0], filled[-1]
    width = max(c for line in lines[top : bottom + 1] for c, cell in enumerate(line, 1) if cell.value is not None)
    headers = [cell.value for cell in lines[top][:width]]
    body = [line[:width] for line in lines[top + 1 : bottom + 1]]
    empty = {c for c in range(width) if headers[c] is None and all(line[c].value is None for line in body)}
    tables: list[_Table] = []
    start = None
    for c in range(width + 1):
        if c < width and c not in empty:
            start = c if start is None else start
        elif start is not None:
            rows = [line[start:c] for line in body]
            while rows and all(cell.value is None for cell in rows[-1]):
                rows.pop()
            tables.append(_Table(start + 1, c, rows, _is_map(headers[start:c], rows)))
            start = None
    if len(tables) == 1:  # nothing beside it to point to
        tables[0].is_map = False
    return _Sheet(ws, top + 1, width, headers, tables)


def _is_map(headers: list, rows: list[list[_Cell]]) -> bool:
    """Whether a table has its columns numbered 0, 1, 2... after an unnamed one that numbers the
    rows, and at least two of them. With one, it's a number for each row instead."""
    return (
        len(headers) > 2 and headers[0] is None and [str(h) for h in headers[1:]] == [str(n) for n in range(len(headers) - 1)]
        and bool(rows) and [row[0].value for row in rows] == list(range(len(rows)))
    )


def _shown(value: object) -> object:
    """A cell as the model is shown it: JSON values, long text cut short."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (dt.date, dt.datetime, dt.time)):
        return value.isoformat().removesuffix("T00:00:00")
    text = str(value)
    return text if len(text) <= SHOWN_CHARS else text[: SHOWN_CHARS - 1] + CUT


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _span(table: _Table) -> str:
    first, last = _letter(table.first), _letter(table.last)
    return first if first == last else f"{first}-{last}"


def _values_held(table: _Table, c: int) -> str | None:
    """The different values in a column, when there are few enough to choose rows by."""
    counts = Counter(_json(_shown(row[c].value)) for row in table.rows if row[c].value is not None)
    if not counts or any(isinstance(row[c].value, float) and row[c].value % 1 for row in table.rows):
        return None
    if len(counts) <= COUNTED_VALUES:
        return ", ".join(f"{v} ({n})" for v, n in counts.most_common())
    listed = ", ".join(counts)
    return listed if len(counts) <= LISTED_VALUES and len(listed) <= LISTED_CHARS else None


def _listing(sheet: _Sheet, shown: int) -> str:
    if not sheet.header:
        return f"Sheet {_json(sheet.title)}: empty"
    followers = _followers(sheet)
    tables = [table for table in sheet.tables if table.first not in followers]
    if len(tables) == 1:
        lines = [f"Sheet {_json(sheet.title)}: {_plural(len(tables[0].rows), 'row')} below the header"]
    else:
        # Listed as one, the shorter table seems to have empty rows waiting to be filled in.
        lines = [f"Sheet {_json(sheet.title)}: {len(tables)} separate tables side by side"]
    links = {link.grid.first: link for link in _links(sheet)}
    for table in tables:
        if len(tables) > 1:
            lines.append(f"Table in columns {_span(table)}: {_plural(len(table.rows), 'row')} below the header")
        headers = {_letter(c): _shown(sheet.headers[c - 1]) for c in range(table.first, table.last + 1)}
        lines.append("columns: " + _json(headers))
        most = shown * 2 if table.is_map else shown
        lines += [_json([_shown(cell.value) for cell in row]) for row in table.rows[:most]]
        if len(table.rows) > most:
            lines.append(f"... and {_plural(len(table.rows) - most, 'more row')}")
        numbered = table.numbering()
        if numbered and not table.is_map:
            columns = ", ".join(str(sheet.headers[table.first - 1 + c] or f"column {_letter(table.first + c)}") for c in numbered)
            lines.append(f"only numbering the rows, and kept in order for you: {columns}")
        link = links.get(table.first)
        if link is not None:
            key = _json(sheet.name_of(link.beside.first + link.key))
            points = ", ".join(str(v) for v in sorted(link.pointing())[:LISTED_VALUES])
            if table.is_map:
                lines.append(
                    f"This is a map of {len(table.rows)} by {table.last - table.first} cells, and its size is fixed: never add rows to "
                    f"it. Each cell holds the {key} of the row in columns {_span(link.beside)} that applies there. They use: {points}. "
                    f"A row there with any other {key} has no effect. To use a new row, \"set\" cells of the map to its {key}, by the "
                    "column's letter" + (
                        f' and "where": {{"{_letter(table.first)}": [ROW NUMBERS]}}, with rows 0 to {len(table.rows) - 1}.'
                        if len(table.rows) > 1 else '. Leave out "where", as the map has one row.'
                    )
                )
                continue
            lines.append(
                f"These numbers point to {key} in columns {_span(link.beside)}: they say which of those rows apply where. "
                f"They use: {points}. A row there with any other {key} has no effect."
            )
        if len(table.rows) > shown:
            for c in range(table.last - table.first + 1):
                held = None if c in numbered else _values_held(table, c)
                if held:
                    lines.append(f"values in {_json(sheet.name_of(table.first + c))}: {held}")
    return "\n".join(lines)


def _asked_for(table: _Table, request: str) -> dict[int, set[object]]:
    """The columns of a table holding values that the request names in full ("Ontario", "white
    spruce"), and which. Yes, none and the like are in too many columns to mean anything."""
    said = set(re.findall(r"\w+", request.casefold()))
    found: dict[int, set[object]] = {}
    for c in range(table.last - table.first + 1):
        for value in {row[c].value for row in table.rows if isinstance(row[c].value, str)}:
            words = set(re.findall(r"\w+", value.casefold()))
            telling = any(len(word) > 2 or re.search(r"[a-z]\d", word) for word in words)  # Ontario, low, S9
            if telling and words <= said and value.casefold() not in ("none", "true", "false", "yes"):
                found.setdefault(c, set()).add(value)
    return found


def describe(template: Template, request: str = "", max_chars: int = TEMPLATE_CHARS) -> str:
    """The template as the model is shown it: each sheet's columns, first rows and the values
    its columns hold, with fewer rows if that would be longer than `max_chars`. Says where the
    workbook holds words of the request, as those are the surest way to choose rows."""
    sheets = [_read(ws) for ws in _load(template).worksheets]
    asked = [
        f"{_json(value)} in {sheet.name_of(table.first + c)} of {sheet.title} "
        f"({_plural(sum(row[c].value == value for row in table.rows), 'row')})"
        for sheet in sheets for table in sheet.tables
        for c, values in _asked_for(table, request).items() for value in sorted(values, key=str)
    ]
    ending = f"\n\nWords of the request that the workbook holds: {'; '.join(asked)}." if asked else ""
    text = ""
    for shown in (SHOWN_ROWS, 4, 2, 1):
        text = "\n\n".join(_listing(sheet, shown) for sheet in sheets) + ending
        if len(text) <= max_chars:
            return text
    return text[: max_chars - 4] + " ..."


# --- Changing a copy of it -------------------------------------------------------------


def _key(value: object) -> object:
    """What two values are compared by: 34, 34.0 and "34" are the same, and so are "Ontario"
    and "ontario"."""
    value = _shown(value)
    if value is None or isinstance(value, bool):
        return value
    try:
        return float(value)  # type: ignore[arg-type]
    except ValueError:
        return str(value).strip().casefold()


def _matches(value: object, wanted: object) -> bool:
    if isinstance(wanted, dict):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        low, high = wanted.get("min"), wanted.get("max")
        return (low is None or value >= low) and (high is None or value <= high)
    options = wanted if isinstance(wanted, list) else [wanted]
    return _key(value) in [_key(option) for option in options]


def _matching_rows(sheet: _Sheet, where: object) -> tuple[list[_Table], set[int], set[tuple[int, int]]]:
    """(the tables the conditions apply to, the rows that match, the columns compared).

    Tables with as many rows as the one compared are in step with it, a row for each of its
    rows, so they go together; a table of another length is left alone."""
    if isinstance(where, dict) and set(where) == {"where"}:  # as it's written under "set"
        where = where["where"]
    if not isinstance(where, dict) or not where:
        raise WriteError(f"Sheet {sheet.title!r}: the rows to change aren't given as {{COLUMN: [VALUES]}}.")
    found = [(*sheet.find(column), column, wanted) for column, wanted in where.items()]
    # Numbers given as well as something the rows hold are the model's guess at which rows
    # those are, made from the few it was shown.
    found = [condition for condition in found if condition[1] not in condition[0].numbering()] or found
    size = len(found[0][0].rows)
    if any(len(table.rows) != size for table, *_ in found):
        raise WriteError(f"Sheet {sheet.title!r}: {', '.join(map(str, where))} are in separate tables, so no row has them all.")
    rows = set(range(size))
    for table, c, column, wanted in found:
        matched = {r for r in rows if _matches(table.rows[r][c].value, wanted)}
        if not matched:
            held = _values_held(table, c)
            if _key(wanted[0] if isinstance(wanted, list) and wanted else wanted) is None:
                raise WriteError(f'Sheet {sheet.title!r}: there is no empty row to fill in. Add a new row with "add_rows".')
            raise WriteError(
                f"Sheet {sheet.title!r}: no row has {_json(wanted)} in {column!r}."
                + (f" It holds: {held}." if held else "")
            )
        rows = matched
    asked = found[0][0]
    together = [t for t in sheet.tables if len(t.rows) == size and (t is asked or not (t.is_map or asked.is_map))]
    return together, rows, {(t.first, c) for t, c, *_ in found}


class _Editor:
    """Applies the model's changes to one sheet, in memory."""

    def __init__(self, sheet: _Sheet):
        self.sheet = sheet
        self.remarks: list[str] = []
        self.problems: list[str] = []
        self.by_number: list[str] = []  # what is wrong with choosing rows by their number, if they were
        self.full = {
            _shown(cell.value): cell.value for table in sheet.tables for row in table.rows for cell in row
            if isinstance(cell.value, str) and len(cell.value) > SHOWN_CHARS
        }
        self.styles = {t.first: [cell.style for cell in t.rows[0]] if t.rows else [] for t in sheet.tables}
        self.numbering = {t.first: t.numbering() for t in sheet.tables}
        self.compared: set[tuple[int, int]] = set()
        self.links = _links(sheet)
        self.followers = _followers(sheet)
        self.touched = False
        # For each table, which of its rows are left (None once they're all replaced), and how
        # many new ones come after them.
        self.added = {t.first: 0 for t in sheet.tables}
        self.kept: dict[int, list[int] | None] = {t.first: list(range(len(t.rows))) for t in sheet.tables}
        self.original = {t.first: [list(row) for row in t.rows] for t in sheet.tables}

    def keep(self, table: _Table, rows: list[int]) -> None:
        kept = self.kept[table.first]
        table.rows = [table.rows[r] for r in rows]
        self.kept[table.first] = [kept[r] for r in rows] if kept is not None else None

    def restore(self, table: _Table, rows: set[int]) -> None:
        """Put back rows of the original that were left out, where they were."""
        left = self.kept[table.first] or []
        now, new = dict(zip(left, table.rows)), table.rows[len(left) :]
        both = sorted(now.keys() | rows)
        table.rows = [now[r] if r in now else list(self.original[table.first][r]) for r in both] + new
        self.kept[table.first] = both

    def apply(self, spec: dict) -> None:
        sheet = self.sheet
        if not any(change in spec for change in _CHANGES):
            given = ", ".join(sorted(set(spec) - {"name"}))
            raise WriteError(f"Sheet {sheet.title!r} has {given}, but a change is one of: {', '.join(_CHANGES)}.")
        self.touched = True
        if "rows" in spec:
            rows = _in_order(sheet, spec["rows"])
            for table in sheet.tables:
                if not table.is_map or any(value is not None for row in rows for value in row[table.first - 1 : table.last]):
                    table.rows, self.kept[table.first] = [], None
            self._add(rows, replacing=True)
            if self.followers:
                self.renumber()
        else:
            moved = False
            for where in spec.get("keep") if isinstance(spec.get("keep"), list) else [spec.get("keep")]:
                if not where:
                    continue
                tables, rows, compared = _matching_rows(sheet, where)
                self.compared |= compared
                if all(c in self.numbering[first] for first, c in compared):
                    self._question_numbers()
                for table in tables:
                    if table.is_map:
                        raise self._fixed_size(table)
                    self.keep(table, sorted(rows))
                moved = True
            if isinstance(spec.get("first"), int) and not isinstance(spec["first"], bool):
                for table in (t for t in sheet.tables if not t.is_map):
                    self.keep(table, list(range(min(max(spec["first"], 0), len(table.rows)))))
                moved = True
            later = []
            for change in spec.get("set") or []:
                try:
                    self._set(change)
                except WriteError:
                    if not spec.get("add_rows"):
                        raise
                    later.append(change)  # it may be about a row that is only added below
            if spec.get("add_rows"):
                self._add(_in_order(sheet, spec["add_rows"]))
                moved = True
            for change in later:
                self._set(change)
            if moved:
                renumbered = self.renumber()
                if renumbered:
                    self.remarks.append(f"Renumbered the rows of `{sheet.title}` (column{'s' if ',' in renumbered else ''} {renumbered}).")
                if any(isinstance(c.value, str) and c.value.startswith("=") and not c.written
                       for t in sheet.tables for row in t.rows for c in row):
                    self.remarks.append(f"`{sheet.title}` has formulas: check that they still point at the right rows.")

    def _question_numbers(self) -> None:
        """Rows chosen by number alone are usually the model's guess from the few it was shown."""
        held = [
            f"{self.sheet.name_of(table.first + c)}: {values}"
            for table in self.sheet.tables for c in range(table.last - table.first + 1)
            if c not in self.numbering[table.first] and isinstance(table.rows[0][c].value if table.rows else None, str)
            and (values := _values_held(table, c)) and "," in values and len(values) <= 200
        ]
        self.by_number.append(
            f"The rows of `{self.sheet.title}` were chosen by their number. Unless the request names those numbers, choose "
            "them by what they hold." + (f" For example, {'; '.join(held[:4])}." if held else "")
        )

    def _cell(self, table: _Table, c: int, value: object) -> _Cell:
        styles = self.styles[table.first]
        value = self.full.get(value, value) if isinstance(value, str) else value
        return _Cell(value, styles[c] if c < len(styles) else None, written=True)

    def _fixed_size(self, table: _Table) -> WriteError:
        size = len(self.original[table.first])
        return WriteError(
            f"Sheet {self.sheet.title!r}: columns {_span(table)} are a map of {size} by {table.last - table.first} cells, so it can't "
            "have more or fewer rows. Name only the other table's columns, and \"set\" cells of the map to the new row's number."
        )

    def _add(self, rows: list[list], replacing: bool = False) -> None:
        """Add each table's part of the rows after its own last row."""
        sheet = self.sheet
        for table in (t for t in sheet.tables if t.is_map):
            given = sum(any(value is not None for value in row[table.first - 1 : table.last]) for row in rows)
            if given and not (replacing and given == len(self.original[table.first])):
                raise self._fixed_size(table)
        uneven = sum(len(row) != sheet.width for row in rows) if sheet.width else 0
        if uneven:
            self.problems.append(f"Sheet {sheet.title!r}: {uneven} row(s) don't have one value per column ({sheet.width}).")
        others = [t for t in sheet.tables if t.first not in self.followers]
        for table in sheet.tables:
            for row in rows:
                part = row[table.first - 1 : table.last]
                part += [None] * (table.last - table.first + 1 - len(part))
                if table.first in self.followers:  # numbered by renumber()
                    if any(value is not None for other in others for value in row[other.first - 1 : other.last]):
                        table.rows.append([self._cell(table, c, value) for c, value in enumerate(part)])
                        self.added[table.first] += 1
                elif len(others) == 1 or any(value is not None for value in part):
                    table.rows.append([self._cell(table, c, value) for c, value in enumerate(part)])
                    self.added[table.first] += 1

    def gaps(self) -> list[str]:
        """New rows that leave a column empty which every row of the template fills."""
        found = []
        for table in self.sheet.tables:
            original = self.original[table.first]
            if len(original) < 2 or table.first in self.followers:
                continue
            filled = [
                c for c in range(table.last - table.first + 1)
                if c not in self.numbering[table.first] and all(row[c].value is not None for row in original)
            ]
            new = [row for row in table.rows if all(cell.written for cell in row)]
            empty = [c for c in filled if any(row[c].value is None for row in new)]
            if empty:
                names = ", ".join(self.sheet.name_of(table.first + c) for c in empty[:8])
                found.append(
                    f"A new row of `{self.sheet.title}` leaves {names}{' and more' if len(empty) > 8 else ''} empty, which every "
                    "other row fills in. If the request doesn't say, use what the existing row most like it has, and say so in the notes."
                )
        return found

    def new_rows(self) -> list[str]:
        """The rows the model added, written out: they come last, where a preview doesn't reach."""
        told = []
        for table in self.sheet.tables:
            count = 0 if table.first in self.followers or self.kept[table.first] is None else self.added[table.first]
            for row in [r for r in table.rows[len(table.rows) - count :] if count and any(cell.written for cell in r)]:
                values = [f"{self.sheet.name_of(table.first + c)} {_shown(cell.value)}" for c, cell in enumerate(row) if cell.value is not None]
                more = f" and {len(values) - NEW_VALUES_TOLD} more" if len(values) > NEW_VALUES_TOLD else ""
                told.append(f"New row in `{self.sheet.title}`: {', '.join(values[:NEW_VALUES_TOLD])}{more}.")
        return told[:NEW_ROWS_TOLD] + ([f"... and {len(told) - NEW_ROWS_TOLD} more new rows."] if len(told) > NEW_ROWS_TOLD else [])

    def left_out(self, request: str) -> list[str]:
        """Rows left out although they hold everything the request names, when others that do
        were kept: chosen by something that only resembles it."""
        found = []
        for table in self.sheet.tables:
            rows, kept = self.original[table.first], self.kept[table.first]
            asked = _asked_for(_Table(table.first, table.last, rows), request)
            if kept is None or len(kept) == len(rows) or not asked:
                continue
            fitting = {r for r, row in enumerate(rows) if all(row[c].value in values for c, values in asked.items())}
            missing = fitting - set(kept)
            if missing and missing != fitting:
                names = " and ".join(
                    f"{self.sheet.name_of(table.first + c)} {' or '.join(_json(v) for v in sorted(values, key=str))}"
                    for c, values in asked.items()
                )
                found.append(
                    f"`{self.sheet.title}`: {len(missing)} of the {len(fitting)} rows with {names}, which the request names, "
                    "were left out."
                )
        return found

    def _set(self, change: object) -> None:
        if not isinstance(change, dict) or "column" not in change:
            raise WriteError(f"Sheet {self.sheet.title!r}: a change under \"set\" doesn't say which column.")
        table, c = self.sheet.find(change["column"])
        rows = set(range(len(table.rows)))
        if change.get("where"):
            tables, rows, _ = _matching_rows(self.sheet, change["where"])
            if table not in tables:
                raise WriteError(
                    f"Sheet {self.sheet.title!r}: {change['column']!r} isn't in the same table as "
                    f"{', '.join(map(str, change['where']))}."
                )
        for link in self.links:
            if link.beside is table and link.key == c and change.get("value") not in link.pointing():
                raise WriteError(
                    f"Sheet {self.sheet.title!r}: {self.sheet.name_of(table.first + c)} can't be {_json(change.get('value'))}. It says "
                    f"which numbers in columns {_span(link.grid)} a row goes with, and those only use "
                    f"{', '.join(map(str, sorted(link.pointing())))}. Leave it as it is."
                )
        for r in rows:
            cell = self._cell(table, c, change.get("value"))
            table.rows[r][c] = cell._replace(style=table.rows[r][c].style)

    def renumber(self) -> str:
        """Number the rows from the top again. Returns the columns that changed."""
        changed = []
        for table in self.sheet.tables:
            for c, start in self.numbering[table.first].items():
                if (table.first, c) in self.compared and not self.links:  # IDs, when nothing depends on their order
                    continue
                if any(link.grid.is_map and link.beside is table and link.key == c for link in self.links):
                    # The map goes by these numbers, so they stay. New rows without one get the next.
                    for row in table.rows:
                        if row[c].value is None:
                            row[c] = row[c]._replace(value=max((r[c].value for r in table.rows if type(r[c].value) is int), default=-1) + 1)
                    continue
                if any(row[c].value != start + r for r, row in enumerate(table.rows)):
                    for r, row in enumerate(table.rows):
                        row[c] = row[c]._replace(value=start + r)
                    changed.append(_letter(table.first + c))
        return ", ".join(changed)

    def broken_links(self) -> list[str]:
        """New rows that nothing points to, and numbers that point to rows that are gone."""
        found = []
        for link in self.links:
            key = self.sheet.name_of(link.beside.first + link.key)
            pointing, columns = link.pointing() - ({-1} if link.grid.is_map else set()), _span(link.grid)
            unused = {row[link.key].value for row in link.beside.rows if row[link.key].written} - pointing
            if unused:
                found.append(
                    f"`{self.sheet.title}`: the new row with {key} {_json(min(unused, key=str))} has no effect, because the "
                    f"numbers in columns {columns}, which say which rows apply, are only: {', '.join(map(str, sorted(pointing)))}."
                    + (" Set some cells of that map to it." if link.grid.is_map else "")
                )
            own = [row[link.key].value for row in self.original[link.beside.first]]
            now = Counter(row[link.key].value for row in link.beside.rows)
            shared = {row[link.key].value for row in link.beside.rows if row[link.key].written and now[row[link.key].value] > 1}
            if shared and len(own) >= 3 and len(set(own)) == len(own):  # each row had its own
                found.append(
                    f"`{self.sheet.title}`: more than one row has {key} {', '.join(map(str, sorted(shared, key=str)))}, so they all apply "
                    f"wherever columns {columns} say that. Every other row has a {key} of its own."
                )
            gone = pointing - link.keys()
            if gone:
                found.append(
                    f"`{self.sheet.title}`: columns {columns} still point to {key} {', '.join(map(str, sorted(gone)))}, "
                    "whose rows were left out."
                )
        return found

    def write(self) -> None:
        ws, header = self.sheet.ws, self.sheet.header
        if ws.max_row > header:
            ws.delete_rows(header + 1, ws.max_row - header)
        for table in self.sheet.tables:
            for r, row in enumerate(table.rows, header + 1):
                for c, cell in enumerate(row, table.first):
                    target = ws.cell(row=r, column=c)
                    if cell.style is not None:
                        target._style = copy.copy(cell.style)
                    if cell.written:
                        _put(target, cell.value)
                    else:
                        target.value = cell.value


def _map_sizes(editors: dict[str, _Editor]) -> set[int]:
    """The rows and columns of the workbook's maps. Settings with these numbers are about the maps."""
    maps = [table for editor in editors.values() for table in editor.sheet.tables if table.is_map]
    return {n for table in maps for n in (len(table.rows), table.last - table.first)}


def _sizes(sheets: list[_Sheet]) -> dict[tuple[str, int], tuple[int, bool]]:
    return {(s.title, t.first): (len(t.rows), bool(t.numbering())) for s in sheets for t in s.tables}


def _keep_maps(editors: dict[str, _Editor]) -> list[str]:
    """Keep the workbook right for its maps, whose size is fixed: settings that say how big they
    are, and the rows that their cells still point to. Returns what was done."""
    done = []
    sizes = {
        (len(table.rows), table.last - table.first)
        for editor in editors.values() for table in editor.sheet.tables if table.is_map
    }
    for title, editor in editors.items():
        sheet = editor.sheet
        if editor.touched and len(sizes) == 1 and len(sheet.tables) == 1 and sheet.width <= 3:  # a sheet of settings
            high, wide = next(iter(sizes))
            for row in sheet.tables[0].rows:
                label = next((cell.value for cell in row if isinstance(cell.value, str)), "")
                size = high if _ROWS.fullmatch(label) else wide if _COLUMNS.fullmatch(label) else None
                for c, cell in enumerate(row):
                    if size is not None and cell.written and type(cell.value) is int and cell.value != size:
                        done.append(f"{label} in `{title}` stays {size}, not {cell.value}: the maps on the other sheets are {high} by {wide} cells.")
                        row[c] = cell._replace(value=size)
        for link in (link for link in editor.links if link.grid.is_map and editor.kept[link.beside.first] is not None):
            gone = link.pointing() - link.keys() - {-1}
            needed = {r for r, row in enumerate(editor.original[link.beside.first]) if row[link.key].value in gone}
            if needed:
                editor.restore(link.beside, needed)
                key = sheet.name_of(link.beside.first + link.key)
                done.append(
                    f"Kept {_plural(len(needed), 'more row')} of `{title}`, because the map still uses them "
                    f"({key} {', '.join(map(str, sorted(gone)))})."
                )
    return done


def _keep_settings(editors: dict[str, _Editor], words: Vocabulary) -> list[str]:
    """Put back rows that were left out although every workbook of the kind has them, like the
    settings a model drops when it lists only those it changes. Returns what was done."""
    done = []
    for title, editor in editors.items():
        for table in editor.sheet.tables:
            name = editor.sheet.headers[table.first - 1]
            names = [row[0].value for row in editor.original[table.first]]
            if len(set(names)) < len(names):  # not a column that names the rows
                continue
            there = {row[0].value for row in table.rows}
            gone = {r for r, word in enumerate(names) if word in words.always.get((title, str(name)), ()) and word not in there}
            if gone:
                editor.restore(table, gone)
                listed = ", ".join(str(names[r]) for r in sorted(gone))
                done.append(f"Kept {listed} in `{title}`, as all of the project's workbooks of this kind have it.")
    return done


def _keep_in_line(editors: dict[str, _Editor], before: dict[tuple[str, int], tuple[int, bool]]) -> list[str]:
    """Where a numbered table lost or gained rows, do the same to every table on another sheet
    that had a numbered row for each, and update settings that counted them. Anything the
    model changed itself is left as it is. Returns what was done."""
    changes: dict[int, tuple[str, list[int], int]] = {}
    unclear: set[int] = set()
    maps = _map_sizes(editors)
    for title, editor in editors.items():
        # A grid that points at the table beside it belongs to rows elsewhere: it follows.
        grids = {link.grid.first for link in editor.links} - editor.followers
        for table in editor.sheet.tables:
            size, numbered = before[(title, table.first)]
            kept, added = editor.kept[table.first], editor.added[table.first]
            if not numbered or table.first in grids or kept is None or (len(kept) == size and not added):
                continue
            if size in changes and changes[size][1:] != (kept, added):
                unclear.add(size)  # two tables of this length changed differently
            changes.setdefault(size, (title, kept, added))
    done = []
    for size, (source, kept, added) in changes.items():
        if size in unclear or not kept:
            continue
        for title, editor in editors.items():
            sheet = editor.sheet
            for table in sheet.tables:
                first = table.first
                grid = any(link.grid.first == first for link in editor.links) and first not in editor.followers
                mine = editor.kept[first]
                if table.is_map:
                    continue
                if before[(title, first)] != (size, True) or editor.added[first] or mine is None or (mine == kept and not added):
                    continue
                if mine != list(range(size)):
                    if not grid:
                        continue
                    editor.restore(table, set(range(size)))  # the model's guess at which rows follow
                what = []
                if len(kept) < size:
                    editor.keep(table, kept)
                    what.append("left the same rows out of it")
                if added:
                    table.rows += [list(table.rows[-1]) for _ in range(added)]
                    editor.added[first] = added
                    what.append(f"added {_plural(added, 'row')} to it like its last one")
                editor.renumber()
                editor.touched = True
                done.append(f"`{title}` (columns {_span(table)}) has a numbered row for each row of `{source}`, so AntAIgent {' and '.join(what)}.")
            if len(sheet.tables) != 1 or sheet.width > 3 or size in maps:
                continue
            for r, row in enumerate(sheet.tables[0].rows):  # a sheet of settings
                label = next((cell.value for cell in row if isinstance(cell.value, str)), "")
                for c, cell in enumerate(row):
                    if cell.written or isinstance(cell.value, bool) or cell.value != size or not _COUNTS.search(label):
                        continue
                    row[c] = cell._replace(value=len(kept) + added, written=True)
                    editor.touched = True
                    place = f"{_letter(sheet.tables[0].first + c)}{sheet.header + 1 + r}"
                    done.append(f"Changed {label} in `{title}` ({place}) from {size} to {len(kept) + added}, the rows `{source}` now has.")
    return done


def _keep_looked_up(editors: dict[str, _Editor]) -> tuple[list[str], list[str]]:
    """Numbered rows are often looked up in a table on another sheet, by the columns the two
    share: stands in their growth curves, say. If rows that are still needed were left out of
    that table, put them back. Returns what was done, and which new rows can't be looked up."""
    done, missing = [], []
    for title, editor in editors.items():
        for table in editor.sheet.tables:
            kept, rows = editor.kept[table.first], editor.original[table.first]
            if not editor.touched or not _Table(table.first, table.last, rows).numbering():
                continue
            named = _text_columns(editor.sheet, table, rows)
            for other_title, other in editors.items():
                for beside in other.sheet.tables if other is not editor else []:
                    left, there = other.kept[beside.first], other.original[beside.first]
                    if _Table(beside.first, beside.last, there).numbering():
                        continue
                    theirs = _text_columns(other.sheet, beside, there)
                    shared = [
                        name for name in named
                        if name in theirs and {r[named[name]].value for r in rows} <= {r[theirs[name]].value for r in there}
                    ]

                    def key(row: list[_Cell], columns: dict[str, int]) -> tuple:
                        return tuple(row[columns[name]].value for name in shared)

                    every = {key(row, theirs) for row in there}
                    if not shared or not {key(row, named) for row in rows} <= every:
                        continue
                    now = {key(row, theirs) for row in beside.rows}
                    if kept is not None and left is not None:
                        wanted = {key(rows[r], named) for r in kept} - now
                        needed = {r for r, row in enumerate(there) if key(row, theirs) in wanted}
                        if needed:
                            other.restore(beside, needed)
                            done.append(
                                f"Kept {_plural(len(needed), 'more row')} of `{other_title}`, because rows still in `{title}` "
                                f"need them (by {', '.join(shared)})."
                            )
                    for row in table.rows:
                        if all(cell.written for cell in row) and key(row, named) not in now | every:
                            missing.append(
                                f"The new row of `{title}` has no match in `{other_title}`, as every other row does (by "
                                f"{', '.join(shared)}: {', '.join(map(str, key(row, named)))}). Add one there, or give it what "
                                "an existing row has."
                            )
    return done, missing


def _text_columns(sheet: _Sheet, table: _Table, rows: list[list[_Cell]]) -> dict[str, int]:
    """The columns of a table that hold text in every row, by the last part of their header."""
    return {
        str(sheet.headers[table.first - 1 + c]).rsplit(".", 1)[-1]: c
        for c in range(table.last - table.first + 1)
        if sheet.headers[table.first - 1 + c] is not None and rows and all(isinstance(row[c].value, str) for row in rows)
    }


def _left_behind(
    sheets: list[_Sheet], before: dict[tuple[str, int], tuple[int, bool]], maps: set[int]
) -> list[str]:
    """Places that still hold the number of rows a table had before it got longer or shorter:
    a setting with that number, or another table with that many numbered rows."""
    now = _sizes(sheets)
    changes: dict[int, tuple[str, int]] = {}
    counted = {size for size, numbered in before.values() if numbered}  # the likelier ones to be counted
    for key, (size, numbered) in before.items():
        if size not in maps and now[key][0] != size and (size >= 3 if numbered else size >= 5 and size not in counted):
            changes.setdefault(size, (key[0], now[key][0]))
    found = []
    for sheet in sheets:
        for table in sheet.tables:
            size, numbered = now[(sheet.title, table.first)]
            if numbered and size in changes and before.get((sheet.title, table.first), (0,))[0] == size:
                other, new = changes[size]
                found.append(
                    f"`{sheet.title}` still has {size} numbered rows (columns {_span(table)}), as many as `{other}` "
                    f"had. `{other}` now has {new}."
                    + (f" If the new row of `{other}` was for another table on it, name only that table's columns." if new > size else "")
                )
        if len(sheet.tables) == 1 and sheet.width <= 3:  # a sheet of settings
            for r, row in enumerate(sheet.tables[0].rows, sheet.header + 1):
                for c, cell in enumerate(row, 1):
                    if isinstance(cell.value, int) and not isinstance(cell.value, bool) and cell.value in changes:
                        other, new = changes[cell.value]
                        label = next((str(x.value) for x in row if isinstance(x.value, str)), "")
                        found.append(
                            f"`{sheet.title}`: {label + ' ' if label else ''}({_letter(c)}{r}) is still {cell.value}, "
                            f"the number of rows `{other}` had. `{other}` now has {new}."
                        )
    return found


def _miscounted(editors: dict[str, _Editor], before: dict[tuple[str, int], tuple[int, bool]]) -> list[str]:
    """Settings that counted the rows of a numbered table, changed by the model to something
    none of those tables has."""
    found = []
    for title, editor in editors.items():
        sheet = editor.sheet
        if not editor.touched or len(sheet.tables) != 1 or sheet.width > 3:
            continue
        original = editor.original[sheet.tables[0].first]
        for row in sheet.tables[0].rows:
            label = next((cell.value for cell in row if isinstance(cell.value, str)), "")
            was = next((old for old in original if old[0].value == row[0].value), None)
            for c, cell in enumerate(row if was is not None and _COUNTS.search(label) else []):
                if not cell.written or not isinstance(cell.value, int) or was is None:
                    continue
                counted = {
                    other: len(table.rows) for other, e in editors.items() for table in e.sheet.tables
                    if before[(other, table.first)] == (was[c].value, True)
                }
                if counted and cell.value not in counted.values():
                    other, size = next(iter(counted.items()))
                    found.append(f"`{title}`: {label} was changed to {cell.value}, but `{other}`, whose rows it counts, has {size}.")
    return found


@dataclass
class Vocabulary:
    """The words that the project's workbooks of a kind use, from what most of them hold."""

    # (sheet, header): {word: how many workbooks have it}
    columns: dict[tuple[str, str], Counter] = field(default_factory=dict)
    # (sheet, {(header, word), (another header, word)}): words that a row of some workbook has
    together: set[tuple[str, frozenset]] = field(default_factory=set)
    # (sheet, header): the words that every one of at least three workbooks has there
    always: dict[tuple[str, str], set[str]] = field(default_factory=dict)


def _settings(sheets: list[tuple[str, tuple, list[tuple]]]) -> set[tuple[str, str]]:
    """The names in the first column of the sheets with up to three columns."""
    return {
        (title, row[0]) for title, header, rows in sheets if sum(h is not None for h in header) <= 3
        for row in rows if row and isinstance(row[0], str)
    }


def vocabulary(sources: Iterable[Path], template: Template) -> Vocabulary:
    """Reads the workbooks. Only columns that take one of a set of words, like a type or a
    species, and not names or notes of their own: most of what they hold is in several.

    Workbooks with a setting that the template lacks are left out. Some of their words may only
    work with it, like types from a database that it names."""
    from openpyxl import load_workbook

    columns: dict[tuple[str, str], Counter] = {}
    rows_held: set[tuple[str, tuple]] = set()
    workbooks: Counter = Counter()

    def read(source: Path | io.BytesIO) -> list[tuple[str, tuple, list[tuple]]]:
        try:
            book = load_workbook(source, read_only=True, data_only=True)
        except Exception:  # openpyxl raises many kinds for files it can't read
            return []
        lines = [(ws.title, list(ws.iter_rows(values_only=True, max_row=VOCABULARY_ROWS)) or [()]) for ws in book.worksheets]
        book.close()
        return [(title, rows[0], rows[1:]) for title, rows in lines]

    own = read(io.BytesIO(template.source) if isinstance(template.source, bytes) else template.source)
    own_sheets, own_settings = {title for title, *_ in own}, _settings(own)
    for source in sources:
        sheets = read(source)
        if any(setting not in own_settings for setting in _settings(sheets) if setting[0] in own_sheets):
            continue
        for title, header, rows in sheets:
            held: dict[str, set[str]] = {}
            lines = [
                {h: v for h, v in zip(header, row) if isinstance(h, str) and isinstance(v, str) and v.strip() and len(v) <= SHOWN_CHARS}
                for row in rows
            ]
            for line in lines:
                for h, word in line.items():
                    held.setdefault(h, set()).add(word)
            for h, words in held.items():
                workbooks[(title, h)] += 1
                columns.setdefault((title, h), Counter()).update(sorted(words))
            rows_held |= {(title, tuple(line.items())) for line in lines}

    def recurs(counts: Counter) -> bool:
        return sum(n for n in counts.values() if n > 1) >= sum(counts.values()) / 2

    kept = {
        key: counts for key, counts in columns.items()
        if workbooks[key] >= 3 and len(counts) <= LISTED_VALUES and recurs(counts)
    }
    together = {
        (sheet, frozenset(pair)) for sheet, row in rows_held
        for pair in itertools.combinations([cell for cell in row if (sheet, cell[0]) in kept], 2)
    }
    always = {
        key: {word for word, n in counts.items() if n == workbooks[key]} for key, counts in columns.items() if workbooks[key] >= 3
    }
    return Vocabulary(kept, together, always)


def describe_vocabulary(words: Vocabulary, template: Template) -> str:
    """The words for the columns the template has, most used first."""
    held = {(sheet.title, str(h)) for sheet in map(_read, _load(template).worksheets) for h in sheet.headers if h is not None}
    return "\n".join(
        f"- {_json(header)} of {sheet}: {', '.join(_json(word) for word, _ in counts.most_common())}"
        for (sheet, header), counts in words.columns.items() if (sheet, header) in held and set(counts) != {"?"}
    )


def _plain(word: str) -> str:
    """For comparing words whatever their capitals, and the dashes and quotes models like."""
    return " ".join(unicodedata.normalize("NFKC", word).translate(_DASHES_AND_QUOTES).casefold().split())


def _use_known_spelling(editor: _Editor, words: Vocabulary) -> None:
    for table in editor.sheet.tables:
        for c in range(table.last - table.first + 1):
            known = words.columns.get((editor.sheet.title, str(editor.sheet.headers[table.first - 1 + c])), ())
            spelling = {_plain(word): word for word in known}
            for row in table.rows:
                if row[c].written and isinstance(row[c].value, str) and row[c].value not in known:
                    row[c] = row[c]._replace(value=spelling.get(_plain(row[c].value), row[c].value))


def _made_up(editor: _Editor, words: Vocabulary, request: str) -> list[str]:
    """Words the model put in a column that no workbook of the kind uses there, or never in the
    same row. Not if the template or the request has them."""
    found = []
    title, said = editor.sheet.title, _plain(request)
    for table in editor.sheet.tables:
        names = [str(editor.sheet.headers[table.first - 1 + c]) for c in range(table.last - table.first + 1)]
        known = {c: words.columns[(title, name)] for c, name in enumerate(names) if (title, name) in words.columns}
        original = editor.original[table.first]
        own = {c: {row[c].value for row in original} for c in known}
        own_pairs = {frozenset(((c, row[c].value), (d, row[d].value))) for row in original for c, d in itertools.combinations(known, 2)}
        unknown: dict[str, None] = {}
        apart: dict[str, None] = {}
        for row in table.rows:
            for c, counts in known.items():
                value = row[c].value
                if row[c].written and isinstance(value, str) and value != "?" and value not in counts and value not in own[c] and _plain(value) not in said:
                    listed = ", ".join(_json(word) for word, _ in counts.most_common())
                    unknown[
                        f"`{title}`: none of the project's workbooks use {_json(value)} as {names[c]}, so it may not be "
                        f"recognised. They use: {listed}."
                    ] = None
            strange = [
                (c, d) for c, d in itertools.combinations(known, 2)
                if (row[c].written or row[d].written) and row[c].value in known[c] and row[d].value in known[d]
                and (title, frozenset(((names[c], row[c].value), (names[d], row[d].value)))) not in words.together
                and frozenset(((c, row[c].value), (d, row[d].value))) not in own_pairs
                and "?" not in (row[c].value, row[d].value)
                and not (_plain(row[c].value) in said and _plain(row[d].value) in said)
            ]
            if strange:
                pairs = "; ".join(f"{names[c]} {_json(row[c].value)} with {names[d]} {_json(row[d].value)}" for c, d in strange[:4])
                apart[
                    f"`{title}`: a row has values that no row of the project's workbooks has together, so they may not be valid: "
                    f"{pairs}. Take such values from one existing row."
                ] = None
        found += [*unknown, *apart]
    return found


def from_template(template: Template, spec_text: str, request: str = "", words: Vocabulary | None = None) -> Rendered:
    """A copy of `template` with the model's changes, checked against the `request` and the
    `words` that other workbooks of its kind use."""
    if spec_text.strip() in ("{}", "[]", '{"sheets": []}', '{"sheets":[]}'):
        raise Unchanged(f"The model didn't change anything in {template.name}.")
    specs = _sheets(spec_text)
    book = _load(template)
    sheets = [_read(ws) for ws in book.worksheets]
    by_name = {sheet.title.lower(): sheet for sheet in sheets}
    before = _sizes(sheets)
    editors = {sheet.title: _Editor(sheet) for sheet in sheets}
    used = set(by_name)
    problems: list[str] = []
    remarks: list[str] = []
    changed: list[str] = []
    failed: list[str] = []
    for n, spec in enumerate(specs, 1):
        for key in [key for key in spec if key.lower() == "changes"]:  # gathered under one name
            for inner in spec[key] if isinstance(spec[key], list) else [spec[key]]:
                spec = {**spec, **inner} if isinstance(inner, dict) else spec
            spec.pop(key)
        name = str(spec.get("name") or "")
        sheet = by_name.get(name.lower())
        if sheet is None:
            if not spec.get("columns"):
                known = ", ".join(s.title for s in sheets)
                raise WriteError(f"{template.name} has no sheet {name!r}. Its sheets are: {known}.")
            ws = book.create_sheet(_sheet_name(name, n, used))
            problems += filter(None, [_fill(ws, spec["columns"], _rows(spec.get("rows")))])
            remarks.append(f"Added a sheet, `{ws.title}`, that {template.name} doesn't have.")
            changed.append(ws.title)
        elif set(spec) - {"name"}:
            try:
                editors[sheet.title].apply(spec)
            except WriteError as exc:  # the other sheets' changes may be fine
                failed.append(str(exc))
                again = by_name[name.lower()] = _read(sheet.ws)
                sheets[sheets.index(sheet)] = again
                editors[sheet.title] = _Editor(again)
    if not changed and not any(editor.touched for editor in editors.values()):
        if failed:
            raise WriteError(" ".join(failed))
        raise Unchanged(f"The model didn't change anything in {template.name}.")
    problems += [f"{why} So `{template.name}` was followed there instead." for why in failed]
    words = words or Vocabulary()
    for editor in editors.values():
        _use_known_spelling(editor, words)
    in_line = _keep_settings(editors, words) + _keep_maps(editors) + _keep_in_line(editors, before)
    kept, unmatched = _keep_looked_up(editors)
    in_line += kept
    problems += unmatched
    grids = {title for title, editor in editors.items() if {link.grid.first for link in editor.links} - editor.followers}
    for title, editor in editors.items():
        if editor.touched:
            problems += editor.broken_links() + editor.gaps() + editor.left_out(request) + _made_up(editor, words, request)
            problems += [] if title in grids else editor.by_number
            remarks += editor.new_rows()
            editor.write()
            changed.append(title)
        problems += editor.problems
        remarks += editor.remarks
    remarks += in_line
    problems += _left_behind(sheets, before, _map_sizes(editors)) + _miscounted(editors, before)
    data = _saved(book)
    if _drawn(data) < _drawn(template.source):
        remarks.append(f"{template.name} has pictures or charts that couldn't be copied, so this file is without them.")
    description = f"{len(changed)} of {_plural(len(book.sheetnames), 'sheet')} changed ({', '.join(changed)})"
    if isinstance(template.source, Path):  # otherwise it's a new version of the same file
        description = f"copy of {template.name}, {description}"
    preview = [_preview(book[title], editors.get(title)) for title in changed]
    return Rendered(data, description, problems, remarks, preview)


def _drawn(workbook: Path | bytes) -> int:
    """How many pictures and charts a workbook holds. openpyxl can leave them out of a copy."""
    with zipfile.ZipFile(io.BytesIO(workbook) if isinstance(workbook, bytes) else workbook) as parts:
        return sum(name.startswith(("xl/media/", "xl/charts/chart")) for name in parts.namelist())


def _preview(ws, editor: _Editor | None = None) -> dict[str, Any]:
    """A sheet's first rows and columns as text, for showing in the app, always including the
    columns where the model changed something. `changed` holds the (row, column) of each cell it
    wrote, as places in `rows`."""
    sheet = _read(ws)
    top = max(sheet.header, 1)
    written = {
        (top + 1 + r, table.first + c) for table in (editor.sheet.tables if editor is not None else [])
        for r, row in enumerate(table.rows) for c, cell in enumerate(row) if cell.written and cell.value is not None
    }
    shown = range(top + 1, min(ws.max_row, top + PREVIEW_ROWS) + 1)
    columns = list(range(1, sheet.width + 1))
    if len(columns) > PREVIEW_COLUMNS:
        elsewhere = sorted({c for r, c in written if r in shown and c > PREVIEW_COLUMNS})
        elsewhere = elsewhere if len(elsewhere) <= 3 else []  # more than that is a whole new row
        columns = columns[: PREVIEW_COLUMNS - len(elsewhere)] + elsewhere

    def text(row: int, column: int) -> str:
        value = ws.cell(row=row, column=column).value
        return "" if value is None else str(_shown(value))

    return {
        "sheet": ws.title,
        "header": [text(top, c) for c in columns],
        "rows": [[text(r, c) for c in columns] for r in shown],
        "changed": [[i, j] for i, r in enumerate(shown) for j, c in enumerate(columns) if (r, c) in written],
        "total_rows": max((len(t.rows) for t in sheet.tables), default=0),
        "total_columns": sheet.width,
    }
