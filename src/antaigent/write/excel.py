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

What the model writes is stored as values only: text that looks like a formula stays text,
so a generated workbook can't run anything the template didn't.
"""

from __future__ import annotations

import copy
import datetime as dt
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .formats import EXCEL_VALUES, Rendered, WriteError, fenced

TEMPLATE_EXTENSIONS = (".xlsx", ".xlsm")
SHOWN_ROWS = 5  # rows of each template sheet shown to the model, at most
TEMPLATE_CHARS = 12_000  # the most room the template's listing takes in the prompt
SHOWN_CHARS = 80  # longer cells are shown cut short, ending in CUT
CUT = "…"
COUNTED_VALUES = 15  # up to this many different values in a column are listed with counts
LISTED_VALUES = 60  # and up to this many without, if they fit in LISTED_CHARS
LISTED_CHARS = 400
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

    def numbering(self) -> dict[int, int]:
        """The columns (counted from 0 in this table) that number its rows, and where each
        starts: 0, 1, 2... or 1, 2, 3..."""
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
                if beside is not grid and all(type(v) is int for v in pointing) and pointing <= link.keys():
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
            tables.append(_Table(start + 1, c, rows))
            start = None
    return _Sheet(ws, top + 1, width, headers, tables)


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
        lines += [_json([_shown(cell.value) for cell in row]) for row in table.rows[:shown]]
        if len(table.rows) > shown:
            lines.append(f"... and {_plural(len(table.rows) - shown, 'more row')}")
        numbered = table.numbering()
        if numbered:
            columns = ", ".join(str(sheet.headers[table.first - 1 + c] or f"column {_letter(table.first + c)}") for c in numbered)
            lines.append(f"only numbering the rows, and kept in order for you: {columns}")
        link = links.get(table.first)
        if link is not None:
            key = _json(sheet.name_of(link.beside.first + link.key))
            points = ", ".join(str(v) for v in sorted(link.pointing())[:LISTED_VALUES])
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
    return [t for t in sheet.tables if len(t.rows) == size], rows, {(t.first, c) for t, c, *_ in found}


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
            for table in sheet.tables:
                table.rows, self.kept[table.first] = [], None
            self._add(_in_order(sheet, spec["rows"]))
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
                    self.keep(table, sorted(rows))
                moved = True
            if isinstance(spec.get("first"), int) and not isinstance(spec["first"], bool):
                for table in sheet.tables:
                    self.keep(table, list(range(min(max(spec["first"], 0), len(table.rows)))))
                moved = True
            for change in spec.get("set") or []:
                self._set(change)
            if spec.get("add_rows"):
                self._add(_in_order(sheet, spec["add_rows"]))
                moved = True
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

    def _add(self, rows: list[list]) -> None:
        """Add each table's part of the rows after its own last row."""
        sheet = self.sheet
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
            if len(original) < 3 or table.first in self.followers:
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
            pointing, columns = link.pointing(), _span(link.grid)
            unused = {row[link.key].value for row in link.beside.rows if row[link.key].written} - pointing
            if unused:
                found.append(
                    f"`{self.sheet.title}`: the new row with {key} {_json(min(unused, key=str))} has no effect, because the "
                    f"numbers in columns {columns}, which say which rows apply, are only: {', '.join(map(str, sorted(pointing)))}."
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


def _sizes(sheets: list[_Sheet]) -> dict[tuple[str, int], tuple[int, bool]]:
    return {(s.title, t.first): (len(t.rows), bool(t.numbering())) for s in sheets for t in s.tables}


def _keep_in_line(editors: dict[str, _Editor], before: dict[tuple[str, int], tuple[int, bool]]) -> list[str]:
    """Where a numbered table lost or gained rows, do the same to every table on another sheet
    that had a numbered row for each, and update settings that counted them. Anything the
    model changed itself is left as it is. Returns what was done."""
    changes: dict[int, tuple[str, list[int], int]] = {}
    unclear: set[int] = set()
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
            if len(sheet.tables) != 1 or sheet.width > 3:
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


def _left_behind(sheets: list[_Sheet], before: dict[tuple[str, int], tuple[int, bool]]) -> list[str]:
    """Places that still hold the number of rows a table had before it got longer or shorter:
    a setting with that number, or another table with that many numbered rows."""
    now = _sizes(sheets)
    changes: dict[int, tuple[str, int]] = {}
    counted = {size for size, numbered in before.values() if numbered}  # the likelier ones to be counted
    for key, (size, numbered) in before.items():
        if now[key][0] != size and (size >= 3 if numbered else size >= 5 and size not in counted):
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


def from_template(template: Template, spec_text: str, request: str = "") -> Rendered:
    """A copy of `template` with the model's changes, checked against the `request`."""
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
        raise WriteError(" ".join(failed) or f"The model didn't change anything in {template.name}.")
    problems += [f"{why} So `{template.name}` was followed there instead." for why in failed]
    in_line = _keep_in_line(editors, before)
    kept, unmatched = _keep_looked_up(editors)
    in_line += kept
    problems += unmatched
    grids = {title for title, editor in editors.items() if {link.grid.first for link in editor.links} - editor.followers}
    for title, editor in editors.items():
        if editor.touched:
            problems += editor.broken_links() + editor.gaps() + editor.left_out(request)
            problems += [] if title in grids else editor.by_number
            remarks += editor.new_rows()
            editor.write()
            changed.append(title)
        problems += editor.problems
        remarks += editor.remarks
    remarks += in_line
    problems += _left_behind(sheets, before) + _miscounted(editors, before)
    description = f"{len(changed)} of {_plural(len(book.sheetnames), 'sheet')} changed ({', '.join(changed)})"
    if isinstance(template.source, Path):  # otherwise it's a new version of the same file
        description = f"copy of {template.name}, {description}"
    preview = [_preview(book[title], editors.get(title)) for title in changed]
    return Rendered(_saved(book), description, problems, remarks, preview)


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
