"""Making new files from what was learned: formats, copying workbooks, planning, the model's
description and reply, saving, and `antai write` end to end with a stand-in model."""

import io
import json
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from antaigent.cli import app
from antaigent.index.indexer import learn
from antaigent.index.store import Store
from antaigent.projects import Registry, index_path
from antaigent.write import excel
from antaigent.write.draft import Draft, open_saved, parse_reply, partial_file, prepare, produce, save
from antaigent.write.formats import EXCEL, NOTEBOOK, WriteError, file_format, notebook_cells, read_notebook, render
from antaigent.write.plan import Plan, plan_reply, plan_target, similar_workbooks, typical_workbook

from .conftest import FakeEmbedder

runner = CliRunner()


# --- Formats ---------------------------------------------------------------------------


def test_the_extension_sets_the_format():
    assert file_format(Path("run.py")).name == "Python script"
    assert file_format(Path("run.py")).language == "python"
    assert file_format(Path("a.ipynb")) is NOTEBOOK
    assert file_format(Path("inputs.XLSX")) is EXCEL
    assert "header row" in file_format(Path("sites.csv")).instructions
    assert file_format(Path("Makefile")).kind == "text"
    for binary in ("report.docx", "chart.png", "data.parquet", "old.xls"):
        with pytest.raises(WriteError, match="can't write"):
            file_format(Path(binary))


def test_text_files_are_checked_without_running_them():
    ok = render(file_format(Path("a.py")), "def f():\n    return 1")
    assert ok.data == b"def f():\n    return 1\n" and ok.description == "2 lines" and ok.problems == []
    assert "line 1" in render(file_format(Path("a.py")), "def f(:\n").problems[0]
    assert "Not valid JSON" in render(file_format(Path("a.json")), '{"a": 1,}').problems[0]
    assert "1 row(s)" in render(file_format(Path("a.csv")), "site,age\nA,10\nB,20,extra\n").problems[0]


def test_a_notebook_is_made_from_a_percent_format_script():
    script = (
        "# %% [markdown]\n# # Run scenario 10\n#\n# Uses the sample curves.\n\n"
        "# %%\nimport pandas as pd\n%matplotlib inline\n\n"
        "# %%\ncurves = pd.read_csv('curves.csv')\n"
        "# %%\nbroken = (\n"
    )
    assert [kind for kind, _ in notebook_cells(script)] == ["markdown", "code", "code", "code"]
    rendered = render(NOTEBOOK, script)
    notebook = json.loads(rendered.data)
    assert notebook["nbformat"] == 4 and notebook["metadata"]["kernelspec"]["name"] == "python3"
    first, second = notebook["cells"][:2]
    assert "".join(first["source"]) == "# Run scenario 10\n\nUses the sample curves."
    assert first["cell_type"] == "markdown" and "outputs" not in first
    assert second["cell_type"] == "code" and second["outputs"] == [] and second["execution_count"] is None
    assert rendered.description == "4 cells"
    # %magics aren't Python but aren't errors; the unclosed bracket in cell 4 is.
    assert len(rendered.problems) == 1 and rendered.problems[0].startswith("Cell 4")
    with pytest.raises(WriteError, match="no cells"):
        render(NOTEBOOK, "\n\n")


def test_a_script_is_not_taken_for_a_notebook():
    """A notebook was once replaced by a script that made a workbook, as one long cell."""
    assert "one long script, not a notebook" in render(NOTEBOOK, "import pandas\n\nprint(1)\n").problems[0]


def test_a_notebook_can_be_read_back_as_a_script():
    script = "# %% [markdown]\n# # Title\n#\n# Some text.\n\n# %%\nx = 1\n\nprint(x)"
    notebook = json.loads(render(NOTEBOOK, script).data)
    assert read_notebook(json.dumps(notebook).encode()) == (script, [])
    notebook["cells"][1]["outputs"] = [{"output_type": "stream", "text": "1"},
                                       {"output_type": "error", "ename": "KeyError", "evalue": "'age'", "traceback": []}]
    assert read_notebook(json.dumps(notebook).encode())[1] == ["Cell 2 failed with KeyError: 'age'"]
    for bad in (b"", b"[]", b"{}", b'{"cells": [1]}', b"\xff\xfe"):
        with pytest.raises(WriteError, match="isn't a valid notebook"):
            read_notebook(bad)


def test_a_workbook_is_made_from_a_json_description():
    from openpyxl import load_workbook

    spec = {
        "sheets": [
            {"name": "Sites: 2024", "columns": ["Site", "Age", "Planted", "Notes"],
             "rows": [["A", 10, "2024-05-01", None], ["B", 20.5, "2024-06-15", "=HYPERLINK(\"http://x\")"], ["C"]]},
            {"name": "Sites: 2024", "columns": ["Key"], "rows": [["v"]]},
        ]
    }
    rendered = render(EXCEL, json.dumps(spec))
    assert rendered.description == "2 sheets, 4 rows"
    assert rendered.problems == ["Sheet 'Sites_ 2024': 1 row(s) don't have one value per column."]
    book = load_workbook(io.BytesIO(rendered.data))
    assert book.sheetnames == ["Sites_ 2024", "Sites_ 2024 (2)"]
    sheet = book["Sites_ 2024"]
    assert [c.value for c in sheet[1]] == ["Site", "Age", "Planted", "Notes"]
    assert sheet["A1"].font.bold and sheet.freeze_panes == "A2"
    assert sheet["B3"].value == 20.5 and sheet["C2"].value.year == 2024 and sheet["C2"].is_date
    assert sheet["D3"].value == '=HYPERLINK("http://x")'
    # Values only: nothing in the file is a formula Excel would run.
    with zipfile.ZipFile(io.BytesIO(rendered.data)) as archive:
        assert not any("<f>" in archive.read(n).decode() for n in archive.namelist() if n.startswith("xl/worksheets/"))

    with pytest.raises(WriteError, match="isn't valid JSON"):
        render(EXCEL, "{sheets: []}")
    with pytest.raises(WriteError, match="no sheets"):
        render(EXCEL, '{"sheets": []}')


def test_the_workbook_instructions_have_no_example_to_copy():
    # Given an example workbook, a model once handed the example back instead of the file asked for.
    assert "SHEET NAME" in EXCEL.instructions and "COLUMN NAMES" in EXCEL.instructions
    assert not any(example in EXCEL.instructions for example in ('"Sheet1"', '"Site"', "10]"))


def make_template(path: Path) -> None:
    """A workbook like a simulation's input: settings, a sheet with a grid beside a table of
    stands, a sheet with a numbered row for each of those beside a short list of events, which
    says which event each row gets, and a table of curves."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    book = Workbook()
    settings = book.active
    settings.title = "settings"
    for row in (["name", "value"], ["start", 2025], ["nrows", 12], ["months", 12], ["projection", LONG]):
        settings.append(row)
    stands = book.create_sheet("stands")
    stands.append([None, 0, None, "index", "classifiers.StandID", "classifiers.Region", "age", "area"])
    for i in range(12):
        stands.append([i, i, None, i, f"S{i + 1}", "North" if i < 8 else "South", 190, 1.5])
    for row in stands.iter_rows(min_row=2):
        row[7].number_format = "0.00"
    stands["E1"].font = Font(bold=True)
    events = book.create_sheet("events")
    events.append([None, 0, None, "index", "type", "year"])
    for i in range(12):
        events.append([i, int(i == 11), None, *([i, "Fire", 2030 + i] if i < 2 else [None, None, None])])
    curves = book.create_sheet("curves")
    curves.append(["StandID", 0, 10, 20])
    for i in range(12):
        curves.append([f"S{i + 1}", 0, i + 0.5, i + 12.25])
    book.save(path)


LONG = "PROJCS[" + "x" * 200 + "]"


def changed(template: excel.Template, *sheets: dict):
    """The copy of `template` with these changes: (the rendered file, its workbook)."""
    from openpyxl import load_workbook

    rendered = excel.from_template(template, json.dumps({"sheets": list(sheets)}))
    return rendered, load_workbook(io.BytesIO(rendered.data))


def rows(sheet) -> list[list]:
    return [list(row) for row in sheet.iter_rows(min_row=2, values_only=True)]


@pytest.fixture
def template(tmp_path):
    path = tmp_path / "input.xlsx"
    make_template(path)
    return excel.Template("input.xlsx", path)


def test_the_model_is_shown_what_it_needs_to_choose_rows(template):
    listing = excel.describe(template)
    assert 'Sheet "events": 2 separate tables side by side\nTable in columns A-B: 12 rows' in listing
    # The events on their own: beside the grid they'd seem to have empty rows to fill in.
    assert 'columns: {"D": "index", "E": "type", "F": "year"}\n[0, "Fire", 2030]\n[1, "Fire", 2031]\n' in listing
    # Columns A and B of the stands only number them: nothing to choose or change there.
    assert 'Sheet "stands": 12 rows below the header\ncolumns: {"D": "index"' in listing
    assert '"F": "classifiers.Region"' in listing and "only numbering the rows, and kept in order for you: index" in listing
    assert '[0, "S1", "North", 190, 1.5]' in listing and "... and 7 more rows" in listing
    assert '"S12"' in listing  # further down than the rows shown
    assert 'values in "classifiers.Region": "North" (8), "South" (4)' in listing
    assert 'These numbers point to "index" in columns D-F' in listing and "They use: 0, 1. " in listing
    assert LONG not in listing and excel.CUT in listing
    assert len(excel.describe(template, max_chars=900)) <= 900
    # Shapes are given with placeholders: a model can hand an example back as its answer.
    assert "South" not in excel.template_instructions(template)


def test_leaving_rows_out_keeps_the_workbook_in_line(template):
    rendered, book = changed(
        template, {"name": "Stands", "keep": {"Region": ["south"]}}, {"name": "curves", "keep": {"StandID": ["S9", "S10", "S11", "S12"]}}
    )
    stands = book["stands"]
    # The very rows of the original, numbered from the top again, with their formatting.
    assert rows(stands) == [[i, i, None, i, f"S{9 + i}", "South", 190, 1.5] for i in range(4)]
    assert [c.value for c in stands[1]] == [None, 0, None, "index", "classifiers.StandID", "classifiers.Region", "age", "area"]
    assert stands["E1"].font.bold and stands["H2"].number_format == "0.00"
    assert rows(book["curves"])[0] == ["S9", 0, 8.5, 20.25]
    # `events` had a numbered row for each stand, so it loses the same ones; the list of events
    # beside them isn't part of that. `nrows` counted them; `months` only happened to be 12.
    assert rows(book["events"]) == [
        [0, 0, None, 0, "Fire", 2030], [1, 0, None, 1, "Fire", 2031], [2, 0, None, None, None, None], [3, 1, None, None, None, None],
    ]
    assert rows(book["settings"])[:3] == [["start", 2025], ["nrows", 4], ["months", 12]]
    assert any("nrows" in r and "from 12 to 4" in r for r in rendered.remarks)
    assert any("`events` (columns A-B)" in r and "left the same rows out" in r for r in rendered.remarks)
    assert len(rendered.problems) == 1 and "months" in rendered.problems[0]  # left for a person to judge
    assert "4 of 4 sheets changed" in rendered.description
    sheet = next(s for s in rendered.preview if s["sheet"] == "stands")
    assert sheet["total_rows"] == 4 and sheet["rows"][0][4] == "S9" and sheet["changed"] == []
    counts = next(s for s in rendered.preview if s["sheet"] == "settings")
    assert counts["rows"][1] == ["nrows", "4"] and counts["changed"] == [[1, 1]]


def test_rows_that_others_are_looked_up_in_are_kept(template):
    # Each stand has its curve. The model left out too many: those of S10 to S12 are needed.
    rendered, book = changed(
        template, {"name": "stands", "keep": {"Region": ["South"]}, "set": [{"column": "age", "value": 5}]},
        {"name": "curves", "keep": {"StandID": ["S1", "S9"]}},
    )
    assert [row[0] for row in rows(book["curves"])] == ["S1", "S9", "S10", "S11", "S12"]
    assert rows(book["curves"])[2] == ["S10", 0, 9.5, 21.25]
    assert any("Kept 3 more rows of `curves`" in r and "(by StandID)" in r for r in rendered.remarks)
    # The other way round nothing is put back: curves without a stand do no harm.
    _, book = changed(template, {"name": "stands", "keep": {"Region": ["South"]}})
    assert len(rows(book["stands"])) == 4 and len(rows(book["curves"])) == 12


def test_choosing_rows_by_their_number_is_questioned(template):
    # It sees only the first rows, so "the planted ones are 3 and 4" is a guess.
    by_number, book = changed(template, {"name": "stands", "keep": {"A": [0, 1], "index": [0, 1]}})
    assert len(rows(book["stands"])) == 2
    assert "chosen by their number" in by_number.problems[0] and 'Region: "North" (8), "South" (4)' in by_number.problems[0]
    # With something the rows hold as well, the numbers are ignored.
    both, book = changed(template, {"name": "stands", "keep": {"Region": ["South"], "A": [0, 1]}})
    assert len(rows(book["stands"])) == 4 and not any("by their number" in p for p in both.problems)
    # One set of conditions for each table, as a list, means the same.
    _, book = changed(template, {"name": "stands", "keep": [{"Region": ["North"]}, {"StandID": ["S1", "S9"]}]})
    assert [row[4] for row in rows(book["stands"])] == ["S1"]


def test_a_new_row_is_followed_through_the_workbook(template):
    rendered, book = changed(template, {"name": "stands", "add_rows": [{"StandID": "S13", "Region": "South", "age": 5}]})
    assert rows(book["stands"])[12] == [12, 12, None, 12, "S13", "South", 5, None]  # numbered, in step
    assert rows(book["events"])[12][:2] == [12, 1] and rows(book["settings"])[1] == ["nrows", 13]
    assert any("added 1 row to it like its last one" in r for r in rendered.remarks)


def test_the_result_is_checked_against_the_requests_own_words(template):
    request = "an input for just the south"
    assert 'the workbook holds: "South" in classifiers.Region of stands (4 rows).' in excel.describe(template, request)
    assert "Words of the request" not in excel.describe(template, "an input for Quebec")

    def problems(request: str, *sheets: dict) -> list[str]:
        return excel.from_template(template, json.dumps({"sheets": list(sheets)}), request).problems

    some = {"name": "stands", "keep": {"StandID": ["S9", "S10"]}}
    found = [p for p in problems(request, some) if "were left out" in p]
    assert len(found) == 1 and '2 of the 4 rows with classifiers.Region "South"' in found[0]
    # All of them, or none ("without the south"), is what was asked for. So is fewer, for another reason.
    for keep in ({"Region": ["South"]}, {"Region": ["North"]}):
        assert not any("were left out" in p for p in problems(request, {"name": "stands", "keep": keep}))
    assert not any("were left out" in p for p in problems("stand S9 in the south", {"name": "stands", "keep": {"StandID": ["S9"]}}))


def test_a_new_row_that_cant_be_looked_up_is_pointed_out(template):
    stand = {"name": "stands", "add_rows": [{"StandID": "S13", "Region": "South", "age": 5, "area": 1}]}
    alone, _ = changed(template, stand)
    assert any("has no match in `curves`" in p and "StandID: S13" in p for p in alone.problems)
    with_curve, _ = changed(template, stand, {"name": "curves", "add_rows": [{"StandID": "S13", "0": 0, "10": 1, "20": 2}]})
    assert not any("no match" in p for p in with_curve.problems)
    again = {"name": "stands", "add_rows": [{"StandID": "S12", "Region": "South", "age": 5, "area": 1}]}
    assert not any("no match" in p for p in changed(template, again)[0].problems)  # it has S12's curve


def test_a_new_row_that_leaves_gaps_is_pointed_out(template):
    rendered, _ = changed(template, {"name": "curves", "add_rows": [{"StandID": "S13", "0": 0}]})
    assert any("new row of `curves` leaves 10, 20 empty" in p for p in rendered.problems)
    full, _ = changed(template, {"name": "curves", "add_rows": [{"StandID": "S13", "0": 0, "10": 1, "20": 2}]})
    assert full.problems == []


def test_a_grid_follows_the_rows_it_belongs_to_whatever_the_model_says(template):
    rendered, book = changed(
        template, {"name": "stands", "keep": {"Region": ["South"]}}, {"name": "events", "keep": {"A": [0, 1, 2, 3]}}
    )
    assert [row[:2] for row in rows(book["events"])] == [[0, 0], [1, 0], [2, 0], [3, 1]]  # the last one's event is 1
    assert not any("by their number" in p for p in rendered.problems)


def test_what_changed_can_be_seen(tmp_path):
    """Far to the right, or on a row far down, where the first rows and columns don't reach."""
    from openpyxl import Workbook

    book = Workbook()
    book.active.append([f"c{i}" for i in range(20)])
    for r in range(30):
        book.active.append([f"r{r}", *range(1, 20)])
    book.save(tmp_path / "wide.xlsx")
    wide = excel.Template("wide.xlsx", tmp_path / "wide.xlsx")
    rendered, _ = changed(wide, {"name": "Sheet", "set": [{"where": {"c0": ["r1"]}, "column": "c18", "value": 40}]})
    (sheet,) = rendered.preview
    assert sheet["header"] == ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c18"]
    assert sheet["rows"][1][-1] == "40" and sheet["changed"] == [[1, 7]] and sheet["total_columns"] == 20
    added, _ = changed(wide, {"name": "Sheet", "add_rows": [{"c0": "new", "c18": 190}]})
    assert "New row in `Sheet`: c0 new, c18 190." in added.remarks
    both, _ = changed(wide, {"name": "Sheet", "set": [{"column": "c18", "value": 40}], "add_rows": [{f"c{i}": 1 for i in range(20)}]})
    assert both.preview[0]["header"][-1] == "c18"  # the new row, out of sight, doesn't crowd it out


def test_rows_the_model_settled_itself_are_left_alone(template):
    def count(value: int) -> dict:
        return {"name": "settings", "set": [{"where": {"name": ["nrows"]}, "column": "value", "value": value}]}

    rendered, book = changed(template, {"name": "stands", "first": 3}, count(99))
    assert rows(book["settings"])[1] == ["nrows", 99] and len(rows(book["stands"])) == 3
    # ... but pointed out when it's wrong.
    assert any("nrows was changed to 99, but `stands`, whose rows it counts, has 3" in p for p in rendered.problems)
    assert any("nrows was changed to 5" in p and "has 12" in p for p in changed(template, count(5))[0].problems)
    right, _ = changed(template, {"name": "stands", "first": 3}, count(3))
    assert not any("nrows" in p for p in right.problems)


def test_cells_and_rows_can_be_changed_and_added(template):
    rendered, book = changed(
        template,
        {"name": "stands", "keep": {"age": {"min": 100}, "Region": "North"}, "set": [
            {"column": "age", "value": 40}, {"where": {"StandID": ["S2"]}, "column": "area", "value": "=1+1"}]},
        {"name": "events", "changes": {"add_rows": [{"C": None, "index": 1, "type": "Harvest", "year": 2050}]}},
        {"name": "settings", "set": [{"where": {"name": "start"}, "column": "B", "value": 2030}]},
        {"name": "extra", "columns": ["note"], "rows": [["made by AntAIgent"]]},
    )
    stands = rows(book["stands"])
    assert len(stands) == 8 and {row[6] for row in stands} == {40}
    assert stands[1][7] == "=1+1" and book["stands"]["H3"].data_type == "s"  # text, not a formula
    # The event goes after the last event, not below the longer grid beside the events.
    assert rows(book["events"])[2] == [2, 0, None, 1, "Harvest", 2050] and len(rows(book["events"])) == 8
    settings = rows(book["settings"])
    assert settings[0] == ["start", 2030] and settings[3] == ["projection", LONG]
    assert rows(book["extra"]) == [["made by AntAIgent"]] and any("extra" in r for r in rendered.remarks)


def test_rows_that_would_have_no_effect_are_pointed_out(template):
    # The grid says which events apply, by their index. Nothing in it says 2.
    unused, _ = changed(template, {"name": "events", "add_rows": [{"index": 2, "type": "Fire", "year": 2040}]})
    assert len(unused.problems) == 1 and "index 2 has no effect" in unused.problems[0] and "are only: 0, 1" in unused.problems[0]
    used, _ = changed(template, {"name": "events", "add_rows": [{"index": 0, "type": "Fire", "year": 2040}]})
    assert used.problems == []
    gone, _ = changed(template, {"name": "events", "keep": {"year": [2031]}})
    assert any("still point to index 0" in p for p in gone.problems)


def test_adding_to_a_numbered_table_by_mistake_is_explained(template):
    rendered, _ = changed(template, {"name": "events", "add_rows": [[12, 0, None, 0, "Fire", 2040]]})
    assert any("`stands` still has 12 numbered rows" in p and "name only that table's columns" in p for p in rendered.problems)


def test_one_bad_change_does_not_sink_the_rest(template):
    rendered, book = changed(
        template, {"name": "stands", "keep": {"Region": ["South"]}},
        {"name": "events", "set": [{"where": {"type": ["Fire"]}, "column": "year", "value": 1}, {"column": "index", "value": 8}]},
    )
    # Nothing in the grid says 8, so no row would get these events. The sheet stays as it was,
    # apart from following the stands.
    assert len(rows(book["stands"])) == 4 and len(rows(book["events"])) == 4
    assert [row[3:] for row in rows(book["events"])[:2]] == [[0, "Fire", 2030], [1, "Fire", 2031]]
    assert any("index can't be 8" in p and "was followed there instead" in p for p in rendered.problems)


def test_a_change_builds_on_the_workbook_as_it_is_now(template):
    south, _ = changed(template, {"name": "stands", "keep": {"Region": ["South"]}})
    assert south.description.startswith("copy of input.xlsx, 3 of 4 sheets changed")
    latest = excel.Template("south.xlsx", south.data)
    assert "4 rows" in excel.describe(latest) and "North" not in excel.describe(latest)
    later, book = changed(latest, {"name": "settings", "set": [{"where": {"name": "start"}, "column": "value", "value": 2030}]})
    assert len(rows(book["stands"])) == 4 and rows(book["settings"])[:2] == [["start", 2030], ["nrows", 4]]
    assert later.description == "1 of 4 sheets changed (settings)"


def test_rows_can_be_replaced_and_cut_short_values_come_back_whole(template):
    shown = LONG[: excel.SHOWN_CHARS - 1] + excel.CUT
    assert shown in excel.describe(template)
    _, book = changed(template, {"name": "settings", "rows": [["start", 2030], ["projection", shown]]})
    assert rows(book["settings"]) == [["start", 2030], ["projection", LONG]]


@pytest.mark.parametrize("sheet, message", [
    ({"name": "stands", "keep": {"province": ["South"]}}, "no column 'province'.*classifiers.Region"),
    ({"name": "stands", "keep": {"Region": ["West"]}}, 'no row has ."West".*"North" .8., "South" .4.'),
    ({"name": "events", "keep": {"type": ["Fire"], "B": [0]}}, "separate tables"),
    ({"name": "stands", "set": [{"where": {"Region": [None]}, "column": "age", "value": 1}]}, 'no empty row to fill in.*"add_rows"'),
    ({"name": "ghost", "rows": [[1]]}, "no sheet 'ghost'.*settings, stands, events, curves"),
    ({"name": "stands"}, "didn't change anything"),
    ({"name": "stands", "filter": {"Region": "South"}}, "has filter, but a change is one of: keep, first, set"),
])
def test_changes_that_make_no_sense_are_refused_with_what_would(template, sheet, message):
    with pytest.raises(WriteError, match=message):
        changed(template, sheet)


# --- Reading the reply -----------------------------------------------------------------


def test_the_file_is_the_reply_s_first_code_block():
    body, notes = parse_reply("````python\nprint(1)\n````\n\nNotes:\n- Prints 1 (`src/a.py:1-2`).")
    assert body == "print(1)" and notes == "Notes:\n- Prints 1 (`src/a.py:1-2`)."
    # Code blocks inside the file, fenced with fewer backticks, don't end it.
    markdown = "````markdown\n# Setup\n\n```powershell\nantai setup\n```\n\nDone.\n````\nNotes: a README."
    assert parse_reply(markdown)[0] == "# Setup\n\n```powershell\nantai setup\n```\n\nDone."
    # Anything said before the block is kept with the notes.
    assert parse_reply("Here it is:\n```sql\nSELECT 1;\n```\n- note") == ("SELECT 1;", "Here it is:\n\n- note")


def test_a_reply_without_a_whole_file_is_refused():
    with pytest.raises(WriteError, match="It said:\n\nThe excerpts don't show"):
        parse_reply("The excerpts don't show which columns the inputs need.")
    with pytest.raises(WriteError, match="stopped before the end"):
        parse_reply("````python\nprint(1)\n")
    assert partial_file("````python\nimport os\nos.lis") == "import os\nos.lis"
    assert partial_file("Thinking about it") == ""


def test_saving_never_replaces_a_file_unless_asked(tmp_path):
    target = tmp_path / "new" / "folder" / "run.py"
    first, second = Draft("run.py", "x = 1", b"x = 1\n", "1 line"), Draft("run.py", "x = 2", b"x = 2\n", "1 line")
    save(first, target)
    with pytest.raises(WriteError, match="already exists"):
        save(second, target)
    assert target.read_bytes() == b"x = 1\n"
    save(second, target, overwrite=True)
    assert target.read_bytes() == b"x = 2\n"
    assert [p.name for p in target.parent.iterdir()] == ["run.py"]  # no partial file left behind
    with pytest.raises(WriteError, match="is a folder"):
        save(first, target.parent)


# --- A project and a stand-in model ----------------------------------------------------


def make_project(root: Path) -> None:
    (root / "inputs").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "inputs" / "sites.csv").write_text("site_id,species,age,planted\nS1,spruce,10,2014-05-01\nS2,pine,25,1999-06-10\n")
    (root / "model" / "growth.py").write_text(
        "import pandas as pd\n\n\ndef run_growth(sites: pd.DataFrame, years: int):\n    '''Grow each site.'''\n"
        "    return sites.assign(age=sites.age + years)\n"
    )
    (root / "README.md").write_text("# Forest model\n\nRun model.growth.run_growth on a sites table.\n")


class FakeModel:
    """Stands in for the model backend. `plan` is its reply when planning, `brief` the file's
    description, and `replies` what it writes, one for each time it's asked to write."""

    name = "fake"

    def __init__(self, *replies: str, plan: object = None, brief: str = "It prints the growth of each site.", reason: str = "stop"):
        self.replies, self.brief, self.reason = list(replies), brief, reason
        self.plans = plan if isinstance(plan, list) else [plan]
        self.planned, self.described, self.requests, self.efforts = [], [], [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def close(self):
        pass

    def chat(self, model, messages, *, think="", max_tokens=None):
        describing = "You describe a new file" in messages[0]["content"]
        (self.described if describing else self.requests).append(messages)
        self.efforts.append(think)
        reply = self.brief if describing else self.replies[min(len(self.requests), len(self.replies)) - 1]
        yield "thinking", "Planning the file."
        for i in range(0, len(reply), 7):
            yield "content", reply[i : i + 7]
        yield "done", {"prompt_eval_count": 900, "eval_count": 40, "eval_duration": 10**9,
                       "total_duration": 2 * 10**9, "done_reason": "stop" if describing else self.reason}

    def complete(self, model, messages, *, think="", max_tokens=None):
        self.planned.append(messages)
        plan = self.plans[min(len(self.planned), len(self.plans)) - 1]
        return (plan if isinstance(plan, str) else json.dumps(plan)), {}


@pytest.fixture
def store(tmp_path, embedder):
    """The index of a small project with a workbook, inputs/model_input.xlsx."""
    make_project(tmp_path / "project")
    make_template(tmp_path / "project" / "inputs" / "model_input.xlsx")
    with Store(tmp_path / "index.db") as store:
        learn(tmp_path / "project", store, embedder)
        yield store


def fenced(text: str, language: str = "python", notes: str = "Notes:\n- Check the years.") -> str:
    return f"````{language}\n{text}\n````\n\n{notes}"


# --- Planning --------------------------------------------------------------------------


def test_a_message_gets_an_answer_or_a_file(store):
    route = {"action": "file", "name": "out/plot:curves.ipynb", "laid_out_like": None,
             "read": ["model/growth.py", "inputs/sites.csv", "made/up.py"]}
    model = FakeModel(plan=route)
    plan = plan_reply(model, "m", store, "a notebook that plots the curves")
    assert plan == Plan("plotcurves.ipynb", "", ("model/growth.py", "inputs/sites.csv"))  # a safe name, real files only
    assert "- inputs/model_input.xlsx" in model.planned[0][-1]["content"]
    for reply in ({"action": "answer"}, "I think you want a chart.", "", "[1]", {"action": "file", "name": "no_extension"}):
        assert plan_reply(FakeModel(plan=reply), "m", store, "how does growth work?") is None


def test_an_excel_file_follows_the_workbook_it_should_be_like(store):
    named = {"action": "file", "name": "new.xlsx", "laid_out_like": "model_input.xlsx", "read": []}
    yes, no = {"same_layout": True}, {"same_layout": False}
    assert plan_reply(FakeModel(plan=[named, yes]), "m", store, "a small input").copy == "inputs/model_input.xlsx"
    assert plan_reply(FakeModel(plan=[named, no]), "m", store, "a summary of the model input").copy == ""
    # Only an Excel file can be laid out like one, and only like a workbook.
    assert plan_reply(FakeModel(plan={**named, "name": "new.py"}), "m", store, "a script").copy == ""
    assert plan_reply(FakeModel(plan={**named, "laid_out_like": "inputs/sites.csv"}), "m", store, "a table").copy == ""

    # It chose none, but the message has every word of the workbook's name: it's asked once more.
    missed = {**named, "laid_out_like": None}
    again = FakeModel(plan=[missed, yes])
    assert plan_reply(again, "m", store, "a model input for the south").copy == "inputs/model_input.xlsx"
    assert plan_reply(FakeModel(plan=[missed, no]), "m", store, "what the model input holds, in excel").copy == ""
    unrelated = FakeModel(plan=missed)
    assert plan_reply(unrelated, "m", store, "a table of species").copy == "" and len(unrelated.planned) == 1


def test_a_follow_up_changes_the_chats_latest_file(store):
    current = Draft("south.xlsx", "{}", b"", "", copy="inputs/model_input.xlsx", read=["model/growth.py"])
    reply = {"action": "file", "name": "south.xlsx", "laid_out_like": None, "read": [], "change": True}
    model = FakeModel(plan=reply)
    plan = plan_reply(model, "m", store, "make it start in 2030", [("an input for the south", "Made it.")], [current])
    assert plan == Plan("south.xlsx", "inputs/model_input.xlsx", ("model/growth.py",), change=True)
    asked = model.planned[0][-1]["content"]
    assert "Files made in this chat, the latest first: south.xlsx (a copy of model_input.xlsx)" in asked and "an input for the south" in asked
    assert not plan_reply(FakeModel(plan=reply), "m", store, "make it start in 2030").change  # nothing to change
    # It stays the same file whatever the model calls it, unless another format is asked for.
    other = {**reply, "name": "simulate.ipynb"}
    assert plan_reply(FakeModel(plan=other), "m", store, "make it start in 2030", [], [current]).name == "south.xlsx"
    assert plan_reply(FakeModel(plan=other), "m", store, "now as a notebook", [], [current]).name == "simulate.ipynb"


def test_a_project_file_can_be_changed_from_any_chat(store):
    def planned(reply: dict, message: str, *checks: object, current: Draft | None = None):
        model = FakeModel(plan=[{"action": "file", "laid_out_like": None, "read": [], "change": None, **reply}, *checks])
        return plan_reply(model, "m", store, message, [], [current] if current is not None else []), model

    fix = {"name": "growth.py", "change": "model/growth.py", "read": ["model/growth.py", "inputs/sites.csv"]}
    same, other = {"same_file": True}, {"same_file": False}
    plan, model = planned(fix, "growth.py fails with KeyError: 'age'", same)
    assert plan == Plan("growth.py", "", ("inputs/sites.csv",), True, "model/growth.py")
    assert "The existing file: model/growth.py" in model.planned[1][-1]["content"]
    # Saving a change can replace the file, so when it's another file that is wanted, it's not a change.
    plan, _ = planned(fix, "a smaller version of growth.py", other)
    assert (plan.change, plan.file) == (False, "")
    # A new file named like one the project has may be meant as a change to it.
    assert planned({"name": "growth.py"}, "make growth.py faster", same)[0].file == "model/growth.py"
    workbook = {"name": "model_input.xlsx", "change": "model_input.xlsx", "laid_out_like": "inputs/model_input.xlsx"}
    assert planned(workbook, "set the start to 2030 in it", same)[0] == Plan("model_input.xlsx", change=True, file="inputs/model_input.xlsx")
    # Only a file the project has, by its whole name, and nothing more is asked.
    for unknown in ("rowth.py", "model/gone.py", "../growth", ""):
        plan, model = planned({"name": "new.py", "change": unknown}, "fix it")
        assert not plan.change and len(model.planned) == 1

    # The chat's own file comes first, by the name it was saved with.
    current = Draft("grow.py", "x", b"x", "", saved_to="C:/elsewhere/growth.py")
    plan, model = planned(fix, "it fails", current=current)
    assert plan == Plan("growth.py", "", ("model/growth.py", "inputs/sites.csv"), True) and len(model.planned) == 1
    assert "Files made in this chat, the latest first: growth.py" in model.planned[0][-1]["content"]
    renamed = {"name": "growth_fixed.py", "change": "growth.py"}
    assert planned(renamed, "the script fails", current=current)[0].name == "growth.py"
    # Its name is enough: models leave "change" empty, or put the file's new text there.
    for change in (None, "import pandas\nprint(1)\n"):
        plan, model = planned({"name": "growth.py", "change": change}, "it fails", current=current)
        assert plan.change and plan.file == "" and len(model.planned) == 1
    elsewhere = {"name": "growth.py", "change": "inputs/sites.csv"}
    assert planned(elsewhere, "fix the sites", same, current=current)[0].file == "inputs/sites.csv"


# --- Following the project's other files -------------------------------------------------


def make_input(path: Path, size: int = 4, stands: list | None = None, events: list | None = None, extra: str = "") -> None:
    """A workbook like the inputs of a spatial simulation: a map of 1 by `size` cells beside the
    stands, and another beside the events, that say which of them is in each cell."""
    from openpyxl import Workbook

    stands = stands or [("Pine", "Forest", "None"), ("Spruce", "Forest", "None"), ("Pine", "Field", "Clay")]
    events = events or [("Fire", 2100)]
    book = Workbook()
    book.active.title = "run_parameters"
    for row in (["parameter", "value"], ["start", 1990], ["end", 2200]):
        book.active.append(row)
    geo = book.create_sheet("geo")
    for row in (["name", "value"], ["nrows", 1], ["ncols", size], ["scale", 500]):
        geo.append(row)
    blank = [None] * (size + 1)
    for title, header, rows, cells in (
        ("inventory", ["species", "cover", "soil"], stands, [n % len(stands) for n in range(size)]),
        ("disturbance", ["type", "year"], events, [0] + [-1] * (size - 1)),
    ):
        sheet = book.create_sheet(title)
        sheet.append([None, *range(size), None, "index", *header])
        for n, row in enumerate(rows):
            sheet.append([*([0, *cells] if n == 0 else blank), None, n, *row])
    if extra:
        book.create_sheet(extra).append(["a", "b"])
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


@pytest.fixture
def runs(tmp_path, embedder):
    """A project with four inputs of a kind, another workbook, and a notebook for each input. One
    more input was made in a chat, with a layout of its own."""
    from openpyxl import Workbook

    root = tmp_path / "project"
    make_input(root / "runs" / "run1" / "run1_input.xlsx")
    make_input(root / "runs" / "run2" / "run2_input.xlsx", 10, events=[("Fire", 2100), ("Harvest", 2050)], extra="filters")
    make_input(root / "runs" / "run3" / "run3_input.xlsx", 6, [("Pine", "Forest", "None"), ("Spruce", "Field", "Clay"), ("Spruce", "Forest", "None")], [("Harvest", 2050)])
    make_input(root / "runs" / "run4" / "run4_input.xlsx", 5, events=[("Fire", 2030), ("Harvest", 2050)])
    book = Workbook()
    book.active.append(["species", "price"])
    book.active.append(["Pine", 10])
    book.save(root / "input.xlsx")
    for n in (1, 2, 3, 4):
        script = f"# %%\nfrom model import Runner\n\n# %%\nrunner = Runner('run{n}_input.xlsx')\nrunner.run()"
        (root / "runs" / f"run{n}" / f"run{n}_simulate.ipynb").write_bytes(render(NOTEBOOK, script).data)
    book = Workbook()
    book.active.title = "yield_curves"
    book.active.append(["Age_class", "Increment"])
    book.active.append([5, 5])
    (root / "fun").mkdir()
    book.save(root / "fun" / "fun_input.xlsx")
    with Store(tmp_path / "index.db") as store:
        learn(root, store, embedder)
        yield store


MADE = ("fun/fun_input.xlsx",)


def test_the_typical_workbook_is_the_plainest_of_the_usual_kind(runs):
    assert typical_workbook(runs, MADE) == ("runs/run1/run1_input.xlsx", ("run_parameters", "geo", "inventory", "disturbance"))
    assert len(similar_workbooks(runs, "runs/run1/run1_input.xlsx", MADE)) == 4
    assert similar_workbooks(runs, "input.xlsx", MADE) == ["input.xlsx"]


def test_a_new_input_follows_the_projects_own_and_never_one_made_in_a_chat(runs):
    """A file with a made-up layout was saved and learned, and then followed by every later one."""
    yes = {"same_layout": True}

    def copied(chosen: str | None, message: str, made=MADE) -> tuple[str, FakeModel]:
        model = FakeModel(plan=[{"action": "file", "name": "new_input.xlsx", "laid_out_like": chosen, "read": []}, yes])
        return plan_reply(model, "m", runs, message, made=made).copy, model

    # It chose the one it made, one that only has a likely name, or none at all.
    for chosen in ("fun/fun_input.xlsx", "input.xlsx", None):
        copy, model = copied(chosen, "an input file like the other ones, for a fun case")
        assert copy == "runs/run1/run1_input.xlsx"
    assert "with the sheets run_parameters, geo, inventory, disturbance" in model.planned[1][-1]["content"]
    listed, _, rest = model.planned[0][-1]["content"].partition("Made by the assistant in earlier chats")
    assert "fun_input.xlsx" not in listed and "- fun/fun_input.xlsx" in rest
    # A choice that the message singles out stands, and so does a made file that it names.
    assert copied("runs/run2/run2_input.xlsx", "an input like run 2")[0] == "runs/run2/run2_input.xlsx"
    assert copied("fun/fun_input.xlsx", "another one like fun_input")[0] == "fun/fun_input.xlsx"


def test_a_file_is_made_again_from_the_others_when_its_layout_is_wrong(runs, tmp_path, embedder):
    """Asked to follow the others, it changed the file it had made, however wrong that was."""
    wrong = Draft("fun_input.xlsx", "{}", (tmp_path / "project" / "fun" / "fun_input.xlsx").read_bytes(), "")
    message = "follow the exact same format as the other input files, this is all wrong"
    reply = {"action": "file", "name": "fun_input.xlsx", "laid_out_like": "input.xlsx", "read": [], "change": None}
    history = [("make an input for a fun case", "It has the sheet yield_curves.")]
    for change in (None, "fun_input.xlsx"):
        model = FakeModel(plan=[{**reply, "change": change}, {"follow_others": True}])
        plan = plan_reply(model, "m", runs, message, history, [wrong], MADE)
        assert plan == Plan("fun_input.xlsx", "runs/run1/run1_input.xlsx", redo=True)
    requests = ["a fire in a park", *(f"no, like the others {n}" for n in range(9))]
    work = prepared(runs, tmp_path, embedder, message, plan, files=[wrong], history=history, made=MADE, requests=requests)
    said = str(work.messages("It's new."))
    assert work.template.name == "run1_input.xlsx" and "make an input for a fun case" in said
    assert "yield_curves" not in said  # nothing of the wrong one is shown, or what was said about it
    # What it's for was said at the start, and a format isn't a whole file to copy.
    assert "- a fire in a park" in said and "no, like the others 8" in said and "others 3" not in said
    assert "the same sheets and columns, not the same values" in work.brief_messages()[0]["content"]

    # Nothing to change, twice: it's still a file to go on from, but says that nothing is new.
    draft = dict(make(FakeModel(fenced("{}", "json")), work))["draft"]
    assert draft.data == (tmp_path / "project" / "runs" / "run1" / "run1_input.xlsx").read_bytes()
    assert draft.copy == "runs/run1/run1_input.xlsx" and draft.problems == [
        "This is run1_input.xlsx itself, with nothing changed in it. Say what should be different."
    ]
    changing = prepared(runs, tmp_path, embedder, "x", Plan("fun_input.xlsx", change=True), files=[wrong], made=MADE)
    with pytest.raises(WriteError, match="didn't change anything"):
        make(FakeModel(fenced('{"sheets": []}', "json")), changing)

    # Also when the model takes the complaint for a question. A question still gets an answer.
    complaint = "that is not the format, I said look at the other input files"
    for said, follow, expected in (
        (complaint, True, Plan("fun_input.xlsx", "runs/run1/run1_input.xlsx", redo=True)), (complaint, False, None),
        ("what format does it have?", True, None), ("thanks, looks good", True, None),
    ):
        model = FakeModel(plan=[{"action": "answer"}, {"follow_others": follow}])
        assert plan_reply(model, "m", runs, said, history, [wrong], MADE) == expected

    # The same for one from another chat, named here. Not for one of the project's own.
    named = "make fun_input.xlsx like the other inputs"
    model = FakeModel(plan=[{**reply, "change": "fun/fun_input.xlsx"}, {"same_file": True}, {"follow_others": True}])
    assert plan_reply(model, "m", runs, named, made=MADE) == Plan("fun_input.xlsx", "runs/run1/run1_input.xlsx", redo=True)
    own = {**reply, "name": "run4_input.xlsx", "change": "run4_input.xlsx", "laid_out_like": None}
    model = FakeModel(plan=[own, {"same_file": True}, {"follow_others": True}])
    assert plan_reply(model, "m", runs, "run4_input.xlsx needs a fire", made=MADE).file == "runs/run4/run4_input.xlsx"

    # Other changes are still made to the file itself, and one that does follow another is kept.
    values = FakeModel(plan=[{**reply, "laid_out_like": None}, {"follow_others": False}])
    assert plan_reply(values, "m", runs, "make it start in 2030", [], [wrong], MADE) == Plan("fun_input.xlsx", change=True)
    right = Draft("fun_input.xlsx", "{}", b"", "", copy="runs/run1/run1_input.xlsx")
    model = FakeModel(plan={**reply, "laid_out_like": "runs/run1/run1_input.xlsx"})
    assert plan_reply(model, "m", runs, "add a fire in 2050", [], [right], MADE).change and len(model.planned) == 1


def test_any_file_of_the_chat_can_be_changed(runs):
    notebook, workbook = Draft("fun.ipynb", "", b"", ""), Draft("fun_input.xlsx", "{}", b"", "", copy="runs/run1/run1_input.xlsx")
    reply = {"action": "file", "name": "fun_input.xlsx", "laid_out_like": None, "read": [], "change": "fun_input.xlsx"}
    plan = plan_reply(FakeModel(plan=reply), "m", runs, "the input needs a fire", [], [notebook, workbook], MADE)
    assert plan == Plan("fun_input.xlsx", "runs/run1/run1_input.xlsx", change=True, back=1)
    # One of the same name from another chat isn't what is meant, unless the message names it.
    new = {**reply, "change": None}
    assert not plan_reply(FakeModel(plan=[new, {"same_layout": True}]), "m", runs, "an input file", made=MADE).change


def test_a_notebook_follows_the_one_for_the_workbook_that_was_copied(runs, tmp_path, embedder):
    copy = Draft("fun_input.xlsx", "{}", (tmp_path / "project" / "runs" / "run3" / "run3_input.xlsx").read_bytes(), "", copy="runs/run3/run3_input.xlsx")
    reply = {"action": "file", "name": "fun.ipynb", "laid_out_like": None, "read": [], "change": None}
    plan = plan_reply(FakeModel(plan=reply), "m", runs, "now make the notebook", [], [copy], MADE)
    assert plan.example == "runs/run3/run3_simulate.ipynb"
    named = FakeModel(plan={**reply, "laid_out_like": "runs/run2/run2_simulate.ipynb"})
    assert plan_reply(named, "m", runs, "a notebook like run 2", [], [copy], MADE).example == "runs/run2/run2_simulate.ipynb"

    work = prepared(runs, tmp_path, embedder, "now make the notebook", plan, files=[copy], made=MADE)
    system, asked = work.messages("")[0]["content"], work.messages("")[-1]["content"]
    assert "Follow `runs/run3/run3_simulate.ipynb`" in system and "runner = Runner('run3_input.xlsx')" in asked
    draft = dict(make(FakeModel(fenced("# %%\nrunner = Runner('fun_input.xlsx')")), work))["draft"]
    assert draft.remarks == ["Made to follow `runs/run3/run3_simulate.ipynb`."]
    # The workbook it's for is shown as well, as it needn't be learned.
    assert "Made earlier in this chat: fun_input.xlsx, not saved in the project" in asked and 'Sheet "inventory"' in asked


def test_a_workbook_with_a_layout_of_its_own_says_so(runs, tmp_path, embedder):
    spec = fenced(json.dumps({"sheets": [{"name": "yield_curves", "columns": ["a"], "rows": [[1]]}]}), "json")
    work = prepared(runs, tmp_path, embedder, "a table", Plan("t.xlsx"), made=MADE)
    model = FakeModel(spec)
    draft = dict(make(model, work))["draft"]
    assert len(model.requests) == 1  # not something for the model to put right
    assert "a layout of its own" in draft.problems[-1] and "`run_parameters`, `geo`, `inventory`, `disturbance`" in draft.problems[-1]


def test_made_up_words_are_pointed_out(runs, tmp_path):
    from openpyxl import load_workbook

    root = tmp_path / "project"
    template = excel.Template("run1_input.xlsx", root / "runs" / "run1" / "run1_input.xlsx")
    like_it = [root / p for p in similar_workbooks(runs, "runs/run1/run1_input.xlsx", MADE)]
    words = excel.vocabulary(like_it, template)
    assert set(words.columns[("disturbance", "type")]) == {"Fire", "Harvest"}
    assert '- "type" of disturbance: "Fire", "Harvest"' in excel.describe_vocabulary(words, template).replace('"Harvest", "Fire"', '"Fire", "Harvest"')

    def made_up(sheet: str, row: dict, request: str = "") -> list[str]:
        edit = {"name": sheet, "add_rows": [row], "set": [{"column": "B", "value": row["index"]}]}
        rendered = excel.from_template(template, json.dumps({"sheets": [edit]}), request, words)
        return [p for p in rendered.problems if "project's workbooks" in p]

    (party,) = made_up("disturbance", {"index": 1, "type": "TreeParty", "year": 2030})
    assert 'none of the project\'s workbooks use "TreeParty" as type' in party and '"Harvest"' in party
    assert made_up("disturbance", {"index": 1, "type": "TreeParty", "year": 2030}, "with a tree party and a TreeParty event") == []
    assert made_up("disturbance", {"index": 1, "type": "harvest", "year": 2030}) == []  # the known spelling is used
    # A column that only ever holds one word is known as well.
    for path in like_it:
        book = load_workbook(path)
        book["disturbance"]["J1"], book["disturbance"]["J2"] = "stand", "?"
        book.save(path)
    words = excel.vocabulary(like_it, template)
    assert 'use "S1" as stand' in made_up("disturbance", {"index": 1, "type": "Harvest", "year": 2030, "stand": "S1"})[0]
    assert "stand" not in excel.describe_vocabulary(words, template)
    # Each word is known, but a forest on clay isn't something any of them has.
    (apart,) = made_up("inventory", {"index": 3, "species": "Pine", "cover": "Forest", "soil": "Clay"})
    assert 'cover "Forest" with soil "Clay"' in apart and "species" not in apart
    assert made_up("inventory", {"index": 3, "species": "Spruce", "cover": "Field", "soil": "Clay"}) == []


def test_words_that_need_a_setting_the_template_lacks_are_not_offered(tmp_path):
    """Types from a database that only some workbooks name: without it, they're unknown."""
    from openpyxl import load_workbook

    paths = [tmp_path / f"{n}.xlsx" for n in range(5)]
    for n, path in enumerate(paths):
        make_input(path, events=[("Fire", 2050), ("Harvest", 2060)] if n < 3 else [("Own type", 2050)])
        if n >= 3:
            book = load_workbook(path)
            book["run_parameters"].append(["database", "own.db"])
            book.save(path)
    template = excel.Template("0.xlsx", paths[0])
    assert set(excel.vocabulary(paths, template).columns[("disturbance", "type")]) == {"Fire", "Harvest"}


def test_settings_that_all_have_are_not_lost(tmp_path):
    paths = [tmp_path / f"{n}.xlsx" for n in range(3)]
    for path in paths:
        make_input(path)
    template = excel.Template("0.xlsx", paths[0])
    edit = {"name": "run_parameters", "keep": {"parameter": ["end"]}, "set": [{"column": "value", "value": 2100}]}
    from openpyxl import load_workbook

    rendered = excel.from_template(template, json.dumps({"sheets": [edit]}), "", excel.vocabulary(paths, template))
    assert rows(load_workbook(io.BytesIO(rendered.data))["run_parameters"]) == [["start", 1990], ["end", 2100]]
    assert any("Kept start in `run_parameters`" in r for r in rendered.remarks)


def test_dashes_and_capitals_get_the_known_spelling(tmp_path):
    paths = [tmp_path / f"{n}.xlsx" for n in range(3)]
    for path in paths:
        make_input(path, events=[("Clear-cut", 2050), ("Fire", 2060)])
    edit = {"name": "disturbance", "set": [{"where": {"year": 2060}, "column": "type", "value": "clear\u2011cut"}]}
    from openpyxl import load_workbook

    template = excel.Template("0.xlsx", paths[0])
    rendered = excel.from_template(template, json.dumps({"sheets": [edit]}), "", excel.vocabulary(paths, template))
    assert load_workbook(io.BytesIO(rendered.data))["disturbance"]["H3"].value == "Clear-cut" and rendered.problems == []


def test_a_map_keeps_its_size_and_the_rows_it_points_to(runs, tmp_path):
    template = excel.Template("run1_input.xlsx", tmp_path / "project" / "runs" / "run1" / "run1_input.xlsx")
    listing = excel.describe(template)
    assert 'This is a map of 1 by 4 cells, and its size is fixed' in listing and "They use: 0, 1, 2." in listing
    fire = {"name": "disturbance", "add_rows": [{"index": 1, "type": "Fire", "year": 2050}], "set": [{"column": "E", "value": 1}]}
    rendered, book = changed(template, fire, {"name": "geo", "set": [{"where": {"name": ["nrows"]}, "column": "value", "value": 10}]})
    assert rows(book["disturbance"]) == [[0, 0, -1, -1, 1, None, 0, "Fire", 2100], [None] * 6 + [1, "Fire", 2050]]
    assert rendered.problems == [] and rows(book["geo"])[:2] == [["nrows", 1], ["ncols", 4]]
    assert any("nrows in `geo` stays 1, not 10: the maps on the other sheets are 1 by 4 cells" in r for r in rendered.remarks)
    # The index isn't numbered again, as the map goes by it, and rows it uses are put back.
    rendered, book = changed(template, {"name": "inventory", "keep": {"species": ["Spruce"]}})
    assert [row[6] for row in rows(book["inventory"])] == [0, 1, 2]
    assert any("Kept 2 more rows of `inventory`, because the map still uses them" in r for r in rendered.remarks)
    edit = {"name": "inventory", "keep": {"species": ["Spruce"]}, "set": [{"column": c, "value": 1} for c in "BCDE"]}
    rendered, book = changed(template, edit)
    assert rows(book["inventory"]) == [[0, 1, 1, 1, 1, None, 1, "Spruce", "Forest", "None"]] and rendered.problems == []
    unused, _ = changed(template, {"name": "inventory", "add_rows": [{"index": 3, "species": "Pine", "cover": "Forest", "soil": "None"}]})
    assert any("index 3 has no effect" in p and "Set some cells of that map to it" in p for p in unused.problems)
    twice = {"name": "inventory", "add_rows": [{"index": 2, "species": "Pine", "cover": "Forest", "soil": "None"}]}
    assert any("more than one row has index 2" in p for p in changed(template, twice)[0].problems)
    nested, _ = changed(template, {"name": "inventory", "keep": {"where": {"species": ["Pine", "Spruce"]}}, "set": [{"column": "B", "value": 1}]})
    assert nested.problems == []
    with pytest.raises(WriteError, match="a map of 1 by 4 cells, so it can't have more or fewer rows"):
        changed(template, {"name": "inventory", "add_rows": [{"A": 1, "B": 0, "C": 0, "D": 0, "E": 0}]})


# --- Making the file -------------------------------------------------------------------


def make(model: FakeModel, work) -> list[tuple[str, object]]:
    return list(produce(model, "m", work, "medium"))


def prepared(store, tmp_path, embedder, request: str, plan: Plan, **options):
    return prepare(store, embedder, request, plan, root=tmp_path / "project", k=1, context_chars=30_000, **options)


def test_a_file_is_described_from_the_project_and_then_written(store, tmp_path, embedder):
    plan = Plan("grow.py", read=("model/growth.py", "inputs/sites.csv"))
    work = prepared(store, tmp_path, embedder, "a script that grows the sites", plan)
    assert {"model/growth.py", "inputs/sites.csv"} <= {h.chunk.path for h in work.context.hits}  # even with k=1
    model = FakeModel(fenced("from model.growth import run_growth"))
    events = make(model, work)
    assert "".join(p for kind, p in events if kind == "brief") == model.brief
    # The description was made from the project's files, and the file from both.
    assert "run_growth" in model.described[0][-1]["content"] and "site_id" in model.described[0][-1]["content"]
    asked = model.requests[0][-1]["content"]
    assert "run_growth" in asked and asked.endswith(f"Description of the file:\n{model.brief}")
    assert "The file to write: `grow.py` (Python script)." in model.requests[0][0]["content"]
    draft = dict(events)["draft"]
    stray = dict(make(FakeModel("```python\nx = 1\n```\n```\nNotes:\n- One."), work))["draft"]
    assert stray.notes == "- One."  # without what is left of a block closed twice
    assert (draft.name, draft.data, draft.notes) == ("grow.py", b"from model.growth import run_growth\n", "- Check the years.")
    assert dict(events)["done"]["eval_count"] == 80  # both replies


def test_the_model_gets_one_chance_to_put_a_problem_right(store, tmp_path, embedder):
    work = prepared(store, tmp_path, embedder, "a script", Plan("grow.py"))
    model = FakeModel(fenced("print(1"), fenced("print(1)"))
    events = make(model, work)
    assert "syntax error" in dict(events)["retry"][0] and dict(events)["draft"].source == "print(1)"
    assert "syntax error" in model.requests[1][-1]["content"] and "print(1" in model.requests[1][-2]["content"]

    # Still wrong, or worse: the better try is kept, with what's wrong with it.
    for second in (fenced("print(1"), "Sorry, I can't."):
        model = FakeModel(fenced("print(1"), second)
        draft = dict(make(model, work))["draft"]
        assert len(model.requests) == 2 and "syntax error" in draft.problems[0]
    with pytest.raises(WriteError, match="Sorry"):
        make(FakeModel("No.", "Sorry, I can't."), work)


def test_running_out_of_room_is_explained_not_retried(store, tmp_path, embedder):
    work = prepared(store, tmp_path, embedder, "a script", Plan("grow.py"))
    for reply in ("````python\nprint(1)\n", ""):  # cut off part way, or all of it went on reasoning
        model = FakeModel(reply, reason="length")
        with pytest.raises(WriteError, match="ran out of room.*ANTAI_NUM_CTX"):
            make(model, work)
        assert len(model.requests) == 1


def test_changing_a_file_starts_from_its_current_version(store, tmp_path, embedder):
    # A text file is shown to the model, which writes all of it again.
    script = Draft("grow.py", "years = 5", b"years = 5\n", "1 line")
    history = [("a script that grows the sites", "It grows them by 5 years.")]
    plan = Plan("grow.py", change=True)
    work = prepared(store, tmp_path, embedder, "make it 10 years", plan, files=[script], history=history)
    system, *earlier, last = work.messages("")
    assert "reply with the whole file again" in system["content"] and history[0][1] in str(earlier)
    assert "Current version of grow.py:\n````python\nyears = 5\n````" in last["content"]
    with pytest.raises(WriteError, match="too long to change here"):
        prepared(store, tmp_path, embedder, "x", plan, files=[Draft("grow.py", "x" * 20_000, b"", "")])

    # A workbook is changed where it stands, so nothing done to it earlier can be forgotten.
    source = excel.Template("model_input.xlsx", tmp_path / "project" / "inputs" / "model_input.xlsx")
    south, _ = changed(source, {"name": "stands", "keep": {"Region": ["South"]}})
    current = Draft("south.xlsx", "{}", south.data, "", copy="inputs/model_input.xlsx")
    plan = Plan("south.xlsx", "inputs/model_input.xlsx", change=True)
    work = prepared(store, tmp_path, embedder, "start in 2030", plan, files=[current])
    system, last = work.messages("")
    assert "starts as a copy of `south.xlsx`" in system["content"] and "North" not in last["content"].split("Excerpts")[0]
    assert "### inputs/model_input.xlsx" not in last["content"]  # the listing shows it better than its excerpts
    edit = {"sheets": [{"name": "settings", "set": [{"where": {"name": "start"}, "column": "value", "value": 2030}]}]}
    draft = dict(make(FakeModel(fenced(json.dumps(edit), "json")), work))["draft"]
    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(draft.data))
    assert book["stands"].max_row == 5 and book["settings"]["B2"].value == 2030
    assert draft.copy == "inputs/model_input.xlsx"  # still where it came from

    # As another kind of file, the workbook is shown to the model instead.
    work = prepared(store, tmp_path, embedder, "as a csv", Plan("south.csv", change=True), files=[current])
    assert work.template is None and 'Sheet "stands": 4 rows' in work.messages("")[-1]["content"]


def test_a_change_starts_from_the_file_on_disk(store, tmp_path, embedder):
    """Not from the version in the chat, or the index: it may have been edited since."""
    project = tmp_path / "project"
    target = project / "model" / "growth.py"
    made = Draft("grow.py", "old = 1", b"old = 1\n", "1 line", read=["inputs/sites.csv"], saved_to=str(target))
    target.write_bytes(b"\xef\xbb\xbfimport pandas\r\nedited = 'by hand'\r\n")

    for plan, current in (
        (Plan("growth.py", change=True), made), (Plan("growth.py", change=True, file="model/growth.py"), None),
    ):
        work = prepared(store, tmp_path, embedder, "it fails in run_growth", plan, files=[current] if current is not None else [])
        asked = work.messages("")[-1]["content"]
        assert "Current version of model/growth.py:\n````python\nimport pandas\nedited = 'by hand'\n" in asked and "old = 1" not in asked
        assert "def run_growth" not in asked  # the index still has the version before
        draft = dict(make(FakeModel(fenced("import pandas\nfixed = 1")), work))["draft"]
        # Its line endings and byte-order mark stay, and saving it offers the same place.
        assert draft.data == b"\xef\xbb\xbfimport pandas\r\nfixed = 1\r\n" and draft.replaces == str(target)
        assert draft.saved_to == "" and target.read_bytes().endswith(b"by hand'\r\n")

    # A further change builds on the unsaved version, for the same place.
    again = prepared(store, tmp_path, embedder, "and this", Plan("growth.py", change=True), files=[draft])
    assert "fixed = 1" in again.messages("")[-1]["content"]
    assert dict(make(FakeModel(fenced("x = 1")), again))["draft"].replaces == str(target)
    # As another kind of file it's a new one, so it replaces nothing.
    notebook = prepared(store, tmp_path, embedder, "as a notebook", Plan("growth.ipynb", change=True), files=[made])
    assert dict(make(FakeModel(fenced("# %%\nx = 1")), notebook))["draft"].replaces == ""
    # Deleted since: the version in the chat is what is left.
    target.unlink()
    gone = prepared(store, tmp_path, embedder, "fix it", Plan("growth.py", change=True), files=[made])
    assert "old = 1" in gone.messages("")[-1]["content"]
    with pytest.raises(WriteError, match="Couldn't read"):
        prepared(store, tmp_path, embedder, "fix it", Plan("growth.py", change=True, file="model/growth.py"))


def test_fixing_a_notebook_shows_its_errors_and_keeps_its_kernel(store, tmp_path, embedder):
    path = tmp_path / "project" / "notebooks" / "plot.ipynb"
    path.parent.mkdir()
    notebook = json.loads(render(NOTEBOOK, "# %%\nprint(sites.age)").data)
    notebook["metadata"] = {"kernelspec": {"display_name": "My env", "language": "python", "name": "my_env"}}
    notebook["cells"][0]["outputs"] = [{"output_type": "error", "ename": "NameError", "evalue": "name 'sites' is not defined"}]
    path.write_text(json.dumps(notebook))
    current = Draft("plot.ipynb", "", b"", "", saved_to=str(path))
    work = prepared(store, tmp_path, embedder, "it fails", Plan("plot.ipynb", change=True), files=[current])
    asked = work.messages("")[-1]["content"]
    for messages in (work.brief_messages(), work.messages("")):  # or the model takes it to be at the top of the project
        assert "saved as `notebooks/plot.ipynb` in the project. A notebook runs in its own folder" in messages[0]["content"]
    assert "# %%\nprint(sites.age)" in asked and "Cell 1 failed with NameError: name 'sites' is not defined" in asked
    fixed = json.loads(dict(make(FakeModel(fenced("# %%\nsites = 1")), work))["draft"].data)
    assert fixed["metadata"]["kernelspec"]["name"] == "my_env" and fixed["cells"][0]["outputs"] == []


def test_changing_a_project_workbook_keeps_the_rest_of_it(store, tmp_path, embedder):
    path = tmp_path / "project" / "inputs" / "model_input.xlsx"
    plan = Plan("model_input.xlsx", change=True, file="inputs/model_input.xlsx")
    work = prepared(store, tmp_path, embedder, "start in 2030", plan)
    assert work.template.name == "model_input.xlsx" and "### inputs/model_input.xlsx" not in work.messages("")[-1]["content"]
    edit = {"sheets": [{"name": "settings", "set": [{"where": {"name": "start"}, "column": "value", "value": 2030}]}]}
    draft = dict(make(FakeModel(fenced(json.dumps(edit), "json")), work))["draft"]
    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(draft.data))
    assert book["settings"]["B2"].value == 2030 and book["stands"].max_row == 13
    assert draft.replaces == str(path) and load_workbook(path)["settings"]["B2"].value == 2025  # not saved yet


def test_lost_pictures_are_mentioned(template):
    plain, _ = changed(template, {"name": "stands", "first": 3})
    assert not any("pictures" in r for r in plain.remarks)
    with zipfile.ZipFile(template.source, "a") as parts:
        parts.writestr("xl/media/image1.png", b"png")
    lost, _ = changed(template, {"name": "stands", "first": 3})
    assert any("input.xlsx has pictures or charts that couldn't be copied" in r for r in lost.remarks)


def test_files_that_cannot_be_read_back_say_why(tmp_path):
    (tmp_path / "a.ipynb").write_text("not json")
    with pytest.raises(WriteError, match="Couldn't read a.ipynb. It isn't a valid notebook"):
        open_saved(tmp_path / "a.ipynb")


# --- antai write -----------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch, embedder):
    home, project = tmp_path / "home", tmp_path / "project"
    make_project(project)
    make_template(project / "inputs" / "model_input.xlsx")
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    Registry(home).touch(project)
    monkeypatch.setenv("ANTAI_HOME", str(home))
    monkeypatch.setenv("ANTAI_EMBED_MODEL", embedder.model)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("antaigent.commands.write.make_embedder", lambda client, settings: FakeEmbedder())
    return project


def antai_write(monkeypatch, project: Path, model: FakeModel, target: Path, request: str, *options: str):
    monkeypatch.setattr("antaigent.commands.write.connect", lambda settings, *models: model)
    return runner.invoke(app, ["write", str(target), request, "-p", str(project), *options])


def test_antai_write_creates_the_file(tmp_path, monkeypatch, project):
    target = tmp_path / "out" / "grow.py"
    model = FakeModel(fenced("from model.growth import run_growth\n\nprint(run_growth)"), plan={"read": ["model/growth.py"]})
    result = antai_write(monkeypatch, project, model, target, "grow the sites by 5 years")
    assert result.exit_code == 0, result.output
    assert target.read_text() == "from model.growth import run_growth\n\nprint(run_growth)\n"
    assert model.brief in result.output and "(Python script, 3 lines)" in result.output
    assert "Check the years" in result.output and "Sources" in result.output
    # Writing has its own effort: at high, gpt-oss can reason through its whole context first.
    assert set(model.efforts) == {"medium"}

    again = antai_write(monkeypatch, project, model, target, "something else")
    assert again.exit_code == 1 and "already exists" in again.output
    assert len(model.planned) == 1  # refused before the model was asked anything
    replaced = antai_write(monkeypatch, project, model, target, "again", "--overwrite", "--think", "low")
    assert replaced.exit_code == 0 and model.efforts[-1] == "low"
    refused = antai_write(monkeypatch, project, model, tmp_path / "report.docx", "a report")
    assert refused.exit_code == 1 and "can't write .docx" in refused.output


def test_antai_write_does_not_learn_the_file(tmp_path, monkeypatch, project):
    model = FakeModel(fenced("def grow_twice():\n    return 2"), plan={"read": []})
    result = antai_write(monkeypatch, project, model, project / "scripts" / "twice.py", "grow twice")
    assert result.exit_code == 0 and (project / "scripts" / "twice.py").exists()
    with Store(index_path(tmp_path / "home", project)) as store:
        assert "scripts/twice.py" not in store.files()


def test_antai_write_copies_a_workbook(tmp_path, monkeypatch, project):
    from openpyxl import load_workbook

    spec = fenced(json.dumps({"sheets": [{"name": "stands", "keep": {"Region": ["South"]}}]}), "json")
    chosen = {"laid_out_like": "inputs/model_input.xlsx", "read": []}
    model = FakeModel(spec, plan=[chosen, {"same_layout": True}])
    result = antai_write(monkeypatch, project, model, tmp_path / "south.xlsx", "only the south")
    assert result.exit_code == 0, result.output
    assert "a copy of model_input.xlsx" in result.output and "CHECK" in result.output and "from 12 to 4" in result.output
    assert load_workbook(tmp_path / "south.xlsx")["stands"].max_row == 5

    # --like says which workbook, whatever the model thinks; it may be anywhere.
    elsewhere = tmp_path / "other.xlsx"
    make_template(elsewhere)
    model = FakeModel(spec, plan=chosen)
    like = antai_write(monkeypatch, project, model, tmp_path / "b.xlsx", "only the south", "--like", str(elsewhere))
    assert like.exit_code == 0 and "a copy of other.xlsx" in like.output
    for target, workbook, message in (
        ("c.py", elsewhere, "Only an Excel file"), ("c.xlsx", project / "README.md", "isn't an Excel workbook"),
        ("c.xlsx", tmp_path / "gone.xlsx", "doesn't exist"),
    ):
        wrong = antai_write(monkeypatch, project, model, tmp_path / target, "x", "--like", str(workbook))
        assert wrong.exit_code == 1 and message in wrong.output


def test_antai_write_saves_nothing_it_could_not_finish(tmp_path, monkeypatch, project):
    target = tmp_path / "x.py"
    result = antai_write(monkeypatch, project, FakeModel("````python\nprint(1)\n"), target, "print one")
    assert result.exit_code == 1 and "stopped before the end" in result.output and "Nothing was written" in result.output
    assert not target.exists()
