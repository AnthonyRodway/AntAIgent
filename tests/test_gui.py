"""Smoke tests for the desktop app, run without a screen. Skipped if PySide6 isn't installed."""

import os
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from antaigent.config import Settings  # noqa: E402
from antaigent.gui.render import (  # noqa: E402
    LIGHT,  # noqa: E402
    file_link,
    markdown_html,
    parse_link,
)
from antaigent.index.indexer import learn  # noqa: E402
from antaigent.index.store import Store  # noqa: E402
from antaigent.projects import Registry, index_path  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_citations_in_answers_become_links():
    html = markdown_html("See `pkg/a.py:3-9` and `other.py:1`.\n\n```python\nx = 1\n```", LIGHT, {"pkg/a.py"})
    assert file_link("pkg/a.py", 3, 9) in html
    assert "other.py:1" in html and file_link("other.py", 1, 1) not in html
    assert parse_link(file_link("pkg/a b.py", 3, 9)) == ("file", {"p": "pkg/a b.py", "s": "3", "e": "9"})
    bracketed = markdown_html("It logs 【pkg/a.py:12-20】 and 【gone.py:1-2】.", LIGHT, {"pkg/a.py"})
    assert file_link("pkg/a.py", 12, 20) in bracketed
    assert "【gone.py:1-2】" in bracketed


def test_window_opens_a_project_and_navigates(tmp_path, embedder, qapp, monkeypatch):
    from antaigent.gui.window import MainWindow

    warm_ups = []
    monkeypatch.setattr("antaigent.gui.panels.warm_up", lambda settings: warm_ups.append(settings))

    home, project = tmp_path / "home", tmp_path / "project"
    (project / "pkg").mkdir(parents=True)
    (project / "pkg" / "util.py").write_text("def helper(x):\n    return x + 1\n")
    (project / "pkg" / "main.py").write_text("from .util import helper\n\n\ndef run():\n    return helper(2)\n")
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    Registry(home).touch(project)

    window = MainWindow(Settings(home=home, ollama_url="http://127.0.0.1:9"), project)
    try:
        assert window.root == project.resolve()
        assert window.paths == {"pkg/util.py", "pkg/main.py"}
        assert window.sidebar.tree.topLevelItemCount() == 1  # the pkg folder

        window.follow_link(file_link("pkg/main.py", 4, 5))
        assert window.tabs.currentWidget() is window.file
        assert window.file.title.text() == "pkg/main.py"
        assert "def run()" in window.file.code.toPlainText()
        assert "pkg/util.py" in window.file.info.toPlainText()  # its import, resolved

        # Links can come from the model; anything outside the index is refused.
        (tmp_path / "secret.txt").write_text("password")
        for bad in ("../secret.txt", str(tmp_path / "secret.txt"), "pkg/missing.py"):
            window.follow_link(file_link(bad, 1, 2))
            assert window.file.path == "pkg/main.py" and "password" not in window.file.code.toPlainText()
        window.follow_link("antai:file?p=pkg/util.py&s=1x&e=")  # bad line numbers are ignored
        assert window.file.path == "pkg/util.py"

        window.open_symbol("helper")
        assert window.tabs.currentWidget() is window.symbol
        window.overview.refresh()
        assert "No overview yet" in window.overview.view.toPlainText()

        # Typing a question has Ollama load the models, but not on every keystroke.
        window.ask.input.setPlainText("   ")
        assert warm_ups == []
        window.ask.input.setPlainText("What does")
        window.ask.input.setPlainText("What does helper do?")
        assert len(warm_ups) == 1
        window.ask._warmed_at -= 1000
        window.ask.input.setPlainText("What does helper do? ")
        assert len(warm_ups) == 2
        window.ask.input.clear()

        # Ollama isn't reachable here, so the answer fails, but the chat is still saved.
        window.ask.submit("What does helper do?")
        deadline = time.time() + 30
        while window.ask.task is not None and time.time() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert window.ask.task is None
        assert window.sidebar.chat_list.topLevelItemCount() == 1
        saved = window.sidebar.chat_list.topLevelItem(0)
        assert saved.text(0) == "What does helper do?"

        window.new_chat()
        assert window.ask.turns == [] and window.ask.conversation_id is None
        window.sidebar._open_chat(window.sidebar.chat_list.topLevelItem(0))
        assert [t.question for t in window.ask.turns] == ["What does helper do?"]
        assert window.ask.turns[0].error
        assert "What does helper do?" in window.ask.view.toPlainText()

        window.delete_chat(window.ask.conversation_id)
        assert window.sidebar.chat_list.topLevelItemCount() == 0
        assert window.ask.turns == []
    finally:
        window.close()


def test_asking_for_a_file_makes_one_to_save(tmp_path, embedder, qapp, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from antaigent.gui.window import MainWindow

    from .test_write import FakeModel, fenced

    home, project = tmp_path / "home", tmp_path / "project"
    (project / "pkg").mkdir(parents=True)
    (project / "pkg" / "util.py").write_text("def helper(x):\n    return x + 1\n")
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    Registry(home).touch(project)
    plan = {"action": "file", "name": "use_helper.py", "laid_out_like": None, "read": ["pkg/util.py"]}
    model = FakeModel(
        fenced("print(helper(1))", notes="Notes:\n- Calls helper (`pkg/util.py:1-2`)."), fenced("print(helper(2))"),
        "It adds one.", plan=[plan, {**plan, "change": True}, {"action": "answer"}], brief="It prints helper of 1.",
    )
    monkeypatch.setattr("antaigent.gui.workers._client", lambda settings, *models: model)
    monkeypatch.setattr("antaigent.gui.workers.make_embedder", lambda client, settings: embedder)

    window = MainWindow(Settings(home=home, ollama_url="http://127.0.0.1:9"), project)
    errors = []
    monkeypatch.setattr(window, "show_error", lambda title, message: errors.append(message))

    def ask(message: str) -> str:
        window.ask.submit(message)
        deadline = time.time() + 30
        while window.ask.task is not None and time.time() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert window.ask.task is None and not window.ask.turns[-1].error, window.ask.turns[-1].error
        return window.ask.view.toPlainText()

    def save_as(chosen: Path | str, link: str = "antai:save?t=0") -> str:
        offered = []
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (offered.append(args[2]), (str(chosen), ""))[1])
        window.ask._on_link(link)
        return offered[0] if offered else ""

    try:
        assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["Ask", "Search", "File", "Symbol", "Overview"]
        window.ask.think.setCurrentText("high")
        page = ask("a script that calls helper")
        for text in ("It prints helper of 1.", "use_helper.py", "Python script, 1 line", "Save...", "print(helper(1))", "Calls helper"):
            assert text in page
        assert set(model.efforts) == {"medium"}  # files are written at ANTAI_WRITE_THINK at most
        assert sorted(p.name for p in project.rglob("*")) == ["pkg", "util.py"]  # nothing is saved until asked

        assert save_as("") == str(project / "use_helper.py")  # the dialog was cancelled
        assert window.ask.turns[0].file.saved_to == ""
        target = project / "scripts" / "use_helper.py"
        save_as(target)
        assert target.read_text() == "print(helper(1))\n" and "Saved to scripts/use_helper.py" in window.ask.view.toPlainText()

        # A follow-up changes that file, and an ordinary question still gets an answer.
        assert "print(helper(2))" in ask("use 2 instead")
        assert "Current version of scripts/use_helper.py" in model.requests[1][-1]["content"]
        assert "It adds one." in ask("what does helper do?")
        assert window.ask.turns[2].file is None and "I made the file `use_helper.py`" in str(model.requests[2])

        # Links in answers come from the model: these do nothing.
        for link in ("antai:save?t=2", "antai:save?t=99", "antai:save?t=-1", "antai:save", "antai:reveal?t=1"):
            assert save_as(tmp_path / "x.py", link) == ""
        # Without the dialog's own check, a file is never replaced.
        workbook = project / "taken.txt.py"
        workbook.write_text("mine")
        save_as(project / "taken.txt")
        assert workbook.read_text() == "mine" and "already exists" in errors[0]

        # The file is kept with the chat, with where it was saved.
        window.new_chat()
        window.sidebar._open_chat(window.sidebar.chat_list.topLevelItem(0))
        first, second, third = window.ask.turns
        assert first.file.saved_to == str(target) and first.file.data == b"print(helper(1))\n"
        assert second.file.source == "print(helper(2))" and third.file is None
        assert "use_helper.py" in window.ask.view.toPlainText()
        save_as(tmp_path / "later.py", "antai:save?t=1")
        assert (tmp_path / "later.py").read_text() == "print(helper(2))\n"
    finally:
        window.close()


def test_a_saved_file_is_not_learned_but_can_be_fixed_from_any_chat(tmp_path, embedder, qapp, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from antaigent.gui.window import MainWindow

    from .test_write import FakeModel, fenced

    home, project = tmp_path / "home", tmp_path / "project"
    (project / "pkg").mkdir(parents=True)
    (project / "pkg" / "util.py").write_text("def helper(x):\n    return x + 1\n")
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    Registry(home).touch(project)
    new = {"action": "file", "name": "triple.py", "laid_out_like": None, "read": [], "change": None}
    model = FakeModel(
        fenced("def triple(x):\n    return helper(x) * 3"), "It adds one.", fenced("def triple(x):\n    return x * 3"),
        plan=[new, {"action": "answer"}, {**new, "change": "triple.py"}, {"same_file": True}],
    )
    monkeypatch.setattr("antaigent.gui.workers._client", lambda settings, *models: model)
    monkeypatch.setattr("antaigent.gui.workers.make_embedder", lambda client, settings: embedder)
    window = MainWindow(Settings(home=home, ollama_url="http://127.0.0.1:9"), project)
    monkeypatch.setattr(window, "show_error", lambda title, message: pytest.fail(f"{title}: {message}"))
    offered = []

    def ask(message: str) -> str:
        window.ask.submit(message)
        deadline = time.time() + 30
        while window.ask.task is not None and time.time() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert window.ask.task is None and not window.ask.turns[-1].error, window.ask.turns[-1].error
        return window.ask.view.toPlainText()

    def save_as(chosen: Path, turn: int = 0) -> None:
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (offered.append(args[2]), (str(chosen), ""))[1])
        window.ask._on_link(f"antai:save?t={turn}")

    try:
        ask("a script that triples")
        target = project / "pkg" / "triple.py"
        save_as(target)
        assert window.job is None and window.paths == {"pkg/util.py"}  # it waits for Update
        assert "joins the file list when you press Update" in window.ask.view.toPlainText()
        assert window.chats.made_files(project) == ["pkg/triple.py"]

        window.new_chat()
        ask("what does helper do?")
        target.write_text("# mine\ndef triple(x):\n    return helper(x) * 3\n")
        page = ask("triple.py fails with NameError: name 'helper' is not defined")
        assert "# mine" in model.requests[2][-1]["content"] and "A new version of pkg/triple.py" in page
        assert target.read_text().startswith("# mine")  # not until it's saved
        save_as(target, turn=1)
        assert offered[-1] == str(target) and "return x * 3" in target.read_text()

        # Learned, it's still marked as a file AntAIgent made.
        with Store(index_path(home, project)) as store:
            learn(project, store, embedder)
        model.plans = [{"action": "answer"}]
        page = ask("how does this project triple a number?")
        assert "AntAIgent made pkg/triple.py in a chat. It is no evidence of how this project does things." in page
        asked = model.requests[-1][-1]["content"]
        mark = "from a file that you, AntAIgent, made in an earlier chat"
        assert asked.count(mark) == 1 and asked.index(mark) < asked.index("### pkg/triple.py")
    finally:
        window.close()


def test_projects_can_be_remembered_from_several_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: Registry(tmp_path).touch(tmp_path / f"p{n % 10}"), range(80)))
    assert {root.name for root, _ in Registry(tmp_path).all()} == {f"p{n}" for n in range(10)}


def test_open_folders_stay_open_after_an_update(tmp_path, embedder, qapp):
    from antaigent.gui.window import MainWindow

    home, project = tmp_path / "home", tmp_path / "project"
    for folder in ("docs", "pkg"):
        (project / folder).mkdir(parents=True)
        (project / folder / "a.py").write_text("x = 1\n")
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    Registry(home).touch(project)
    window = MainWindow(Settings(home=home, ollama_url="http://127.0.0.1:9"), project)
    try:
        window.sidebar.tree.topLevelItem(1).setExpanded(True)
        window.refresh_views()
        tree = window.sidebar.tree
        assert [(tree.topLevelItem(i).text(0), tree.topLevelItem(i).isExpanded()) for i in (0, 1)] == [("docs", False), ("pkg", True)]
    finally:
        window.close()


@pytest.mark.parametrize("earlier", [0, 1, 3, 12])
def test_the_chat_follows_an_answer_until_the_user_scrolls_away(tmp_path, embedder, qapp, monkeypatch, earlier):
    """Also below long earlier answers, whose height Qt only estimates at first."""
    from types import SimpleNamespace

    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QTextCursor, QWheelEvent

    from antaigent.gui.panels import Turn
    from antaigent.gui.window import MainWindow

    class StandInTask:
        """Does nothing: the test sends the answer itself."""

        def __init__(self, *args):
            self.event = self.failed = self.finished = SimpleNamespace(connect=lambda f: None, disconnect=lambda: None)
            self.start = self.stop = self.wait = lambda *args: None

    monkeypatch.setattr("antaigent.gui.panels.Task", StandInTask)
    home, project = tmp_path / "home", tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("x = 1\n")
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    Registry(home).touch(project)
    window = MainWindow(Settings(home=home, ollama_url="http://127.0.0.1:9"), project)
    window.resize(1200, 800)
    window.show()
    ask, view = window.ask, window.ask.view
    bar = view.verticalScrollBar()

    def wait(seconds: float) -> None:
        deadline = time.time() + seconds
        while time.time() < deadline:
            qapp.processEvents()
            time.sleep(0.005)

    def stream(n: int, kind: str = "content") -> None:
        for i in range(n):
            ask._on_event(kind, f"Line {i} of the new answer, with enough words to fill some of it.\n\n")
            wait(0.03)
        wait(0.3)

    def wheel(pixels: int) -> None:
        middle = QPointF(view.viewport().rect().center())
        qapp.sendEvent(view.viewport(), QWheelEvent(
            middle, view.viewport().mapToGlobal(middle), QPoint(0, pixels), QPoint(0, pixels),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        ))

    def below() -> int:
        """How much of the chat is below what is shown."""
        height = view.document().documentLayout().documentSize().toSize().height()
        return max(0, height - view.viewport().height()) - bar.value()

    answer = "\n\n".join(f"Paragraph {i}: " + "some words of an answer " * 14 + "\n\n```python\ny = 1\n```" for i in range(10))
    try:
        ask.turns = [Turn(f"Question {i}", answer, done=True) for i in range(earlier)]
        ask.render()
        ask.submit("A follow-up")
        wait(0.3)
        assert below() == 0
        stream(12, "thinking")
        stream(25)
        assert below() == 0 and bar.value() > 0

        # Scrolled up, even a little, it stays there, with what was selected still selected.
        wheel(40)
        place = bar.value()
        assert below() > 0
        if earlier:
            cursor = QTextCursor(view.document())
            cursor.setPosition(5)
            cursor.setPosition(15, QTextCursor.MoveMode.KeepAnchor)
            view.setTextCursor(cursor)
            selected, place = view.textCursor().selectedText(), bar.value()
        stream(5)
        assert bar.value() == place and below() > 0
        assert not earlier or view.textCursor().selectedText() == selected
        # Dragged with the mouse, the scroll bar goes where it's dragged.
        bar.setSliderDown(True)
        for place in (bar.maximum() // 3, bar.maximum() // 2):
            bar.setSliderPosition(place)
            stream(2)
            assert bar.value() == place
        bar.setSliderDown(False)

        # Back at the end it follows again, also when the window changes size.
        bar.setSliderPosition(bar.maximum())
        stream(5)
        assert below() == 0
        window.resize(900, 600)
        wait(0.3)
        assert below() == 0
        ask.task = None
        ask.turns[-1].done = True
        ask.render(follow=True)
        wait(0.3)
        assert below() == 0

        # A saved chat opens at its end.
        ask._save(ask.turns[-1])
        for turn in ask.turns[:-1]:
            window.chats.add_turn(ask.conversation_id, turn)
        chat = ask.conversation_id
        window.new_chat()
        window.open_chat(chat)
        wait(0.3)
        assert below() == 0 and bar.value() > 0
    finally:
        ask.task = None
        window.close()


def test_a_new_workbook_is_shown_as_tables(tmp_path, embedder, qapp):
    from antaigent.gui.panels import Turn
    from antaigent.gui.window import MainWindow
    from antaigent.write.draft import Draft

    home, project = tmp_path / "home", tmp_path / "project"
    project.mkdir()
    (project / "main.py").write_text("x = 1\n")
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    window = MainWindow(Settings(home=home, ollama_url="http://127.0.0.1:9"), project)
    try:
        sheet = {"sheet": "stands", "header": ["id", "age"], "rows": [["<i>S1</i>", "40"], ["S2", "190"]],
                 "changed": [[0, 1]], "total_rows": 18, "total_columns": 20}
        file = Draft(
            "south.xlsx", "{}", b"", "copy of a.xlsx", "- One assumption.", ["`months` is still 12."],
            ["Changed nrows from 12 to 4."], [sheet],
        )
        page = window.ask._turn_html(Turn("a south input", "Only the south.", file=file, done=True))
        assert "18 rows, 20 columns" in page and "&lt;i&gt;S1&lt;/i&gt;" in page and "<i>S1</i>" not in page
        assert "<b>40</b>" in page and "<b>190</b>" not in page  # what changed is marked
        assert "Check:" in page and "Changed nrows from 12 to 4." in page and "One assumption." in page
    finally:
        window.close()


def test_answers_about_antaigent_link_to_its_own_files(tmp_path, embedder, qapp, monkeypatch):
    from antaigent import self_knowledge
    from antaigent.gui.panels import Turn
    from antaigent.gui.window import MainWindow

    home, project, own = tmp_path / "home", tmp_path / "project", tmp_path / "antaigent"
    project.mkdir()
    (project / "main.py").write_text("def run():\n    return 1\n")
    own.mkdir()
    (own / "README.md").write_text("# AntAIgent\n\nAdd folders to .antaiignore to skip them.\n")
    monkeypatch.setattr(self_knowledge, "own_root", lambda: own)
    for root, db in ((project, index_path(home, project)), (own, self_knowledge.own_index_path(home))):
        with Store(db) as store:
            learn(root, store, embedder)
    Registry(home).touch(project)

    window = MainWindow(Settings(home=home, ollama_url="http://127.0.0.1:9"), project)
    try:
        turn = Turn(
            "How do I make antai skip a folder?", "Add it to `.antaiignore` (`AntAIgent/README.md:3`).",
            sources=[("AntAIgent/README.md", 1, 3), ("main.py", 1, 2)], done=True,
        )
        page = window.ask._turn_html(turn)
        assert file_link("AntAIgent/README.md", 3, 3) in page  # the citation in the answer
        assert "2 excerpts (1 from AntAIgent&#x27;s own files)" in page

        window.follow_link(file_link("AntAIgent/README.md", 3, 3))
        assert window.tabs.currentWidget() is window.file
        assert window.file.title.text() == "AntAIgent/README.md"
        assert ".antaiignore" in window.file.code.toPlainText()
        assert window.file.subtitle.text().startswith("Part of AntAIgent itself")

        # As for the project's files, only those in AntAIgent's own index are opened.
        (tmp_path / "secret.txt").write_text("password")
        for bad in ("AntAIgent/../secret.txt", "AntAIgent/missing.md"):
            window.follow_link(file_link(bad, 1, 2))
            assert window.file.path == "AntAIgent/README.md" and "password" not in window.file.code.toPlainText()

        window.follow_link(file_link("main.py", 1, 2))  # the project's own files still open
        assert window.file.title.text() == "main.py"
    finally:
        window.close()
