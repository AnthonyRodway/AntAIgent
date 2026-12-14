"""AntAIgent learns its own files, and answers questions about itself from them in any project."""

import pytest

from antaigent import self_knowledge
from antaigent.config import Settings
from antaigent.index.indexer import learn
from antaigent.index.store import Store
from antaigent.projects import index_path
from antaigent.query.answer import ITSELF_PROMPT
from antaigent.query.context import gather
from antaigent.self_knowledge import PREFIX, is_about_antaigent, own_index, own_root, search_terms


@pytest.mark.parametrize("question", [
    "How do I make antai skip a folder?",
    "What does ANTAI_TOP_K do?",
    "how does .antaiignore work",
    "Can AntAIgent read Excel files?",
    "why is antai's first answer slow",
    "does antai-gui need a console?",
])
def test_questions_that_name_antaigent_are_about_it(question):
    assert is_about_antaigent(question)


@pytest.mark.parametrize("question", [
    "How is the growth curve computed?",
    "Where is the antenna configured?",
    "What does Santai do?",
    "",
])
def test_other_questions_are_not(question):
    assert not is_about_antaigent(question)


def test_its_own_files_are_searched_without_its_name():
    # Every one of AntAIgent's files is about AntAIgent, so the name finds nothing in particular.
    assert search_terms("How does antai learn? Ask AntAIgent.").split() == ["How", "does", "learn?", "Ask", "."]
    kept = "Does antai-gui use ANTAI_TOP_K or .antaiignore?"
    assert search_terms(kept) == kept


def test_its_own_folder_is_the_checkout_it_runs_from():
    root = own_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "antaigent" / "self_knowledge.py").is_file()


class CountingEmbedder:
    """The fake embedder, counting the chunks it embeds."""

    def __init__(self, embedder):
        self.inner, self.model, self.batch_size = embedder, embedder.model, embedder.batch_size
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A stand-in for AntAIgent's own folder, and a project that has nothing to do with it."""
    own, project = tmp_path / "antaigent", tmp_path / "project"
    (own / "src").mkdir(parents=True)
    (own / "tests").mkdir()
    (own / "README.md").write_text(
        "# AntAIgent\n\n## Skipped files\n\n"
        "To skip a folder when learning, add a .antaiignore file with gitignore syntax, such as archive/.\n"
    )
    (own / "src" / "config.py").write_text("TOP_K = 12  # excerpts retrieved per question, ANTAI_TOP_K\n")
    (own / "tests" / "test_skip.py").write_text("def test_skip():\n    write('.antaiignore', 'skip a folder when learning')\n")
    (own / "LICENSE").write_text("Permission to skip a folder is granted.\n")
    (project / "model").mkdir(parents=True)
    (project / "model" / "growth.py").write_text("def growth_curve(age):\n    return age ** 0.5\n")
    monkeypatch.setattr(self_knowledge, "own_root", lambda: own)
    return own, project


def test_a_question_about_antaigent_is_answered_from_its_own_files(tmp_path, folders, embedder):
    own, project = folders
    home = tmp_path / "home"
    settings = Settings(home=home, chunk_chars=500)
    counting = CountingEmbedder(embedder)
    question = "How do I make antai skip a folder when learning?"

    with Store(index_path(home, project)) as store:
        learn(project, store, embedder, chunk_chars=500)
        with own_index(settings, counting, question, project) as own_store:
            context = gather(store, embedder, question, project="project", k=4, context_chars=10_000, own=own_store)
        first = counting.embedded

        assert context.hits[0].chunk.path == f"{PREFIX}README.md"  # own excerpts first, taking turns
        assert any(h.chunk.path == "model/growth.py" for h in context.hits)
        # Its README and code, but not its tests, whose made-up material isn't about AntAIgent.
        with Store(self_knowledge.own_index_path(home)) as own_store:
            assert set(own_store.files()) == {"README.md", "src/config.py"}
        assert not index_path(home, own).exists()  # separate from the index `antai learn` would build
        assert context.own_excerpts == sum(h.chunk.path.startswith(PREFIX) for h in context.hits) >= 1
        system, prompt = context.messages[0]["content"], context.messages[-1]["content"]
        assert ITSELF_PROMPT in system
        assert f"### {PREFIX}README.md:1-" in prompt and ".antaiignore" in prompt

        # It isn't listed as a learned project, and later questions only process changes.
        assert not (home / "projects.json").exists()
        with own_index(settings, counting, question, project):
            pass
        assert counting.embedded == first > 0
        (own / "README.md").write_text("# AntAIgent\n\nAdd folders to .antaiignore to skip them.\n")
        with own_index(settings, counting, question, project) as own_store:
            assert "Add folders to .antaiignore" in own_store.chunks_for_file("README.md")[0].text
        assert counting.embedded > first

        # Questions about the project don't involve AntAIgent's own files.
        plain = gather(store, embedder, "How is growth computed?", project="project", k=4, context_chars=10_000)
        assert plain.own_excerpts == 0 and ITSELF_PROMPT not in plain.messages[0]["content"]
        assert not any(h.chunk.path.startswith(PREFIX) for h in plain.hits)


def test_its_own_files_are_used_only_when_needed(tmp_path, folders, embedder):
    own, project = folders
    settings = Settings(home=tmp_path / "home")
    assert own_index(settings, embedder, "How is growth computed?", project) is None
    # Asking about AntAIgent in AntAIgent's own folder: the project's index has its files already.
    assert own_index(settings, embedder, "How does antai learn?", own) is None
    assert not (tmp_path / "home").exists()


def test_without_an_embedding_model_its_own_files_are_searched_by_keyword(tmp_path, folders, embedder):
    own, project = folders
    home = tmp_path / "home"
    settings = Settings(home=home, embed_model="none")
    question = "Which antai setting sets TOP_K?"
    with Store(index_path(home, project)) as store:
        learn(project, store, None)
        with own_index(settings, None, question, project) as own_store:
            assert len(own_store.vectors()[0]) == 0
            context = gather(store, None, question, project="project", k=4, context_chars=10_000, own=own_store)
    assert context.hits[0].chunk.path == f"{PREFIX}src/config.py"
