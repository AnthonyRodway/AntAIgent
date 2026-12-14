"""Without an embedding model (ANTAI_EMBED_MODEL=none) the index holds no vectors, search uses
keywords, and the chat model suggests the keywords."""

from typer.testing import CliRunner

from antaigent.cli import app
from antaigent.index import indexer
from antaigent.index.indexer import learn
from antaigent.index.store import Store
from antaigent.llm.backend import ModelError
from antaigent.projects import Registry, index_path
from antaigent.query.context import gather
from antaigent.query.keywords import MAX_TERMS_CHARS, MAX_TERMS_TOKENS, suggest_terms
from antaigent.query.retrieval import search

runner = CliRunner()


def make_project(root):
    (root / "src").mkdir(parents=True)
    (root / "src" / "auth.py").write_text(
        "def check_password(user, secret):\n"
        "    '''Compare a login attempt with the stored hash.'''\n"
        "    return verify_hash(user.password_hash, secret)\n"
    )
    (root / "src" / "growth.py").write_text("def compute_growth_curve(age, site_index):\n    return site_index * age ** 0.5\n")
    (root / "README.md").write_text("# Forest model\n\nSimulates carbon pools over time.\n")


def test_learning_without_an_embedding_model_stores_no_vectors(tmp_path, embedder, monkeypatch):
    monkeypatch.setattr(indexer, "KEYWORD_BATCH_CHUNKS", 1)  # several batches, even for a small project
    project = tmp_path / "project"
    make_project(project)
    with Store(tmp_path / "index.db") as store:
        report = learn(project, store, None, chunk_chars=500)
        assert report.added == 3 and report.chunks == store.stats()["chunks"] > 0
        assert len(store.vectors()[0]) == 0
        assert store.get_meta("signature").startswith("none|")

        hits = search(store, None, "growth curve", k=3)
        assert hits[0].chunk.path == "src/growth.py" and hits[0].vector_rank is None

        # Adding an embedding model later rebuilds the index, with a vector for every chunk.
        again = learn(project, store, embedder, chunk_chars=500)
        assert again.rebuilt and len(store.vectors()[0]) == store.stats()["chunks"]


def test_the_chat_model_suggests_search_terms_when_there_are_no_embeddings(tmp_path, embedder):
    project = tmp_path / "project"
    make_project(project)
    question = "How do people sign in?"  # shares no words with auth.py
    calls = []

    def complete(messages, max_tokens):
        calls.append(messages)
        assert max_tokens == MAX_TERMS_TOKENS  # a model can otherwise list terms for minutes
        return "login\n  password   check_password authenticate"

    with Store(tmp_path / "keywords.db") as store:
        learn(project, store, None, chunk_chars=500)
        assert gather(store, None, question, project="p", k=3, context_chars=10_000).hits == []
        context = gather(store, None, question, project="p", k=3, context_chars=10_000, complete=complete)
    assert context.hits[0].chunk.path == "src/auth.py"
    assert context.terms == "login password check_password authenticate"
    assert calls[0][-1] == {"role": "user", "content": question}

    # With embeddings, the chat model isn't asked.
    with Store(tmp_path / "vectors.db") as store:
        learn(project, store, embedder, chunk_chars=500)
        assert gather(store, embedder, question, project="p", k=3, context_chars=10_000, complete=complete).terms == ""
    assert len(calls) == 1


def test_search_terms_fall_back_to_the_question_when_the_model_fails():
    def offline(messages, max_tokens):
        raise ModelError("Can't reach the model")

    assert suggest_terms(offline, "where is the config read?") == ""
    assert len(suggest_terms(lambda messages, max_tokens: "term " * 500, "q")) <= MAX_TERMS_CHARS


def test_commands_without_an_embedding_model(tmp_path, monkeypatch, embedder):
    home, project = tmp_path / "home", tmp_path / "project"
    make_project(project)
    monkeypatch.setenv("ANTAI_HOME", str(home))
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("ANTAI_EMBED_MODEL", "none")
    monkeypatch.setenv("ANTAI_OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens there
    with Store(index_path(home, project)) as store:
        learn(project, store, embedder)
    Registry(home).touch(project)

    # An index with embeddings needs relearning before it's searched by keyword only.
    mismatch = runner.invoke(app, ["search", "growth", "-p", str(project)])
    assert mismatch.exit_code == 1
    assert "embedding model fake-embed, but no embedding model (keyword search only) is configured" in mismatch.output

    # Learning and searching by keyword need no model, so they work with Ollama not running.
    relearn = runner.invoke(app, ["learn", str(project)])
    assert relearn.exit_code == 0, relearn.output
    found = runner.invoke(app, ["search", "growth", "-p", str(project)])
    assert found.exit_code == 0, found.output
    assert "src/growth.py" in found.output and "Keyword search only" in found.output
    status = runner.invoke(app, ["status", "-p", str(project)])
    assert "none (keyword search only)" in status.output
