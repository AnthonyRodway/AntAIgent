"""What AntAIgent knows about itself.

AntAIgent learns its own files (its README and code) into an index of their own. When a
question is about AntAIgent, which is when it names AntAIgent, `antai`, an `ANTAI_`
setting or `.antaiignore`, that index is brought up to date and searched alongside the
project's. So questions about setting up, using or configuring AntAIgent are answered
from its README and code whichever project is open, and the answers follow the code as
it changes.

Only files that changed since the last time are processed, so after the first question
this takes a moment. AntAIgent's own folder isn't added to the list of learned projects,
and its index is separate from the one `antai learn` builds if you learn that folder.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import Settings
from .index.indexer import DocumentEmbedder, ProgressFn, learn
from .index.store import Store
from .projects import index_dir

# How AntAIgent's own files are named in prompts, sources and links, to tell them apart
# from the project's.
PREFIX = "AntAIgent/"

_PACKAGE = Path(__file__).resolve().parent

# "antai", "AntAIgent", "antai-gui", "ANTAI_TOP_K", ".antaiignore", "antai's"
_MENTION = re.compile(r"\bantai(?:gent|ignore|_\w+)?\b", re.IGNORECASE)
# The name on its own: what makes a question about AntAIgent, but useless for finding the
# answer among AntAIgent's files, which are all about it.
_NAME = re.compile(r"\bantai(?:gent)?\b(?!-)", re.IGNORECASE)


def own_root() -> Path:
    """AntAIgent's own folder: the source checkout it runs from when it was installed
    with `pip install -e`, otherwise the installed package."""
    checkout = _PACKAGE.parent.parent
    if _PACKAGE.parent.name == "src" and (checkout / "pyproject.toml").is_file():
        return checkout
    return _PACKAGE


def own_index_path(home: Path) -> Path:
    """Beside the index `antai learn` would build for AntAIgent's folder, but separate from
    it: this one leaves out the tests."""
    return index_dir(home, own_root()) / "itself.db"


def _checkout_file(rel: str) -> bool:
    """The README, pyproject.toml and the code of a source checkout. Not the tests: their
    made-up projects and settings would pass for AntAIgent's own."""
    return rel in ("README.md", "pyproject.toml") or rel.startswith("src/")


def is_about_antaigent(text: str) -> bool:
    return _MENTION.search(text) is not None


def search_terms(question: str) -> str:
    """The question to search AntAIgent's own files with: without the bare name, which every
    one of them matches, but keeping `antai learn`'s "learn" and names like ANTAI_TOP_K."""
    return _NAME.sub(" ", question)


def learn_itself(
    settings: Settings, embedder: DocumentEmbedder | None, progress: ProgressFn | None = None
) -> Store:
    """Bring the index of AntAIgent's own files up to date, and open it."""
    root = own_root()
    store = Store(own_index_path(settings.home))
    try:
        learn(
            root, store, embedder,
            max_file_bytes=settings.max_file_bytes, max_pdf_bytes=settings.max_pdf_bytes,
            chunk_chars=settings.chunk_chars, progress=progress,
            select=None if root == _PACKAGE else _checkout_file,
        )
    except BaseException:
        store.close()
        raise
    return store


def own_index(
    settings: Settings,
    embedder: DocumentEmbedder | None,
    question: str,
    root: Path,
    progress: ProgressFn | None = None,
) -> Store | None:
    """The up-to-date index of AntAIgent's own files, if `question` is about AntAIgent and
    the project `root` isn't AntAIgent's own folder (its index has the files already).
    Otherwise None. Close the store when done."""
    if not is_about_antaigent(question) or index_dir(settings.home, root) == index_dir(settings.home, own_root()):
        return None
    return learn_itself(settings, embedder, progress)
