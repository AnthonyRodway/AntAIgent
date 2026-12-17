"""Background jobs for the desktop app.

Each job runs on its own thread with its own database connection (SQLite connections
can't be shared between threads) and reports back to the window through Qt signals.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from ..config import Settings
from ..index.indexer import learn
from ..index.store import Store
from ..index.summarize import summarize
from ..index.watch import watch
from ..llm.backend import Backend, open_backend
from ..llm.embed import make_embedder
from ..projects import Registry, index_path
from ..query.context import Prompt, gather, search_text
from ..query.retrieval import search
from ..self_knowledge import own_index
from ..write.draft import Draft, prepare, produce
from ..write.plan import plan_reply


class Cancelled(Exception):
    pass


class Task(QThread):
    """Runs `fn(task)` on a worker thread. `fn` reports through the task's signals."""

    progress = Signal(int, int, str)
    event = Signal(str, object)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[Task], Any], parent=None):
        super().__init__(parent)
        self._fn = fn
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    @property
    def stopping(self) -> bool:
        return self.stop_event.is_set()

    def run(self) -> None:
        try:
            result = self._fn(self)
        except Cancelled:
            self.succeeded.emit(None)
        except Exception as exc:  # shown to the user rather than lost on a background thread
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.succeeded.emit(result)


def _client(settings: Settings, *models: str | None) -> Backend:
    """A client for the model backend, after checking it has `models` (None, for no
    embedding model, is skipped). Use it in a `with` block."""
    client = open_backend(settings)
    try:
        missing = client.missing([m for m in models if m])
    except Exception:
        client.close()
        raise
    if missing:
        client.close()
        raise RuntimeError(
            f"{client.name} doesn't have {', '.join(missing)} yet. Download with: "
            + "; ".join(client.download_commands(missing))
        )
    return client


def learn_job(settings: Settings, root: Path, full: bool = False):
    def run(task: Task):
        def progress(done: int, total: int, current: str) -> None:
            if task.stopping:
                raise Cancelled
            task.progress.emit(done, total, current)

        with _client(settings, settings.embedding) as client, Store(index_path(settings.home, root)) as store:
            report = learn(
                root, store, make_embedder(client, settings),
                max_file_bytes=settings.max_file_bytes, max_pdf_bytes=settings.max_pdf_bytes,
                chunk_chars=settings.chunk_chars, full=full, progress=progress,
            )
        Registry(settings.home).touch(root)
        return report

    return run


def summarize_job(settings: Settings, root: Path):
    def run(task: Task):
        with _client(settings, settings.embedding, settings.summarizer) as client:

            def complete(messages: list[dict[str, str]]) -> str:
                return client.complete(settings.summarizer, messages, think=settings.think)[0]

            with Store(index_path(settings.home, root)) as store:
                return summarize(
                    root.name, store, make_embedder(client, settings), complete,
                    model=settings.summarizer,
                    progress=lambda done, total, current: task.progress.emit(done, total, current),
                    should_stop=lambda: task.stopping,
                )

    return run


_EFFORTS = ("low", "medium", "high")


def _writing_effort(settings: Settings, think: str) -> str:
    """The chosen effort, but no higher than ANTAI_WRITE_THINK: see config.py for why."""
    if think in _EFFORTS and settings.write_think in _EFFORTS:
        return min(think, settings.write_think, key=_EFFORTS.index)
    return settings.write_think


def ask_job(
    settings: Settings,
    root: Path,
    question: str,
    history: Sequence[tuple[str, str]],
    think: str,
    files: Sequence[Draft] = (),
    made: Sequence[str] = (),
    requests: Sequence[str] = (),
):
    """Answer `question`, or make or change the file it asks for. `files` are those made in
    the chat, the latest first, which the question may want changed, and `made` the project's
    files that were made in any chat. `requests` are the chat's earlier messages that asked for
    a file. Making a file emits "plan", then what
    write.draft.produce yields; the file isn't saved."""

    def run(task: Task):
        with _client(settings, settings.embedding, settings.chat_model) as client:
            embedder = make_embedder(client, settings)

            def complete(messages: list[dict[str, str]], max_tokens: int | None) -> str:
                return client.complete(settings.chat_model, messages, think=settings.think, max_tokens=max_tokens)[0]

            def learning(done: int, total: int, current: str) -> None:
                if total:  # only when some of AntAIgent's own files changed
                    task.event.emit("learning", (done, total))

            # A short or referring follow-up ("and how do I turn it off?") is about AntAIgent
            # when the question it follows was: it's searched together with that question.
            own = own_index(settings, embedder, search_text(question, history), root, learning)
            with nullcontext() if own is None else own, Store(index_path(settings.home, root)) as store:
                plan = plan_reply(client, settings.chat_model, store, question, history, files, made)
                if task.stopping:
                    raise Cancelled
                if plan is None:
                    context = gather(
                        store, embedder, question,
                        project=root.name, k=settings.top_k, context_chars=settings.context_chars, history=history,
                        complete=complete, own=own, prompt=Prompt(made=tuple(made)),
                    )
                else:
                    task.event.emit("plan", plan)
                    work = prepare(
                        store, embedder, question, plan,
                        root=root, k=settings.top_k, context_chars=settings.context_chars, history=history,
                        files=files, made=made, requests=requests, complete=complete, own=own,
                    )
                    context = work.context
            task.event.emit("context", context)
            if not context.hits and (plan is None or work.template is None):
                raise RuntimeError("The index is empty, so there's nothing to answer from.")
            if plan is None:
                stream = client.chat(settings.chat_model, context.messages, think=think)
            else:
                stream = produce(client, settings.chat_model, work, _writing_effort(settings, think))
            try:
                for kind, payload in stream:
                    if task.stopping:
                        break
                    task.event.emit(kind, payload)
            finally:
                stream.close()  # closing the stream makes the model stop generating

    return run


def search_job(settings: Settings, root: Path, query: str, k: int):
    def run(task: Task):
        with _client(settings, settings.embedding) as client, Store(index_path(settings.home, root)) as store:
            return search(store, make_embedder(client, settings), query, k)

    return run


def status_job(settings: Settings):
    def run(task: Task):
        with open_backend(settings, timeout=10) as client:
            missing = client.missing([m for m in (settings.chat_model, settings.embedding) if m])
            return {
                "version": client.version(),
                "missing": missing,
                "download": client.download_commands(missing) if missing else [],
                "loaded": client.loaded(),
            }

    return run


def warm_up(settings: Settings) -> threading.Thread:
    """Start loading the embedding and chat models, so a question typed meanwhile is
    answered without waiting for them: a cold start of a 20B model takes 10-20 seconds.

    A daemon thread rather than a Task: it touches no Qt objects, reports nothing, and
    mustn't keep the app open while the backend finishes loading."""

    def run() -> None:
        try:
            with open_backend(settings) as client:
                if settings.embedding:
                    client.embed(settings.embedding, [])
                client.load(settings.chat_model)
        except Exception:  # only a head start: the question itself loads whatever is missing
            pass

    thread = threading.Thread(target=run, name="antai-warm-up", daemon=True)
    thread.start()
    return thread


def watch_job(root: Path, poll: bool = False):
    def run(task: Task):
        watch(root, lambda paths: task.event.emit("changed", sorted(paths)), stop_event=task.stop_event, poll=poll)

    return run
