"""Gather everything worth showing the model for one question.

That is the excerpts from hybrid search, plus (when the index has them) the project
overview, the most relevant file and folder summaries, and code-graph facts about any
symbols or files the question names: where they are defined, what calls them, and
what imports what. For a question about AntAIgent itself, excerpts of AntAIgent's own
files are added too.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..index.store import STOPWORDS, Store, StoredChunk, SymbolRow
from ..ingest.chunking import CODE_LANGUAGES, DOC_EXTENSIONS, NOTEBOOK_EXTENSIONS
from ..ingest.pdf import PDF_EXTENSIONS
from ..ingest.profiling import PROFILE_EXTENSIONS
from ..self_knowledge import PREFIX, search_terms
from .answer import SYSTEM_PROMPT, build_messages
from .keywords import CompleteFn, suggest_terms
from .retrieval import Hit, QueryEmbedder, search

# Excerpts of AntAIgent's own files for a question about it: half of k, and at least this many.
MIN_OWN_HITS = 3
MAX_SYMBOLS = 3
MAX_FILES = 2
MAX_CALLERS = 12
MAX_CALLEES = 20
MAX_SUMMARIES = 6
OVERVIEW_CHARS = 2_500
GRAPH_CHARS = 3_500
SUMMARY_CHARS = 3_000
CODE_KINDS = ("function", "method", "class", "interface", "module", "macro")

_TOKEN = re.compile(r"`?([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)(`|\(\))?")
_FILE_TOKEN = re.compile(r"[\w./\\-]*\w\.[A-Za-z][A-Za-z0-9]{0,6}\b")
_FILE_EXTENSIONS = (
    set(CODE_LANGUAGES) | DOC_EXTENSIONS | NOTEBOOK_EXTENSIONS | PROFILE_EXTENSIONS | PDF_EXTENSIONS
    | {".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".xml", ".html", ".css", ".rst", ".bat", ".cmd"}
)


def _is_file_token(token: str) -> bool:
    return "." in token and "." + token.rsplit(".", 1)[1].lower() in _FILE_EXTENSIONS


@dataclass
class Context:
    messages: list[dict[str, str]]
    hits: list[Hit]  # excerpts given to the model
    symbols: list[str] = field(default_factory=list)  # code symbols recognised in the question
    files: list[str] = field(default_factory=list)  # files recognised in the question
    summaries: list[str] = field(default_factory=list)  # paths whose summaries were included
    terms: str = ""  # search terms the chat model suggested (indexes without embeddings)
    own_excerpts: int = 0  # how many of the hits are from AntAIgent's own files


@dataclass(frozen=True)
class Prompt:
    """How gather builds the prompt. The default answers a question; see write.draft for another."""

    system: str = SYSTEM_PROMPT  # the instructions
    label: str = "Question"  # what the question is called in the prompt
    file_chunks: int = 0  # chunks of each file the question names to include, in order
    files: tuple[str, ...] = ()  # other files to include in the same way
    notes: tuple[tuple[str, str], ...] = ()  # (title, text) sections to put first
    skip: tuple[str, ...] = ()  # files whose excerpts to leave out, as the notes show them
    made: tuple[str, ...] = ()  # files AntAIgent made, whose excerpts are marked as such


def _looks_like_code(token: str, marker: str | None) -> bool:
    return bool(marker) or "_" in token or "." in token or (token != token.lower() and token != token.upper())


def recognise_symbols(store: Store, question: str, limit: int = MAX_SYMBOLS) -> list[str]:
    """Names in the question that are defined in the project, most code-like first."""
    candidates: list[tuple[str, bool]] = []
    for match in _TOKEN.finditer(question):
        token, marker = match.group(1).strip("."), match.group(2)
        if len(token) < 3 or token.lower() in STOPWORDS or _is_file_token(token):
            continue
        candidates.append((token, _looks_like_code(token, marker)))
        if "." in token:
            candidates.append((token.rsplit(".", 1)[-1], True))
    defined = store.defined_names(t for t, _ in candidates)
    chosen: list[str] = []
    for code_like in (True, False):
        for token, is_code in candidates:
            if is_code != code_like or token not in defined or token in chosen:
                continue
            # A plain English word ("validate", "run") only counts if exactly one thing has that name.
            if not is_code and len(store.find_definitions(token, limit=2)) != 1:
                continue
            chosen.append(token)
    # `log` adds nothing once `Logger.log` is chosen.
    chosen = [t for t in chosen if not any(o != t and o.endswith("." + t) for o in chosen)]
    return chosen[:limit]


def recognise_files(store: Store, question: str, limit: int = MAX_FILES) -> list[str]:
    found: list[str] = []
    for token in _FILE_TOKEN.findall(question):
        if not _is_file_token(token):
            continue
        matches = store.match_paths(token, limit=4)
        if matches and len(matches) <= 3 and matches[0] not in found:
            found.append(matches[0])
    return found[:limit]


def _where(ref) -> str:
    return f"{ref.path}:{ref.line} (in {ref.caller or 'module level'})"


def symbol_facts(store: Store, name: str) -> tuple[list[str], list[SymbolRow]]:
    defs = store.find_definitions(name, limit=8)
    if not defs:
        return [], []
    lines: list[str] = []
    if len(defs) == 1:
        d = defs[0]
        lines.append(f"- `{d.qualname}` ({d.kind}) is defined at {d.location}.")
    else:
        listed = ", ".join(f"`{d.qualname}` ({d.kind}) at {d.location}" for d in defs[:5])
        more = f", and {len(defs) - 5} more" if len(defs) > 5 else ""
        lines.append(f"- `{name}` has {len(defs)} definitions: {listed}{more}.")
    refs = store.references_to(name, limit=200)
    if refs:
        shown = ", ".join(_where(r) for r in refs[:MAX_CALLERS])
        more = f", and {len(refs) - MAX_CALLERS} more" if len(refs) > MAX_CALLERS else ""
        lines.append(f"  Referenced or called from {len(refs)} place(s): {shown}{more}.")
    else:
        lines.append("  No calls to it were found by static analysis (it may be unused, an entry point, or called dynamically).")
    if len(defs) == 1 and defs[0].kind in CODE_KINDS:
        d = defs[0]
        callees = list(dict.fromkeys(r.name for r in store.calls_within(d.path, d.qualname)))
        if callees:
            more = f", and {len(callees) - MAX_CALLEES} more" if len(callees) > MAX_CALLEES else ""
            lines.append(f"  It calls: {', '.join(callees[:MAX_CALLEES])}{more}.")
    if len(defs) == 1:
        importers = sorted({i.path for i in store.imported_by(defs[0].path)})
        if importers:
            more = f", and {len(importers) - MAX_CALLERS} more" if len(importers) > MAX_CALLERS else ""
            lines.append(f"  Its file {defs[0].path} is imported by: {', '.join(importers[:MAX_CALLERS])}{more}.")
    return lines, defs


def file_facts(store: Store, path: str) -> list[str]:
    imports = store.imports_of(path)
    resolved = {(i.line, i.module) for i in imports if i.target}
    local = sorted({i.target for i in imports if i.target})
    external = sorted({i.module for i in imports if (i.line, i.module) not in resolved})
    importers = sorted({i.path for i in store.imported_by(path)})
    defs = [d.qualname for d in store.definitions_in(path) if "." not in d.qualname and d.kind in CODE_KINDS]
    lines = [f"- `{path}`:"]
    if defs:
        lines.append(f"  Defines: {', '.join(defs[:25])}{' ...' if len(defs) > 25 else ''}.")
    if local:
        lines.append(f"  Imports project files: {', '.join(local)}.")
    if external:
        lines.append(f"  Imports other modules: {', '.join(external[:25])}.")
    lines.append(f"  Imported by: {', '.join(importers)}." if importers else "  No project file imports it.")
    return lines


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 4].rstrip() + " ..."


def summary_matches(store: Store, vector: np.ndarray | None, k: int = 4) -> list[tuple[str, str]]:
    if vector is None:
        return []
    keys, matrix = store.summary_vectors()
    if not keys or matrix.shape[1] != len(vector):
        return []
    sims = matrix @ vector
    return [keys[i] for i in np.argsort(-sims)[:k]]


_REFERRING = frozenset("it its it's this that these those they them their there he she".split())


def search_text(question: str, history: Sequence[tuple[str, str]] = ()) -> str:
    """What to search for. A short or referring follow-up ("which files import it?") means
    little on its own, so it is searched together with the previous question."""
    if not history:
        return question
    words = re.findall(r"[a-z']+", question.lower())
    if len(words) <= 12 or _REFERRING.intersection(words):
        return f"{history[-1][0]}\n{question}"
    return question


def gather(
    store: Store,
    embedder: QueryEmbedder | None,
    question: str,
    *,
    project: str,
    k: int,
    context_chars: int,
    history: Sequence[tuple[str, str]] = (),
    complete: CompleteFn | None = None,
    own: Store | None = None,
    prompt: Prompt = Prompt(),
) -> Context:
    """`complete` runs the chat model. In an index without embeddings it is asked for
    search terms first, since keyword search alone misses answers worded differently.

    `own` is the index of AntAIgent's own files, for a question about AntAIgent (see
    self_knowledge.own_index). Its best excerpts take turns with the project's, named
    `AntAIgent/<path>` so they can't be mistaken for the project's files.

    `prompt` shapes prompts other than answering a question, such as writing a file."""
    file_chunks = prompt.file_chunks
    query = search_text(question, history)
    ids, _ = store.vectors()
    vector = embedder.embed_query(query) if len(ids) and embedder is not None else None
    terms = suggest_terms(complete, query) if complete is not None and not len(ids) else ""
    searched = f"{query}\n{terms}" if terms else query
    hits = [h for h in search(store, embedder, searched, k, vector=vector) if h.chunk.path not in prompt.skip]
    own_hits = _own_hits(own, embedder, searched, k, vector) if own is not None else []

    symbols = recognise_symbols(store, query)
    files = [f for f in dict.fromkeys([*recognise_files(store, query), *prompt.files]) if f not in prompt.skip]
    graph_lines: list[str] = []
    definition_chunks: list[StoredChunk] = []
    for name in symbols:
        lines, defs = symbol_facts(store, name)
        graph_lines += lines
        for d in defs[:2]:
            chunk = store.chunk_at(d.path, d.start_line)
            if chunk is not None and d.path not in prompt.skip:
                definition_chunks.append(chunk)
    named_chunks: list[StoredChunk] = []
    for path in files:
        graph_lines += file_facts(store, path)
        if file_chunks:
            named_chunks += store.chunks_for_file(path)[:file_chunks]

    # Definitions of the symbols asked about go right after the best match, and so do the
    # files named, moved up if search found them further down.
    named_ids = {c.id for c in named_chunks}
    first, rest = hits[:1], [h for h in hits[1:] if h.chunk.id not in named_ids]
    seen = {h.chunk.id for h in first + rest}
    extra = [Hit(c, 0.0, None, None) for c in definition_chunks + named_chunks if c.id not in seen and not seen.add(c.id)]
    hits = first + extra + rest

    notes: list[tuple[str, str]] = list(prompt.notes)
    overview = store.get_summary("project", "")
    if overview is not None:
        notes.append(("Project overview", _truncate(overview.text, OVERVIEW_CHARS)))
    own_overview = own.get_summary("project", "") if own is not None and own_hits else None
    if own_overview is not None:
        notes.append(("Overview of AntAIgent itself", _truncate(own_overview.text, OVERVIEW_CHARS)))
    if graph_lines:
        notes.append(("Code graph facts (static analysis; may be incomplete)", _truncate("\n".join(graph_lines), GRAPH_CHARS)))

    summary_keys = summary_matches(store, vector)
    for hit in hits[:4]:
        summary_keys.append(("file", hit.chunk.path))
    summary_lines: list[str] = []
    used_summaries: list[str] = []
    for scope, key in dict.fromkeys(summary_keys):
        if len(used_summaries) >= MAX_SUMMARIES:
            break
        s = store.get_summary(scope, key)
        if s is None:
            continue
        label = f"{key}/" if scope == "dir" else key
        summary_lines.append(f"- `{label}`: {s.text}")
        used_summaries.append(label)
    if summary_lines:
        notes.append(("Summaries of relevant files and folders", _truncate("\n".join(summary_lines), SUMMARY_CHARS)))

    # Taking turns, own first, keeps the best of both within the context budget.
    if own_hits:
        hits = [h for pair in itertools.zip_longest(own_hits, hits) for h in pair if h is not None]
    messages, used = build_messages(
        question, hits, project, context_chars, notes=notes, history=history, itself=bool(own_hits),
        system=prompt.system, label=prompt.label, made=prompt.made,
    )
    own_ids = {id(h) for h in own_hits}
    return Context(messages, used, symbols, files, used_summaries, terms, sum(id(h) in own_ids for h in used))


def _own_hits(own: Store, embedder: QueryEmbedder | None, query: str, k: int, vector: np.ndarray | None) -> list[Hit]:
    """The best excerpts of AntAIgent's own files, their paths starting with PREFIX. The
    keyword search leaves out AntAIgent's name, which all of them match."""
    found = search(own, embedder, search_terms(query), max(MIN_OWN_HITS, k // 2), vector=vector)
    return [dataclasses.replace(h, chunk=dataclasses.replace(h.chunk, path=PREFIX + h.chunk.path)) for h in found]
