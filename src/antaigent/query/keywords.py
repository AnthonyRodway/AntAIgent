"""Search terms suggested by the chat model, for indexes without embeddings.

Keyword search only finds chunks that share words with the question. Asking the chat
model first which words the answer is likely to contain (identifiers, synonyms, the
names programmers use) finds much of what embedding search would.
"""

from __future__ import annotations

from collections.abc import Callable

from ..llm.backend import ModelError

KEYWORD_PROMPT = """\
You help search one project folder (code, documents and data files) with a keyword \
search engine. Reply with search terms only, on one line: 5 to 15 words or identifiers \
that are likely to appear in the files that answer the question. Include synonyms and \
the names programmers usually use: for a question about signing in, for example, \
login authenticate session password token. No sentences and no explanations."""

MAX_TERMS_CHARS = 400
# Enough for brief reasoning and a line of terms. Without a cap, a model sometimes keeps
# listing terms for minutes.
MAX_TERMS_TOKENS = 400

# Runs the chat model: (messages, max_tokens) -> the reply.
CompleteFn = Callable[[list[dict[str, str]], "int | None"], str]


def keyword_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": KEYWORD_PROMPT}, {"role": "user", "content": question}]


def suggest_terms(complete: CompleteFn, question: str) -> str:
    """Search terms for `question`, on one line. "" if the model fails: the search then
    uses the question's own words, and answering reports the model's error."""
    try:
        reply = complete(keyword_messages(question), MAX_TERMS_TOKENS)
    except ModelError:
        return ""
    return " ".join(reply.split())[:MAX_TERMS_CHARS]
