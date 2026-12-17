"""Chat: build a grounded prompt from retrieved chunks and stream the answer."""

from __future__ import annotations

from collections.abc import Iterator

from app.llm.provider import get_provider
from app.retrieve import Retrieved, retrieve

SYSTEM_PROMPT = """You are DocChat, a careful assistant that answers questions \
about an uploaded document.

Rules:
- Answer ONLY using the provided context passages.
- If the answer is not in the context, say "I couldn't find that in the document." \
Do not guess.
- Cite the page number(s) you used, e.g. "(p. 4)".
"""


def _format_pages(p: Retrieved) -> str:
    return f"p. {p.page_start}" if p.page_start == p.page_end else f"p. {p.page_start}-{p.page_end}"


def _build_user_prompt(question: str, passages: list[Retrieved]) -> str:
    context_blocks = []
    for i, p in enumerate(passages, start=1):
        context_blocks.append(f"[Passage {i} | {_format_pages(p)}]\n{p.content}")
    context = "\n\n".join(context_blocks)
    return f"Context:\n{context}\n\nQuestion: {question}"


def answer_stream(document_id: str, question: str) -> tuple[Iterator[str], list[Retrieved]]:
    """Return (token iterator, citations). Caller streams the tokens via SSE."""
    passages = retrieve(document_id, question)
    user_prompt = _build_user_prompt(question, passages)
    provider = get_provider()
    stream = provider.complete_stream(SYSTEM_PROMPT, user_prompt)
    return stream, passages
