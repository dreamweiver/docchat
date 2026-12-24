"""Chat: build a grounded prompt from retrieved chunks and stream the answer."""

from __future__ import annotations

from collections.abc import Iterator

from app.condense import Turn, condense_question
from app.config import settings
from app.llm.provider import get_provider
from app.retrieve import Retrieved, retrieve

SYSTEM_PROMPT = """You are DocChat, a careful assistant that answers questions \
about an uploaded document.

Rules:
- Answer ONLY using the provided context passages.
- If the answer is not in the context, say "I couldn't find that in the document." \
Do not guess.
- Cite the page number(s) you used, e.g. "(p. 4)".
- Chat history (if shown) is only to resolve what the question refers to. It is \
NOT a source — never answer from it, only from the context passages.
"""


def _format_pages(p: Retrieved) -> str:
    return f"p. {p.page_start}" if p.page_start == p.page_end else f"p. {p.page_start}-{p.page_end}"


def _format_history(history: list[Turn]) -> str:
    lines = [f"{t.role.capitalize()}: {t.content}" for t in history]
    return "\n".join(lines)


def _build_user_prompt(
    question: str, passages: list[Retrieved], history: list[Turn] | None = None
) -> str:
    context_blocks = []
    for i, p in enumerate(passages, start=1):
        context_blocks.append(f"[Passage {i} | {_format_pages(p)}]\n{p.content}")
    context = "\n\n".join(context_blocks)

    history_section = ""
    if history:
        history_section = f"Chat history:\n{_format_history(history)}\n\n"

    return f"{history_section}Context:\n{context}\n\nQuestion: {question}"


def answer_stream(
    document_id: str, question: str, history: list[Turn] | None = None
) -> tuple[Iterator[str], list[Retrieved]]:
    """Return (token iterator, citations). Caller streams the tokens via SSE.

    When ``settings.agentic`` is on, delegate to the Phase-3 tool-use agent loop;
    any error there falls back to the Phase-2 pipeline below, so the agent can
    only add capability, never break chat.

    Phase-2 path: when conversation memory is on and ``history`` is provided, the
    follow-up is first condensed into a standalone query so retrieval searches the
    real intent; recent turns are also passed into the generation prompt so the
    model can resolve references. History never relaxes the "answer only from the
    retrieved context" rule (see SYSTEM_PROMPT).
    """
    if settings.agentic:
        try:
            from app.agent import run_agent

            return run_agent(document_id, question, history)
        except Exception:  # noqa: BLE001 — never let the agent loop break chat
            pass  # fall through to the proven Phase-2 pipeline

    recent = (history or [])[-settings.history_turns :] if settings.conversation_memory else []
    search_query = condense_question(recent, question)
    passages = retrieve(document_id, search_query)
    user_prompt = _build_user_prompt(question, passages, recent)
    provider = get_provider()
    stream = provider.complete_stream(SYSTEM_PROMPT, user_prompt)
    return stream, passages
