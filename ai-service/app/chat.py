"""Chat: build a grounded prompt from retrieved chunks and stream the answer."""

from __future__ import annotations

from collections.abc import Iterator

from app.condense import Turn, condense_question
from app.config import settings
from app.events import ChatEvent, CitationsEvent, DoneEvent, TokenEvent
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
    """Phase-2 pipeline: return (token iterator, citations).

    When conversation memory is on and ``history`` is provided, the follow-up is
    first condensed into a standalone query so retrieval searches the real intent;
    recent turns are also passed into the generation prompt so the model can
    resolve references. History never relaxes the "answer only from the retrieved
    context" rule (see SYSTEM_PROMPT).

    This is the fixed, non-agentic path. ``answer_events`` wraps it (and chooses
    the agent when ``settings.agentic`` is on).
    """
    recent = (history or [])[-settings.history_turns :] if settings.conversation_memory else []
    search_query = condense_question(recent, question)
    passages = retrieve(document_id, search_query)
    user_prompt = _build_user_prompt(question, passages, recent)
    provider = get_provider()
    stream = provider.complete_stream(SYSTEM_PROMPT, user_prompt)
    return stream, passages


def answer_events(
    document_id: str, question: str, history: list[Turn] | None = None
) -> Iterator[ChatEvent]:
    """Unified chat-event stream consumed by the /chat SSE route.

    When ``settings.agentic`` is on, delegate to the Phase-3 agent loop (which
    interleaves StepEvents as its tools run); any error there falls back to the
    Phase-2 pipeline, so the agent can only add capability, never break chat.
    Otherwise run the fixed pipeline: one CitationsEvent, then the answer tokens.
    """
    if settings.agentic:
        agent_events = None
        try:
            from app.agent import run_agent_events

            # Materialize the loop up to (and including) citations BEFORE yielding
            # anything, so a loop failure falls back cleanly to the pipeline. The
            # final token stream stays lazy. run_agent_events returns an iterator
            # whose steps+citations are produced eagerly; see its docstring.
            agent_events = run_agent_events(document_id, question, history)
        except Exception:  # noqa: BLE001 — never let agent setup break chat
            agent_events = None
        if agent_events is not None:
            yield from agent_events
            return

    stream, passages = answer_stream(document_id, question, history)
    yield CitationsEvent(citations=passages)
    for token in stream:
        yield TokenEvent(text=token)
    yield DoneEvent()
