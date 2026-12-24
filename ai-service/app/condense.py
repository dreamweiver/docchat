"""Conversation memory: condense a follow-up into a standalone question.

A context-dependent follow-up ("what about its cost?", "and in Europe?") is
useless to the retrieval arms on its own — the vector and keyword searches need
the real intent, not a dangling pronoun. Before retrieval we therefore rewrite
the follow-up into a self-contained query using the recent chat history.

This is fail-safe, like re-ranking: with no history, or on any LLM error or an
empty rewrite, the original question is returned unchanged. Condensing can only
help retrieval, never break it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.config import settings
from app.llm.provider import get_provider

Role = Literal["user", "assistant"]


@dataclass
class Turn:
    """One prior chat message. Role + text only — no ids, no citations."""

    role: Role
    content: str


_CONDENSE_SYSTEM = (
    "You rewrite a user's latest message into a single, standalone question that "
    "can be understood without the chat history. Resolve pronouns and references "
    "(it, that, they, the former) using the history. If the latest message is "
    "already self-contained, return it unchanged. Return ONLY the rewritten "
    "question as plain text — no preamble, no quotes, no explanation."
)


def _format_history(history: list[Turn]) -> str:
    lines = [f"{t.role.capitalize()}: {t.content}" for t in history]
    return "\n".join(lines)


def _build_condense_prompt(history: list[Turn], question: str) -> str:
    return (
        f"Chat history:\n{_format_history(history)}\n\n"
        f"Latest message: {question}\n\n"
        "Standalone question:"
    )


def condense_question(history: list[Turn], question: str) -> str:
    """Rewrite ``question`` into a standalone query using ``history``.

    Returns the original ``question`` unchanged when there is no history, when
    conversation memory is disabled, or when the LLM call fails or yields an
    empty result — so retrieval always has a usable query.
    """
    if not settings.conversation_memory or not history:
        return question

    recent = history[-settings.history_turns :]
    provider = get_provider()
    prompt = _build_condense_prompt(recent, question)
    try:
        rewritten = provider.complete(_CONDENSE_SYSTEM, prompt)
    except Exception:  # noqa: BLE001 — condensing must never break retrieval
        return question
    rewritten = rewritten.strip()
    return rewritten or question
