"""Typed chat-stream events shared by the Phase-2 pipeline and the Phase-3 agent.

Both ``chat.answer_events`` (the fixed pipeline) and ``agent.run_agent_events``
(the tool-use loop) yield this same event stream, and ``main.py`` renders each
event to one SSE frame. Unifying on a single event type lets the agent interleave
``StepEvent``s ("searching…", "calculating…") with the answer tokens — something
the older ``(token_iterator, citations)`` return shape could not express, since
it forced citations to be known up front.

Event order guarantees for a turn:
- zero or more ``StepEvent`` (agent path only; the fixed pipeline emits none),
- exactly one ``CitationsEvent`` (possibly empty),
- zero or more ``TokenEvent`` (the streamed answer),
- exactly one ``DoneEvent`` last.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.retrieve import Retrieved


@dataclass
class StepEvent:
    """An agent tool invocation, surfaced live so the UI can show progress."""

    tool: str
    summary: str


@dataclass
class CitationsEvent:
    """The source passages backing the answer (rendered as citation chips)."""

    citations: list[Retrieved] = field(default_factory=list)


@dataclass
class TokenEvent:
    """One streamed chunk of the answer text."""

    text: str


@dataclass
class DoneEvent:
    """Terminal marker — the stream is complete."""


ChatEvent = StepEvent | CitationsEvent | TokenEvent | DoneEvent
