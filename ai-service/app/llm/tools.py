"""Provider-neutral tool-calling types.

Phase 3 turns the fixed retrieve→generate pipeline into an agent loop: the model
is offered *tools* and either calls one or returns a final answer. These
dataclasses are the vendor-agnostic contract between the agent loop and the
provider — so `app/agent.py` and its tests never import a vendor SDK. Only the
concrete provider in `app/llm/provider.py` maps these to/from the Gemini shapes.

A conversation turn is a ``Message``; a tool the model may call is described by a
``ToolSpec`` (JSON-schema parameters). One provider round-trip returns a
``ToolCallRequest`` (the model wants to call tools) or a ``FinalText`` (it's
done). After executing a call, the loop appends its ``ToolResult`` and goes
again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass
class Message:
    """One turn in the agent conversation.

    ``tool_calls`` is set on an assistant turn that requested tools; ``name`` +
    ``tool_call_id`` identify a ``role="tool"`` turn carrying a tool's output.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    name: str | None = None
    tool_call_id: str | None = None


@dataclass
class ToolSpec:
    """A tool the model may call. ``parameters`` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """A single tool invocation the model asked for.

    ``thought_signature`` is an opaque provider token attached to the model's
    function-call part. Some providers (Gemini) REQUIRE it to be echoed back
    verbatim when the call is replayed in the next turn's history, or they reject
    the request. The agent treats it as a black box: store it, pass it back
    untouched. It is never inspected or constructed outside the provider.
    """

    name: str
    args: dict[str, Any]
    id: str | None = None
    thought_signature: bytes | None = None


@dataclass
class ToolResult:
    """The output of executing a ToolCall, fed back to the model."""

    name: str
    content: str
    tool_call_id: str | None = None


@dataclass
class ToolCallRequest:
    """Provider result: the model wants to call one or more tools."""

    calls: list[ToolCall]


@dataclass
class FinalText:
    """Provider result: the model produced a final answer, no tool needed."""

    text: str


# A single tool-aware round-trip yields exactly one of these.
ToolTurn = ToolCallRequest | FinalText
