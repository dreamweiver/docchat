"""Tests for the Phase-3 tool-calling provider primitive.

``complete_with_tools`` runs one tool-aware turn: given the conversation and the
tools the model may call, it returns either a ToolCallRequest or a FinalText.
These tests inject a fake Gemini client so nothing hits the network, and verify:

* a final-answer response maps to FinalText,
* a function-call response maps to ToolCallRequest with name/args/id,
* neutral Messages (incl. tool-result turns) map to the Gemini content shape,
* ToolSpecs map to function declarations.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.llm.provider import GeminiProvider
from app.llm.tools import (
    FinalText,
    Message,
    ToolCall,
    ToolCallRequest,
    ToolSpec,
)


def _provider_with_fake_client(resp) -> GeminiProvider:
    """A GeminiProvider whose SDK client returns ``resp`` from generate_content."""
    prov = GeminiProvider.__new__(GeminiProvider)  # skip __init__ (no API key needed)
    client = MagicMock()
    client.models.generate_content.return_value = resp
    prov._client = client  # type: ignore[attr-defined]
    return prov


SEARCH_TOOL = ToolSpec(
    name="search_document",
    description="Search the uploaded document for relevant passages.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)


def test_final_text_response_maps_to_finaltext():
    resp = SimpleNamespace(text="The answer is 42.", function_calls=[])
    prov = _provider_with_fake_client(resp)

    out = prov.complete_with_tools("sys", [Message("user", "what?")], [SEARCH_TOOL])

    assert isinstance(out, FinalText)
    assert out.text == "The answer is 42."


def test_function_call_response_maps_to_toolcallrequest():
    fc = SimpleNamespace(name="search_document", args={"query": "cost"}, id="call-1")
    resp = SimpleNamespace(text="", function_calls=[fc])
    prov = _provider_with_fake_client(resp)

    out = prov.complete_with_tools("sys", [Message("user", "cost?")], [SEARCH_TOOL])

    assert isinstance(out, ToolCallRequest)
    assert len(out.calls) == 1
    call = out.calls[0]
    assert call.name == "search_document"
    assert call.args == {"query": "cost"}
    assert call.id == "call-1"


def test_function_call_with_none_args_is_coerced_to_empty_dict():
    fc = SimpleNamespace(name="ping", args=None, id=None)
    resp = SimpleNamespace(text="", function_calls=[fc])
    prov = _provider_with_fake_client(resp)

    out = prov.complete_with_tools("sys", [Message("user", "hi")], [SEARCH_TOOL])
    assert isinstance(out, ToolCallRequest)
    assert out.calls[0].args == {}


def test_missing_function_calls_attr_is_treated_as_final_text():
    # A response object without a function_calls attribute must not explode.
    resp = SimpleNamespace(text="plain answer")
    prov = _provider_with_fake_client(resp)

    out = prov.complete_with_tools("sys", [Message("user", "q")], [SEARCH_TOOL])
    assert isinstance(out, FinalText)
    assert out.text == "plain answer"


def test_to_contents_maps_roles_and_tool_turns():
    prov = GeminiProvider.__new__(GeminiProvider)
    messages = [
        Message("user", "how much does it cost?"),
        Message(
            "assistant",
            "",
            tool_calls=[ToolCall(name="search_document", args={"query": "cost"}, id="c1")],
        ),
        Message("tool", "The cable car is 15000 KRW.", name="search_document", tool_call_id="c1"),
    ]

    contents = prov._to_contents(messages)

    assert [c.role for c in contents] == ["user", "model", "tool"]
    # The assistant turn carries a function-call part.
    assert any(getattr(p, "function_call", None) for p in contents[1].parts)
    # The tool turn carries a function-response part.
    assert any(getattr(p, "function_response", None) for p in contents[2].parts)


def test_to_gemini_tools_builds_function_declarations():
    prov = GeminiProvider.__new__(GeminiProvider)
    tools = prov._to_gemini_tools([SEARCH_TOOL])

    assert len(tools) == 1
    decls = tools[0].function_declarations
    assert len(decls) == 1
    assert decls[0].name == "search_document"


def test_passes_tools_and_contents_to_client():
    fc = SimpleNamespace(name="search_document", args={"query": "x"}, id="c")
    resp = SimpleNamespace(text="", function_calls=[fc])
    prov = _provider_with_fake_client(resp)

    prov.complete_with_tools("you are helpful", [Message("user", "q")], [SEARCH_TOOL])

    _, kwargs = prov._client.models.generate_content.call_args  # type: ignore[attr-defined]
    assert kwargs["config"].system_instruction == "you are helpful"
    assert kwargs["config"].tools  # tools were attached
    assert len(kwargs["contents"]) == 1  # one user turn mapped through


@pytest.mark.parametrize("empty_text", [None, ""])
def test_empty_final_text_is_empty_string(empty_text):
    resp = SimpleNamespace(text=empty_text, function_calls=[])
    prov = _provider_with_fake_client(resp)
    out = prov.complete_with_tools("s", [Message("user", "q")], [SEARCH_TOOL])
    assert isinstance(out, FinalText)
    assert out.text == ""
