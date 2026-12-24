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


def _fc_part(name, args, call_id=None, signature=None):
    """A fake response Part carrying a function_call (+ optional thought_signature)."""
    fc = SimpleNamespace(name=name, args=args, id=call_id)
    return SimpleNamespace(function_call=fc, thought_signature=signature)


def _resp(text="", parts=None):
    """A fake GenerateContentResponse: .text plus candidates[0].content.parts."""
    content = SimpleNamespace(parts=parts or [])
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(content=content)])


def test_final_text_response_maps_to_finaltext():
    prov = _provider_with_fake_client(_resp(text="The answer is 42."))

    out = prov.complete_with_tools("sys", [Message("user", "what?")], [SEARCH_TOOL])

    assert isinstance(out, FinalText)
    assert out.text == "The answer is 42."


def test_function_call_response_maps_to_toolcallrequest():
    resp = _resp(parts=[_fc_part("search_document", {"query": "cost"}, "call-1", b"sig")])
    prov = _provider_with_fake_client(resp)

    out = prov.complete_with_tools("sys", [Message("user", "cost?")], [SEARCH_TOOL])

    assert isinstance(out, ToolCallRequest)
    assert len(out.calls) == 1
    call = out.calls[0]
    assert call.name == "search_document"
    assert call.args == {"query": "cost"}
    assert call.id == "call-1"
    # The opaque thought_signature is captured so it can be echoed back next turn.
    assert call.thought_signature == b"sig"


def test_function_call_with_none_args_is_coerced_to_empty_dict():
    resp = _resp(parts=[_fc_part("ping", None, None)])
    prov = _provider_with_fake_client(resp)

    out = prov.complete_with_tools("sys", [Message("user", "hi")], [SEARCH_TOOL])
    assert isinstance(out, ToolCallRequest)
    assert out.calls[0].args == {}


def test_no_candidates_is_treated_as_final_text():
    # A response with no candidates/parts must not explode -> FinalText.
    resp = SimpleNamespace(text="plain answer", candidates=[])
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
            tool_calls=[
                ToolCall(
                    name="search_document",
                    args={"query": "cost"},
                    id="c1",
                    thought_signature=b"sig",
                )
            ],
        ),
        Message("tool", "The cable car is 15000 KRW.", name="search_document", tool_call_id="c1"),
    ]

    contents = prov._to_contents(messages)

    # Gemini only accepts user/model roles — the tool-result turn maps to "user"
    # (role="tool" is rejected by the API with 400 INVALID_ARGUMENT).
    assert [c.role for c in contents] == ["user", "model", "user"]
    # The assistant turn carries a function-call part that preserves the signature.
    fc_parts = [p for p in contents[1].parts if getattr(p, "function_call", None)]
    assert len(fc_parts) == 1
    assert fc_parts[0].thought_signature == b"sig"
    # The tool turn carries a function-response part.
    assert any(getattr(p, "function_response", None) for p in contents[2].parts)


def test_to_contents_omits_signature_when_absent():
    # A ToolCall without a signature must still build a valid function-call part.
    prov = GeminiProvider.__new__(GeminiProvider)
    call = ToolCall(name="calculator", args={"expression": "1+1"})
    messages = [Message("assistant", "", tool_calls=[call])]
    contents = prov._to_contents(messages)
    fc_parts = [p for p in contents[0].parts if getattr(p, "function_call", None)]
    assert len(fc_parts) == 1
    assert fc_parts[0].thought_signature is None


def test_to_gemini_tools_builds_function_declarations():
    prov = GeminiProvider.__new__(GeminiProvider)
    tools = prov._to_gemini_tools([SEARCH_TOOL])

    assert len(tools) == 1
    decls = tools[0].function_declarations
    assert len(decls) == 1
    assert decls[0].name == "search_document"


def test_passes_tools_and_contents_to_client():
    resp = _resp(parts=[_fc_part("search_document", {"query": "x"}, "c")])
    prov = _provider_with_fake_client(resp)

    prov.complete_with_tools("you are helpful", [Message("user", "q")], [SEARCH_TOOL])

    _, kwargs = prov._client.models.generate_content.call_args  # type: ignore[attr-defined]
    assert kwargs["config"].system_instruction == "you are helpful"
    assert kwargs["config"].tools  # tools were attached
    assert len(kwargs["contents"]) == 1  # one user turn mapped through


@pytest.mark.parametrize("empty_text", [None, ""])
def test_empty_final_text_is_empty_string(empty_text):
    prov = _provider_with_fake_client(_resp(text=empty_text))
    out = prov.complete_with_tools("s", [Message("user", "q")], [SEARCH_TOOL])
    assert isinstance(out, FinalText)
    assert out.text == ""
