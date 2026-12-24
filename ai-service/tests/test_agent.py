"""Tests for the Phase-3 agent loop — mocked provider + retrieve (CI-safe).

The agent offers a search_document tool and loops: call the model, execute any
tool calls, feed results back, until a final answer (or the iteration cap). The
final answer is streamed via complete_stream over the gathered passages. These
tests script the provider's tool turns and stub retrieve, so nothing hits Gemini
or Postgres.
"""

from __future__ import annotations

import app.agent as agent_mod
from app.agent import _dedupe_passages, _dispatch_tool, run_agent
from app.condense import Turn
from app.llm.tools import FinalText, ToolCall, ToolCallRequest
from app.retrieve import Retrieved


class _ScriptedProvider:
    """Returns queued ToolTurns from complete_with_tools; records final stream call."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.tool_turn_calls = 0
        self.stream_prompt = None

    def complete_with_tools(self, system, messages, tools):
        self.tool_turn_calls += 1
        if self._turns:
            return self._turns.pop(0)
        return FinalText(text="")  # safety: default to done

    def complete_stream(self, system, user):
        self.stream_prompt = (system, user)
        yield "final "
        yield "answer"


def _patch(monkeypatch, provider, retrieve_fn):
    monkeypatch.setattr(agent_mod, "get_provider", lambda: provider)
    monkeypatch.setattr(agent_mod, "retrieve", retrieve_fn)


def _search(query: str, call_id: str) -> ToolCallRequest:
    """A one-call search_document request (keeps test lines short)."""
    call = ToolCall(name="search_document", args={"query": query}, id=call_id)
    return ToolCallRequest(calls=[call])


# --- helpers -----------------------------------------------------------------


def test_dispatch_search_with_no_results_reports_empty(monkeypatch):
    monkeypatch.setattr(agent_mod, "retrieve", lambda doc, q: [])
    call = ToolCall(name="search_document", args={"query": "zzz"})
    text, passages = _dispatch_tool(call, "doc-1")
    assert passages == []
    assert "No matching passages" in text


def test_dedupe_passages_keeps_first_occurrence_and_order():
    a = Retrieved("Alpha", 1, 1, 0.9)
    b = Retrieved("Beta", 2, 2, 0.8)
    a_dup = Retrieved("Alpha", 1, 1, 0.5)  # same content+pages, different score
    assert _dedupe_passages([a, b, a_dup]) == [a, b]


def test_dispatch_unknown_tool_returns_empty():
    text, passages = _dispatch_tool(ToolCall(name="mystery", args={}), "doc-1")
    assert passages == []
    assert "Unknown tool" in text


def test_dispatch_search_with_blank_query_is_rejected():
    text, passages = _dispatch_tool(ToolCall(name="search_document", args={"query": "  "}), "doc-1")
    assert passages == []
    assert "Invalid query" in text


# --- loop behaviour ----------------------------------------------------------


def test_single_search_then_final_answer(monkeypatch):
    passages = [Retrieved("Cable car is 15000 KRW", 1, 1, 0.9)]
    provider = _ScriptedProvider(
        [
            _search("cost", "c1"),
            FinalText(text="done"),
        ]
    )
    searched = []

    def fake_retrieve(doc, q):
        searched.append((doc, q))
        return passages

    _patch(monkeypatch, provider, fake_retrieve)

    stream, citations = run_agent("doc-1", "how much does it cost?")
    tokens = list(stream)

    assert tokens == ["final ", "answer"]
    assert searched == [("doc-1", "cost")]
    assert citations == passages
    # Final streaming prompt grounded the gathered passage.
    _, user = provider.stream_prompt
    assert "Cable car is 15000 KRW" in user


def test_multiple_searches_accumulate_and_dedupe(monkeypatch):
    p1 = [Retrieved("Day 2 Namsan", 1, 1, 0.9)]
    p2 = [Retrieved("Day 2 Namsan", 1, 1, 0.8), Retrieved("Day 3 Palace", 3, 3, 0.7)]
    provider = _ScriptedProvider(
        [
            _search("day 2", "a"),
            _search("day 3", "b"),
            FinalText(text="done"),
        ]
    )
    results = iter([p1, p2])
    _patch(monkeypatch, provider, lambda doc, q: next(results))

    _, citations = run_agent("doc-1", "compare day 2 and day 3")

    # Two searches ran; the duplicate "Day 2 Namsan" is collapsed.
    assert provider.tool_turn_calls == 3  # 2 tool turns + 1 final
    contents = [c.content for c in citations]
    assert contents == ["Day 2 Namsan", "Day 3 Palace"]


def test_parallel_tool_calls_in_one_turn(monkeypatch):
    provider = _ScriptedProvider(
        [
            ToolCallRequest(
                calls=[
                    ToolCall(name="search_document", args={"query": "x"}, id="1"),
                    ToolCall(name="search_document", args={"query": "y"}, id="2"),
                ]
            ),
            FinalText(text="done"),
        ]
    )
    calls = []
    _patch(monkeypatch, provider, lambda doc, q: (calls.append(q), [Retrieved(q, 1, 1, 0.5)])[1])

    _, citations = run_agent("doc-1", "two things")
    assert calls == ["x", "y"]
    assert {c.content for c in citations} == {"x", "y"}


def test_immediate_final_answer_without_searching(monkeypatch):
    provider = _ScriptedProvider([FinalText(text="hi")])
    searched = []
    _patch(monkeypatch, provider, lambda doc, q: (searched.append(q), [])[1])

    stream, citations = run_agent("doc-1", "hello")
    list(stream)
    assert searched == []       # model chose not to search
    assert citations == []
    assert provider.tool_turn_calls == 1


def test_max_iterations_cap_stops_the_loop(monkeypatch):
    # Provider always asks for another tool call — the cap must stop it.
    monkeypatch.setattr(agent_mod.settings, "max_agent_iterations", 3)
    always_search = _search("q", "z")
    provider = _ScriptedProvider([always_search] * 10)
    _patch(monkeypatch, provider, lambda doc, q: [Retrieved("p", 1, 1, 0.5)])

    stream, _ = run_agent("doc-1", "loop forever?")
    list(stream)

    # Exactly max_agent_iterations tool turns, then it answered from what it had.
    assert provider.tool_turn_calls == 3
    assert provider.stream_prompt is not None  # final answer still produced


def test_history_seeds_the_conversation(monkeypatch):
    provider = _ScriptedProvider([FinalText(text="ok")])
    _patch(monkeypatch, provider, lambda doc, q: [])
    captured = {}

    def capture_tools(system, messages, tools):
        captured["messages"] = messages
        return FinalText(text="ok")

    provider.complete_with_tools = capture_tools  # type: ignore[assignment]

    history = [Turn("user", "about Namsan"), Turn("assistant", "it has a tower")]
    run_agent("doc-1", "how tall?", history)

    roles = [m.role for m in captured["messages"]]
    assert roles == ["user", "assistant", "user"]  # history then the new question
    assert captured["messages"][-1].content == "how tall?"
