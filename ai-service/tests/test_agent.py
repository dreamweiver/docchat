"""Tests for the Phase-3 agent loop — mocked provider + retrieve (CI-safe).

The agent offers a search_document tool and loops: call the model, execute any
tool calls, feed results back, until a final answer (or the iteration cap). The
final answer is streamed via complete_stream over the gathered passages. These
tests script the provider's tool turns and stub retrieve, so nothing hits Gemini
or Postgres.
"""

from __future__ import annotations

import pytest

import app.agent as agent_mod
from app.agent import (
    _dedupe_passages,
    _dispatch_tool,
    _run_calculator,
    _safe_eval,
    run_agent_events,
)
from app.condense import Turn
from app.events import CitationsEvent, StepEvent, TokenEvent
from app.llm.tools import FinalText, ToolCall, ToolCallRequest
from app.retrieve import Retrieved


def _collect(events):
    """Drain a chat-event stream into (steps, citations, answer_text)."""
    steps, citations, tokens = [], [], []
    for ev in events:
        if isinstance(ev, StepEvent):
            steps.append(ev)
        elif isinstance(ev, CitationsEvent):
            citations = ev.citations
        elif isinstance(ev, TokenEvent):
            tokens.append(ev.text)
    return steps, citations, "".join(tokens)


def _steps_and_citations(events):
    """Drain a chat-event stream, returning just (steps, citations)."""
    steps, citations, _answer = _collect(events)
    return steps, citations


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


def test_step_summary_for_unknown_tool():
    from app.agent import _step_summary

    assert _step_summary(ToolCall(name="mystery", args={}), "x") == "Running mystery"


def test_dispatch_search_with_blank_query_is_rejected():
    text, passages = _dispatch_tool(ToolCall(name="search_document", args={"query": "  "}), "doc-1")
    assert passages == []
    assert "Invalid query" in text


# --- calculator tool ---------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 3", "5"),
        ("15000 * 6", "90000"),
        ("(3 + 4) / 2", "3.5"),
        ("10 // 3", "3"),
        ("10 % 3", "1"),
        ("2 ** 10", "1024"),
        ("-5 + 2", "-3"),
        ("7 / 2", "3.5"),
        ("4 / 2", "2"),  # whole-number float renders without ".0"
    ],
)
def test_calculator_arithmetic(expr, expected):
    assert _run_calculator(expr) == expected


@pytest.mark.parametrize(
    "malicious",
    [
        "__import__('os').system('ls')",  # call + name
        "os.getcwd()",  # attribute + call
        "x + 1",  # bare name
        "len([1,2])",  # builtin call
        "1 if True else 2",  # conditional expr
        "[1, 2, 3]",  # list literal
        "1 == 1",  # comparison
        "lambda: 1",  # lambda
    ],
)
def test_calculator_rejects_non_arithmetic(malicious):
    # Must never raise, never execute — returns a readable error for the model.
    out = _run_calculator(malicious)
    assert out.startswith("Could not evaluate")


def test_calculator_rejects_boolean_literal():
    # bool is a subclass of int — explicitly disallowed so True/False aren't math.
    assert _run_calculator("True + 1").startswith("Could not evaluate")


def test_calculator_handles_division_by_zero():
    assert _run_calculator("1 / 0").startswith("Could not evaluate")


def test_calculator_handles_syntax_error():
    assert _run_calculator("2 +").startswith("Could not evaluate")


def test_safe_eval_direct_returns_number():
    # The pure evaluator (used internally) returns a numeric value.
    assert _safe_eval("2 + 3 * 4") == 14


def test_dispatch_calculator_runs_expression():
    call = ToolCall(name="calculator", args={"expression": "15000*6"})
    text, passages = _dispatch_tool(call, "d")
    assert passages == []  # calculator yields no citations
    assert text == "90000"


def test_dispatch_calculator_blank_expression_rejected():
    call = ToolCall(name="calculator", args={"expression": ""})
    text, passages = _dispatch_tool(call, "d")
    assert passages == []
    assert "Invalid expression" in text


def test_agent_searches_then_calculates(monkeypatch):
    # The model searches, then calls the calculator over what it found.
    provider = _ScriptedProvider(
        [
            _search("daily cost", "s1"),
            ToolCallRequest(
                calls=[ToolCall(name="calculator", args={"expression": "15000 * 6"}, id="c1")]
            ),
            FinalText(text="done"),
        ]
    )
    passages = [Retrieved("Cable car 15000 KRW/day", 1, 1, 0.9)]
    _patch(monkeypatch, provider, lambda doc, q: passages)

    stream, citations = _steps_and_citations(run_agent_events("doc-1", "total for 6 days?"))

    assert provider.tool_turn_calls == 3  # search + calc + final
    # Only the search contributes citations; the calculator does not.
    assert citations == passages


def test_calculator_result_reaches_final_answer_prompt(monkeypatch):
    # Regression: the calculator output must be in the final-answer prompt, or the
    # model refuses a derived figure ("I couldn't find that in the document").
    provider = _ScriptedProvider(
        [
            _search("per-adult price", "s1"),
            ToolCallRequest(
                calls=[ToolCall(name="calculator", args={"expression": "15000 * 4"}, id="c1")]
            ),
            FinalText(text="done"),
        ]
    )
    _patch(monkeypatch, provider, lambda doc, q: [Retrieved("15000 KRW per adult", 1, 1, 0.9)])

    list(run_agent_events("doc-1", "total for a family of 4?"))

    _system, user = provider.stream_prompt
    # Both the retrieved passage AND the calculator's result are in the prompt.
    assert "15000 KRW per adult" in user
    assert "60000" in user  # 15000 * 4, from the calculator tool note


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

    _steps, citations, answer = _collect(run_agent_events("doc-1", "how much does it cost?"))

    assert answer == "final answer"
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

    _, citations = _steps_and_citations(run_agent_events("doc-1", "compare day 2 and day 3"))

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

    _, citations = _steps_and_citations(run_agent_events("doc-1", "two things"))
    assert calls == ["x", "y"]
    assert {c.content for c in citations} == {"x", "y"}


def test_steps_are_emitted_for_each_tool_call(monkeypatch):
    provider = _ScriptedProvider(
        [
            _search("namsan", "s1"),
            ToolCallRequest(
                calls=[ToolCall(name="calculator", args={"expression": "2+2"}, id="c1")]
            ),
            FinalText(text="done"),
        ]
    )
    _patch(monkeypatch, provider, lambda doc, q: [Retrieved("p", 1, 1, 0.5)])

    steps, _citations, _answer = _collect(run_agent_events("doc-1", "q"))

    assert [s.tool for s in steps] == ["search_document", "calculator"]
    assert "Searching: namsan" in steps[0].summary
    assert "Calculating: 2+2 = 4" in steps[1].summary


def test_event_order_is_steps_then_citations_then_tokens_then_done(monkeypatch):
    provider = _ScriptedProvider([_search("q", "s1"), FinalText(text="done")])
    _patch(monkeypatch, provider, lambda doc, q: [Retrieved("p", 1, 1, 0.5)])

    kinds = [type(ev).__name__ for ev in run_agent_events("doc-1", "q")]
    assert kinds[0] == "StepEvent"
    assert kinds[1] == "CitationsEvent"
    assert kinds[-1] == "DoneEvent"
    assert kinds[2:-1] == ["TokenEvent", "TokenEvent"]  # "final ", "answer"


def test_immediate_final_answer_without_searching(monkeypatch):
    provider = _ScriptedProvider([FinalText(text="hi")])
    searched = []
    _patch(monkeypatch, provider, lambda doc, q: (searched.append(q), [])[1])

    steps, citations, _answer = _collect(run_agent_events("doc-1", "hello"))
    assert searched == []  # model chose not to search
    assert steps == []  # no tools -> no step events
    assert citations == []
    assert provider.tool_turn_calls == 1


def test_max_iterations_cap_stops_the_loop(monkeypatch):
    # Provider always asks for another tool call — the cap must stop it.
    monkeypatch.setattr(agent_mod.settings, "max_agent_iterations", 3)
    always_search = _search("q", "z")
    provider = _ScriptedProvider([always_search] * 10)
    _patch(monkeypatch, provider, lambda doc, q: [Retrieved("p", 1, 1, 0.5)])

    list(run_agent_events("doc-1", "loop forever?"))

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
    list(run_agent_events("doc-1", "how tall?", history))

    roles = [m.role for m in captured["messages"]]
    assert roles == ["user", "assistant", "user"]  # history then the new question
    assert captured["messages"][-1].content == "how tall?"


# --- clarifying_question tool (terminal) -------------------------------------


def _clarify(question: str, call_id: str = "q1") -> ToolCallRequest:
    """A one-call clarifying_question request."""
    return ToolCallRequest(
        calls=[ToolCall(name="clarifying_question", args={"question": question}, id=call_id)]
    )


def test_step_summary_for_clarifying_question():
    from app.agent import _step_summary

    call = ToolCall(name="clarifying_question", args={"question": "Which day?"})
    # The clarifying tool ignores the second arg (there is no tool-result text).
    assert _step_summary(call, "") == "Asking: Which day?"


def test_clarifying_question_short_circuits_the_loop(monkeypatch):
    # A clarifying_question ends the turn: its text is the answer, no citations,
    # no search ran, and no grounded final-answer stream was produced.
    provider = _ScriptedProvider([_clarify("Which day's itinerary do you mean?")])
    searched = []
    _patch(monkeypatch, provider, lambda doc, q: (searched.append(q), [])[1])

    steps, citations, answer = _collect(run_agent_events("doc-1", "what's the plan?"))

    assert answer == "Which day's itinerary do you mean?"
    assert citations == []
    assert searched == []  # never searched
    assert provider.stream_prompt is None  # no final-answer generation
    assert provider.tool_turn_calls == 1  # stopped immediately after the ask


def test_clarifying_question_step_is_emitted(monkeypatch):
    provider = _ScriptedProvider([_clarify("Adults or children?")])
    _patch(monkeypatch, provider, lambda doc, q: [])

    steps, _citations, _answer = _collect(run_agent_events("doc-1", "how much?"))

    assert [s.tool for s in steps] == ["clarifying_question"]
    assert steps[0].summary == "Asking: Adults or children?"


def test_clarifying_question_event_order(monkeypatch):
    provider = _ScriptedProvider([_clarify("Which section?")])
    _patch(monkeypatch, provider, lambda doc, q: [])

    kinds = [type(ev).__name__ for ev in run_agent_events("doc-1", "summarize it")]
    # step -> (empty) citations -> single token question -> done
    assert kinds == ["StepEvent", "CitationsEvent", "TokenEvent", "DoneEvent"]


def test_clarifying_question_blank_is_ignored(monkeypatch):
    # A blank question must NOT terminate with an empty answer — the call is a
    # no-op and the loop continues to the next turn (here, a normal final answer).
    provider = _ScriptedProvider([_clarify("   "), FinalText(text="done")])
    _patch(monkeypatch, provider, lambda doc, q: [])

    steps, citations, answer = _collect(run_agent_events("doc-1", "q"))

    assert answer == "final answer"  # fell through to the grounded answer
    assert steps == []  # blank ask emitted no step
    assert citations == []
    assert provider.tool_turn_calls == 2  # blank ask turn + final
