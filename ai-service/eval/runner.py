"""Eval runner: ingest the gold document, answer each gold question through the
RAG pipelines (Phase-2 fixed path AND the Phase-3 agent), score with the judge
metrics, and print aggregate reports side by side.

Run it (needs the normal .env with DATABASE_URL + GEMINI_API_KEY):

    uv run python -m eval.runner

It is a standalone script, not part of the app or the pytest suite — it hits the
live DB + Gemini. It ingests a temporary gold document and deletes it afterward.

It scores TWO paths so their quality can be A/B-compared on the same gold set:
- **phase2** — the fixed condense->retrieve->generate pipeline (answer_stream).
- **agent**  — the tool-use loop (run_agent_events): searches, calculates, and
  asks clarifying questions. Scored over the full gold set, including the
  agent-specific cases (a calculator multi-step case and an ambiguous case).

The agent path is driven DIRECTLY (not via settings.agentic), so the eval does
not depend on the AGENTIC env flag being set. The agent fires more LLM calls per
case (tool turns + final answer), so running both paths roughly doubles the call
volume — the free-tier pacing below still applies.
"""

from __future__ import annotations

import statistics
import tempfile
import time

from app.chat import answer_stream
from app.documents import delete_document
from app.events import CitationsEvent, StepEvent, TokenEvent
from app.ingest import ingest_pdf
from app.llm.provider import get_provider
from eval.dataset import GOLD_CASES, GOLD_DOCUMENT_TEXT_BY_PAGE, EvalCase
from eval.metrics import (
    answer_relevance,
    clarification_asked,
    context_precision,
    faithfulness,
    faithfulness_with_tools,
    refusal_correct,
)

# Seconds to wait between gold cases to stay under the free-tier req/min cap.
SECONDS_BETWEEN_CASES = 20.0


def _write_gold_pdf() -> str:
    """Render the gold document's pages to a temporary PDF; return its path."""
    import os

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    fd, path = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)  # reportlab writes by path; we only need the unique name
    c = canvas.Canvas(path, pagesize=letter)
    for page_text in GOLD_DOCUMENT_TEXT_BY_PAGE:
        y = 740
        for line in page_text.split("\n"):
            c.drawString(72, y, line)
            y -= 22
        c.showPage()
    c.save()
    return path


def _collect_answer(document_id: str, question: str) -> tuple[str, str]:
    """Phase-2: run the fixed pipeline; return (answer_text, joined_context)."""
    stream, passages = answer_stream(document_id, question)
    answer = "".join(stream)
    context = "\n\n".join(p.content for p in passages)
    return answer, context


def _collect_agent_answer(document_id: str, question: str) -> tuple[str, str, list[str], bool]:
    """Agent: drain the event stream into (answer, context, tool_notes, asked_clarification).

    Mirrors how the /chat route consumes run_agent_events, but accumulates the
    pieces the metrics need instead of emitting SSE. The calculator's result is
    carried in its StepEvent summary (e.g. "Calculating: 30 * 5 = 150"); a
    clarifying_question is a terminal StepEvent whose answer is the question text
    with empty citations.
    """
    from app.agent import run_agent_events

    answer_parts: list[str] = []
    context = ""
    tool_notes: list[str] = []
    asked_clarification = False
    for ev in run_agent_events(document_id, question, history=None):
        if isinstance(ev, StepEvent):
            if ev.tool == "clarifying_question":
                asked_clarification = True
            elif ev.tool != "search_document":
                # Non-search tool outputs (e.g. the calculator) for tool-aware
                # faithfulness. Searches contribute passages via CitationsEvent.
                tool_notes.append(ev.summary)
        elif isinstance(ev, CitationsEvent):
            context = "\n\n".join(p.content for p in ev.citations)
        elif isinstance(ev, TokenEvent):
            answer_parts.append(ev.text)
    return "".join(answer_parts), context, tool_notes, asked_clarification


def _score_phase2(judge, case: EvalCase, answer: str, context: str) -> dict:
    """Score a Phase-2 answer. Skips agent-only cases (returns {})."""
    if case.expects_clarification:
        return {}  # Phase-2 has no clarifying tool — not scored against it.
    if case.out_of_document:
        return {"refusal_correct": refusal_correct(answer)}
    return {
        "faithfulness": faithfulness(judge, answer, context),
        "answer_relevance": answer_relevance(judge, case.question, answer),
        "context_precision": context_precision(judge, case.question, context),
    }


def _score_agent(
    judge, case: EvalCase, answer: str, context: str, tool_notes: list[str], asked: bool
) -> dict:
    """Score an agent answer, using tool-aware faithfulness and the clarify check."""
    if case.expects_clarification:
        return {"clarification_asked": clarification_asked(asked)}
    if case.out_of_document:
        return {"refusal_correct": refusal_correct(answer)}
    return {
        "faithfulness": faithfulness_with_tools(judge, answer, context, tool_notes),
        "answer_relevance": answer_relevance(judge, case.question, answer),
        "context_precision": context_precision(judge, case.question, context),
    }


def run() -> dict:
    provider = get_provider()
    judge = provider.complete

    pdf_path = _write_gold_pdf()
    result = ingest_pdf(pdf_path, filename="gold_handbook.pdf")
    document_id = result["document_id"]

    phase2_rows = []
    agent_rows = []
    try:
        for i, case in enumerate(GOLD_CASES):
            # Free-tier Gemini caps requests/minute and each case fires several
            # calls (answer + judges), now doubled since we run both paths. Space
            # the cases out; the provider's backoff covers any overshoot.
            if i:
                time.sleep(SECONDS_BETWEEN_CASES)

            # Phase-2 path (skips agent-only cases).
            p2_answer, p2_context = _collect_answer(document_id, case.question)
            p2_scores = _score_phase2(judge, case, p2_answer, p2_context)
            if p2_scores:
                phase2_rows.append((case, p2_answer, p2_scores))

            time.sleep(SECONDS_BETWEEN_CASES)

            # Agent path (scores every case, including agent-specific ones).
            a_answer, a_context, a_notes, a_asked = _collect_agent_answer(
                document_id, case.question
            )
            a_scores = _score_agent(judge, case, a_answer, a_context, a_notes, a_asked)
            agent_rows.append((case, a_answer, a_scores))
    finally:
        delete_document(document_id)
        _remove_file(pdf_path)

    _print_report("phase2", phase2_rows)
    _print_report("agent", agent_rows)
    phase2_agg = _aggregate(phase2_rows)
    agent_agg = _aggregate(agent_rows)
    _print_delta(phase2_agg, agent_agg)
    return {"phase2": phase2_agg, "agent": agent_agg}


def _remove_file(path: str) -> None:
    import contextlib
    import os

    with contextlib.suppress(OSError):
        os.unlink(path)


def _aggregate(rows) -> dict:
    agg: dict[str, list[float]] = {}
    for _case, _answer, scores in rows:
        for name, value in scores.items():
            agg.setdefault(name, []).append(value)
    return {name: round(statistics.mean(values), 3) for name, values in agg.items()}


def _print_report(label: str, rows) -> None:
    print(f"\n=== DocChat eval — {label} ===\n")
    for case, answer, scores in rows:
        tags = []
        if case.out_of_document:
            tags.append("out-of-doc")
        if case.multi_step:
            tags.append("multi-step")
        if case.expects_clarification:
            tags.append("ambiguous")
        tag = f" [{', '.join(tags)}]" if tags else ""
        print(f"Q: {case.question}{tag}")
        print(f"   answer: {answer.strip()[:100]}")
        print(f"   scores: {scores}")
        print()
    print(f"--- {label} aggregate (mean per metric) ---")
    for name, value in _aggregate(rows).items():
        print(f"   {name:18}: {value}")
    print()


def _print_delta(phase2_agg: dict, agent_agg: dict) -> None:
    """Side-by-side of the metrics the two paths share (agent - phase2)."""
    shared = sorted(set(phase2_agg) & set(agent_agg))
    if not shared:
        return
    print("--- phase2 vs agent (shared metrics) ---")
    print(f"   {'metric':18} {'phase2':>8} {'agent':>8} {'delta':>8}")
    for name in shared:
        p2, ag = phase2_agg[name], agent_agg[name]
        print(f"   {name:18} {p2:>8} {ag:>8} {ag - p2:>+8.3f}")
    print()


if __name__ == "__main__":
    run()
