"""Eval runner: ingest the gold document, answer each gold question through the
real RAG pipeline, score with the judge metrics, and print an aggregate report.

Run it (needs the normal .env with DATABASE_URL + GEMINI_API_KEY):

    uv run python -m eval.runner

It is a standalone script, not part of the app or the pytest suite — it hits the
live DB + Gemini. It ingests a temporary gold document and deletes it afterward.
"""

from __future__ import annotations

import statistics
import tempfile
import time

from app.chat import answer_stream
from app.documents import delete_document
from app.ingest import ingest_pdf
from app.llm.provider import get_provider
from eval.dataset import GOLD_CASES, GOLD_DOCUMENT_TEXT_BY_PAGE
from eval.metrics import (
    answer_relevance,
    context_precision,
    faithfulness,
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
    """Run the RAG pipeline; return (answer_text, joined_context)."""
    stream, passages = answer_stream(document_id, question)
    answer = "".join(stream)
    context = "\n\n".join(p.content for p in passages)
    return answer, context


def run() -> dict:
    provider = get_provider()
    judge = provider.complete

    pdf_path = _write_gold_pdf()
    result = ingest_pdf(pdf_path, filename="gold_handbook.pdf")
    document_id = result["document_id"]

    rows = []
    try:
        for i, case in enumerate(GOLD_CASES):
            # Free-tier Gemini caps requests/minute and each case fires several
            # calls (answer + judges). Space the cases out proactively so we stay
            # under the ceiling; the provider's backoff covers any overshoot.
            if i:
                time.sleep(SECONDS_BETWEEN_CASES)
            answer, context = _collect_answer(document_id, case.question)
            if case.out_of_document:
                scores = {"refusal_correct": refusal_correct(answer)}
            else:
                scores = {
                    "faithfulness": faithfulness(judge, answer, context),
                    "answer_relevance": answer_relevance(judge, case.question, answer),
                    "context_precision": context_precision(judge, case.question, context),
                }
            rows.append((case, answer, scores))
    finally:
        delete_document(document_id)
        _remove_file(pdf_path)

    _print_report(rows)
    return _aggregate(rows)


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


def _print_report(rows) -> None:
    print("\n=== DocChat eval — baseline ===\n")
    for case, answer, scores in rows:
        tag = " [out-of-doc]" if case.out_of_document else ""
        print(f"Q: {case.question}{tag}")
        print(f"   answer: {answer.strip()[:100]}")
        print(f"   scores: {scores}")
        print()
    print("--- aggregate (mean per metric) ---")
    for name, value in _aggregate(rows).items():
        print(f"   {name:18}: {value}")
    print()


if __name__ == "__main__":
    run()
