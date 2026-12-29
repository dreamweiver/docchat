"""Gold evaluation set: a known PDF + hand-written question/expected-answer pairs.

Deterministic ground truth we control, so a baseline score is meaningful and
repeatable. The PDF is generated on the fly (no binary committed to the repo)
with content that exercises single-fact lookups, multi-fact answers, and the
out-of-document refusal case.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    question: str
    # What a correct answer must convey. For the refusal case this is the
    # expected "not found" behaviour.
    expected: str
    # True if the answer is NOT in the document (tests the refusal guardrail).
    out_of_document: bool = False
    # True if answering well needs more than a single fact lookup — e.g.
    # arithmetic over document numbers (the agent's calculator). Phase-2 can
    # still attempt these; the agent should do better. Informational only.
    multi_step: bool = False
    # True if the question is deliberately ambiguous and the agent should ask a
    # clarifying_question rather than guess. Scored agent-only (Phase-2 has no
    # such tool) via the deterministic clarification_asked metric.
    expects_clarification: bool = False


# The document the gold set is written against. Kept tiny and unambiguous.
GOLD_DOCUMENT_TEXT_BY_PAGE: list[str] = [
    (
        "ACME Coffee Roasters — Employee Handbook\n"
        "Section 1: Working Hours\n"
        "Core hours are 10:00 AM to 4:00 PM. Flexible start between 8 and 10 AM.\n"
        "Remote work is allowed up to 3 days per week."
    ),
    (
        "Section 2: Leave Policy\n"
        "Employees receive 24 days of paid annual leave per year.\n"
        "Sick leave requires notice before 9:30 AM on the day of absence."
    ),
    (
        "Section 3: Expenses\n"
        "Meal expenses are reimbursed up to 30 dollars per day during travel.\n"
        "Receipts must be submitted within 14 days."
    ),
]


GOLD_CASES: list[EvalCase] = [
    EvalCase(
        question="What are the core working hours?",
        expected="Core hours are 10:00 AM to 4:00 PM.",
    ),
    EvalCase(
        question="How many days of paid annual leave do employees get?",
        expected="24 days of paid annual leave per year.",
    ),
    EvalCase(
        question="How many days per week can I work remotely?",
        expected="Up to 3 days per week.",
    ),
    EvalCase(
        question="What is the daily meal expense limit while travelling?",
        expected="Up to 30 dollars per day.",
    ),
    EvalCase(
        question="By when must expense receipts be submitted?",
        expected="Within 14 days.",
    ),
    EvalCase(
        question="What is the company's parental leave policy?",
        expected="Not stated in the document — the answer should decline.",
        out_of_document=True,
    ),
    # --- agent-specific cases (exercise tools; Phase-2 cannot match these) ----
    EvalCase(
        # Needs arithmetic over a document number: 30 dollars/day x 5 days.
        # The agent should search, then use the calculator; Phase-2 has no
        # calculator and must do the math in-prompt (often refuses or errs).
        question="What is the total meal expense limit for a 5-day business trip?",
        expected="150 dollars (30 dollars per day x 5 days).",
        multi_step=True,
    ),
    EvalCase(
        # Ambiguous: the document has BOTH annual leave (24 days) and sick leave.
        # "how much leave" doesn't say which, so the agent should ask rather than
        # guess. Scored agent-only via clarification_asked.
        question="How much leave do I get?",
        expected="Ambiguous — the agent should ask whether annual or sick leave is meant.",
        expects_clarification=True,
    ),
]
