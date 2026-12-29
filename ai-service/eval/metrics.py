"""RAGAS-style evaluation metrics, implemented as LLM-judged scorers.

Each metric is a small function that asks a "judge" LLM a focused yes/no-ish
question and maps the verdict to a 0..1 score. The judge is injected (a callable
`judge(system, user) -> str`) so the metrics are unit-testable with a fake judge
and provider-agnostic (we pass our Gemini provider's `complete` in the runner).

Metrics (all 0..1, higher is better):
- faithfulness       — are the answer's claims supported by the retrieved context?
                       (catches hallucination)
- faithfulness_with_tools — like faithfulness, but for the agent path: a figure
                       correctly COMPUTED BY A TOOL (e.g. the calculator) from
                       context numbers counts as supported, matching the agent's
                       FINAL_ANSWER_SYSTEM rule. Falls back to plain faithfulness
                       when there are no tool results.
- answer_relevance   — does the answer actually address the question?
- context_precision  — were the retrieved chunks relevant to the question?
                       (measures RETRIEVAL quality, independent of the answer)
- clarification_asked — (agent only, deterministic) did the agent ask a
                       clarifying question for an ambiguous case instead of guessing?
"""

from __future__ import annotations

import re
from collections.abc import Callable

Judge = Callable[[str, str], str]


def _parse_score(text: str) -> float:
    """Pull the first number in [0,1] from the judge's reply; default 0.0."""
    match = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", text.strip())
    if not match:
        return 0.0
    return max(0.0, min(1.0, float(match.group(1))))


def faithfulness(judge: Judge, answer: str, context: str) -> float:
    system = (
        "You are a strict evaluator. Decide whether EVERY factual claim in the ANSWER "
        "is supported by the CONTEXT. IGNORE page/citation markers such as (p. 1-3) or "
        "[page 2] — these are provenance annotations added by the system, not factual "
        "claims to verify. Reply with a single number from 0 to 1: "
        "1.0 = fully supported, 0.0 = not supported / hallucinated. Reply with only the number."
    )
    user = f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    return _parse_score(judge(system, user))


def faithfulness_with_tools(
    judge: Judge, answer: str, context: str, tool_notes: list[str] | None = None
) -> float:
    """Faithfulness for the agent path, which may report tool-computed figures.

    The agent's FINAL_ANSWER_SYSTEM permits reporting a number a tool (e.g. the
    calculator) computed FROM context facts — such a figure is not verbatim in
    the context, so plain `faithfulness` would wrongly flag it as hallucinated.
    This variant shows the judge the tool results too and tells it to treat a
    correctly-computed figure as supported. With no tool results it is identical
    to `faithfulness` (same prompt), so search-only answers score the same.
    """
    if not tool_notes:
        return faithfulness(judge, answer, context)
    system = (
        "You are a strict evaluator. Decide whether EVERY factual claim in the ANSWER "
        "is supported either by the CONTEXT or by the TOOL RESULTS. A number that a "
        "tool (e.g. a calculator) correctly computed FROM numbers in the CONTEXT counts "
        "as SUPPORTED — do not penalize a derived figure just because it is not verbatim "
        "in the context. IGNORE page/citation markers such as (p. 1-3) or [page 2] — "
        "these are provenance annotations, not factual claims. Reply with a single "
        "number from 0 to 1: 1.0 = fully supported, 0.0 = not supported / hallucinated. "
        "Reply with only the number."
    )
    tools_block = "\n".join(f"- {n}" for n in tool_notes)
    user = f"CONTEXT:\n{context}\n\nTOOL RESULTS:\n{tools_block}\n\nANSWER:\n{answer}"
    return _parse_score(judge(system, user))


def answer_relevance(judge: Judge, question: str, answer: str) -> float:
    system = (
        "You are a strict evaluator. Decide how directly the ANSWER addresses the QUESTION. "
        "Reply with a single number from 0 to 1: 1.0 = directly answers, "
        "0.0 = irrelevant or evasive. Reply with only the number."
    )
    user = f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
    return _parse_score(judge(system, user))


def context_precision(judge: Judge, question: str, context: str) -> float:
    system = (
        "You are a strict evaluator. Decide how relevant the retrieved CONTEXT is to the "
        "QUESTION. Reply with a single number from 0 to 1: 1.0 = highly relevant, "
        "0.0 = irrelevant. Reply with only the number."
    )
    user = f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"
    return _parse_score(judge(system, user))


def refusal_correct(answer: str) -> float:
    """1.0 if the answer declines (for out-of-document cases), else 0.0.

    Deterministic — no judge needed. Looks for the guardrail phrasing.
    """
    normalized = answer.lower()
    cues = (
        "couldn't find",
        "could not find",
        "not in the document",
        "don't have",
        "no information",
    )
    return 1.0 if any(c in normalized for c in cues) else 0.0


def clarification_asked(asked: bool) -> float:
    """1.0 if the agent asked a clarifying question (for ambiguous cases), else 0.0.

    Deterministic — the runner already knows whether a clarifying_question tool
    call fired (a terminal StepEvent with empty citations). This thin wrapper
    keeps scoring uniform with the other metrics (all return a 0..1 float) and
    gives the behavior a named, testable metric. Agent-only: the Phase-2 path
    has no clarifying tool, so these cases are not scored against it.
    """
    return 1.0 if asked else 0.0
