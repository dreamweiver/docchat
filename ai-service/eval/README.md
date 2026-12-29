# Eval harness

A lightweight, RAGAS-style evaluation harness for DocChat's RAG pipeline. It
measures retrieval + answer quality with LLM-judged metrics so changes (chunking,
hybrid search, re-ranking) can be **proven** rather than eyeballed.

## Why custom instead of the RAGAS library?

Same metrics, far fewer dependencies, and — for a learning project — you see
exactly how each score is computed. Each metric asks a judge LLM a focused
question and maps the verdict to a 0..1 score. The judge is injected, so metrics
are unit-tested with a fake judge (no network) and use our existing swappable
`app/llm/provider.py` (currently Gemini) with no new AI dependency.

## Metrics (all 0..1, higher is better)

| Metric | Measures | Needs ground truth? |
|--------|----------|---------------------|
| `faithfulness` | Are the answer's claims supported by the retrieved context? (hallucination) | No |
| `faithfulness_with_tools` | Like `faithfulness`, but a figure a tool (e.g. the calculator) correctly computed from context numbers counts as supported. Used for the agent path so correct derived totals aren't scored as hallucinations. Falls back to `faithfulness` when there are no tool results. | No |
| `answer_relevance` | Does the answer address the question? | No |
| `context_precision` | Were the retrieved chunks relevant to the question? (retrieval quality) | No |
| `refusal_correct` | For out-of-document questions, did the system decline? (deterministic) | Yes (case is flagged) |
| `clarification_asked` | For an ambiguous question, did the **agent** ask a clarifying question instead of guessing? (deterministic, agent-only) | Yes (case is flagged) |

## Gold set

`dataset.py` holds a small hand-written set of question / expected-answer pairs
over a known handbook document. It covers single-fact lookups, an out-of-document
refusal case, and two **agent-specific** cases:

- a **multi-step** case ("total meal expense for a 5-day trip") that needs
  arithmetic over a document number — the agent's calculator should shine here;
- an **ambiguous** case ("how much leave do I get?", when the doc has both annual
  and sick leave) that the agent should answer by asking a clarifying question.

The PDF is generated on the fly — no binary is committed.

## Run it

```bash
# needs the normal .env (DATABASE_URL + GEMINI_API_KEY)
cd ai-service
uv run python -m eval.runner
```

It ingests a temporary gold document, answers each question through **both** the
Phase-2 pipeline and the Phase-3 agent, scores each, prints a per-question +
aggregate report for each path and a side-by-side delta of the shared metrics,
then deletes the gold document. The agent path is driven directly, so the eval
does **not** depend on the `AGENTIC` env flag.

It is **not** part of the pytest suite (it hits the live DB + Gemini); only the
metric logic is unit-tested (`tests/test_eval_metrics.py`).

> **Free-tier note:** running both paths roughly doubles the LLM calls per case
> (the agent fires tool turns + a final answer on top of the Phase-2 answer and
> the judges). The runner spaces cases out (`SECONDS_BETWEEN_CASES`) and the
> provider retries on 429 — but expect the full run to take a few minutes.

## Interpreting the baseline

Record the aggregate numbers before making a change, then re-run after. A good
change moves the relevant metric up — e.g. better chunking should raise
`context_precision`; a re-ranker should raise it further. That before/after delta
is the point of the harness.

The **phase2 vs agent** delta table is a second use: it shows where the agent
adds value (the multi-step case should lift the agent's faithfulness over
Phase-2) and confirms it didn't regress the single-fact basics.
