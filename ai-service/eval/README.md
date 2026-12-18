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
| `answer_relevance` | Does the answer address the question? | No |
| `context_precision` | Were the retrieved chunks relevant to the question? (retrieval quality) | No |
| `refusal_correct` | For out-of-document questions, did the system decline? (deterministic) | Yes (case is flagged) |

## Gold set

`dataset.py` holds a small hand-written set of question / expected-answer pairs
over a known handbook document (single-fact lookups, plus one out-of-document
refusal case). The PDF is generated on the fly — no binary is committed.

## Run it

```bash
# needs the normal .env (DATABASE_URL + GEMINI_API_KEY)
cd ai-service
uv run python -m eval.runner
```

It ingests a temporary gold document, answers each question through the real RAG
pipeline, scores it, prints per-question + aggregate results, then deletes the
gold document. It is **not** part of the pytest suite (it hits the live DB +
Gemini); only the metric logic is unit-tested (`tests/test_eval_metrics.py`).

## Interpreting the baseline

Record the aggregate numbers before making a change, then re-run after. A good
change moves the relevant metric up — e.g. better chunking should raise
`context_precision`; a re-ranker should raise it further. That before/after delta
is the point of the harness.
