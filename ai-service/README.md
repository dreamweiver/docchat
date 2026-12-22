# DocChat — ai-service (Phase 2)

FastAPI backend for DocChat: RAG over PDFs with citations. Uses **Gemini**
(free tier) for embeddings + generation and **pgvector** + Postgres full-text
search for hybrid retrieval.

See [`../PLAN.md`](../PLAN.md) for the full three-phase plan and design rationale.

## How RAG works here (the 30-second version)

1. **Ingest** — a PDF is split into sentence-aware ~1200-char chunks; each chunk is turned
   into a 768-dim vector (embedding) by Gemini and stored in Postgres with its page numbers
   (and a generated `content_tsv` for keyword search).
2. **Retrieve (hybrid + re-rank)** — your question is embedded and searched two ways: a
   vector arm (pgvector cosine) and a keyword arm (Postgres full-text). Their ranked lists
   are fused with Reciprocal Rank Fusion, then an LLM re-ranking pass reorders the top
   candidates by relevance. Toggles: `HYBRID_SEARCH`, `RERANK`.
3. **Generate** — those chunks go into the prompt as context; Gemini answers *only* from
   them and cites page numbers. Out-of-document questions get "I couldn't find that."

## Prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- A Postgres DB with the `vector` extension (Neon or Supabase free tier)
- A free Gemini API key: https://aistudio.google.com/apikey

## Setup

```bash
cd ai-service
uv sync                      # create venv + install deps
cp .env.example .env         # then fill in DATABASE_URL and GEMINI_API_KEY

# Verify the Gemini key works and see which models your account can use:
uv run python -m app.list_models

# Create the schema (once), e.g. with psql:
psql "$DATABASE_URL" -f sql/schema.sql
```

> We use the current `google-genai` SDK (`from google import genai`). The embedding
> model `gemini-embedding-2` defaults to 3072 dims but we request **768** via
> `output_dimensionality` to match the `vector(768)` column. If `app.list_models` shows
> the configured model isn't available to your key, update `GEMINI_*` in `.env`.

## Run

```bash
uv run uvicorn app.main:app --reload --port 8000
# http://localhost:8000/health  -> {"status":"ok"}
# http://localhost:8000/docs    -> interactive API
```

## Endpoints

- `GET  /health` — liveness.
- `POST /ingest` — multipart `file=<pdf>` → `{ document_id, num_chunks }`.
- `POST /chat` — JSON `{ document_id, question }` → **SSE** stream:
  a `citations` event, then `token` events, then `done`.

## Test

```bash
uv run pytest
```

Note: per project convention, run tests locally before committing, not eagerly while coding.
The included tests (`test_chunking.py`, `test_health.py`) need no DB or network. Ingest/
retrieve tests that hit Postgres/Gemini come as you build those out.

## Layout

```
app/
  main.py          FastAPI routes (/health, /ingest, /chat SSE)
  config.py        env-driven settings (model ids, dims, chunk sizes)
  db.py            pgvector connection
  ingest.py        PDF -> pages -> chunks -> embeddings -> DB
  retrieve.py      hybrid search (vector + keyword) + RRF fusion + LLM re-rank
  chat.py          grounded prompt + stream
  llm/provider.py  swappable embed()/complete_stream()/complete() — Gemini impl
sql/schema.sql     documents + chunks tables, hnsw index + content_tsv GIN index
tests/
```
