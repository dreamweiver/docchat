# DocChat

Chat with your PDFs. Upload a document, ask questions, get answers **grounded in the
source with page citations** — a from-scratch RAG (Retrieval-Augmented Generation) app
built for learning, on free-tier infrastructure.

## Architecture

```
web/ (Next.js 16 + React 19)  ──HTTP──▶  ai-service/ (FastAPI)  ──▶  Postgres + pgvector (Neon)
   upload + streaming chat UI              ingest / retrieve / chat        vector store
                                                   │
                                                   ▼
                                           Google Gemini (free tier)
                                           embeddings + generation
```

- **`ai-service/`** — Python FastAPI backend: PDF → chunk → embed → store → hybrid-retrieve → re-rank → answer.
  See [`ai-service/README.md`](ai-service/README.md).
- **`web/`** — Next.js frontend: drag-drop upload and a streaming chat UI with citations.
- **`PLAN.md`** — the three-phase roadmap (currently Phase 2).
- **`docs/how-rag-works.md`** — a walkthrough of the RAG pipeline with a real trace. Start here to understand how it works.

## Features

- **RAG with citations** — answers are grounded in retrieved chunks and cite source pages; out-of-document questions are refused rather than hallucinated.
- **Streaming responses** — answers stream token-by-token over SSE.
- **Data retention** — the PDF file is never stored; extracted chunks/embeddings auto-expire **24 hours** after upload (lazy TTL sweep). The window is shown in the UI.
- **Explicit clear** — a "Clear document" action (with confirmation) deletes a document and its data from the server on demand.
- **Session resume** — document id + chat history are persisted client-side (localStorage), so an accidental tab close can be resumed (within the retention window) without re-uploading. No login required.

## How it works underneath

DocChat is a RAG pipeline in two phases. [`docs/how-rag-works.md`](docs/how-rag-works.md) has the full walkthrough with a real trace; this is the implementation summary.

**Ingestion** (once, per upload — [`ingest.py`](ai-service/app/ingest.py)):

1. **Extract** text per page with `pypdf` (page numbers are kept — they drive citations).
2. **Chunk** with a sentence-aware recursive splitter: ~1200-char chunks that break at the best nearby boundary (paragraph → line → sentence → word), never mid-word, with ~15% overlap snapped to a clean boundary.
3. **Embed** each chunk via Gemini into a 768-dim vector. Calls run through a bounded thread pool (`embed_concurrency`) because the model can't batch — a large speedup on big PDFs while staying under the free-tier cap.
4. **Store** chunks in Postgres/pgvector, alongside a generated `content_tsv` full-text column (kept in sync automatically) for keyword search.

**Query** (every question — [`condense.py`](ai-service/app/condense.py) → [`retrieve.py`](ai-service/app/retrieve.py) → [`chat.py`](ai-service/app/chat.py)):

1. **Condense the follow-up** — if the client sent chat history, one LLM call rewrites a context-dependent question ("what about its cost?") into a standalone query ("what is the cost of the X API?") so retrieval searches the real intent, not a dangling pronoun. **Fail-safe:** no history, an LLM error, or an empty rewrite falls back to the raw question, so it can only help, never break retrieval.
2. **Embed the question** with the same model.
3. **Hybrid retrieve** — two arms in parallel: a **vector** arm (pgvector cosine, for meaning) and a **keyword** arm (Postgres full-text `websearch_to_tsquery`, for exact terms like names/IDs/acronyms the embedding smooths over). Each pulls `fetch_k` candidates.
4. **Fuse** the two ranked lists with **Reciprocal Rank Fusion** — it combines by rank position, so the arms' incomparable scores (cosine vs. `ts_rank_cd`) need no normalization. This maximizes recall.
5. **Re-rank** — one LLM call scores the top `rerank_candidates` fused passages for relevance and reorders them, keeping the final `top_k`. This adds precision. **Fail-safe:** any LLM error or unparseable response falls back to the fused order, so it can only help, never break retrieval.
6. **Generate** — the retrieved chunks (plus recent history, to resolve references) go into a grounded prompt ("answer ONLY from the context, cite pages, refuse if absent" — history is never a source); Gemini streams the answer over SSE with citation chips.

The server stores no conversation state — the client sends recent turns per request (it already persists them for session resume), keeping the "nothing stored server-side" property.

**Agentic mode** (Phase 3, opt-in via `AGENTIC` — [`agent.py`](ai-service/app/agent.py)): instead of the single fixed pass above, the model runs a **tool-use loop** — it's given a `search_document` tool (a wrapper over the hybrid retrieval) and a safe `calculator` tool (arithmetic over numbers it finds, evaluated via an AST walk — never `eval`), and decides when and how often to call each, so a multi-part question can trigger several refined searches and a calculation before the answer. Each tool call is streamed to the UI as a live **step** ("🔎 Searching: …", "🧮 Calculating: …") over a new SSE `step` event, so progress is visible before the answer begins. A `max_agent_iterations` cap bounds LLM calls on the free tier. The final answer is still streamed over the gathered passages with the same grounding/citation rules. **Fail-safe:** any loop error falls back to the fixed Phase-2 pipeline, and it's off by default so the two can be A/B compared.

Each retrieval stage is independently toggleable for A/B comparison — `HYBRID_SEARCH`, `RERANK`, `CONVERSATION_MEMORY`, `AGENTIC` — along with knobs `top_k`, `fetch_k`, `rrf_k`, `rerank_candidates`, `history_turns`, `max_agent_iterations` in [`config.py`](ai-service/app/config.py). All model access goes through a swappable provider interface ([`llm/provider.py`](ai-service/app/llm/provider.py)), so switching providers (or pointing just the re-ranker/eval-judge elsewhere) is a one-file change.

Design constraint across all phases: **zero spend** — Gemini free tier (768-dim embeddings + Flash-class generation) and pgvector on a Neon/Supabase free-tier Postgres.

## Quick start

```bash
# 1. Backend (needs a .env with DATABASE_URL + GEMINI_API_KEY — see ai-service/.env.example)
cd ai-service && uv sync && uv run uvicorn app.main:app --reload --port 8000

# 2. Frontend (separate terminal)
cd web && pnpm install && pnpm dev
# open http://localhost:3000
```

## Stack

| Layer    | Tech                                                                       |
| -------- | -------------------------------------------------------------------------- |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind 4, shadcn/ui (@base-ui), Vitest |
| Backend  | FastAPI, psycopg, pgvector, pypdf, ruff, pytest                            |
| AI       | Google Gemini (`gemini-embedding-2` @ 768 dims, `gemini-2.5-flash`)        |
| Data     | Postgres + pgvector (Neon free tier)                                       |

## Development

All changes land via a **feature branch → pull request**; `main` is protected and
requires CI to pass. CI (`.github/workflows/ci.yml`) runs on every PR:

| Job          | Checks                          |
| ------------ | ------------------------------- |
| `web`        | Prettier, ESLint, `tsc`, Vitest |
| `ai-service` | ruff, pytest                    |

Run the same checks locally before opening a PR:

```bash
cd web && pnpm check            # lint + typecheck + test
cd ai-service && uv run ruff check . && uv run pytest
```

## Roadmap

- **Phase 1 (done):** plain RAG — retrieve top-k chunks, answer with citations, refuse out-of-doc questions. Plus retention, explicit clear, and session resume.
- **Phase 2 (done):** ✅ sentence-aware chunking · ✅ hybrid (keyword + vector) search with RRF fusion · ✅ LLM re-ranking · ✅ RAGAS eval harness · ✅ conversation memory (follow-up condensing + history-aware answers).
- **Phase 3 (in progress):** agentic tool-use — the model picks tools (search the document, calculator, …) in a loop via Gemini native function calling, instead of a single fixed retrieve→generate pass.
- **Later:** multi-user accounts (Clerk) — document ownership + per-user library (as a feature/skill exercise, not a privacy mechanism).
