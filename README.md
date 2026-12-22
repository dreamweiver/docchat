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

- **`ai-service/`** — Python FastAPI backend: PDF → chunk → embed → store → retrieve → answer.
  See [`ai-service/README.md`](ai-service/README.md).
- **`web/`** — Next.js frontend: drag-drop upload and a streaming chat UI with citations.
- **`PLAN.md`** — the three-phase roadmap (this is Phase 1: plain RAG).
- **`docs/how-rag-works.md`** — a walkthrough of the RAG pipeline with a real trace. Start here to understand how it works.

## Features

- **RAG with citations** — answers are grounded in retrieved chunks and cite source pages; out-of-document questions are refused rather than hallucinated.
- **Streaming responses** — answers stream token-by-token over SSE.
- **Data retention** — the PDF file is never stored; extracted chunks/embeddings auto-expire **24 hours** after upload (lazy TTL sweep). The window is shown in the UI.
- **Explicit clear** — a "Clear document" action (with confirmation) deletes a document and its data from the server on demand.
- **Session resume** — document id + chat history are persisted client-side (localStorage), so an accidental tab close can be resumed (within the retention window) without re-uploading. No login required.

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
- **Phase 2 (in progress):** ✅ sentence-aware chunking · ✅ hybrid (keyword + vector) search with RRF fusion · ✅ LLM re-ranking · ✅ RAGAS eval harness · ⬜ conversation memory.
- **Phase 3:** agentic tool-use (function calling / MCP).
- **Later:** multi-user accounts (Clerk) — document ownership + per-user library (as a feature/skill exercise, not a privacy mechanism).
