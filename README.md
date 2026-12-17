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

## Quick start

```bash
# 1. Backend (needs a .env with DATABASE_URL + GEMINI_API_KEY — see ai-service/.env.example)
cd ai-service && uv sync && uv run uvicorn app.main:app --reload --port 8000

# 2. Frontend (separate terminal)
cd web && pnpm install && pnpm dev
# open http://localhost:3000
```

## Stack

| Layer | Tech |
|-------|------|
| Frontend | Next.js 16, React 19, TypeScript, Tailwind 4, Vitest |
| Backend | FastAPI, psycopg, pgvector, pypdf, ruff, pytest |
| AI | Google Gemini (`gemini-embedding-2` @ 768 dims, `gemini-2.5-flash`) |
| Data | Postgres + pgvector (Neon free tier) |

## Roadmap

- **Phase 1 (done):** plain RAG — retrieve top-k chunks, answer with citations, refuse out-of-doc questions.
- **Phase 2:** hybrid (keyword + vector) search, re-ranking, conversation memory, RAGAS evals.
- **Phase 3:** agentic tool-use (function calling / MCP).
