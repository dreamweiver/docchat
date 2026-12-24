# DocChat — Phase 1 Plan (Plain RAG over PDFs)

> **Goal:** Upload a PDF, ask questions, get answers **with citations** to the source pages.
> This phase is intentionally the simplest correct RAG pipeline. No hybrid search, no
> re-ranking, no agents yet — those are Phase 2 and 3. Ship this, demo it, then grow it.
>
> **Learning outcomes for Phase 1:** embeddings, chunking, vector similarity search,
> the retrieve-then-generate loop, and streaming an answer back to a UI.
>
> **Provider: Google Gemini (free tier).** Chosen because it is the only option that is
> genuinely free (free input/output tokens, no required spend) AND covers *both* halves of
> RAG — a free embedding model and a free Flash-class chat model — from one SDK you already
> used in DigiResume. Claude has no free API tier and no first-party embeddings; OpenAI has
> no free API tier. See §0 for the free-tier details and the across-all-phases rationale.

---

## 0. Provider & cost model (Gemini free tier)

**Zero spend is a hard requirement for this project.** Everything below stays on free tiers:

| Need | Free choice | Notes |
|------|-------------|-------|
| Embeddings | Gemini embedding model | Free. Output dim commonly **768** — set the pgvector column to match (NOT 1536). |
| Generation | Gemini Flash-class model | Free, streaming-capable, native function calling (matters in Phase 3). |
| Vector store | pgvector on Neon/Supabase free tier | No added cost; just enable the `vector` extension. |

**Model names drift** (Google renames Flash/embedding models often). Do **not** hardcode a
model id across the codebase — put it in one config value read by `llm/provider.py`, and
pick the current free Flash + free embedding model from the Gemini pricing page at build time.

**Keep the provider swappable.** All LLM/embedding access goes through `llm/provider.py`
(`embed()` + `complete()`). If the free tier ever tightens, or you want to benchmark quality
in Phase 2/3, you change that one file to point generation (or just the eval-judge) at
another provider — while keeping Gemini's free embeddings. No lock-in.

**Free-tier gotchas to design around:**
- Rate limits are per-minute / per-day. Fine for a demo, but Phase 2 evals fire many LLM
  calls — add simple retry/backoff and run evals in small batches.
- Cache embeddings (don't re-embed unchanged chunks) to stay well under limits.
- Free-tier inputs may be used by Google to improve products → **only feed public/non-sensitive
  PDFs.** Fine for a learning app; just don't upload anything confidential.

**Does Gemini carry Phases 2 and 3?** Yes — see §10. Phase 2 is mostly DB/orchestration work
that doesn't touch the provider (hybrid search is pure SQL; re-ranking can run locally free);
the only provider-specific step is pointing **RAGAS at Gemini** instead of its OpenAI default.
Phase 3 uses Gemini's **native function calling**, and every agent framework (LangGraph,
LlamaIndex, MCP) has a Gemini adapter.

---

## 1. Architecture (Phase 1)

```
┌─────────────────────┐        ┌──────────────────────────┐        ┌─────────────────┐
│  Next.js 16 (web)   │  HTTP  │   FastAPI (ai-service)   │        │  Postgres +     │
│  - upload PDF       │ ─────► │   - /ingest              │ ─────► │  pgvector       │
│  - chat UI (stream) │ ◄───── │   - /chat (SSE stream)   │ ◄───── │  (Neon/Supabase)│
└─────────────────────┘        └──────────────────────────┘        └─────────────────┘
                                         │  ▲
                                         ▼  │
                                 ┌────────────────────┐
                                 │  Embedding + LLM   │
                                 │  provider (swappable)│
                                 └────────────────────┘
```

- **web/** — Next.js 16 / React 19 (reuse your existing stack: Tailwind, shadcn-style UI).
  Thin client. Does NOT talk to the LLM directly — it calls the Python service.
- **ai-service/** — FastAPI. Owns ingestion, retrieval, and generation. This is the new
  Python backend you wanted to learn.
- **Postgres + pgvector** — single database for both document metadata and vectors.
  No new infra: enable the `vector` extension on your existing Neon/Supabase Postgres.

> Keep the LLM/embedding provider behind a small interface (`llm/provider.py`) so Phase 2
> can swap models without touching the pipeline. **Phase 1 uses Gemini for both** the free
> embedding model and the free Flash-class generation model (see §0).

---

## 2. Data model (pgvector)

Enable the extension once:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Two tables:

```sql
-- One row per uploaded PDF
CREATE TABLE documents (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  filename    TEXT NOT NULL,
  num_pages   INT  NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. embedding dimension MUST match your model.
-- Gemini's embedding model outputs 768 dims → use vector(768).
-- (Was 1536 in an earlier draft — that is OpenAI's size, not Gemini's.)
CREATE TABLE chunks (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  content     TEXT NOT NULL,
  page_start  INT  NOT NULL,     -- for citations
  page_end    INT  NOT NULL,
  chunk_index INT  NOT NULL,
  embedding   vector(768) NOT NULL
);

-- Approximate-nearest-neighbour index (cosine distance)
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
```

> **Pitfall:** the `vector(N)` dimension is fixed at table-creation time and must equal
> your embedding model's output size — **768 for Gemini embeddings**. If you switch
> embedding models later, you re-embed and recreate the column. Pick one model for all of
> Phase 1 and confirm its output dimension before creating the table.

---

## 3. Ingestion pipeline (`POST /ingest`)

Input: a PDF file. Steps:

1. **Extract text per page.** Use `pypdf` (simple) or `pymupdf`/`fitz` (better layout).
   Keep page numbers — they drive citations.
2. **Chunk.** Start with a fixed-size recursive splitter:
   - ~800–1000 tokens per chunk, ~15% overlap (e.g. 150 tokens).
   - Record `page_start`/`page_end` for each chunk.
   - *Don't over-engineer chunking in Phase 1.* Tuning it is a Phase 2 experiment.
3. **Embed** each chunk via the provider interface (batch the calls).
4. **Store** `documents` row + `chunks` rows (with embeddings) in Postgres.
5. Return `{ document_id, num_chunks }`.

**Acceptance:** uploading a 20-page PDF creates one `documents` row and N `chunks` rows,
each with a non-null 1536-dim embedding and correct page numbers.

---

## 4. Query pipeline (`POST /chat`)

Input: `{ document_id, question }`. Steps:

1. **Embed the question** with the *same* embedding model used at ingest.
2. **Retrieve** top-k (start k=5) chunks by cosine similarity:
   ```sql
   SELECT content, page_start, page_end,
          1 - (embedding <=> $1) AS score
   FROM chunks
   WHERE document_id = $2
   ORDER BY embedding <=> $1
   LIMIT 5;
   ```
3. **Build the prompt.** System prompt instructs: *answer ONLY from the provided context;
   if the answer isn't there, say so; cite page numbers.* Interpolate the retrieved chunks
   with their page numbers.
4. **Generate**, streaming the answer back to the client via **SSE**.
5. **Return citations** — the pages/chunks used — so the UI can show "Source: p. 4–5".

**Acceptance:** asking a question whose answer is in the PDF returns a correct answer that
cites the right pages. Asking something *not* in the PDF returns an "I don't know" rather
than a hallucination.

---

## 5. Frontend (Next.js)

Two screens, kept deliberately minimal for Phase 1:

- **Upload** — drag/drop a PDF → `POST /ingest` → show "ready, N chunks indexed".
- **Chat** — text input + streamed answer bubble + a citations footer (clickable page refs).

Reuse your DigiResume/MonTra UI conventions (shadcn components, Tailwind, sonner toasts).
The Next.js app proxies to FastAPI (via a route handler or direct fetch with CORS).

---

## 6. Repo layout

```
docchat/
├── PLAN.md                 # this file
├── web/                    # Next.js 16 app (your stack)
└── ai-service/             # FastAPI
    ├── pyproject.toml      # or requirements.txt  (use `uv` or venv)
    ├── app/
    │   ├── main.py         # FastAPI app, routes
    │   ├── ingest.py       # extract → chunk → embed → store
    │   ├── retrieve.py     # similarity search
    │   ├── chat.py         # prompt build + stream
    │   ├── db.py           # pgvector connection (psycopg / SQLAlchemy)
    │   └── llm/provider.py # swappable embed() + complete() interface
    └── tests/              # pytest — mirror your TS testing discipline
```

---

## 7. Suggested build order (checklist)

- [ ] Enable `vector` extension; create `documents` + `chunks` tables.
- [ ] `ai-service` skeleton: FastAPI app + `/health`.
- [ ] `llm/provider.py`: `embed(texts) -> list[vector]` and `complete(messages) -> stream`.
      Wire **Gemini** behind it (free embedding + free Flash model), model ids from config.
- [ ] `/ingest`: PDF → pages → chunks → embeddings → DB. Test with one real PDF.
- [ ] `/chat`: embed question → top-k search → prompt → **non-streaming** answer first.
- [ ] Add citations to the `/chat` response.
- [ ] Switch `/chat` to **SSE streaming**.
- [ ] Next.js upload + chat pages talking to the service.
- [ ] `pytest`: ingestion creates correct rows; retrieval returns relevant chunks;
      "not in doc" question yields an "I don't know".

---

## 8. Definition of done (Phase 1)

1. Upload a PDF, then ask 3 questions and get correct, **cited** answers.
2. An out-of-document question is refused rather than hallucinated.
3. Provider is swappable via `llm/provider.py` (no pipeline changes to switch models).
4. A README with setup steps and a short "how RAG works here" explainer — this is the
   part a reviewer actually reads.

---

## 9. What's intentionally deferred

- **Phase 2:** hybrid (keyword + vector) search, re-ranking, chunking experiments,
  conversation memory, and a **RAGAS eval harness** (faithfulness / answer-relevance /
  retrieval hit-rate). The evals are the senior-level differentiator.
  **Status (done):** ✅ eval harness + 80% coverage gate · ✅ sentence-aware
  chunking + concurrent embedding · ✅ hybrid search (vector + keyword, fused with RRF)
  · ✅ LLM re-ranking · ✅ conversation memory (follow-up condensing + history-aware
  answers; client-sent history, server stateless).
- **Phase 3 (in progress):** turn it into an **agent** with tool-use (search docs, calculator, external
  API, clarifying questions) via function-calling / MCP. **Built on native Gemini
  function-calling.** Rolling out in steps: provider tool-calling primitive (done),
  then an agent loop + `search_document` tool, a calculator tool, UI step streaming,
  an optional clarifying-question tool, and extended evals.

> Do not pull Phase 2/3 work into Phase 1. Shipping the simple version first is the point.

---

## 10. Provider across all phases (does Gemini free tier carry us?)

Yes — Gemini on the free tier carries all three phases. Details so there are no surprises:

### Phase 2 — "make it good" (stays free)
- **Hybrid search** = pgvector (vector) + Postgres full-text search (keyword), merged in SQL.
  **No LLM involved. Free.** ✅ Implemented: a generated `content_tsv` column + GIN index feed
  a `websearch_to_tsquery` keyword arm, fused with the vector arm via Reciprocal Rank Fusion.
- **Re-ranking** — either ask Gemini to score/reorder top chunks (a few more free requests),
  or run a cross-encoder reranker **locally for free** via `sentence-transformers`. Provider-
  independent either way. ✅ Implemented via the Gemini scoring option (one `complete()` call
  through the swappable provider; fail-safe fallback to fused order). Adds one LLM call/query.
- **Conversation memory** — ✅ Implemented. The client sends recent chat history per request
  (server stays stateless, keeping "nothing stored server-side"); one `complete()` call
  condenses a follow-up into a standalone query before retrieval, and recent turns go into the
  generation prompt to resolve references. Fail-safe: no history / LLM error / empty rewrite
  falls back to the raw question. Adds at most one extra LLM call per follow-up. Free.
- **RAGAS evals** — ⚠️ the one provider-specific step. RAGAS calls *an LLM* to judge, and
  defaults to OpenAI. It supports **custom LLM + embedding wrappers**, so point it at Gemini
  explicitly (wrap the same `llm/provider.py`). Works on free tier; just run evals in small
  batches with retry/backoff because they fire many calls.

### Phase 3 — agentic (stays free)
- Gemini has **native function calling / tool use** — first-class, not bolted on. The agent
  loop (model picks a tool → you execute → feed result back) works directly.
- If you adopt a framework later (LangGraph, LlamaIndex agents, MCP), all have **Gemini
  adapters**. None are OpenAI/Claude-only.

### The only real risk (true of any free provider, not Gemini-specific)
- Free Flash-class quality is good but below top paid models on hard agent reasoning / strict
  eval-judging. For a **learning/demo** project this gap doesn't matter.
- Mitigation if ever needed: because of `llm/provider.py`, swap *just* the generation or
  *just* the eval-judge step to a paid model in one file, keeping Gemini's free embeddings.
