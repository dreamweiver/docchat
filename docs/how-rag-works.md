# How RAG works in DocChat

A walkthrough of DocChat's Retrieval-Augmented Generation (RAG) pipeline, with a
real trace over a sample PDF. Read this to understand _what actually happens_
when you upload a document and ask a question.

> **RAG in one sentence:** instead of asking the LLM to answer from its own
> memory, we first **retrieve** the passages of _your_ document that are most
> relevant to the question, then ask the LLM to answer **using only those
> passages**. That is what prevents hallucination and lets every answer cite its
> source pages.

RAG is **not** the same as the app's localStorage session persistence. That
feature only remembers _which_ document you were chatting with so a tab close can
resume — it stores no embeddings, does no retrieval, and touches no AI. The two
are independent: delete the persistence feature and RAG works identically.

---

## The two phases

RAG splits into **Ingestion** (runs once, when you upload) and **Query** (runs on
every question).

```
╔══════════════════════════════════════════════════════════════════════════╗
║  PHASE A — INGESTION  (runs once, when you upload the PDF)                  ║
╚══════════════════════════════════════════════════════════════════════════╝

   Seoul_6Day_Family_Itinerary.pdf  (3 pages)
            │
            ▼
   ┌─────────────────┐   pypdf extracts raw text, page by page
   │ 1. EXTRACT TEXT │   "SEOUL 6-DAY FAMILY TRIP … 9:00 AM Breakfast …"
   └─────────────────┘
            │
            ▼
   ┌─────────────────┐   split into overlapping ~3500-char chunks
   │ 2. CHUNK        │   → 2 chunks here (small doc), each tagged with page range
   └─────────────────┘
            │
            ▼
   ┌─────────────────┐   Gemini turns each chunk into a 768-number vector
   │ 3. EMBED        │   chunk → [-0.02, 0.03, -0.01, …]  (768 dims)
   │   (Gemini)      │   vectors that "mean" similar things sit close together
   └─────────────────┘
            │
            ▼
   ┌─────────────────┐   stored in Postgres (Neon) via the pgvector extension
   │ 4. STORE        │   chunks table: (content, page_start, page_end, embedding)
   │   (pgvector)    │
   └─────────────────┘
   ✔ Document is now "indexed." The PDF file itself is thrown away.


╔══════════════════════════════════════════════════════════════════════════╗
║  PHASE B — QUERY  (runs every time you ask a question)                     ║
╚══════════════════════════════════════════════════════════════════════════╝

   You ask:  "What should we do on day 2?"
            │
            ▼
   ┌─────────────────┐   embed the QUESTION the same way (same Gemini model)
   │ 1. EMBED QUERY  │   → [-0.0222, 0.0277, -0.0138, …]  (768 dims)
   └─────────────────┘
            │
            ▼
   ┌─────────────────┐   pgvector finds the chunks whose vectors are CLOSEST
   │ 2. RETRIEVE     │   (cosine similarity) — "which passages are most about
   │   (vector       │    this question?"   Real result for this query:
   │    search)      │       #1  score 0.658   p.1-3   "SEOUL 6-DAY … 9:00 AM…"
   └─────────────────┘       #2  score 0.633   p.3-3   "nature day. Return…"
            │
            ▼
   ┌─────────────────┐   build a prompt:
   │ 3. BUILD PROMPT │     SYSTEM: "Answer ONLY from the context. If not there,
   │                 │              say you can't find it. Cite page numbers."
   │                 │     CONTEXT: [the retrieved chunks + their pages]
   │                 │     QUESTION: "What should we do on day 2?"
   └─────────────────┘
            │
            ▼
   ┌─────────────────┐   Gemini writes the answer FROM the context, streamed
   │ 4. GENERATE     │   token-by-token over SSE:
   │   (Gemini)      │     "On Day 2 … 9:00 AM Breakfast at Gurkha … 14:30
   │                 │      Namsan Cable Car + N Seoul Tower …  (p. 1-2)"
   └─────────────────┘
            │
            ▼
   Browser renders the streaming answer + citation chips (p. 1-2)
```

---

## Live ingestion trace

Here is Phase A run against a throwaway 2-page handbook PDF, printing the real
output of each stage (`extract_pages` → `chunk_pages` → `provider.embed`):

```
STEP 1  EXTRACT: 2 pages
   page 1: 180 chars  | starts: "ACME Coffee Roasters — Employee Handbook  Section…"
   page 2: 125 chars  | starts: "Section 2: Leave Policy  Employees receive 24 day…"

STEP 2  CHUNK: 1 chunk(s)  (chunk_chars=3500, overlap=525)
   chunk #0: 305 chars | pages p.1-2

STEP 3  EMBED: 1 chunk(s) -> 1 vector(s), each 768 dims
   chunk #0 vector, first 6 dims: [0.0137, -0.0198, 0.0294, -0.0546, -0.0014, 0.0057]

STEP 4  STORE: INSERT rows into pgvector (documents + chunks table)
```

What to notice:

- **Extraction is per page** — page numbers are preserved here so citations work
  later.
- **Chunking is size-based, not page-based** — the whole 305-char handbook fits
  in one ~3500-char chunk, so that single chunk spans `p.1-2`. A larger document
  would produce many chunks, each tagged with the page range it covers.
- **Embedding turns text into geometry** — each chunk becomes a fixed-length
  768-number vector. The numbers are not meaningful individually; what matters is
  that chunks about similar topics end up close together in this 768-dimensional
  space, which is what the query-time similarity search exploits.

This small example also shows the Phase-1 chunking limitation in miniature: a
whole document collapsing into one coarse `p.1-2` chunk is exactly what Phase 2's
smaller/smarter chunking will refine.

---

## The key insight (why this isn't just "ask ChatGPT")

In **Phase B, step 2**, the LLM never sees your whole PDF. It only sees the 2–5
chunks that are _semantically closest_ to your question. That single idea is what
makes RAG valuable:

- **Scales** — a 500-page manual still sends only ~5 relevant chunks to the LLM,
  not the whole book (LLMs have a limited context window, and sending everything
  is slow and expensive).
- **Grounded** — the answer is built from _your_ document, so it cites `p. 1-2`
  and cannot invent facts.
- **Refuses** — ask "what's the capital of France?" and the retrieved chunks
  won't contain it, so the system prompt makes the model reply _"I couldn't find
  that in the document"_ instead of answering from general knowledge.

---

## Where each step lives in the code

| Step                                           | File                                                                  |
| ---------------------------------------------- | --------------------------------------------------------------------- |
| Extract → chunk → embed → store (ingestion)    | [`ai-service/app/ingest.py`](../ai-service/app/ingest.py)             |
| Embed query + pgvector similarity search       | [`ai-service/app/retrieve.py`](../ai-service/app/retrieve.py)         |
| Build the grounded prompt + stream the answer  | [`ai-service/app/chat.py`](../ai-service/app/chat.py)                 |
| The Gemini embed/generate calls (swappable)    | [`ai-service/app/llm/provider.py`](../ai-service/app/llm/provider.py) |
| Vector schema (`chunks.embedding vector(768)`) | [`ai-service/sql/schema.sql`](../ai-service/sql/schema.sql)           |

---

## A note on chunk size (what Phase 2 improves)

In the real trace above, the 3-page itinerary became only **2 large chunks**, so
a "day 2" question retrieves a chunk spanning the whole trip — the answer is
correct, but the citation is coarse (`p. 1-2` rather than `p. 2`).

This is a known limitation of Phase 1's simple fixed-size chunker. **Phase 2**
addresses it with smaller/smarter chunking, hybrid (keyword + vector) search, and
re-ranking — yielding sharper retrieval and tighter citations. See
[`../PLAN.md`](../PLAN.md).
