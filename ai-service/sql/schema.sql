-- DocChat Phase 1 schema (pgvector).
-- Run against your Neon/Supabase free-tier Postgres.
-- Gemini embedding model outputs 768 dims → vector(768). Do NOT change to 1536.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per uploaded PDF
CREATE TABLE IF NOT EXISTS documents (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  filename    TEXT NOT NULL,
  num_pages   INT  NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk
CREATE TABLE IF NOT EXISTS chunks (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  content     TEXT NOT NULL,
  page_start  INT  NOT NULL,     -- for citations
  page_end    INT  NOT NULL,
  chunk_index INT  NOT NULL,
  embedding   vector(768) NOT NULL
);

-- Phase 2 (hybrid search): full-text vector over the chunk text, kept in sync
-- automatically by Postgres (STORED generated column). Paired with the vector
-- embedding, this gives a keyword arm that complements semantic similarity.
-- ADD COLUMN IF NOT EXISTS makes this safe to re-run on an existing table.
ALTER TABLE chunks
  ADD COLUMN IF NOT EXISTS content_tsv tsvector
  GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

-- Approximate-nearest-neighbour index (cosine distance)
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
  ON chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text search index for the keyword arm of hybrid retrieval
CREATE INDEX IF NOT EXISTS chunks_content_tsv_gin
  ON chunks USING gin (content_tsv);

-- Speeds up per-document retrieval filters
CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
