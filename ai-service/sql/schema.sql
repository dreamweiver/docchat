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

-- Approximate-nearest-neighbour index (cosine distance)
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
  ON chunks USING hnsw (embedding vector_cosine_ops);

-- Speeds up per-document retrieval filters
CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
