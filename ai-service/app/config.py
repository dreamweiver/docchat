"""Central config, loaded from environment / .env.

Keep model ids here (NOT hardcoded across the codebase) — Gemini renames its
free Flash and embedding models often. Pick the current free ones from the
Gemini pricing page and set them here.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Postgres (Neon/Supabase free tier). e.g. postgresql://user:pass@host/db
    database_url: str = ""

    # Gemini
    gemini_api_key: str = ""
    # Model ids — verify current free-tier names with `uv run python -m app.list_models`.
    # gemini-embedding-2 defaults to 3072 dims but supports output_dimensionality;
    # we request 768 to match the pgvector column (change both together if you alter it).
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_chat_model: str = "gemini-2.5-flash"
    embedding_dim: int = 768

    # Retrieval
    top_k: int = 5

    # Hybrid search (Phase 2): combine a vector (semantic) arm and a keyword
    # (Postgres full-text) arm, fusing their ranked lists with Reciprocal Rank
    # Fusion. RRF needs no score normalization, so cosine and ts_rank scales
    # never have to be made comparable. Set hybrid_search=False to fall back to
    # pure vector retrieval.
    hybrid_search: bool = True
    # Candidates pulled from EACH arm before fusion (then fused down to top_k).
    # Wider than top_k so a chunk the vector arm ranks low can still surface if
    # the keyword arm ranks it high, and vice versa.
    fetch_k: int = 20
    # RRF constant: score = sum over arms of 1 / (rrf_k + rank). 60 is the value
    # from the original RRF paper and the de-facto default; larger flattens the
    # contribution of top ranks, smaller sharpens it.
    rrf_k: int = 60

    # Re-ranking (Phase 2): after fusion, ask the LLM to score the top fused
    # candidates for relevance to the question and reorder by that score, then
    # keep top_k. Fusion is recall-oriented (surface anything plausibly
    # relevant); re-ranking is precision-oriented (put the genuinely best
    # passages first). Set rerank=False to return the RRF order directly.
    rerank: bool = True
    # How many fused candidates to send to the re-ranker. Must be >= top_k;
    # scoring more costs one extra token-bounded LLM call's worth of context but
    # gives the re-ranker more to choose from. One call total, not one per chunk.
    rerank_candidates: int = 10

    # Conversation memory (Phase 2): use recent chat history so follow-up
    # questions work. Two uses, both fed by history the (stateless) client
    # sends per request — nothing is stored server-side:
    #   1. Condense a context-dependent follow-up ("what about its cost?") into a
    #      standalone query BEFORE retrieval, so the vector/keyword arms search
    #      the real intent, not a pronoun. One extra LLM call; fail-safe (falls
    #      back to the raw question on any error/empty result).
    #   2. Include recent turns in the generation prompt so the model can resolve
    #      references conversationally. History never relaxes the "answer only
    #      from the retrieved context" grounding rule.
    # Set conversation_memory=False to A/B against the stateless behaviour.
    conversation_memory: bool = True
    # How many most-recent history messages to use (caps prompt tokens / cost).
    history_turns: int = 6

    # Agentic mode (Phase 3): instead of one fixed retrieve->generate pass, run a
    # tool-use loop — the model is offered tools (search_document, …) and decides
    # which to call, iteratively, before answering. This lets it search multiple
    # times with refined queries for multi-part questions. Default OFF so the
    # proven Phase-2 pipeline stays the fallback and the two can be A/B compared.
    # Fail-safe: any loop error falls back to the Phase-2 answer path.
    agentic: bool = False
    # Hard cap on tool-call rounds per question — bounds free-tier LLM calls so a
    # confused agent can't loop and exhaust the per-minute quota. On reaching it,
    # the loop stops and answers from whatever it has gathered so far.
    max_agent_iterations: int = 4


    # Embedding concurrency. The embedding model returns a meaningless single
    # vector when given a list (verified), so we must embed one text per call.
    # Instead of batching we parallelize the per-text calls with a bounded pool;
    # each call is ~0.5s of latency, so modest concurrency gives a large speedup
    # on big PDFs while staying under the free-tier per-minute cap. Keep this
    # low (free tier) — raise only if your quota allows.
    embed_concurrency: int = 5

    # Chunking (tokens approximated as ~4 chars).
    # Phase 2: a sentence-aware recursive splitter replaced the blunt char-window.
    # Smaller, boundary-aligned chunks give finer-grained, self-contained passages
    # (better context_precision) and never cut mid-word/mid-sentence.
    chunk_chars: int = 1200          # ~300 tokens — finer-grained than Phase 1's 3500
    chunk_overlap_chars: int = 180   # ~15% overlap, carried back to a clean boundary

    # Retention — documents (and their chunks) are deleted this many hours after
    # upload. Enforced lazily: each /ingest sweeps expired documents first.
    retention_hours: int = 24


settings = Settings()
