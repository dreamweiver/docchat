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

    # Chunking (tokens approximated as ~4 chars; refined in Phase 2)
    chunk_chars: int = 3500          # ~800-1000 tokens
    chunk_overlap_chars: int = 525   # ~15% overlap

    # Retention — documents (and their chunks) are deleted this many hours after
    # upload. Enforced lazily: each /ingest sweeps expired documents first.
    retention_hours: int = 24


settings = Settings()
