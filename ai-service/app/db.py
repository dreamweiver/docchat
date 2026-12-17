"""Postgres + pgvector connection helpers (psycopg 3, sync — simple for Phase 1)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    """Yield a connection with the pgvector type registered."""
    conn = psycopg.connect(settings.database_url)
    try:
        register_vector(conn)
        yield conn
    finally:
        conn.close()
