"""Document lifecycle: TTL sweep and explicit deletion.

Kept separate from ingest/retrieve so lifecycle concerns live in one place.
Chunks are removed automatically via the `chunks.document_id` ON DELETE CASCADE,
so deleting a `documents` row is sufficient.
"""

from __future__ import annotations

from app.config import settings
from app.db import get_conn


def sweep_expired() -> int:
    """Delete documents older than the retention window. Returns rows removed.

    Enforced lazily (called at the start of each ingest) so no scheduler is
    needed — fits a free-tier deployment with no always-on worker.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM documents
                WHERE created_at < now() - make_interval(hours => %s)
                """,
                (settings.retention_hours,),
            )
            removed = cur.rowcount
        conn.commit()
    return removed


def delete_document(document_id: str) -> bool:
    """Explicitly delete one document (and its chunks). Returns True if a row was removed."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            removed = cur.rowcount
        conn.commit()
    return removed > 0


def document_exists(document_id: str) -> bool:
    """Whether a document row still exists (used to validate a restored session)."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT 1 FROM documents WHERE id = %s", (document_id,))
        return cur.fetchone() is not None
