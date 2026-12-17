"""Retrieval: embed the question, cosine-search top-k chunks for a document."""

from __future__ import annotations

from dataclasses import dataclass

from pgvector import Vector

from app.config import settings
from app.db import get_conn
from app.llm.provider import get_provider


@dataclass
class Retrieved:
    content: str
    page_start: int
    page_end: int
    score: float


def retrieve(document_id: str, question: str, k: int | None = None) -> list[Retrieved]:
    k = k or settings.top_k
    provider = get_provider()
    query_vec = Vector(provider.embed([question])[0])

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
                SELECT content, page_start, page_end,
                       1 - (embedding <=> %s::vector) AS score
                FROM chunks
                WHERE document_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
            (query_vec, document_id, query_vec, k),
        )
        rows = cur.fetchall()

    return [
        Retrieved(content=r[0], page_start=r[1], page_end=r[2], score=float(r[3]))
        for r in rows
    ]
