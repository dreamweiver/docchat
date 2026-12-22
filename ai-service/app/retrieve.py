"""Retrieval: find the top-k chunks for a question.

Two strategies, selected by ``settings.hybrid_search``:

* **Vector (semantic)** — embed the question and cosine-search the chunk
  embeddings. Good at paraphrase / meaning, weak on rare exact terms.
* **Hybrid** — run the vector arm *and* a keyword arm (Postgres full-text
  search over ``content_tsv``), then fuse the two ranked lists with Reciprocal
  Rank Fusion. Keyword recall rescues exact names/IDs/acronyms that embeddings
  miss, while the vector arm keeps semantic matches.

RRF is used for fusion because it combines by *rank position*, so the two arms'
incomparable scores (cosine distance vs. ``ts_rank_cd``) never need
normalization. See ``settings.rrf_k`` / ``fetch_k``.
"""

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


@dataclass
class _Candidate:
    """A chunk returned by one arm, with enough to dedupe and fuse."""

    chunk_id: str
    content: str
    page_start: int
    page_end: int


def _vector_candidates(cur, query_vec: Vector, document_id: str, k: int) -> list[_Candidate]:
    cur.execute(
        """
            SELECT id, content, page_start, page_end
            FROM chunks
            WHERE document_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
        (document_id, query_vec, k),
    )
    return [_Candidate(str(r[0]), r[1], r[2], r[3]) for r in cur.fetchall()]


def _keyword_candidates(cur, question: str, document_id: str, k: int) -> list[_Candidate]:
    # websearch_to_tsquery parses human query syntax (quotes, OR, -) safely and
    # never raises on arbitrary input, unlike plainto/to_tsquery. ts_rank_cd
    # orders by cover density. A query with no lexemes matches nothing -> [].
    cur.execute(
        """
            SELECT id, content, page_start, page_end
            FROM chunks
            WHERE document_id = %s
              AND content_tsv @@ websearch_to_tsquery('english', %s)
            ORDER BY ts_rank_cd(content_tsv, websearch_to_tsquery('english', %s)) DESC
            LIMIT %s
            """,
        (document_id, question, question, k),
    )
    return [_Candidate(str(r[0]), r[1], r[2], r[3]) for r in cur.fetchall()]


def reciprocal_rank_fusion(
    ranked_lists: list[list[_Candidate]], rrf_k: int
) -> list[tuple[_Candidate, float]]:
    """Fuse ranked candidate lists into one, highest fused score first.

    Each candidate contributes ``1 / (rrf_k + rank)`` per list it appears in
    (rank 1-based). Candidates are matched across lists by ``chunk_id``; the
    first-seen ``_Candidate`` object is kept for the output. Pure and
    DB-independent so it can be unit-tested directly.
    """
    scores: dict[str, float] = {}
    seen: dict[str, _Candidate] = {}
    for candidates in ranked_lists:
        for rank, cand in enumerate(candidates, start=1):
            scores[cand.chunk_id] = scores.get(cand.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            seen.setdefault(cand.chunk_id, cand)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(seen[cid], score) for cid, score in ranked]


def retrieve(document_id: str, question: str, k: int | None = None) -> list[Retrieved]:
    k = k or settings.top_k
    provider = get_provider()
    query_vec = Vector(provider.embed([question])[0])

    with get_conn() as conn, conn.cursor() as cur:
        if not settings.hybrid_search:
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
            return [
                Retrieved(content=r[0], page_start=r[1], page_end=r[2], score=float(r[3]))
                for r in cur.fetchall()
            ]

        fetch_k = settings.fetch_k
        vector_hits = _vector_candidates(cur, query_vec, document_id, fetch_k)
        keyword_hits = _keyword_candidates(cur, question, document_id, fetch_k)

    fused = reciprocal_rank_fusion([vector_hits, keyword_hits], settings.rrf_k)
    return [
        Retrieved(
            content=c.content,
            page_start=c.page_start,
            page_end=c.page_end,
            score=score,
        )
        for c, score in fused[:k]
    ]
