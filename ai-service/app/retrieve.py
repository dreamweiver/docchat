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

When ``settings.rerank`` is on, the top fused candidates then go through an
LLM re-ranking pass: one ``complete()`` call scores each passage's relevance to
the question and the list is reordered by that score before the top-k cut.
Fusion maximizes recall (surface anything plausibly relevant); re-ranking adds
precision (put the genuinely best passages first). Re-ranking is fail-safe — any
LLM error or unparseable response falls back to the fused order, so it can only
help, never break retrieval.
"""

from __future__ import annotations

import json
import re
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


_RERANK_SYSTEM = (
    "You score how well each passage answers the user's question. "
    "Return ONLY a JSON array of objects like "
    '[{"index": 0, "score": 0.0}, ...], one per passage, where index is the '
    "passage number shown and score is a float in [0, 1] (1 = directly and "
    "fully answers the question, 0 = irrelevant). No prose, no code fences."
)


def _build_rerank_prompt(question: str, candidates: list[_Candidate]) -> str:
    blocks = [f"[{i}] {c.content}" for i, c in enumerate(candidates)]
    passages = "\n\n".join(blocks)
    return f"Question: {question}\n\nPassages:\n{passages}"


def _parse_rerank_scores(raw: str, n: int) -> list[float] | None:
    """Parse the LLM's JSON score array into a dense score-per-candidate list.

    Returns a list of length ``n`` (score for index i, default 0.0 if the model
    omitted it), or ``None`` if the response can't be parsed as the expected
    shape — the caller then falls back to the pre-rerank order. Tolerates code
    fences / surrounding prose by extracting the first JSON array.
    """
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None

    scores = [0.0] * n
    saw_valid = False
    for item in parsed:
        if not isinstance(item, dict) or "index" not in item or "score" not in item:
            continue
        idx = item["index"]
        if not isinstance(idx, int) or not (0 <= idx < n):
            continue
        try:
            scores[idx] = float(item["score"])
            saw_valid = True
        except (ValueError, TypeError):
            continue
    return scores if saw_valid else None


def _rerank(question: str, candidates: list[_Candidate]) -> list[_Candidate]:
    """Reorder candidates by LLM-judged relevance (stable on failure).

    One LLM call scores all candidates; results are sorted by score descending.
    If the LLM errors or returns an unparseable response, the input order is
    returned unchanged so re-ranking can only help, never break retrieval.
    """
    if len(candidates) <= 1:
        return candidates
    provider = get_provider()
    prompt = _build_rerank_prompt(question, candidates)
    try:
        raw = provider.complete(_RERANK_SYSTEM, prompt)
    except Exception:  # noqa: BLE001 — never let reranking break retrieval
        return candidates
    scores = _parse_rerank_scores(raw, len(candidates))
    if scores is None:
        return candidates
    # Stable sort by score desc; ties keep the pre-rerank (fused) order.
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    return [candidates[i] for i in order]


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
    fused_candidates = [c for c, _ in fused]

    if settings.rerank and len(fused_candidates) > 1:
        # Re-rank the top fused candidates (recall set), then keep top_k.
        pool = fused_candidates[: settings.rerank_candidates]
        reranked = _rerank(question, pool)
        # Score here is a descending rank proxy so the UI still sees an ordering;
        # the real relevance ordering is the list order itself.
        return [
            Retrieved(
                content=c.content,
                page_start=c.page_start,
                page_end=c.page_end,
                score=float(len(reranked) - rank),
            )
            for rank, c in enumerate(reranked[:k])
        ]

    return [
        Retrieved(
            content=c.content,
            page_start=c.page_start,
            page_end=c.page_end,
            score=score,
        )
        for c, score in fused[:k]
    ]
