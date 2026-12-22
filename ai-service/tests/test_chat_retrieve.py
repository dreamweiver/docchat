"""Tests for answer_stream and retrieve wiring — mocked provider/DB (CI-safe).

Verifies the glue between retrieval, prompt building, and the provider's
streaming call, without touching Gemini or Postgres.
"""

from __future__ import annotations

from contextlib import contextmanager

from app import chat as chat_mod
from app import retrieve as retrieve_mod
from app.chat import SYSTEM_PROMPT, answer_stream
from app.retrieve import Retrieved, retrieve


class _FakeProvider:
    def __init__(self):
        self.seen_prompts = None

    def embed(self, texts):
        return [[0.1] * 768 for _ in texts]

    def complete_stream(self, system, user):
        self.seen_prompts = (system, user)
        yield "answer "
        yield "text"


def test_answer_stream_builds_grounded_prompt_and_returns_passages(monkeypatch):
    passages = [Retrieved(content="Alpha", page_start=1, page_end=1, score=0.9)]
    monkeypatch.setattr(chat_mod, "retrieve", lambda doc, q: passages)
    fake = _FakeProvider()
    monkeypatch.setattr(chat_mod, "get_provider", lambda: fake)

    stream, returned = answer_stream("doc-1", "What is alpha?")
    tokens = list(stream)

    assert tokens == ["answer ", "text"]
    assert returned is passages
    system, user = fake.seen_prompts
    assert system == SYSTEM_PROMPT
    assert "What is alpha?" in user
    assert "Alpha" in user  # retrieved context is in the prompt


def test_retrieve_embeds_question_and_maps_rows(monkeypatch):
    # Pure-vector path (hybrid disabled): single scored query, rows mapped 1:1.
    monkeypatch.setattr(retrieve_mod.settings, "hybrid_search", False)
    fake = _FakeProvider()
    monkeypatch.setattr(retrieve_mod, "get_provider", lambda: fake)

    captured = {}

    class _Cursor:
        def execute(self, sql, params):
            captured["sql"] = sql
            captured["params"] = params

        def fetchall(self):
            return [("Chunk A", 1, 2, 0.75), ("Chunk B", 3, 3, 0.50)]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Conn:
        def cursor(self):
            return _Cursor()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    @contextmanager
    def fake_get_conn():
        yield _Conn()

    monkeypatch.setattr(retrieve_mod, "get_conn", fake_get_conn)

    results = retrieve("doc-1", "question", k=2)

    assert len(results) == 2
    assert results[0] == Retrieved(content="Chunk A", page_start=1, page_end=2, score=0.75)
    assert results[1].score == 0.50
    # document_id and k were bound into the query params.
    assert "doc-1" in captured["params"]
    assert 2 in captured["params"]


# ---------------------------------------------------------------------------
# Hybrid search (Phase 2)
# ---------------------------------------------------------------------------


def test_reciprocal_rank_fusion_rewards_agreement_and_dedupes():
    from app.retrieve import _Candidate, reciprocal_rank_fusion

    def c(cid):
        return _Candidate(chunk_id=cid, content=cid, page_start=1, page_end=1)

    # "B" is ranked #1 by the keyword arm and #2 by the vector arm; "A" is only
    # #1 in the vector arm. With rrf_k small enough, B's agreement wins.
    vector = [c("A"), c("B"), c("C")]
    keyword = [c("B"), c("D")]

    fused = reciprocal_rank_fusion([vector, keyword], rrf_k=1)
    order = [cand.chunk_id for cand, _ in fused]

    assert order[0] == "B"  # appears high in both lists -> highest fused score
    assert set(order) == {"A", "B", "C", "D"}  # union, deduped by chunk_id
    # Scores are strictly descending.
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


class _HybridCursor:
    """Fake cursor returning distinct rows for the vector vs. keyword queries."""

    def __init__(self, vector_rows, keyword_rows):
        self._vector_rows = vector_rows
        self._keyword_rows = keyword_rows
        self._next = None
        self.executed = []

    def execute(self, sql, params):
        self.executed.append(sql)
        # Route by a token unique to each arm's SQL.
        self._next = self._keyword_rows if "tsquery" in sql else self._vector_rows

    def fetchall(self):
        return self._next

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_retrieve_hybrid_fuses_vector_and_keyword_arms(monkeypatch):
    monkeypatch.setattr(retrieve_mod.settings, "hybrid_search", True)
    monkeypatch.setattr(retrieve_mod.settings, "rrf_k", 1)
    fake = _FakeProvider()
    monkeypatch.setattr(retrieve_mod, "get_provider", lambda: fake)

    # (id, content, page_start, page_end)
    vector_rows = [("id-a", "Alpha", 1, 1), ("id-b", "Beta", 2, 2)]
    keyword_rows = [("id-b", "Beta", 2, 2), ("id-c", "Gamma", 3, 3)]
    cursor = _HybridCursor(vector_rows, keyword_rows)

    class _Conn:
        def cursor(self):
            return cursor

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    @contextmanager
    def fake_get_conn():
        yield _Conn()

    monkeypatch.setattr(retrieve_mod, "get_conn", fake_get_conn)

    results = retrieve("doc-1", "beta question", k=3)

    # Both arms ran (two execute calls), results are deduped across arms.
    assert len(cursor.executed) == 2
    contents = [r.content for r in results]
    assert contents[0] == "Beta"  # in both arms -> top after fusion
    assert set(contents) == {"Alpha", "Beta", "Gamma"}
    assert len(results) == 3  # id-b deduped, not counted twice


def test_retrieve_hybrid_respects_k(monkeypatch):
    monkeypatch.setattr(retrieve_mod.settings, "hybrid_search", True)
    fake = _FakeProvider()
    monkeypatch.setattr(retrieve_mod, "get_provider", lambda: fake)

    vector_rows = [("id-a", "A", 1, 1), ("id-b", "B", 2, 2), ("id-c", "C", 3, 3)]
    keyword_rows = [("id-d", "D", 4, 4)]
    cursor = _HybridCursor(vector_rows, keyword_rows)

    class _Conn:
        def cursor(self):
            return cursor

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    @contextmanager
    def fake_get_conn():
        yield _Conn()

    monkeypatch.setattr(retrieve_mod, "get_conn", fake_get_conn)

    results = retrieve("doc-1", "q", k=2)
    assert len(results) == 2  # fused union is 4, truncated to k
