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

    def complete(self, system, user):
        # Default rerank response: unparseable, so retrieve falls back to the
        # fused order. Tests that exercise real reranking set their own provider.
        return ""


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


def test_answer_stream_condenses_followup_and_includes_history(monkeypatch):
    from app import condense as condense_mod
    from app.condense import Turn

    passages = [Retrieved(content="Pricing details", page_start=4, page_end=4, score=0.8)]
    searched = {}

    def fake_retrieve(doc, q):
        searched["query"] = q
        return passages

    monkeypatch.setattr(chat_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(chat_mod.settings, "conversation_memory", True)

    # condense_question (called inside answer_stream) rewrites the follow-up.
    class _CondenseProvider:
        def complete(self, system, user):
            return "What is the cost of the X API?"

    monkeypatch.setattr(condense_mod, "get_provider", lambda: _CondenseProvider())

    # answer_stream's own provider handles the generation stream.
    gen = _FakeProvider()
    monkeypatch.setattr(chat_mod, "get_provider", lambda: gen)

    history = [
        Turn("user", "Tell me about the X API."),
        Turn("assistant", "The X API does foo."),
    ]
    stream, returned = answer_stream("doc-1", "what about its cost?", history)
    list(stream)

    # Retrieval used the condensed, standalone query — not the raw pronoun form.
    assert searched["query"] == "What is the cost of the X API?"
    assert returned is passages
    _, user = gen.seen_prompts
    # Generation prompt carries the history and the original question + context.
    assert "Chat history:" in user
    assert "Tell me about the X API." in user
    assert "what about its cost?" in user
    assert "Pricing details" in user


def test_answer_events_delegates_to_agent_when_agentic(monkeypatch):
    # With agentic on, answer_events yields the agent's event stream.
    from app.events import CitationsEvent, DoneEvent, StepEvent, TokenEvent

    monkeypatch.setattr(chat_mod.settings, "agentic", True)
    passages = [Retrieved(content="Agent ctx", page_start=1, page_end=1, score=1.0)]

    def fake_run_agent_events(doc, q, history=None):
        assert doc == "doc-1"
        assert q == "agent question"
        return iter(
            [
                StepEvent(tool="search_document", summary="Searching: x"),
                CitationsEvent(citations=passages),
                TokenEvent(text="agent answer"),
                DoneEvent(),
            ]
        )

    import app.agent as agent_mod

    monkeypatch.setattr(agent_mod, "run_agent_events", fake_run_agent_events)

    events = list(chat_mod.answer_events("doc-1", "agent question"))
    assert [type(e).__name__ for e in events] == [
        "StepEvent",
        "CitationsEvent",
        "TokenEvent",
        "DoneEvent",
    ]


def test_answer_events_falls_back_to_pipeline_when_agent_errors(monkeypatch):
    # If the agent setup raises, answer_events falls back to the Phase-2 path
    # without having yielded anything (no half-sent stream).
    from app.events import CitationsEvent, DoneEvent, TokenEvent

    monkeypatch.setattr(chat_mod.settings, "agentic", True)
    passages = [Retrieved(content="Fallback ctx", page_start=2, page_end=2, score=0.7)]
    monkeypatch.setattr(chat_mod, "retrieve", lambda doc, q: passages)
    fake = _FakeProvider()
    monkeypatch.setattr(chat_mod, "get_provider", lambda: fake)

    import app.agent as agent_mod

    def boom(doc, q, history=None):
        raise RuntimeError("agent exploded")

    monkeypatch.setattr(agent_mod, "run_agent_events", boom)

    events = list(chat_mod.answer_events("doc-1", "q"))
    # Phase-2 shape: one CitationsEvent, the provider's tokens, then Done.
    assert isinstance(events[0], CitationsEvent)
    assert events[0].citations is passages
    assert "".join(e.text for e in events if isinstance(e, TokenEvent)) == "answer text"
    assert isinstance(events[-1], DoneEvent)


def test_answer_events_non_agentic_pipeline_shape(monkeypatch):
    # Default (non-agentic): answer_events wraps answer_stream into events.
    from app.events import CitationsEvent, DoneEvent

    monkeypatch.setattr(chat_mod.settings, "agentic", False)
    passages = [Retrieved(content="ctx", page_start=1, page_end=1, score=0.5)]
    monkeypatch.setattr(chat_mod, "retrieve", lambda doc, q: passages)
    fake = _FakeProvider()
    monkeypatch.setattr(chat_mod, "get_provider", lambda: fake)

    events = list(chat_mod.answer_events("doc-1", "q"))
    assert isinstance(events[0], CitationsEvent)
    assert not any(type(e).__name__ == "StepEvent" for e in events)  # no steps in pipeline
    assert isinstance(events[-1], DoneEvent)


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
    monkeypatch.setattr(retrieve_mod.settings, "rerank", False)  # test fusion order only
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
    monkeypatch.setattr(retrieve_mod.settings, "rerank", False)  # test fusion/k only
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


# ---------------------------------------------------------------------------
# Re-ranking (Phase 2)
# ---------------------------------------------------------------------------


def _cand(cid, content=None):
    from app.retrieve import _Candidate

    return _Candidate(chunk_id=cid, content=content or cid, page_start=1, page_end=1)


def test_parse_rerank_scores_happy_path():
    from app.retrieve import _parse_rerank_scores

    raw = '[{"index": 0, "score": 0.2}, {"index": 1, "score": 0.9}]'
    assert _parse_rerank_scores(raw, 2) == [0.2, 0.9]


def test_parse_rerank_scores_tolerates_code_fence_and_prose():
    from app.retrieve import _parse_rerank_scores

    raw = 'Here you go:\n```json\n[{"index": 1, "score": 1.0}]\n```'
    # index 0 omitted -> defaults to 0.0; index 1 filled.
    assert _parse_rerank_scores(raw, 2) == [0.0, 1.0]


def test_parse_rerank_scores_returns_none_on_garbage():
    from app.retrieve import _parse_rerank_scores

    assert _parse_rerank_scores("not json at all", 3) is None
    assert _parse_rerank_scores('{"not": "a list"}', 3) is None
    assert _parse_rerank_scores("[1, 2, 3]", 3) is None  # no index/score dicts


def test_parse_rerank_scores_skips_malformed_items():
    from app.retrieve import _parse_rerank_scores

    # Out-of-range index, non-int index, and non-numeric score are all skipped;
    # the one valid item still yields a score vector (so not None).
    raw = (
        '[{"index": 9, "score": 1.0},'  # index out of range
        ' {"index": "x", "score": 0.5},'  # non-int index
        ' {"index": 0, "score": "nope"},'  # non-numeric score
        ' {"index": 1, "score": 0.7}]'  # the only valid one
    )
    assert _parse_rerank_scores(raw, 2) == [0.0, 0.7]


def test_rerank_single_candidate_skips_llm(monkeypatch):
    from app import retrieve as rmod

    class _NeverCalled:
        def complete(self, system, user):
            raise AssertionError("LLM should not be called for <=1 candidate")

    monkeypatch.setattr(rmod, "get_provider", lambda: _NeverCalled())
    cands = [_cand("only")]
    assert rmod._rerank("q", cands) == cands


def test_rerank_falls_back_when_response_unparseable(monkeypatch):
    from app import retrieve as rmod

    class _JunkProvider:
        def complete(self, system, user):
            return "I cannot score these."  # no JSON array -> None -> fallback

    monkeypatch.setattr(rmod, "get_provider", lambda: _JunkProvider())
    cands = [_cand("a"), _cand("b")]
    assert [c.chunk_id for c in rmod._rerank("q", cands)] == ["a", "b"]


def test_rerank_reorders_by_llm_score(monkeypatch):
    from app import retrieve as rmod

    class _ScoringProvider:
        def complete(self, system, user):
            # Rank the 2nd passage highest, then 0th, then 1st.
            return '[{"index":0,"score":0.5},{"index":1,"score":0.1},{"index":2,"score":0.9}]'

    monkeypatch.setattr(rmod, "get_provider", lambda: _ScoringProvider())
    cands = [_cand("a"), _cand("b"), _cand("c")]
    out = rmod._rerank("q", cands)
    assert [c.chunk_id for c in out] == ["c", "a", "b"]


def test_rerank_falls_back_to_input_order_on_llm_error(monkeypatch):
    from app import retrieve as rmod

    class _BoomProvider:
        def complete(self, system, user):
            raise RuntimeError("429 rate limited")

    monkeypatch.setattr(rmod, "get_provider", lambda: _BoomProvider())
    cands = [_cand("a"), _cand("b"), _cand("c")]
    out = rmod._rerank("q", cands)
    assert [c.chunk_id for c in out] == ["a", "b", "c"]  # unchanged


def test_retrieve_applies_reranking_over_fused_candidates(monkeypatch):
    monkeypatch.setattr(retrieve_mod.settings, "hybrid_search", True)
    monkeypatch.setattr(retrieve_mod.settings, "rerank", True)

    class _RerankProvider:
        def embed(self, texts):
            return [[0.1] * 768 for _ in texts]

        def complete(self, system, user):
            # Promote the keyword-only hit ("Gamma") to the top regardless of
            # its fused rank, to prove reranking reorders the final result.
            return (
                '[{"index":0,"score":0.1},{"index":1,"score":0.2},'
                '{"index":2,"score":0.99}]'
            )

    monkeypatch.setattr(retrieve_mod, "get_provider", lambda: _RerankProvider())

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

    results = retrieve("doc-1", "gamma?", k=3)
    # Reranker scored index 2 highest -> that candidate is now first.
    assert results[0].content == "Gamma"
    assert {r.content for r in results} == {"Alpha", "Beta", "Gamma"}


def test_rerank_preserves_fused_order_on_ties():
    # Equal scores must not reshuffle: stable sort keeps the input (fused) order.
    from app import retrieve as rmod

    class _TieProvider:
        def complete(self, system, user):
            return '[{"index":0,"score":0.5},{"index":1,"score":0.5},{"index":2,"score":0.5}]'

    import app.retrieve as patched
    original = patched.get_provider
    patched.get_provider = lambda: _TieProvider()
    try:
        cands = [_cand("a"), _cand("b"), _cand("c")]
        out = rmod._rerank("q", cands)
    finally:
        patched.get_provider = original
    assert [c.chunk_id for c in out] == ["a", "b", "c"]


def _hybrid_conn(vector_rows, keyword_rows):
    """Build a fake connection/cursor pair for the two-arm hybrid query."""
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

    return fake_get_conn, cursor


def test_retrieve_rerank_off_returns_fused_order_without_llm(monkeypatch):
    # Functional contract: rerank=False bypasses the LLM entirely and returns
    # the pure RRF-fused order.
    monkeypatch.setattr(retrieve_mod.settings, "hybrid_search", True)
    monkeypatch.setattr(retrieve_mod.settings, "rerank", False)

    class _NoRerankProvider:
        def embed(self, texts):
            return [[0.1] * 768 for _ in texts]

        def complete(self, system, user):
            raise AssertionError("complete() must not be called when rerank is off")

    monkeypatch.setattr(retrieve_mod, "get_provider", lambda: _NoRerankProvider())

    vector_rows = [("id-a", "Alpha", 1, 1), ("id-b", "Beta", 2, 2)]
    keyword_rows = [("id-b", "Beta", 2, 2), ("id-c", "Gamma", 3, 3)]
    fake_get_conn, _ = _hybrid_conn(vector_rows, keyword_rows)
    monkeypatch.setattr(retrieve_mod, "get_conn", fake_get_conn)

    results = retrieve("doc-1", "q", k=3)
    # Beta is in both arms -> fused #1; no reranking applied.
    assert results[0].content == "Beta"
    assert {r.content for r in results} == {"Alpha", "Beta", "Gamma"}


def test_retrieve_rerank_only_scores_rerank_candidates(monkeypatch):
    # Functional contract: only the top `rerank_candidates` fused hits are sent
    # to the LLM, not the whole fused list (bounds cost on large candidate sets).
    monkeypatch.setattr(retrieve_mod.settings, "hybrid_search", True)
    monkeypatch.setattr(retrieve_mod.settings, "rerank", True)
    monkeypatch.setattr(retrieve_mod.settings, "rerank_candidates", 2)

    seen = {}

    class _CountingProvider:
        def embed(self, texts):
            return [[0.1] * 768 for _ in texts]

        def complete(self, system, user):
            # Count how many "[i] " passage markers were included in the prompt.
            import re as _re

            seen["n_passages"] = len(_re.findall(r"\[\d+\]", user))
            return '[{"index":0,"score":0.9},{"index":1,"score":0.1}]'

    monkeypatch.setattr(retrieve_mod, "get_provider", lambda: _CountingProvider())

    # Four distinct fused candidates, but rerank_candidates=2.
    vector_rows = [("id-a", "A", 1, 1), ("id-b", "B", 2, 2), ("id-c", "C", 3, 3)]
    keyword_rows = [("id-d", "D", 4, 4)]
    fake_get_conn, _ = _hybrid_conn(vector_rows, keyword_rows)
    monkeypatch.setattr(retrieve_mod, "get_conn", fake_get_conn)

    retrieve("doc-1", "q", k=5)
    assert seen["n_passages"] == 2  # only the top 2 candidates were scored


def test_retrieve_rerank_caps_results_at_k(monkeypatch):
    # Functional contract: even with a larger reranked pool, only k are returned.
    monkeypatch.setattr(retrieve_mod.settings, "hybrid_search", True)
    monkeypatch.setattr(retrieve_mod.settings, "rerank", True)
    monkeypatch.setattr(retrieve_mod.settings, "rerank_candidates", 10)

    class _RerankProvider:
        def embed(self, texts):
            return [[0.1] * 768 for _ in texts]

        def complete(self, system, user):
            return (
                '[{"index":0,"score":0.1},{"index":1,"score":0.2},'
                '{"index":2,"score":0.3},{"index":3,"score":0.4}]'
            )

    monkeypatch.setattr(retrieve_mod, "get_provider", lambda: _RerankProvider())

    vector_rows = [("id-a", "A", 1, 1), ("id-b", "B", 2, 2), ("id-c", "C", 3, 3)]
    keyword_rows = [("id-d", "D", 4, 4)]
    fake_get_conn, _ = _hybrid_conn(vector_rows, keyword_rows)
    monkeypatch.setattr(retrieve_mod, "get_conn", fake_get_conn)

    results = retrieve("doc-1", "q", k=2)
    assert len(results) == 2  # reranked pool is 4, capped to k
    # Fused order of the 4 candidates is [A, D, B, C] (A & D tie on RRF, A first
    # as it's seen in the vector arm). The reranker scores index 3 highest, then
    # index 2 -> C then B.
    assert [r.content for r in results] == ["C", "B"]
