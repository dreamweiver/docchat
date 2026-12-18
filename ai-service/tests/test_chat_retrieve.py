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
