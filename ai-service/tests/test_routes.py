"""Route tests for the FastAPI service — fully mocked, no DB/network (CI-safe).

main.py imports its collaborators by name (answer_stream, ingest_pdf,
delete_document, document_exists), so we monkeypatch them on the `app.main`
module to exercise the HTTP layer in isolation.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.main import app
from app.retrieve import Retrieved

client = TestClient(app)


def test_root_redirects_to_docs():
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code in (307, 308)
    assert resp.headers["location"] == "/docs"


def test_config_returns_retention_hours():
    resp = client.get("/config")
    assert resp.status_code == 200
    assert resp.json() == {"retention_hours": settings.retention_hours}


def test_ingest_saves_upload_and_returns_result(monkeypatch):
    seen = {}

    def fake_ingest_pdf(path, filename):
        seen["path"] = path
        seen["filename"] = filename
        return {"document_id": "doc-1", "num_chunks": 3}

    monkeypatch.setattr(main, "ingest_pdf", fake_ingest_pdf)

    resp = client.post(
        "/ingest",
        files={"file": ("hello.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
    )

    assert resp.status_code == 200
    assert resp.json() == {"document_id": "doc-1", "num_chunks": 3}
    assert seen["filename"] == "hello.pdf"
    assert seen["path"].endswith(".pdf")  # suffix preserved from filename


def test_document_exists_true(monkeypatch):
    monkeypatch.setattr(main, "document_exists", lambda _id: True)
    resp = client.get("/documents/doc-1/exists")
    assert resp.status_code == 200
    assert resp.json() == {"exists": True}


def test_document_exists_swallows_errors_as_false(monkeypatch):
    def boom(_id):
        raise RuntimeError("bad id")

    monkeypatch.setattr(main, "document_exists", boom)
    resp = client.get("/documents/garbage/exists")
    assert resp.status_code == 200
    assert resp.json() == {"exists": False}  # never 500s on a stale/bad id


def test_delete_document_found(monkeypatch):
    monkeypatch.setattr(main, "delete_document", lambda _id: True)
    resp = client.delete("/documents/doc-1")
    assert resp.status_code == 200
    assert resp.json() == {"deleted": "doc-1"}


def test_delete_document_not_found_returns_404(monkeypatch):
    monkeypatch.setattr(main, "delete_document", lambda _id: False)
    resp = client.delete("/documents/missing")
    assert resp.status_code == 404


def test_chat_streams_citations_then_tokens_then_done(monkeypatch):
    from app.events import CitationsEvent, DoneEvent, TokenEvent

    passages = [Retrieved(content="ctx", page_start=1, page_end=2, score=0.1234)]

    def fake_answer_events(document_id, question, history=None):
        assert document_id == "doc-1"
        assert question == "What?"
        yield CitationsEvent(citations=passages)
        yield TokenEvent(text="Hello")
        yield TokenEvent(text=" world")
        yield DoneEvent()

    monkeypatch.setattr(main, "answer_events", fake_answer_events)

    resp = client.post("/chat", json={"document_id": "doc-1", "question": "What?"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    # Citations event first, with page range and rounded score.
    assert "event: citations" in body
    assert '"page_start": 1' in body
    assert '"page_end": 2' in body
    assert "0.1234" in body
    # Then token events, then a terminal done event.
    assert body.index("event: citations") < body.index("event: token")
    assert '"Hello"' in body
    assert body.rstrip().endswith("event: done\ndata: {}")


def test_chat_streams_agent_step_events(monkeypatch):
    from app.events import CitationsEvent, DoneEvent, StepEvent, TokenEvent

    def fake_answer_events(document_id, question, history=None):
        yield StepEvent(tool="search_document", summary="Searching: cost")
        yield CitationsEvent(citations=[])
        yield TokenEvent(text="hi")
        yield DoneEvent()

    monkeypatch.setattr(main, "answer_events", fake_answer_events)

    resp = client.post("/chat", json={"document_id": "doc-1", "question": "cost?"})
    body = resp.text
    assert "event: step" in body
    assert '"tool": "search_document"' in body
    assert "Searching: cost" in body
    # Step comes before citations/tokens.
    assert body.index("event: step") < body.index("event: citations")


def test_chat_forwards_history_as_turns(monkeypatch):
    from app.events import DoneEvent

    seen = {}

    def fake_answer_events(document_id, question, history=None):
        seen["history"] = history
        yield DoneEvent()

    monkeypatch.setattr(main, "answer_events", fake_answer_events)

    resp = client.post(
        "/chat",
        json={
            "document_id": "doc-1",
            "question": "its cost?",
            "history": [
                {"role": "user", "content": "about the X API"},
                {"role": "assistant", "content": "it does foo"},
            ],
        },
    )

    assert resp.status_code == 200
    history = seen["history"]
    assert [(t.role, t.content) for t in history] == [
        ("user", "about the X API"),
        ("assistant", "it does foo"),
    ]


def test_chat_without_history_passes_empty_list(monkeypatch):
    from app.events import DoneEvent

    seen = {}

    def fake_answer_events(document_id, question, history=None):
        seen["history"] = history
        yield DoneEvent()

    monkeypatch.setattr(main, "answer_events", fake_answer_events)

    resp = client.post("/chat", json={"document_id": "doc-1", "question": "What?"})
    assert resp.status_code == 200
    assert seen["history"] == []


def test_chat_rejects_invalid_history_role():
    resp = client.post(
        "/chat",
        json={
            "document_id": "doc-1",
            "question": "q",
            "history": [{"role": "system", "content": "nope"}],
        },
    )
    assert resp.status_code == 422  # role must be user|assistant


def test_chat_rejects_missing_fields():
    resp = client.post("/chat", json={"document_id": "doc-1"})  # no question
    assert resp.status_code == 422  # pydantic validation
