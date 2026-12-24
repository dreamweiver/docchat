"""FastAPI app: /health, /config, /ingest, /chat (SSE streaming), DELETE /documents/{id}."""

from __future__ import annotations

import json
import os
import tempfile
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel

from app.chat import answer_events
from app.condense import Turn
from app.config import settings
from app.documents import delete_document, document_exists
from app.events import CitationsEvent, DoneEvent, StepEvent, TokenEvent
from app.ingest import ingest_pdf

app = FastAPI(title="DocChat AI Service", version="0.1.0")

# Allow the Next.js dev server to call us.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send the bare root URL to the interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/config")
def get_config() -> dict:
    """Public, non-secret config the UI needs — e.g. the retention window to display."""
    return {"retention_hours": settings.retention_hours}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict:  # noqa: B008 (FastAPI dependency idiom)
    # Save upload to a temp file; pypdf reads from a path.
    suffix = os.path.splitext(file.filename or "upload.pdf")[1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        return ingest_pdf(tmp_path, filename=file.filename or "upload.pdf")
    finally:
        os.unlink(tmp_path)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    document_id: str
    question: str
    # Prior turns the client holds (it owns history; the server stores nothing).
    # Used to condense follow-ups before retrieval and to resolve references in
    # the answer prompt. Optional — absent/empty means a stateless single-shot.
    history: list[ChatTurn] | None = None


@app.get("/documents/{document_id}/exists")
def document_exists_route(document_id: str) -> dict:
    """Does this document still exist? Used by the client to validate a restored session.

    Returns {"exists": false} for a malformed id rather than erroring, so a stale
    localStorage value can never 500 the client.
    """
    try:
        exists = document_exists(document_id)
    except Exception:
        exists = False
    return {"exists": exists}


@app.delete("/documents/{document_id}")
def delete_document_route(document_id: str) -> dict:
    """Explicitly delete a document and its chunks (the UI 'Remove' action)."""
    removed = delete_document(document_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": document_id}


@app.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    history = [Turn(role=t.role, content=t.content) for t in (req.history or [])]
    events = answer_events(req.document_id, req.question, history)

    def event_gen():
        for ev in events:
            if isinstance(ev, StepEvent):
                # Agent progress (search/calculate), surfaced live before the answer.
                payload = {"tool": ev.tool, "summary": ev.summary}
                yield f"event: step\ndata: {json.dumps(payload)}\n\n"
            elif isinstance(ev, CitationsEvent):
                citations = [
                    {"page_start": p.page_start, "page_end": p.page_end, "score": round(p.score, 4)}
                    for p in ev.citations
                ]
                yield f"event: citations\ndata: {json.dumps(citations)}\n\n"
            elif isinstance(ev, TokenEvent):
                yield f"event: token\ndata: {json.dumps(ev.text)}\n\n"
            elif isinstance(ev, DoneEvent):
                yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
