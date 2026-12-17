"""FastAPI app: /health, /ingest, /chat (SSE streaming)."""

from __future__ import annotations

import json
import os
import tempfile

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel

from app.chat import answer_stream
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


class ChatRequest(BaseModel):
    document_id: str
    question: str


@app.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    stream, passages = answer_stream(req.document_id, req.question)

    def event_gen():
        # First event: citations, so the UI can render sources immediately.
        citations = [
            {"page_start": p.page_start, "page_end": p.page_end, "score": round(p.score, 4)}
            for p in passages
        ]
        yield f"event: citations\ndata: {json.dumps(citations)}\n\n"
        # Then stream answer tokens.
        for token in stream:
            yield f"event: token\ndata: {json.dumps(token)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
