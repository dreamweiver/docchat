"""Ingestion: PDF -> per-page text -> chunks -> embeddings -> Postgres.

Phase 1 uses a simple char-based recursive-ish splitter. Chunking *strategy*
is a Phase 2 experiment — don't over-tune it here.
"""

from __future__ import annotations

from dataclasses import dataclass

from pypdf import PdfReader

from app.config import settings
from app.db import get_conn
from app.documents import sweep_expired
from app.llm.provider import get_provider


@dataclass
class Chunk:
    content: str
    page_start: int
    page_end: int
    chunk_index: int


def extract_pages(pdf_bytes_path: str) -> list[str]:
    """Return text for each page (index 0 == page 1)."""
    reader = PdfReader(pdf_bytes_path)
    return [(page.extract_text() or "") for page in reader.pages]


def chunk_pages(pages: list[str]) -> list[Chunk]:
    """Naive char-window chunker that tracks page boundaries for citations.

    Concatenates pages with markers, then windows over the full text, mapping
    each window back to the page range it covers.
    """
    # Build a flat char stream with (char_index -> page_number) mapping.
    full = []
    char_page: list[int] = []
    for page_no, text in enumerate(pages, start=1):
        char_page.extend([page_no] * len(text))
        full.append(text)
    flat = "".join(full)

    chunks: list[Chunk] = []
    size = settings.chunk_chars
    overlap = settings.chunk_overlap_chars
    step = max(1, size - overlap)

    idx = 0
    chunk_index = 0
    while idx < len(flat):
        window = flat[idx : idx + size]
        if not window.strip():
            idx += step
            continue
        start_page = char_page[idx] if idx < len(char_page) else pages_len(pages)
        end_char = min(idx + size, len(char_page)) - 1
        end_page = char_page[end_char] if 0 <= end_char < len(char_page) else start_page
        chunks.append(
            Chunk(
                content=window,
                page_start=start_page,
                page_end=end_page,
                chunk_index=chunk_index,
            )
        )
        chunk_index += 1
        idx += step
    return chunks


def pages_len(pages: list[str]) -> int:
    return max(1, len(pages))


def ingest_pdf(pdf_path: str, filename: str) -> dict:
    """Full ingest pipeline. Returns {document_id, num_chunks}."""
    # Lazy retention: remove expired documents before adding a new one.
    sweep_expired()

    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("No extractable text found in PDF")

    provider = get_provider()
    # TODO(Phase 2): cache embeddings so unchanged chunks are not re-embedded.
    embeddings = provider.embed([c.content for c in chunks])
    # Guard: never let a count mismatch silently drop chunks via zip().
    if len(embeddings) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch: {len(chunks)} chunks but "
            f"{len(embeddings)} embeddings returned"
        )

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (filename, num_pages) VALUES (%s, %s) RETURNING id",
                (filename, len(pages)),
            )
            document_id = cur.fetchone()[0]
            for c, emb in zip(chunks, embeddings, strict=True):
                cur.execute(
                    """
                    INSERT INTO chunks
                        (document_id, content, page_start, page_end, chunk_index, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (document_id, c.content, c.page_start, c.page_end, c.chunk_index, emb),
                )
        conn.commit()

    return {"document_id": str(document_id), "num_chunks": len(chunks)}
