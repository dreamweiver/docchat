"""Ingestion: PDF -> per-page text -> chunks -> embeddings -> Postgres.

Chunking (Phase 2) is a sentence-aware recursive splitter: it windows over the
page-concatenated text but ends each chunk at the best available boundary near
the target size (paragraph > line > sentence > word), so chunks never cut
mid-word and stay self-contained. Page ranges are preserved for citations.
"""

from __future__ import annotations

import re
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


# Boundary patterns in priority order: prefer to break at a paragraph gap, then
# a line break, then the end of a sentence, then any whitespace. Each matches the
# position *after* the separator so the break falls between units, not inside one.
_BOUNDARY_PATTERNS = (
    re.compile(r"\n\s*\n"),       # paragraph break
    re.compile(r"\n"),            # line break
    re.compile(r"(?<=[.!?])\s"),  # sentence end followed by whitespace
    re.compile(r"\s"),            # any whitespace (word boundary)
)
# How far back from the hard size limit we are willing to look for a clean
# boundary. If none is found within this window, we hard-cut at `size`.
_BOUNDARY_SEARCH_FRACTION = 0.5


def extract_pages(pdf_bytes_path: str) -> list[str]:
    """Return text for each page (index 0 == page 1)."""
    reader = PdfReader(pdf_bytes_path)
    return [(page.extract_text() or "") for page in reader.pages]


def _find_break(text: str, start: int, size: int) -> int:
    """Return the absolute index to end a chunk that begins at `start`.

    Looks within [start, start+size] for the latest high-priority boundary that
    is not too early (>= start + size*fraction). Falls back to a hard cut at
    start+size when the window has no usable boundary, and to len(text) when the
    remaining text is shorter than `size`.
    """
    hard_end = min(start + size, len(text))
    if hard_end >= len(text):
        return len(text)

    min_end = start + int(size * _BOUNDARY_SEARCH_FRACTION)
    window = text[start:hard_end]
    for pattern in _BOUNDARY_PATTERNS:
        best = None
        for m in pattern.finditer(window):
            pos = start + m.end()
            if pos >= min_end:
                best = pos  # keep the latest acceptable boundary for this priority
        if best is not None:
            return best
    return hard_end  # no clean boundary found — hard cut


def chunk_pages(pages: list[str]) -> list[Chunk]:
    """Sentence-aware recursive chunker that tracks page boundaries for citations.

    Concatenates pages into a flat char stream (keeping a char->page map), then
    walks it, ending each chunk at the best boundary near the target size and
    starting the next one `overlap` chars earlier (snapped forward to a boundary
    so the overlap itself does not begin mid-word).
    """
    full: list[str] = []
    char_page: list[int] = []
    for page_no, text in enumerate(pages, start=1):
        char_page.extend([page_no] * len(text))
        full.append(text)
    flat = "".join(full)

    size = settings.chunk_chars
    overlap = settings.chunk_overlap_chars

    chunks: list[Chunk] = []
    idx = 0
    chunk_index = 0
    while idx < len(flat):
        end = _find_break(flat, idx, size)
        window = flat[idx:end]
        if window.strip():
            start_page = char_page[idx] if idx < len(char_page) else pages_len(pages)
            end_char = min(end, len(char_page)) - 1
            end_page = char_page[end_char] if 0 <= end_char < len(char_page) else start_page
            chunks.append(
                Chunk(
                    content=window.strip(),
                    page_start=start_page,
                    page_end=end_page,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
        if end >= len(flat):
            break
        # Step forward, keeping `overlap` chars of context; snap the overlap start
        # to the next whitespace so it does not begin mid-word. Always advance.
        next_idx = max(idx + 1, end - overlap)
        ws = flat.find(" ", next_idx, end)
        if ws != -1:
            next_idx = ws + 1
        idx = next_idx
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
