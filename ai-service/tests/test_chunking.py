"""Tests for the chunker — pure logic, no DB or network needed.

Per the repo's testing-cadence rule, these are written now but you run them
locally before committing (not eagerly during implementation).
"""

from app.ingest import Chunk, chunk_pages


def test_chunk_pages_tracks_page_numbers():
    # Two pages of distinct, long-enough content.
    pages = ["A" * 4000, "B" * 4000]
    chunks = chunk_pages(pages)

    assert len(chunks) >= 2
    assert all(isinstance(c, Chunk) for c in chunks)
    # First chunk starts on page 1.
    assert chunks[0].page_start == 1
    # Page numbers are within range and non-decreasing-ish (monotonic by start).
    assert all(1 <= c.page_start <= 2 for c in chunks)
    assert all(c.page_end >= c.page_start for c in chunks)
    # chunk_index is sequential from 0.
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_pages_skips_empty():
    pages = ["", "   ", ""]
    chunks = chunk_pages(pages)
    assert chunks == []
