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


def test_small_document_is_a_single_chunk():
    pages = ["This is a short page. It fits in one chunk."]
    chunks = chunk_pages(pages)
    assert len(chunks) == 1
    assert chunks[0].content == "This is a short page. It fits in one chunk."
    assert chunks[0].page_start == chunks[0].page_end == 1


def test_breaks_on_sentence_boundary_not_mid_word(monkeypatch):
    # Force a small chunk size so a break is needed within prose.
    from app.config import settings

    monkeypatch.setattr(settings, "chunk_chars", 60)
    monkeypatch.setattr(settings, "chunk_overlap_chars", 10)

    # Several sentences; a 60-char window lands partway through, so the splitter
    # must back up to the previous sentence boundary rather than cut a word.
    text = (
        "The cat sat on the mat. The dog ran in the park. "
        "Birds fly south in winter. Fish swim in the sea."
    )
    chunks = chunk_pages([text])

    assert len(chunks) >= 2
    # No chunk should start or end in the middle of a word: each chunk's edges
    # align with sentence punctuation / whitespace after stripping.
    for c in chunks:
        assert c.content == c.content.strip()
        # A boundary-aligned chunk ends with sentence punctuation (the last chunk
        # may just be the tail of the document).
        assert c.content[-1] in ".!?" or c is chunks[-1]


def test_overlap_does_not_begin_mid_word(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "chunk_chars", 50)
    monkeypatch.setattr(settings, "chunk_overlap_chars", 15)

    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    chunks = chunk_pages([text])

    assert len(chunks) >= 2
    # Every chunk (after stripping) starts at a word, never a partial token.
    words = set(text.split())
    for c in chunks:
        first_token = c.content.split()[0]
        assert first_token in words, f"chunk starts mid-word: {first_token!r}"


def test_find_break_hard_cuts_when_no_boundary(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "chunk_chars", 100)
    monkeypatch.setattr(settings, "chunk_overlap_chars", 10)

    # No spaces or punctuation at all -> must hard-cut at the size limit.
    chunks = chunk_pages(["X" * 250])
    assert len(chunks) >= 2
    assert len(chunks[0].content) == 100  # hard cut at chunk_chars
