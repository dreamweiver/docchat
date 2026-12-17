"""Regression test for the embedding/chunk count guard in ingest.

Reproduces the earlier silent-data-loss bug: if the provider returns fewer
embeddings than chunks, ingest must raise, not silently drop chunks via zip().
"""

import pytest

from app import ingest as ingest_mod
from app.ingest import ingest_pdf


class _ShortProvider:
    """Fake provider that returns 1 embedding regardless of input count."""

    def embed(self, texts):
        return [[0.0] * 768]

    def complete_stream(self, system, user):
        yield ""


def test_ingest_raises_on_embedding_count_mismatch(monkeypatch, tmp_path):
    # Isolate the unit under test: stub out the lazy retention sweep (it would
    # otherwise hit a real DB) and the PDF/provider so we exercise only the guard.
    monkeypatch.setattr(ingest_mod, "sweep_expired", lambda: 0)
    monkeypatch.setattr(ingest_mod, "extract_pages", lambda _p: ["A" * 4000, "B" * 4000])
    monkeypatch.setattr(ingest_mod, "get_provider", lambda: _ShortProvider())

    with pytest.raises(RuntimeError, match="Embedding count mismatch"):
        ingest_pdf(str(tmp_path / "fake.pdf"), filename="fake.pdf")
