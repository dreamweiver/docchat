"""Unit tests for the rate-limit retry helper and streaming retry (no network)."""

import pytest

from app.llm.provider import GeminiProvider, _retry_on_rate_limit


def test_returns_value_without_retry():
    assert _retry_on_rate_limit(lambda: 42) == 42


def test_retries_then_succeeds(monkeypatch):
    # Avoid real sleeping.
    monkeypatch.setattr("app.llm.provider.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    assert _retry_on_rate_limit(flaky, attempts=5, base_delay=0) == "ok"
    assert calls["n"] == 3


def test_non_rate_limit_error_propagates_immediately(monkeypatch):
    monkeypatch.setattr("app.llm.provider.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise ValueError("something else")

    with pytest.raises(ValueError, match="something else"):
        _retry_on_rate_limit(boom, attempts=5)
    assert calls["n"] == 1  # no retries for non-429


def test_gives_up_after_attempts(monkeypatch):
    monkeypatch.setattr("app.llm.provider.time.sleep", lambda _s: None)

    def always_429():
        raise RuntimeError("429")

    with pytest.raises(RuntimeError, match="429"):
        _retry_on_rate_limit(always_429, attempts=3, base_delay=0)


class _Chunk:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    """Stand-in for client.models whose stream raises a 429 the first N times.

    Re-raising mid-iteration mimics the real SDK: the free-tier 429 surfaces
    while the stream generator is being consumed, not when it is opened.
    """

    def __init__(self, fail_times, chunks):
        self._fail_times = fail_times
        self._chunks = chunks
        self.open_count = 0

    def generate_content_stream(self, **_kwargs):
        self.open_count += 1
        attempt = self.open_count

        def _gen():
            yield _Chunk("partial ")  # emitted before a mid-stream failure
            if attempt <= self._fail_times:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            for text in self._chunks:
                yield _Chunk(text)

        return _gen()


def _provider_with(models):
    """Build a GeminiProvider without touching the real SDK/network."""
    provider = GeminiProvider.__new__(GeminiProvider)
    provider._client = type("C", (), {"models": models})()
    return provider


def test_complete_stream_retries_mid_stream_429_without_double_emit(monkeypatch):
    monkeypatch.setattr("app.llm.provider.time.sleep", lambda _s: None)
    models = _FakeModels(fail_times=1, chunks=["Hello", " world"])
    provider = _provider_with(models)

    out = list(provider.complete_stream("sys", "user"))

    # The first (failed) attempt emitted a "partial " chunk internally, but it
    # must NOT reach the caller: only the clean attempt's chunks are yielded.
    assert out == ["partial ", "Hello", " world"]
    assert models.open_count == 2  # reopened once after the 429


def test_complete_stream_happy_path_single_open(monkeypatch):
    monkeypatch.setattr("app.llm.provider.time.sleep", lambda _s: None)
    models = _FakeModels(fail_times=0, chunks=["A", "B"])
    provider = _provider_with(models)

    out = list(provider.complete_stream("sys", "user"))

    assert out == ["partial ", "A", "B"]
    assert models.open_count == 1  # no retry when there is no 429


class _FakeEmbedResp:
    def __init__(self, dim, marker=0.0):
        vals = [marker] * dim
        self.embeddings = [type("E", (), {"values": vals})()]


class _FakeEmbedModels:
    def __init__(self, dim):
        self.dim = dim
        self.calls = 0

    def embed_content(self, *, contents, **_kwargs):
        self.calls += 1
        # Encode the input so tests can assert result ordering: use the length
        # of the text as the vector's fill value.
        return _FakeEmbedResp(self.dim, marker=float(len(contents)))


def test_embed_returns_one_vector_per_text(monkeypatch):
    # Regression for the silent-chunk-drop bug: one call per text, N vectors for N texts.
    from app.config import settings

    models = _FakeEmbedModels(settings.embedding_dim)
    provider = _provider_with(models)

    vectors = provider.embed(["a", "b", "c"])

    assert len(vectors) == 3  # one per input, not collapsed to 1
    assert all(len(v) == settings.embedding_dim for v in vectors)
    assert models.calls == 3  # one API call per text


def test_embed_preserves_input_order_under_concurrency():
    # Concurrency must not reorder results: vector i must belong to text i.
    from app.config import settings

    models = _FakeEmbedModels(settings.embedding_dim)
    provider = _provider_with(models)

    texts = ["x", "yy", "zzz", "wwww"]  # distinct lengths -> distinct markers
    vectors = provider.embed(texts)

    # Each vector's fill value equals its input text's length, in order.
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0]


def test_embed_empty_list_makes_no_calls():
    from app.config import settings

    models = _FakeEmbedModels(settings.embedding_dim)
    provider = _provider_with(models)

    assert provider.embed([]) == []
    assert models.calls == 0


def test_get_provider_is_singleton(monkeypatch):
    import app.llm.provider as prov

    sentinel = object()
    monkeypatch.setattr(prov, "_provider", sentinel)
    assert prov.get_provider() is sentinel  # reuses the cached instance
