"""Swappable LLM/embedding provider.

ALL model access goes through this interface. Phase 1 uses Gemini (free tier)
via the current `google-genai` SDK (`from google import genai`).
To swap providers later (or point just the eval-judge elsewhere in Phase 2),
implement this Protocol and change `get_provider()` — nothing else in the
pipeline should import a vendor SDK directly.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, TypeVar

from app.config import settings

T = TypeVar("T")


def _retry_on_rate_limit(fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 2.0) -> T:
    """Call `fn`, retrying on transient 429 rate-limit errors with backoff.

    Free-tier Gemini caps requests/minute; eval runs and bursty ingestion can hit
    it. We retry a bounded number of times with exponential backoff. Non-429
    errors propagate immediately.
    """
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — inspect message for a 429 signal
            is_rate_limit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if not is_rate_limit or attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError("unreachable")


class LLMProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text (dim == settings.embedding_dim)."""
        ...

    def complete_stream(self, system: str, user: str) -> Iterator[str]:
        """Yield answer text chunks (for SSE streaming)."""
        ...

    def complete(self, system: str, user: str) -> str:
        """Return a single, complete (non-streamed) response. Used by the eval judges."""
        ...


class GeminiProvider:
    """Gemini implementation (free tier) using the `google-genai` SDK.

    Embeddings use gemini-embedding-2 truncated to settings.embedding_dim (768)
    via output_dimensionality, so they match the pgvector(768) column.
    """

    def __init__(self) -> None:
        from google import genai

        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        # Client reads the key from the arg (or GEMINI_API_KEY env var).
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._genai = genai

    def embed(self, texts: list[str]) -> list[list[float]]:
        from google.genai import types

        # TODO(Phase 2): cache embeddings so unchanged chunks are not re-embedded.
        # NOTE: embed one text per call. A single call with a list of N texts was
        # verified to return only 1 (meaningless) vector, not N — it silently
        # drops chunks. So batching is NOT possible with this model; instead we
        # run the per-text calls concurrently (bounded pool) for a large speedup
        # on big PDFs. Each call keeps its own rate-limit retry/backoff.
        def embed_one(text: str) -> list[float]:
            resp = _retry_on_rate_limit(
                lambda: self._client.models.embed_content(
                    model=settings.gemini_embedding_model,
                    contents=text,
                    config=types.EmbedContentConfig(
                        output_dimensionality=settings.embedding_dim,
                    ),
                )
            )
            return list(resp.embeddings[0].values)

        if not texts:
            return []
        # Preserve input order: ThreadPoolExecutor.map yields results in order.
        workers = max(1, min(settings.embed_concurrency, len(texts)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(embed_one, texts))

    def complete_stream(self, system: str, user: str) -> Iterator[str]:
        from google.genai import types

        # A free-tier 429 is raised when the request is first sent — i.e. while
        # opening/first-draining the stream, before any text reaches the client.
        # We retry by draining the whole stream inside the retry helper; on a
        # 429 the partial drain is discarded and the stream is reopened from
        # scratch. Chunks are only yielded to the caller after a clean drain,
        # so a retry never double-emits text. (Eval runs and bursty traffic
        # hit the per-minute cap; a single interactive chat will not.)
        def _drain() -> list[str]:
            stream = self._client.models.generate_content_stream(
                model=settings.gemini_chat_model,
                contents=user,
                config=types.GenerateContentConfig(system_instruction=system),
            )
            return [chunk.text for chunk in stream if getattr(chunk, "text", None)]

        yield from _retry_on_rate_limit(_drain)

    def complete(self, system: str, user: str) -> str:
        from google.genai import types

        resp = _retry_on_rate_limit(
            lambda: self._client.models.generate_content(
                model=settings.gemini_chat_model,
                contents=user,
                config=types.GenerateContentConfig(system_instruction=system),
            )
        )
        return resp.text or ""


_provider: LLMProvider | None = None


def get_provider() -> LLMProvider:
    """Singleton accessor — swap the implementation here to change providers."""
    global _provider
    if _provider is None:
        _provider = GeminiProvider()
    return _provider
