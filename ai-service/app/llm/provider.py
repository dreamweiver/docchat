"""Swappable LLM/embedding provider.

ALL model access goes through this interface. Phase 1 uses Gemini (free tier)
via the current `google-genai` SDK (`from google import genai`).
To swap providers later (or point just the eval-judge elsewhere in Phase 2),
implement this Protocol and change `get_provider()` — nothing else in the
pipeline should import a vendor SDK directly.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from app.config import settings


class LLMProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text (dim == settings.embedding_dim)."""
        ...

    def complete_stream(self, system: str, user: str) -> Iterator[str]:
        """Yield answer text chunks (for SSE streaming)."""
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
        # observed to return only 1 embedding (not N), which silently dropped chunks.
        # Per-text calls guarantee one vector per input. Fine for free-tier volumes.
        vectors: list[list[float]] = []
        for text in texts:
            resp = self._client.models.embed_content(
                model=settings.gemini_embedding_model,
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=settings.embedding_dim,
                ),
            )
            vectors.append(list(resp.embeddings[0].values))
        return vectors

    def complete_stream(self, system: str, user: str) -> Iterator[str]:
        from google.genai import types

        stream = self._client.models.generate_content_stream(
            model=settings.gemini_chat_model,
            contents=user,
            config=types.GenerateContentConfig(system_instruction=system),
        )
        for chunk in stream:
            if getattr(chunk, "text", None):
                yield chunk.text


_provider: LLMProvider | None = None


def get_provider() -> LLMProvider:
    """Singleton accessor — swap the implementation here to change providers."""
    global _provider
    if _provider is None:
        _provider = GeminiProvider()
    return _provider
