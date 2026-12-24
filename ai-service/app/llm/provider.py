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
from app.llm.tools import (
    FinalText,
    Message,
    ToolCall,
    ToolCallRequest,
    ToolSpec,
    ToolTurn,
)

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

    def complete_with_tools(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ToolTurn:
        """Run one tool-aware turn.

        Given the system instruction, the conversation so far, and the tools the
        model may call, return either a ``ToolCallRequest`` (the model wants to
        call one or more tools) or a ``FinalText`` (it produced a final answer).
        The agent loop executes any requested calls, appends their results as
        ``role="tool"`` messages, and calls again until it gets a ``FinalText``.
        """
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

    def _to_contents(self, messages: list[Message]) -> list:
        """Map neutral Messages to Gemini Content turns (vendor shape stays here)."""
        from google.genai import types

        contents = []
        for m in messages:
            if m.role == "tool":
                # A tool's output goes back as a function_response part. Gemini
                # only accepts the roles "user" and "model" — a function response
                # is sent with role="user" (NOT "tool", which the API rejects with
                # 400 INVALID_ARGUMENT). The payload goes under a "result" key.
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=m.name or "", response={"result": m.content}
                            )
                        ],
                    )
                )
                continue
            parts = []
            if m.content:
                parts.append(types.Part.from_text(text=m.content))
            for call in m.tool_calls:
                # Rebuild the function-call part, preserving the thought_signature
                # Gemini attached — it rejects a replayed call that drops it.
                part = types.Part(
                    function_call=types.FunctionCall(name=call.name, args=call.args)
                )
                if call.thought_signature is not None:
                    part.thought_signature = call.thought_signature
                parts.append(part)
            # Gemini uses "model" for assistant turns; "user" otherwise.
            role = "model" if m.role == "assistant" else "user"
            contents.append(types.Content(role=role, parts=parts))
        return contents

    def _to_gemini_tools(self, tools: list[ToolSpec]) -> list:
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters,
            )
            for t in tools
        ]
        return [types.Tool(function_declarations=declarations)]

    def complete_with_tools(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ToolTurn:
        from google.genai import types

        contents = self._to_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=self._to_gemini_tools(tools),
        )
        resp = _retry_on_rate_limit(
            lambda: self._client.models.generate_content(
                model=settings.gemini_chat_model,
                contents=contents,
                config=config,
            )
        )
        # Read function calls from the raw response parts (not the `function_calls`
        # convenience accessor) so we can capture each part's thought_signature —
        # Gemini REQUIRES it echoed back when the call is replayed next turn.
        calls = self._extract_tool_calls(resp)
        if calls:
            return ToolCallRequest(calls=calls)
        return FinalText(text=resp.text or "")

    def _extract_tool_calls(self, resp) -> list[ToolCall]:
        """Pull function-call ToolCalls (with thought_signature) from a response."""
        calls: list[ToolCall] = []
        candidates = getattr(resp, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                fc = getattr(part, "function_call", None)
                if fc is None:
                    continue
                calls.append(
                    ToolCall(
                        name=fc.name,
                        args=dict(fc.args or {}),
                        id=getattr(fc, "id", None),
                        thought_signature=getattr(part, "thought_signature", None),
                    )
                )
        return calls


_provider: LLMProvider | None = None


def get_provider() -> LLMProvider:
    """Singleton accessor — swap the implementation here to change providers."""
    global _provider
    if _provider is None:
        _provider = GeminiProvider()
    return _provider
