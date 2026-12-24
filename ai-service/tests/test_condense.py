"""Tests for conversation-memory condensing — the fail-safe follow-up rewrite.

Condensing turns a context-dependent follow-up into a standalone query before
retrieval. The critical property is that it can only help: with no history, a
disabled flag, an LLM error, or an empty rewrite it must return the original
question unchanged.
"""

from unittest.mock import patch

import pytest

from app.condense import Turn, _build_condense_prompt, condense_question


class _FakeProvider:
    def __init__(self, result=None, raises=False):
        self._result = result
        self._raises = raises
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if self._raises:
            raise RuntimeError("boom")
        return self._result

    # Unused by condensing, present to satisfy the interface shape.
    def embed(self, texts):  # pragma: no cover
        return []

    def complete_stream(self, system, user):  # pragma: no cover
        yield ""


def test_no_history_returns_question_unchanged_without_calling_llm():
    fake = _FakeProvider(result="should not be used")
    with patch("app.condense.get_provider", return_value=fake):
        out = condense_question([], "What is alpha?")
    assert out == "What is alpha?"
    assert fake.calls == 0


def test_disabled_flag_returns_question_unchanged():
    fake = _FakeProvider(result="rewritten")
    history = [Turn("user", "Tell me about the X API.")]
    with (
        patch("app.condense.settings") as s,
        patch("app.condense.get_provider", return_value=fake),
    ):
        s.conversation_memory = False
        s.history_turns = 6
        out = condense_question(history, "what about its cost?")
    assert out == "what about its cost?"
    assert fake.calls == 0


def test_rewrites_followup_using_history():
    fake = _FakeProvider(result="What is the cost of the X API?")
    history = [
        Turn("user", "Tell me about the X API."),
        Turn("assistant", "The X API does foo and bar."),
    ]
    with patch("app.condense.get_provider", return_value=fake):
        out = condense_question(history, "what about its cost?")
    assert out == "What is the cost of the X API?"
    assert fake.calls == 1


def test_llm_error_falls_back_to_original_question():
    fake = _FakeProvider(raises=True)
    history = [Turn("user", "Tell me about the X API.")]
    with patch("app.condense.get_provider", return_value=fake):
        out = condense_question(history, "what about its cost?")
    assert out == "what about its cost?"


@pytest.mark.parametrize("empty", ["", "   ", "\n"])
def test_empty_rewrite_falls_back_to_original_question(empty):
    fake = _FakeProvider(result=empty)
    history = [Turn("user", "Tell me about the X API.")]
    with patch("app.condense.get_provider", return_value=fake):
        out = condense_question(history, "what about its cost?")
    assert out == "what about its cost?"


def test_history_is_capped_to_recent_turns():
    fake = _FakeProvider(result="standalone")
    history = [Turn("user", f"msg {i}") for i in range(20)]
    captured = {}

    def capture(system, user):
        captured["user"] = user
        return "standalone"

    fake.complete = capture  # type: ignore[assignment]
    with (
        patch("app.condense.settings") as s,
        patch("app.condense.get_provider", return_value=fake),
    ):
        s.conversation_memory = True
        s.history_turns = 3
        condense_question(history, "next?")

    # Only the last 3 messages should appear in the prompt.
    assert "msg 19" in captured["user"]
    assert "msg 17" in captured["user"]
    assert "msg 16" not in captured["user"]


def test_prompt_includes_history_and_latest_message():
    history = [Turn("user", "about the X API"), Turn("assistant", "it does foo")]
    prompt = _build_condense_prompt(history, "its cost?")
    assert "about the X API" in prompt
    assert "it does foo" in prompt
    assert "its cost?" in prompt
