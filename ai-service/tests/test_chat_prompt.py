"""Tests for the chat prompt builder — pure logic, no DB/LLM.

Verifies the retrieved passages are turned into a grounded prompt with page
citations, which is the core of the "answer only from context" guarantee.
"""

from app.chat import _build_user_prompt
from app.condense import Turn
from app.retrieve import Retrieved


def test_prompt_includes_question_and_passages():
    passages = [
        Retrieved(content="Alpha content", page_start=1, page_end=1, score=0.9),
        Retrieved(content="Beta content", page_start=2, page_end=3, score=0.8),
    ]
    prompt = _build_user_prompt("What is alpha?", passages)

    assert "What is alpha?" in prompt
    assert "Alpha content" in prompt
    assert "Beta content" in prompt


def test_prompt_formats_single_and_multi_page_citations():
    passages = [
        Retrieved(content="x", page_start=4, page_end=4, score=0.5),
        Retrieved(content="y", page_start=2, page_end=5, score=0.4),
    ]
    prompt = _build_user_prompt("q", passages)

    assert "p. 4" in prompt          # single page
    assert "p. 2-5" in prompt        # range


def test_prompt_omits_history_section_when_absent():
    passages = [Retrieved(content="x", page_start=1, page_end=1, score=0.5)]
    prompt = _build_user_prompt("q", passages)
    assert "Chat history:" not in prompt


def test_prompt_includes_history_when_provided():
    passages = [Retrieved(content="x", page_start=1, page_end=1, score=0.5)]
    history = [Turn("user", "about the X API"), Turn("assistant", "it does foo")]
    prompt = _build_user_prompt("its cost?", passages, history)

    assert "Chat history:" in prompt
    assert "about the X API" in prompt
    assert "it does foo" in prompt
    # The grounding context and the question are still present and distinct.
    assert "Context:" in prompt
    assert "its cost?" in prompt
