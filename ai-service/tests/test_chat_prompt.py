"""Tests for the chat prompt builder — pure logic, no DB/LLM.

Verifies the retrieved passages are turned into a grounded prompt with page
citations, which is the core of the "answer only from context" guarantee.
"""

from app.chat import _build_user_prompt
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
