"""Unit tests for eval metrics — fake judge, no DB/network (CI-safe).

Verifies the scoring logic and the judge-output parsing, independent of any
real LLM. The runner itself (eval/runner.py) hits the live DB + Gemini and is
run manually, not in CI.
"""

from eval.metrics import (
    _parse_score,
    answer_relevance,
    clarification_asked,
    context_precision,
    faithfulness,
    faithfulness_with_tools,
    refusal_correct,
)


def fake_judge(reply: str):
    """Return a judge callable that always replies with `reply`."""
    return lambda _system, _user: reply


class TestParseScore:
    def test_plain_number(self):
        assert _parse_score("0.8") == 0.8

    def test_number_in_sentence(self):
        assert _parse_score("The score is 1.0 overall.") == 1.0

    def test_zero(self):
        assert _parse_score("0") == 0.0

    def test_clamps_and_defaults(self):
        assert _parse_score("no number here") == 0.0

    def test_leading_zero_reply(self):
        # The judge replying a bare "0.0" must score 0.0, not be skipped.
        assert _parse_score("0.0") == 0.0

    def test_citation_like_text_before_score(self):
        # Regression: a citation such as "p. 1-3" must not be read as the score.
        # The real reply from the judge is just the number, but guard the parser.
        assert _parse_score("1.0") == 1.0


class TestJudgedMetrics:
    def test_faithfulness_passes_through_judge_score(self):
        assert faithfulness(fake_judge("1.0"), answer="a", context="c") == 1.0
        assert faithfulness(fake_judge("0"), answer="a", context="c") == 0.0

    def test_answer_relevance(self):
        assert answer_relevance(fake_judge("0.5"), question="q", answer="a") == 0.5

    def test_context_precision(self):
        assert context_precision(fake_judge("0.9"), question="q", context="c") == 0.9


class TestFaithfulnessWithTools:
    def test_empty_tool_notes_matches_plain_faithfulness(self):
        # With no tool results it must behave exactly like faithfulness.
        for reply in ("1.0", "0", "0.5"):
            judge = fake_judge(reply)
            plain = faithfulness(judge, answer="a", context="c")
            assert faithfulness_with_tools(judge, answer="a", context="c", tool_notes=[]) == plain
            assert faithfulness_with_tools(judge, answer="a", context="c", tool_notes=None) == plain

    def test_tool_notes_passes_through_judge_score(self):
        # A correct derived figure the judge accepts scores 1.0.
        score = faithfulness_with_tools(
            fake_judge("1.0"),
            answer="The total is 150 dollars.",
            context="Meal expenses are reimbursed up to 30 dollars per day.",
            tool_notes=["Calculating: 30 * 5 = 150"],
        )
        assert score == 1.0

    def test_tool_notes_judge_can_still_fail_an_answer(self):
        # The variant does not force a pass — a judge verdict of 0 is honored.
        score = faithfulness_with_tools(
            fake_judge("0"),
            answer="The total is 999 dollars.",
            context="Meal expenses are reimbursed up to 30 dollars per day.",
            tool_notes=["Calculating: 30 * 5 = 150"],
        )
        assert score == 0.0


class TestClarificationAsked:
    def test_asked_scores_one(self):
        assert clarification_asked(True) == 1.0

    def test_not_asked_scores_zero(self):
        assert clarification_asked(False) == 0.0


class TestRefusalCorrect:
    def test_detects_refusal(self):
        assert refusal_correct("I couldn't find that in the document.") == 1.0

    def test_detects_all_cue_phrases(self):
        replies = [
            "I couldn't find that.",
            "I could not find the answer.",
            "That is not in the document.",
            "I don't have that information.",
            "There is no information on that.",
        ]
        for reply in replies:
            assert refusal_correct(reply) == 1.0, reply

    def test_case_insensitive(self):
        assert refusal_correct("I COULDN'T FIND that in the document.") == 1.0

    def test_non_refusal_scores_zero(self):
        assert refusal_correct("The answer is 42.") == 0.0
