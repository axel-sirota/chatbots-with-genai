"""Light test for the delegation trigger policy (Module 6 v6: when-to-delegate).

Real proof is feeling simple questions stay fast in Gradio; this confirms should_delegate routes a
simple question to a direct answer and a deep question to the researcher, and that the chatbot's answer
path consults the policy before delegating. No live calls.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agents import medassist as chatbot_mod
from medassist.agents.delegate_policy import _is_trivial, should_delegate


def test_simple_questions_do_not_delegate():
    """V6.1/V6.3: trivial turns and quick factual lookups are answered direct (no delegate)."""
    assert should_delegate("hello") is False
    assert should_delegate("What is a normal resting heart rate?") is False
    assert should_delegate("thanks") is False


def test_deep_questions_delegate():
    """V6.1/V6.3: current / open-ended / comparison questions delegate to the researcher."""
    assert should_delegate("What are the current CDC flu guidelines this season?") is True
    assert should_delegate("Compare ACE inhibitors versus ARBs for resistant hypertension") is True
    assert should_delegate(
        "What is the latest evidence on managing treatment resistant hypertension in older adults?"
    ) is True


def test_short_medical_phrases_are_not_misclassified_as_trivial():
    """V6.1: a short medical phrase that substring-matches a trivial cue (e.g. "hi" in "chills") is
    NOT treated as trivial - _is_trivial matches only at a word boundary, not as a bare substring."""
    assert should_delegate("chills") is False  # not trivial, but not a deep cue either -> quick lookup
    assert _is_trivial("chills") is False
    assert _is_trivial("high fever") is False
    assert _is_trivial("shin pain") is False
    assert _is_trivial("chin") is False


def test_answer_delegates_only_for_deep_questions():
    """V6.2: the chatbot's answer path delegates for deep questions and answers direct for simple ones."""
    fake_agent = MagicMock()
    fake_agent.invoke.return_value = {"messages": [{"role": "assistant", "content": "60 to 100 bpm."}]}

    # simple -> no delegate, direct agent answer
    with patch.object(chatbot_mod, "delegate_to_researcher") as dele:
        out = chatbot_mod.answer("What is a normal resting heart rate?", agent=fake_agent)
    dele.assert_not_called()
    assert out == "60 to 100 bpm."

    # deep -> delegate path
    with patch.object(chatbot_mod, "delegate_to_researcher", return_value="cited brief") as dele:
        out = chatbot_mod.answer("What is the latest CDC flu guidance this season?", agent=fake_agent)
    dele.assert_called_once()
    assert out == "cited brief"
