"""Test the enforced typed handoff in the delegate path (Module 6 v7: typed-handoff).

Real proof is the brief's citations showing in the chatbot answer in Gradio; this confirms the delegate
path constructs a typed ResearchRequest (serialized with model_dump across the boundary), consumes a
ResearchBrief, and rejects a malformed brief with pydantic.ValidationError instead of using it silently.
No live calls.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from unittest.mock import patch

from medassist.agents import medassist as chatbot_mod
from medassist.agents.contract import Citation, ResearchBrief, ResearchRequest


def test_typed_round_trip_works():
    """V7.1/V7.2: a well-formed typed round-trip produces the chatbot's cited answer."""
    brief = ResearchBrief(
        question="q",
        summary="A grounded answer.",
        citations=[Citation(source="Endocrine_Tiny.txt", snippet="insulin lowers glucose")],
    )

    captured = {}

    def _fake_research(req):
        captured["req"] = req
        return brief

    with patch.object(chatbot_mod, "researcher_research", side_effect=_fake_research):
        out = chatbot_mod.delegate_to_researcher("What does insulin do?", context="diabetes chat")
    # the researcher received a typed ResearchRequest rebuilt from the serialized payload
    assert isinstance(captured["req"], ResearchRequest)
    assert captured["req"].question == "What does insulin do?"
    assert captured["req"].context == "diabetes chat"
    assert "A grounded answer." in out
    assert "Endocrine_Tiny.txt" in out


def test_malformed_brief_raises_and_is_rejected():
    """V7.1/V7.2: a malformed brief (missing required summary) raises ValidationError, not silent use."""
    bad = {"question": "q"}  # missing the required summary field

    with patch.object(chatbot_mod, "researcher_research", return_value=bad):
        with pytest.raises(ValidationError):
            chatbot_mod.delegate_to_researcher("a deep question")
