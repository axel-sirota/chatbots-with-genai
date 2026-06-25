"""Test the enforced typed handoff in the delegate path (Module 6 v7: typed-handoff).

Real proof is the brief's citations showing in the chatbot answer in Gradio; this confirms the delegate
path constructs a typed ResearchRequest (serialized with model_dump across the boundary), consumes a
ResearchBrief, and rejects a malformed brief instead of using it silently. The delegate path runs the
researcher through the v8 guard, so the researcher function is mocked at the guard's call site (no live
call). The raw typed contract (model_validate raising on a malformed brief) is also asserted directly.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from unittest.mock import patch

from medassist.agents import medassist as chatbot_mod
from medassist.agents import researcher_guard as guard_mod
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

    # The guard calls the researcher via its research_fn; mock it at that boundary (no live call).
    with patch.object(guard_mod, "researcher_research", side_effect=_fake_research):
        out = chatbot_mod.delegate_to_researcher("What does insulin do?", context="diabetes chat")
    # the researcher received a typed ResearchRequest rebuilt from the serialized payload
    assert isinstance(captured["req"], ResearchRequest)
    assert captured["req"].question == "What does insulin do?"
    assert captured["req"].context == "diabetes chat"
    assert "A grounded answer." in out
    assert "Endocrine_Tiny.txt" in out


def test_malformed_brief_is_rejected_not_used():
    """V7.1/V7.2: a malformed brief is rejected (a fallback is returned), never used as real data.

    The typed contract raises pydantic.ValidationError on a malformed brief (asserted directly); the
    delegate path handles that cleanly by degrading to a fallback rather than presenting the bad data.
    """
    bad = {"question": "q"}  # missing the required summary field

    # the raw contract rejects the malformed brief
    with pytest.raises(ValidationError):
        ResearchBrief.model_validate(bad)

    # the delegate path does not surface the bad data; it degrades to a recognizable fallback
    with patch.object(guard_mod, "researcher_research", return_value=bad):
        out = chatbot_mod.delegate_to_researcher("a deep question")
    assert "researcher unavailable" in out
