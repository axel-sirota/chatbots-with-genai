"""Test the typed handoff contract (Module 6 v3: design-two-agent-split).

The contract is the typed boundary between the chatbot and the researcher. This confirms a well-formed
request/brief validates and a malformed one raises pydantic.ValidationError (so a bad brief is rejected,
not silently used). No live calls; pure Pydantic v2.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from medassist.agents.contract import Citation, ResearchBrief, ResearchRequest


def test_well_formed_request_validates_and_round_trips():
    """V3.1/V3.3: a well-formed ResearchRequest validates and survives model_dump round-trip."""
    req = ResearchRequest(question="What is resistant hypertension?", context="patient on 3 meds")
    payload = req.model_dump()
    again = ResearchRequest.model_validate(payload)
    assert again.question == "What is resistant hypertension?"
    assert again.max_sources == 5  # default applied


def test_well_formed_brief_validates_with_citations():
    """V3.1: a well-formed ResearchBrief validates and exposes its cited sources."""
    brief = ResearchBrief(
        question="What is resistant hypertension?",
        summary="BP above goal despite three agents.",
        citations=[Citation(source="Cardiology_Tiny.txt", snippet="resistant hypertension is...")],
        confidence=0.8,
    )
    again = ResearchBrief.model_validate(brief.model_dump())
    assert again.summary
    assert again.cited_sources() == ["Cardiology_Tiny.txt"]


def test_malformed_request_missing_required_raises():
    """V3.3: a request missing the required question field raises ValidationError."""
    with pytest.raises(ValidationError):
        ResearchRequest.model_validate({"context": "no question given"})


def test_malformed_brief_wrong_type_raises():
    """V3.3: a brief whose citations are the wrong type raises ValidationError."""
    with pytest.raises(ValidationError):
        ResearchBrief.model_validate(
            {"question": "q", "summary": "s", "citations": "not-a-list-of-citations"}
        )
