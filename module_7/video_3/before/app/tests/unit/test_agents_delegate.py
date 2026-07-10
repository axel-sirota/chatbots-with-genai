"""Light test for the chatbot's delegate-to-researcher tool (Module 6 v5: delegate-to-researcher).

Real proof is the two agents working together in Gradio; this confirms the delegate tool calls the
researcher and folds the cited brief into the chatbot's answer. The researcher is mocked (no live call).
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.agents import medassist as chatbot_mod
from medassist.agents.contract import Citation, ResearchBrief


def _fake_brief():
    return ResearchBrief(
        question="What is the current guidance for resistant hypertension?",
        summary="Confirm adherence, then add a mineralocorticoid receptor antagonist.",
        citations=[
            Citation(source="Cardiology_Tiny.txt", snippet="add spironolactone"),
            Citation(source="https://cdc.gov/htn", snippet="confirm adherence first"),
        ],
        confidence=0.85,
    )


def test_delegate_tool_returns_brief_with_citations():
    """V5.1/V5.2/V5.3: the delegate tool calls research and the result carries the brief's citations.

    The delegate path goes through guarded_research (v8); patch it here at the chatbot's call site so
    the researcher is mocked (no live call) and the typed request handed across the boundary is checked.
    """
    with patch.object(chatbot_mod, "guarded_research", return_value=_fake_brief()) as rr:
        out = chatbot_mod.delegate_to_researcher(
            "What is the current guidance for resistant hypertension?", context="patient on 3 meds"
        )
    rr.assert_called_once()
    # the typed request was built and handed to the researcher (via the guard)
    req = rr.call_args.args[0]
    assert req.question.startswith("What is the current guidance")
    assert req.context == "patient on 3 meds"
    # the chatbot's text weaves in the brief summary AND its cited sources
    assert "mineralocorticoid receptor antagonist" in out
    assert "Cardiology_Tiny.txt" in out
    assert "https://cdc.gov/htn" in out


def test_delegate_spec_is_tool_spec_shape():
    """V5.1: delegate_to_researcher_spec exposes the inherited tool_spec schema by exact name."""
    spec = chatbot_mod.delegate_to_researcher_spec()
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "delegate_to_researcher"
    assert "question" in spec["function"]["parameters"]["properties"]


def test_build_chatbot_appends_delegate_tool():
    """V5.1: build_chatbot builds the inherited agent with the delegate tool appended to its toolset."""
    captured = {}

    def _fake_build(tools=None, specialists=None):
        captured["tools"] = tools
        return object()

    with patch.object(chatbot_mod, "build_integrated_agent", side_effect=_fake_build):
        chatbot_mod.build_chatbot(tools=[])
    assert chatbot_mod.delegate_to_researcher_tool in captured["tools"]
