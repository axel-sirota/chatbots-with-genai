"""Light test for the standalone researcher sub-agent (Module 6 v4: researcher-in-isolation).

Real proof is the brief reading synthesized and cited in Gradio; this confirms research() drives the
researcher and returns a valid ResearchBrief with citations pulled from the tool results. The model and
tools are mocked at the agent.invoke boundary; no live call.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from medassist.agents import researcher as researcher_mod
from medassist.agents.contract import ResearchBrief, ResearchRequest


def _scripted_researcher_run():
    """A fake researcher run: multi-step, tool results carry cited '[source] text' lines."""
    agent = MagicMock()
    agent.invoke.return_value = {
        "messages": [
            HumanMessage(content="What is resistant hypertension?"),
            AIMessage(content="I will search and retrieve."),
            ToolMessage(
                content="[Cardiology_Tiny.txt] Resistant hypertension is BP above goal on three agents.",
                tool_call_id="t1",
            ),
            ToolMessage(
                content="[https://cdc.gov/htn] Current guidance recommends confirming adherence first.",
                tool_call_id="t2",
            ),
            AIMessage(
                content="Resistant hypertension is blood pressure above goal despite three agents; "
                "confirm adherence first."
            ),
        ]
    }
    return agent


def test_research_returns_valid_brief_with_citations():
    """V4.1/V4.2/V4.3: research returns a ResearchBrief with a synthesized summary and citations."""
    agent = _scripted_researcher_run()
    req = ResearchRequest(question="What is resistant hypertension?", context="patient on 3 meds")
    brief = research_brief = researcher_mod.research(req, agent=agent)
    assert isinstance(brief, ResearchBrief)
    assert "resistant hypertension" in brief.summary.lower()
    sources = brief.cited_sources()
    assert "Cardiology_Tiny.txt" in sources
    assert "https://cdc.gov/htn" in sources
    assert brief.confidence >= 0.5  # has citations -> higher confidence


def test_research_low_confidence_without_citations():
    """V4.2: a brief with no citations is marked low-confidence (nothing to ground on)."""
    agent = MagicMock()
    agent.invoke.return_value = {"messages": [AIMessage(content="No sources found.")]}
    brief = researcher_mod.research(ResearchRequest(question="obscure q"), agent=agent)
    assert brief.citations == []
    assert brief.confidence < 0.5


def test_build_researcher_uses_create_react_agent():
    """V4.1: build_researcher builds a react agent over the inherited web + remote tools."""
    with patch.object(researcher_mod, "create_react_agent", return_value=MagicMock()) as cra:
        researcher_mod.build_researcher()
    cra.assert_called_once()
    # the researcher's tools are the inherited web_search + remote_retrieve wrappers
    _, kwargs = cra.call_args
    assert kwargs["tools"] == researcher_mod.RESEARCHER_TOOLS
