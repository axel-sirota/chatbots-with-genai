"""Test the timeout/budget/fallback guard around the researcher (Module 6 v8: errors-timeouts-cost).

Real proof is killing/slowing the researcher in Gradio and watching the chatbot recover; this confirms
guarded_research returns a clean brief on a good run and a degraded fallback brief (never raises) when
the researcher is slow, fails, or is over budget, so the chatbot can degrade to its own answer. No live
calls; the researcher is mocked.
"""

from __future__ import annotations

import time

from medassist.agent.budget import BudgetConfig
from medassist.agents.contract import Citation, ResearchBrief, ResearchRequest
from medassist.agents.researcher_guard import guarded_research


def _good_brief(req):
    return ResearchBrief(
        question=req.question,
        summary="A solid cited brief.",
        citations=[Citation(source="Cardiology_Tiny.txt", snippet="...")],
        confidence=0.8,
    )


def test_clean_run_returns_the_brief():
    """V8.1: a healthy researcher run returns its real ResearchBrief."""
    out = guarded_research(ResearchRequest(question="deep q"), research_fn=_good_brief)
    assert out.summary == "A solid cited brief."
    assert out.confidence == 0.8


def test_timeout_falls_back():
    """V8.2/V8.3: a slow researcher times out and the guard returns a fallback (no hang, no raise)."""

    def _slow(req):
        time.sleep(0.5)
        return _good_brief(req)

    out = guarded_research(ResearchRequest(question="deep q"), research_fn=_slow, timeout_s=0.05)
    assert out.confidence == 0.0
    assert "researcher unavailable" in out.summary
    assert "timed out" in out.summary
    assert out.citations == []


def test_failure_falls_back():
    """V8.2/V8.3: a failing researcher is caught and the guard returns a fallback (no crash)."""

    def _boom(req):
        raise RuntimeError("researcher exploded")

    out = guarded_research(ResearchRequest(question="deep q"), research_fn=_boom)
    assert out.confidence == 0.0
    assert "researcher unavailable" in out.summary
    assert "error" in out.summary


def test_over_budget_before_start_falls_back():
    """V8.2/V8.3: an exhausted budget (zero calls allowed) trips the cap and returns a fallback."""
    out = guarded_research(
        ResearchRequest(question="deep q"),
        research_fn=_good_brief,
        budget=BudgetConfig(max_cost_usd=None, max_calls=0, max_latency_s=None),
    )
    assert out.confidence == 0.0
    assert "over budget" in out.summary


def test_malformed_result_falls_back():
    """V8.2/V8.3: a non-conforming researcher result degrades to a fallback rather than raising."""
    out = guarded_research(
        ResearchRequest(question="deep q"), research_fn=lambda req: {"question": "q"}
    )
    assert out.confidence == 0.0
    assert "malformed brief" in out.summary
