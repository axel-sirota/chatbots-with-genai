"""Test the two-agent scorecard (Module 6 v10: two-agent-scored).

Real proof is running the scorecard in Gradio and seeing deep questions stronger and simple ones not
slower; this confirms the scorecard runs over the deep+simple probes and emits the single-vs-two-agent
comparison with the right delegation decision per probe. Agents are mocked at the model boundary; no
live calls.
"""

from __future__ import annotations

from medassist import app as app_mod
from medassist.eval import probes as probes_mod
from medassist.eval.scorecard import score_two_agent


def test_probes_have_deep_and_simple():
    """V10.1: the two-agent probe set includes both deep and simple probes."""
    kinds = {p["kind"] for p in probes_mod.TWO_AGENT_PROBES}
    assert "deep" in kinds
    assert "simple" in kinds


def test_score_two_agent_emits_comparison():
    """V10.2: score_two_agent runs over the fixture probes and reports the single-vs-two comparison."""
    rows = score_two_agent(
        single_agent_fn=lambda q: f"single: {q[:10]}",
        two_agent_fn=lambda q: f"two: {q[:10]}",
        should_delegate_fn=lambda q: "current" in q.lower() or "latest" in q.lower() or "compare" in q.lower(),
    )
    assert len(rows) == len(probes_mod.TWO_AGENT_PROBES)
    # every deep probe delegated; every simple probe did not; all decisions matched expectation
    for r in rows:
        assert r.delegated_ok, f"delegation decision mismatch on {r.question!r}"
        if r.kind == "deep":
            assert r.delegated is True
        if r.kind == "simple":
            assert r.delegated is False
        assert r.single_answer.startswith("single:")
        assert r.two_agent_answer.startswith("two:")


def test_app_run_two_agent_scorecard_table():
    """V10.2: app.run_two_agent_scorecard returns the table rows with the delegation columns."""
    rows = app_mod.run_two_agent_scorecard(
        single_fn=lambda q: "single answer",
        two_agent_fn=lambda q: "two-agent answer",
        # use the real delegation policy; the single/two-agent answers are mocked (no live calls)
    )
    assert rows
    # each row is [kind, question, delegated?, decision ok?, single, two-agent]
    assert len(rows[0]) == 6
    assert all(r[3] == "ok" for r in rows), "all delegation decisions should match expectation"
