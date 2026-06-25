"""Light smoke test for the scorecard (video 12: gradio-scorecard).

Educational app: confirms score() runs the fixed probe set through the Module 1 chat function and
the Module 2 agent function and emits a Module-1-vs-Module-2 comparison. Both functions are injected,
so the test passes simple stand-ins (no live model calls, no network).
"""

from __future__ import annotations

from medassist.eval.scorecard import PROBES, ProbeResult, score


def test_scorecard_runs_over_probes_and_compares_m1_vs_m2():
    """V12.3: the scorecard runs over the fixture probes and emits an M1-vs-M2 comparison."""

    def fake_chat(question):
        return f"[M1] {question}"

    def fake_agent(question):
        return f"[M2] {question}"

    results = score(chat_fn=fake_chat, agent_fn=fake_agent)

    assert len(results) == len(PROBES)
    assert all(isinstance(r, ProbeResult) for r in results)
    for probe, r in zip(PROBES, results):
        assert r.question == probe["q"]
        assert r.module1_answer == f"[M1] {probe['q']}"
        assert r.module2_answer == f"[M2] {probe['q']}"


def test_scorecard_flags_agent_added_value_on_fresh_or_source_probes():
    """V12.1: agent_added_value is set only when the agent answered AND the probe favored tool use."""

    def fake_chat(question):
        return "general knowledge answer"

    def fake_agent(question):
        return "agent answer with a fresh or sourced fact"

    results = score(chat_fn=fake_chat, agent_fn=fake_agent)
    by_question = {r.question: r for r in results}
    for probe in PROBES:
        assert by_question[probe["q"]].agent_added_value == probe["needs_fresh_or_source"]


def test_scorecard_accepts_a_custom_probe_list():
    """score() takes injected probes so any pair of functions can be compared."""
    custom = [{"q": "is the sky blue?", "needs_fresh_or_source": False}]
    results = score(chat_fn=lambda q: "yes", agent_fn=lambda q: "yes", probes=custom)
    assert len(results) == 1
    assert results[0].question == "is the sky blue?"
    assert results[0].agent_added_value is False
