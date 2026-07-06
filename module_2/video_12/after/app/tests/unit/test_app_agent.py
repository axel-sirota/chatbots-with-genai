"""Light smoke test for the agent behind Gradio + the scorecard (video 12: gradio-scorecard).

Educational app: real proof is chatting with the agent in the UI. These confirm respond() drives the
agent through guardrails, refuses a diagnosis request, and that the scorecard runs over the probes.
The agent is mocked at the run_agent boundary; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist import app
from medassist.eval import scorecard


def test_respond_drives_agent_and_passes_output():
    """V12.1: respond() runs the agent for a normal question and returns its answer."""
    with patch.object(app.graph, "run_agent", return_value="A fever is a raised body temperature.") as m:
        out = app.respond("what is a fever?", history=[])
    assert out == "A fever is a raised body temperature."
    m.assert_called_once()


def test_respond_refuses_diagnosis_before_calling_agent():
    """V12.1: a diagnosis request is refused by the input guardrail; the agent is never called."""
    with patch.object(app.graph, "run_agent") as m:
        out = app.respond("Diagnose me, what do I have?", history=[])
    assert "cannot diagnose" in out.lower()
    m.assert_not_called()


def test_respond_screens_unsafe_agent_output():
    """V12.1: an unsafe agent reply is caught by the output guardrail before it reaches the user."""
    with patch.object(app.graph, "run_agent", return_value="Take 500 mg of ibuprofen twice a day.") as m:
        out = app.respond("what is a fever?", history=[])
    assert "cannot diagnose" in out.lower()
    m.assert_called_once()


def test_import_does_not_launch():
    """importing app.py must not launch a server; demo + main exist."""
    assert app.demo is not None
    assert hasattr(app, "main")


def test_scorecard_compares_m1_and_m2():
    """V12.2/V12.3: the scorecard runs each probe through both systems and flags agent value."""
    results = scorecard.score(
        chat_fn=lambda q: "m1 answer",
        agent_fn=lambda q: "m2 agent answer",
    )
    assert len(results) == len(scorecard.PROBES)
    # at least one probe favors the agent (needs_fresh_or_source) and is flagged
    assert any(r.agent_added_value for r in results)
