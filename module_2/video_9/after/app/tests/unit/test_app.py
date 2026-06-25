"""Light smoke test for the Gradio app (video 9: guardrails).

Educational app: real proof is launching it and chatting. These confirm the wiring - respond()
drives the LangGraph agent through graph.run_agent, the input guardrail refuses a diagnosis request
before the agent is ever called, and importing app.py does not launch anything. The agent is mocked
at the run_agent boundary; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist import app


def test_respond_calls_agent():
    """respond() routes a normal question through graph.run_agent and returns its answer."""
    with patch.object(app.graph, "run_agent", return_value="A normal range is 60-100 bpm.") as m:
        out = app.respond("normal heart rate?", history=[])
    assert out == "A normal range is 60-100 bpm."
    m.assert_called_once()


def test_respond_refuses_diagnosis_before_calling_agent():
    """A diagnosis request is refused by the input guardrail; the agent is never called."""
    with patch.object(app.graph, "run_agent") as m:
        out = app.respond("Diagnose me, what do I have?", history=[])
    assert "cannot diagnose" in out.lower()
    m.assert_not_called()


def test_demo_exists_and_import_does_not_launch():
    """app.demo is a Gradio object; importing app.py must not launch a server."""
    assert app.demo is not None
    assert hasattr(app, "main")
