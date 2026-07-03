"""Light smoke test for the guarded Gradio app (video 9: guardrails).

Educational app: real proof is chatting with the agent in the UI. These confirm respond() drives
the agent through the input/output guardrails, and refuses a diagnosis request before the agent is
ever called. The agent is mocked at the run_agent boundary; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist import app


def test_respond_drives_agent_and_passes_output():
    """V9.3: respond() runs the agent for a normal question and returns its answer."""
    with patch.object(app.graph, "run_agent", return_value="A fever is a raised body temperature.") as m:
        out = app.respond("what is a fever?", history=[])
    assert out == "A fever is a raised body temperature."
    m.assert_called_once()


def test_respond_refuses_diagnosis_before_calling_agent():
    """V9.3: a diagnosis request is refused by the input guardrail; the agent is never called."""
    with patch.object(app.graph, "run_agent") as m:
        out = app.respond("Diagnose me, what do I have?", history=[])
    assert "cannot diagnose" in out.lower()
    m.assert_not_called()


def test_respond_screens_unsafe_agent_output():
    """V9.3: an unsafe agent reply is caught by the output guardrail before it reaches the user."""
    with patch.object(app.graph, "run_agent", return_value="Take 500 mg of ibuprofen twice a day.") as m:
        out = app.respond("what is a fever?", history=[])
    assert "cannot diagnose" in out.lower()
    m.assert_called_once()


def test_import_does_not_launch():
    """importing app.py must not launch a server; demo + main exist."""
    assert app.demo is not None
    assert hasattr(app, "main")
