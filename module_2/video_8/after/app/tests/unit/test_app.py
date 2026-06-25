"""Light smoke test for the Gradio app (video 8: small-tools).

Educational app: real proof is launching it and chatting. This just confirms the wiring - respond()
drives the LangGraph agent through graph.run_agent and importing app.py does not launch anything. The
agent is mocked at the run_agent boundary; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist import app


def test_respond_calls_agent():
    """respond() routes the message through graph.run_agent and returns its answer."""
    with patch.object(app.graph, "run_agent", return_value="A normal range is 60-100 bpm.") as m:
        out = app.respond("normal heart rate?", history=[])
    assert out == "A normal range is 60-100 bpm."
    m.assert_called_once()


def test_demo_exists_and_import_does_not_launch():
    """app.demo is a Gradio object; importing app.py must not launch a server."""
    assert app.demo is not None
    assert hasattr(app, "main")
