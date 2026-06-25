"""Light smoke test for the Gradio app (video 3: gradio-chat).

Educational app: real proof is launching it and chatting. This just confirms the wiring - respond()
calls the llm layer and importing app.py does not launch anything. llm is mocked.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist import app


def test_respond_calls_llm():
    """respond() routes the message through the llm call layer and returns its reply."""
    with patch.object(app.client, "chat", return_value="A normal range is 60-100 bpm.") as m:
        out = app.respond("normal heart rate?", history=[])
    assert out == "A normal range is 60-100 bpm."
    m.assert_called_once()


def test_demo_exists_and_import_does_not_launch():
    """app.demo is a Gradio object; importing app.py must not launch a server."""
    assert app.demo is not None
    assert hasattr(app, "main")
