"""Light smoke test for the hand-rolled agent loop (video 2: pure-python-loop).

Educational app: real proof is running the agent. These confirm the loop terminates - on a normal
answer, across a scripted multi-step run, and at the max_steps cap. The model (llm.client.chat) is
mocked; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.agent import loop


def test_loop_returns_answer_and_stops():
    """A plain model answer ends the loop after one step."""
    with patch.object(loop.client, "chat", return_value="Resting heart rate is 60-100 bpm.") as m:
        out = loop.run_loop("normal heart rate?", max_steps=5)
    assert out == "Resting heart rate is 60-100 bpm."
    assert m.call_count == 1


def test_loop_runs_multiple_steps_then_stops():
    """V2.3: a scripted multi-step model output runs N steps then stops.

    Two empty replies (not yet done) followed by a real answer: the loop must call the model
    three times, not stop early and not loop past the real answer.
    """
    scripted = ["", "", "Resting heart rate is 60-100 bpm."]
    with patch.object(loop.client, "chat", side_effect=scripted) as m:
        out = loop.run_loop("normal heart rate?", max_steps=5)
    assert out == "Resting heart rate is 60-100 bpm."
    assert m.call_count == 3


def test_loop_respects_max_steps_cap():
    """The loop cannot run forever: an empty model reply keeps it looping until the cap."""
    with patch.object(loop.client, "chat", return_value="") as m:
        out = loop.run_loop("hi", max_steps=3)
    assert m.call_count == 3  # stopped at the cap, not infinite
    assert out == ""
