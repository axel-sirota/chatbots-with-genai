"""Light test for the ONE integrated agent entry point (Module 4 video 2: one-project-one-agent).

Educational app: real proof is chatting in Gradio. This confirms build_medassist() is the single
place the agent is wired (built on the Module 3 build_agent) and that run_medassist returns the final
answer string. The model is mocked at the create_react_agent / invoke boundary; no live calls.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agent import medassist as medassist_agent


def test_build_medassist_builds_on_module3_build_agent():
    """V2.1: build_medassist returns the integrated agent, built via the Module 3 build_agent."""
    with patch.object(medassist_agent, "build_agent", return_value=MagicMock()) as ba:
        agent = medassist_agent.build_medassist()
    assert agent is not None
    ba.assert_called_once()


def test_run_medassist_returns_final_string():
    """V2.3: run_medassist runs one turn end to end and returns the final message content."""
    fake_agent = MagicMock()
    fake_agent.invoke.return_value = {
        "messages": [MagicMock(content="A fever is a raised body temperature.")]
    }
    with patch.object(medassist_agent, "build_medassist", return_value=fake_agent):
        out = medassist_agent.run_medassist("what is a fever?")
    assert out == "A fever is a raised body temperature."
