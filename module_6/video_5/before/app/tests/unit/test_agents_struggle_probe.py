"""Light test for the deep-research struggle probe (Module 6 v2: single-agent-struggles).

The real proof is feeling the slowness in Gradio; this confirms deep_probe runs a question through the
single integrated agent and reports a high step count and a growing context. The agent is mocked with a
scripted multi-step run; no live call.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from medassist.agents import struggle_probe


def _scripted_deep_run():
    """A fake single-agent run that returns a many-message (multi-step) result, like a deep question."""
    agent = MagicMock()
    long = "passage " * 200  # a long retrieved passage that bloats the context
    agent.invoke.return_value = {
        "messages": [
            {"role": "user", "content": "What is the latest guidance on managing resistant hypertension?"},
            {"role": "assistant", "content": "I should search and retrieve."},
            {"role": "tool", "content": long},
            {"role": "assistant", "content": "Let me look deeper."},
            {"role": "tool", "content": long},
            {"role": "assistant", "content": "Synthesized answer with the findings."},
        ]
    }
    return agent


def test_deep_probe_reports_high_step_count():
    """V2.2: a scripted multi-step run reports a high step count for the single agent."""
    agent = _scripted_deep_run()
    out = struggle_probe.deep_probe("deep hypertension question", agent=agent)
    assert out["steps"] >= 4
    assert out["messages"] == 6


def test_deep_probe_reports_growing_context():
    """V2.1/V2.2: deep_probe records a context size that grew large in one turn."""
    agent = _scripted_deep_run()
    out = struggle_probe.deep_probe("deep hypertension question", agent=agent)
    assert out["context_chars"] >= 1000
    assert any("context grew" in n for n in out["notes"])
    assert out["latency_s"] >= 0.0
