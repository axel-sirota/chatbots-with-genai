"""Test the cross-agent trace (Module 6 v9: two-agent-observability).

Real proof is reading the trace in Gradio as one story across both agents; this confirms a delegated
turn produces ONE trace tree with the researcher's run nested under the chatbot's delegate call. The
researcher is mocked at the guard's call site so the trace spans are produced without a live call.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.agents import medassist as chatbot_mod
from medassist.agents import researcher as researcher_mod
from medassist.agents import researcher_guard as guard_mod
from medassist.agents.contract import Citation, ResearchBrief, ResearchRequest
from medassist.observability import trace


def test_delegated_turn_nests_researcher_under_delegate():
    """V9.1/V9.2: one trace tree; the researcher's run span is a child of the delegate span."""
    trace.reset_traces()

    def _real_research(req):
        # exercise the real research() so its researcher_span is opened inside the delegate span
        agent = type("A", (), {})()
        agent.invoke = lambda payload: {
            "messages": [{"role": "assistant", "content": "Cited synthesized answer."}]
        }
        return researcher_mod.research(req, agent=agent)

    with patch.object(guard_mod, "researcher_research", side_effect=_real_research):
        chatbot_mod.delegate_to_researcher("a deep current-guidance question")

    roots = trace.get_trace_tree()
    delegate = next((r for r in roots if r.name == "delegate_to_researcher"), None)
    assert delegate is not None, "the delegate span should be a root span"
    # the researcher's run span nests UNDER the delegate span (one cross-agent tree)
    researcher_run = trace.find_span(delegate, "researcher.run")
    assert researcher_run is not None
    assert researcher_run is not delegate
