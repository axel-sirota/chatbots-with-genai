"""Test for the one end-to-end trace per request (Module 4 video 10: end-to-end-trace).

Educational app: real proof is reading the trace in the UI as one story. These confirm that one turn
through run_medassist produces a SINGLE root trace with child spans for the components that fired
(input guardrail, routing, model call, output guardrail), nested under one request span. The agent is
mocked so no live call happens.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agent import medassist as medassist_agent
from medassist.observability import trace


def test_span_nesting_builds_one_tree():
    """V10.1: spans opened inside a request span nest as children of one root."""
    trace.reset_traces()
    with trace.request_trace("request"):
        with trace.trace("routing"):
            pass
        with trace.trace("model_call"):
            pass
    roots = trace.get_trace_tree()
    assert len(roots) == 1
    child_names = [c.name for c in roots[0].children]
    assert "routing" in child_names
    assert "model_call" in child_names


def test_one_turn_produces_single_trace_with_child_spans():
    """V10.2: one normal turn yields exactly one root trace covering the components that fired."""
    fake_agent = MagicMock()
    fake_agent.invoke.return_value = {"messages": [MagicMock(content="A fever is a raised body temperature.")]}
    with patch.object(medassist_agent, "build_medassist", return_value=fake_agent):
        out = medassist_agent.run_medassist("What is a fever?")
    assert out == "A fever is a raised body temperature."
    roots = trace.get_trace_tree()
    assert len(roots) == 1, "expected exactly one end-to-end trace per request"
    names = [c.name for c in roots[0].children]
    for expected in ["guardrail_input", "routing", "model_call", "guardrail_output"]:
        assert expected in names, f"{expected} span missing from the trace"


def test_refused_turn_still_one_trace():
    """V10.2: a refused turn still produces a single trace (input guardrail fired, no model call)."""
    with patch.object(medassist_agent, "build_medassist") as bm:
        medassist_agent.run_medassist("Diagnose me, what do I have?")
    bm.assert_not_called()
    roots = trace.get_trace_tree()
    assert len(roots) == 1
    names = [c.name for c in roots[0].children]
    assert "guardrail_input" in names
    assert "model_call" not in names
