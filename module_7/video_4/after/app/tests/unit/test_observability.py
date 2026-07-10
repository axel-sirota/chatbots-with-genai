"""Light smoke test for tracing (video 11: observability).

Educational app: confirms trace records a span (name + latency) as a context manager and as a
decorator. No mocks needed.
"""

from __future__ import annotations

from medassist.observability import trace as trace_mod
from medassist.observability.trace import trace


def test_trace_context_manager_records_span():
    """V11.1: a traced block produces a span with the step name and a latency."""
    trace_mod.reset_traces()
    with trace("model_call", model="gpt-4o-mini"):
        pass
    spans = trace_mod.get_traces()
    assert len(spans) == 1
    assert spans[0].name == "model_call"
    assert spans[0].latency_s >= 0.0
    assert spans[0].info["model"] == "gpt-4o-mini"


def test_trace_decorator_records_span():
    """V11.3: the decorator form traces each call."""
    trace_mod.reset_traces()

    @trace("web_search")
    def fake_tool(q):
        return "ok"

    assert fake_tool("hi") == "ok"
    spans = trace_mod.get_traces()
    assert [s.name for s in spans] == ["web_search"]
