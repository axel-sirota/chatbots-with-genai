"""Light smoke test for the LangGraph react agent (video 5: langgraph-react-agent).

Educational app: real proof is running the graph. This confirms build_agent constructs a graph with
the M1 SYSTEM_PROMPT and the two tools, and that run_agent returns a final string. The compiled
graph's .invoke is mocked so no live model call happens.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agent import graph
from medassist.memory.conversation import SYSTEM_PROMPT
from medassist.observability import trace as trace_mod


def test_default_tools_include_m1_functions():
    """V5.1/V8.2: the agent's default tools include web_search + file_search (plus v8 utilities)."""
    names = [t.__name__ for t in graph.DEFAULT_TOOLS]
    assert "web_search" in names
    assert "file_search" in names
    # video 8 added the small utilities as tools too
    assert "calculator" in names


def test_build_agent_uses_system_prompt():
    """V5.2: build_agent passes the M1 SYSTEM_PROMPT through to create_react_agent."""
    with patch.object(graph, "create_react_agent", return_value=MagicMock()) as cra:
        graph.build_agent()
    _, kwargs = cra.call_args
    assert kwargs["prompt"] == SYSTEM_PROMPT


def test_run_agent_returns_final_string():
    """V5.3: run_agent returns the final message content as a string."""
    fake_graph = MagicMock()
    fake_graph.invoke.return_value = {"messages": [MagicMock(content="Tachycardia is a fast heart rate.")]}
    with patch.object(graph, "build_agent", return_value=fake_graph):
        out = graph.run_agent("what is tachycardia?")
    assert out == "Tachycardia is a fast heart rate."


def test_run_agent_resets_traces_at_turn_start():
    """V11.2: run_agent clears the trace store so a turn's spans start from zero."""
    trace_mod.reset_traces()
    with trace_mod.trace("stale_span"):
        pass
    assert len(trace_mod.get_traces()) == 1

    fake_graph = MagicMock()
    fake_graph.invoke.return_value = {"messages": [MagicMock(content="ok")]}
    with patch.object(graph, "build_agent", return_value=fake_graph):
        graph.run_agent("hello")
    assert trace_mod.get_traces() == []


def test_default_tools_are_traced():
    """V11.2: each registered tool call leaves a span (decorator-wrapped by exact name)."""
    trace_mod.reset_traces()
    # calculator needs no external key and runs cleanly; call it to prove the @trace span appears
    calculator_fn = next(fn for fn in graph.DEFAULT_TOOLS if fn.__name__ == "calculator")
    calculator_fn("1 + 1")
    names = [s.name for s in trace_mod.get_traces()]
    assert "calculator" in names
