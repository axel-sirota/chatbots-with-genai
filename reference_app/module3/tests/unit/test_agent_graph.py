"""Light smoke test for the LangGraph react agent (video 5: langgraph-react-agent).

Educational app: real proof is running the graph. This confirms build_agent constructs a graph with
the M1 SYSTEM_PROMPT and the two tools, and that run_agent returns a final string. The compiled
graph's .invoke is mocked so no live model call happens.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agent import graph
from medassist.memory.conversation import SYSTEM_PROMPT


def test_default_tools_include_web_search_and_semantic_retrieve():
    """Module 3 V4.2: the agent's default tools include web_search + the semantic retrieve tool (the
    keyword file_search is superseded and off the agent), plus the Module 2 v8 utilities."""
    names = [t.__name__ for t in graph.DEFAULT_TOOLS]
    assert "web_search" in names
    assert "retrieve" in names
    # the keyword file_search is superseded by retrieve in Module 3 (off the agent)
    assert "file_search" not in names
    # but file_search stays importable for prior-module code
    assert hasattr(graph, "file_search")
    # video 8 (Module 2) added the small utilities as tools too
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
