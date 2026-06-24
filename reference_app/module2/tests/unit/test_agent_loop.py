"""Light smoke tests for the hand-rolled agent loop (videos 2-4).

Educational app: real proof is running the agent. These confirm the loop terminates, dispatches a
tool when the model asks, and routes between tools. The model (chat_with_tools) and the tools are
mocked; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.agent import loop
from medassist.tools.schemas import tool_spec


def test_tool_spec_shape():
    """V3.1: tool_spec turns a function into the model tool schema."""
    def web_search(query: str):
        """Search the web."""
    spec = tool_spec(web_search)
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "web_search"
    assert "query" in spec["function"]["parameters"]["properties"]
    assert "query" in spec["function"]["parameters"]["required"]


def test_loop_plain_answer_stops():
    """A plain model answer (no tool call) ends the loop after one step."""
    with patch.object(
        loop.client, "chat_with_tools",
        return_value={"content": "Resting heart rate is 60-100 bpm.", "tool_calls": []},
    ) as m:
        out = loop.run_loop("normal heart rate?", max_steps=5)
    assert out == "Resting heart rate is 60-100 bpm."
    assert m.call_count == 1


def test_loop_dispatches_web_search_then_answers():
    """V3.3: model requests web_search, loop runs it, then the model answers with the result."""
    calls = [
        {"content": "", "tool_calls": [{"id": "1", "name": "web_search", "arguments": '{"query": "flu"}'}]},
        {"content": "Here is what I found about the flu.", "tool_calls": []},
    ]
    with patch.object(loop.client, "chat_with_tools", side_effect=calls), \
         patch.dict(loop.TOOLS, {"web_search": lambda query: [{"title": "Flu", "snippet": "..."}]}):
        out = loop.run_loop("tell me about the flu", max_steps=5)
    assert out == "Here is what I found about the flu."


def test_loop_respects_max_steps_cap():
    """The loop cannot run forever: repeated tool requests stop at the cap."""
    looping = {"content": "", "tool_calls": [{"id": "1", "name": "web_search", "arguments": "{}"}]}
    with patch.object(loop.client, "chat_with_tools", return_value=looping) as m, \
         patch.dict(loop.TOOLS, {"web_search": lambda **k: "x"}):
        loop.run_loop("hi", max_steps=3)
    assert m.call_count == 3  # stopped at the cap, not infinite


def test_both_tools_registered():
    """V4.1: both web_search and file_search are available by exact name."""
    assert "web_search" in loop.TOOLS
    assert "file_search" in loop.TOOLS


def test_unknown_tool_handled_cleanly():
    """V4.2: an unknown tool name yields a clean error, not a crash."""
    out = loop._run_tool("does_not_exist", "{}")
    assert "unknown tool" in out.lower()


def test_loop_routes_to_file_search():
    """V4.3: the model can pick file_search; the loop dispatches it."""
    calls = [
        {"content": "", "tool_calls": [{"id": "1", "name": "file_search", "arguments": '{"query": "insulin"}'}]},
        {"content": "From the textbooks: insulin lowers blood glucose.", "tool_calls": []},
    ]
    with patch.object(loop.client, "chat_with_tools", side_effect=calls), \
         patch.dict(loop.TOOLS, {"file_search": lambda query: [{"source": "Robbins", "text": "insulin..."}]}):
        out = loop.run_loop("how does insulin work", max_steps=5)
    assert "insulin" in out.lower()
