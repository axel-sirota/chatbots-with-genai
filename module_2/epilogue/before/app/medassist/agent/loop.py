"""medassist.agent.loop - the hand-rolled reason-act-observe loop.

Video 2 built the bare loop (the model calls itself until done or a step cap). Video 3 gives the
loop HANDS: it exposes a tool (web_search) to the model, detects when the model asks to call it,
runs the real Module 1 function by exact name, feeds the result back, and loops. Video 4 adds a
second tool and lets the model choose. Video 5 replaces this file with a LangGraph react agent;
loop.py stays as the teaching reference.
"""

from __future__ import annotations

import json

from medassist.agent.hardening import safe_tool
from medassist.llm import client
from medassist.memory import conversation
from medassist.tools import file_search as file_search_mod
from medassist.tools import web_search as web_search_mod
from medassist.tools.schemas import tool_spec

# Default safety cap so the loop can never run forever. ReAct itself uses a small 5-7 step ceiling.
DEFAULT_MAX_STEPS = 6


def web_search(query: str) -> list:
    """Search the public web for current information and return top results."""
    return web_search_mod.web_search(query)


def file_search(query: str) -> list:
    """Search MedAssist's local medical-textbook library for relevant passages."""
    return file_search_mod.file_search(query)


# The tools the loop exposes to the model, by exact Module 1 name. Video 4 adds file_search, so the
# model now has a real choice: the routing lives entirely in these names and docstrings.
TOOLS = {
    "web_search": web_search,
    "file_search": file_search,
}


def _tool_specs() -> list[dict]:
    """Build the model tool schemas for every registered tool."""
    return [tool_spec(fn) for fn in TOOLS.values()]


def _run_tool(name: str, arguments: str) -> str:
    """Execute a tool call by exact name and return a string result.

    arguments is the JSON string the model produced. We parse it defensively (the model can emit
    empty or malformed JSON), run the tool, and return a string (json.dumps non-strings). An unknown
    tool name is reported cleanly rather than crashing the loop.
    """
    fn = TOOLS.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'."
    try:
        kwargs = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        kwargs = {}
    # video 10: a raising tool must not crash the run - wrap it so it returns a clean error string.
    result = safe_tool(fn)(**kwargs)
    return json.dumps(result) if not isinstance(result, str) else result


def run_loop(user_message: str, max_steps: int = DEFAULT_MAX_STEPS) -> str:
    """Run the agent loop for one user message and return the final answer.

    Each step the model is called WITH the tool schemas via client.chat_with_tools. If the model
    returns a plain answer (no tool_calls), the loop is done. If it requests a tool, the loop records
    the request, runs the tool via _run_tool, appends the observation, and loops. The hard max_steps
    cap guarantees termination even if the model never stops asking for tools.
    """
    messages = conversation.new_conversation()
    conversation.add_user(messages, user_message)

    last = ""
    for _ in range(max_steps):
        msg = client.chat_with_tools(messages, _tool_specs())
        last = msg["content"]

        if not msg["tool_calls"]:
            # plain answer -> done
            conversation.add_assistant(messages, msg["content"])
            return msg["content"]

        # record the assistant's tool request in the real Chat Completions shape, then run each tool
        # and feed the result back as a role:"tool" message keyed by tool_call_id. This is exactly the
        # protocol the OpenAI API expects, so the second model turn sees a well-formed transcript.
        messages.append(
            {
                "role": "assistant",
                "content": msg["content"],
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                    for call in msg["tool_calls"]
                ],
            }
        )
        for call in msg["tool_calls"]:
            result = _run_tool(call["name"], call["arguments"])
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )

    return last
