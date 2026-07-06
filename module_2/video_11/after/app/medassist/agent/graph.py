"""medassist.agent.graph - the LangGraph react agent (replaces the hand loop).

Video 5: the hand-rolled loop gets clunky once tools, retries, and routing pile up. LangGraph gives
us the same reason-act-observe agent as a battle-tested graph in one call. graph.py becomes the spine
the Gradio app uses; loop.py stays only as the teaching reference.

We use create_react_agent from langgraph.prebuilt (the function the course teaches). Note: in
LangGraph v1 this is being superseded by langchain.agents.create_agent (same idea, system_prompt=
instead of prompt=); create_react_agent still works and is the clearest name for teaching the concept.
Tools are plain Python functions; the model is selected by an init-chat-model string ("openai:...").

Video 11: each tool function is decorated with @trace(...) so every tool call leaves a span, and
run_agent calls reset_traces() at the start of a turn. LangGraph's create_react_agent resolves its
own model internally rather than calling llm/client.py's chat(), so a run_agent turn today records
one span per tool call but not yet a model_call span; the call layer's own model_call span (see
llm/client.py) fires wherever chat()/chat_with_tools() is used directly, such as the hand loop.
Behavior is unchanged; we only observe it.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from medassist.config import get_settings
from medassist.memory.conversation import SYSTEM_PROMPT
from medassist.observability.trace import reset_traces, trace
from medassist.tools import file_search as file_search_mod
from medassist.tools import utilities
from medassist.tools import web_search as web_search_mod

@trace("web_search")
def web_search(query: str) -> str:
    """Search the public web for current information."""
    results = web_search_mod.web_search(query)
    return "\n".join(f"{r['title']}: {r['snippet']} ({r['link']})" for r in results[:5])

@trace("file_search")
def file_search(query: str) -> str:
    """Search MedAssist's local medical-textbook library for relevant passages."""
    results = file_search_mod.file_search(query)
    return "\n".join(f"[{r['source']}] {r['text'][:300]}" for r in results)

# The default toolset for the agent: the two Module 1 functions plus the small utilities (video 8),
# all by exact name. The utilities are wrapped with trace() here so they leave a span too; @trace
# preserves each function's name, docstring, and signature, so create_react_agent still builds the
# tool schema correctly.
DEFAULT_TOOLS = [
    web_search,
    file_search,
    trace("calculator")(utilities.calculator),
    trace("now")(utilities.now),
    trace("bmi")(utilities.bmi),
]

def _model_string() -> str:
    """The init-chat-model string for the agent's model (from config).

    Module 5/config uses plain 'gpt-4o-mini'; LangGraph/LiteLLM want a provider-prefixed string.
    Video 6 makes config return the LiteLLM form; here we accept either and prefix with openai: if
    no provider is present.
    """
    model_id = get_settings().model_id
    if ":" in model_id or "/" in model_id:
        return model_id.replace("/", ":", 1)
    return f"openai:{model_id}"

def build_agent(tools: list | None = None, prompt: str = SYSTEM_PROMPT):
    """Build the MedAssist LangGraph react agent.

    tools defaults to web_search + file_search; prompt defaults to the Module 1 SYSTEM_PROMPT (the
    MedAssist persona). Returns a compiled graph; call .invoke({"messages": [...]}) to run a turn.
    """
    return create_react_agent(
        _model_string(),
        tools=tools if tools is not None else DEFAULT_TOOLS,
        prompt=prompt,
    )

def run_agent(user_message: str, tools: list | None = None) -> str:
    """Convenience: build the agent, run one user message, and return the final answer string.

    This gives the graph the same simple answer contract the hand loop had (run_loop). Video 11
    clears the trace at the start so get_traces() after the call holds only this turn's spans.
    """
    reset_traces()
    agent = build_agent(tools=tools)
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content
