"""medassist.agent.graph - the LangGraph react agent (replaces the hand loop).

Video 5: the hand-rolled loop gets clunky once tools, retries, and routing pile up. LangGraph gives
us the same reason-act-observe agent as a battle-tested graph in one call. graph.py becomes the spine
the Gradio app uses; loop.py stays only as the teaching reference.

We use create_react_agent from langgraph.prebuilt (the function the course teaches). Note: in
LangGraph v1 this is being superseded by langchain.agents.create_agent (same idea, system_prompt=
instead of prompt=); create_react_agent still works and is the clearest name for teaching the concept.
Tools are plain Python functions; the model is selected by an init-chat-model string ("openai:...").
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from medassist.config import get_settings
from medassist.memory.conversation import SYSTEM_PROMPT
from medassist.rag import local_upload as local_upload_mod
from medassist.rag import retrieve as retrieve_mod
from medassist.tools import file_search as file_search_mod
from medassist.tools import utilities
from medassist.tools import web_search as web_search_mod


def web_search(query: str) -> str:
    """Search the public web for current information."""
    results = web_search_mod.web_search(query)
    return "\n".join(f"{r['title']}: {r['snippet']} ({r['link']})" for r in results[:5])


def file_search(query: str) -> str:
    """Search MedAssist's local medical-textbook library for relevant passages.

    Module 3 supersedes this keyword-style tool with the semantic `retrieve` tool below. It stays
    importable (so prior modules' code still works) but is no longer in the agent's default toolset.
    """
    results = file_search_mod.file_search(query)
    return "\n".join(f"[{r['source']}] {r['text'][:300]}" for r in results)


def _format_passages(results: list[dict], empty_msg: str) -> str:
    """Format retrieved passages as cited lines: '[source] text...'."""
    if not results:
        return empty_msg
    return "\n".join(f"[{r['source']}] {r['text'][:300]}" for r in results)


def retrieve(query: str) -> str:
    """Look up relevant passages in MedAssist's PUBLIC medical-textbook library, with sources.

    Routes to the local FAISS index or the remote Pinecone store per config (video 5). Returns the
    retrieved passages each tagged with its source textbook so the answer can cite them. This is the
    Module 3 semantic retrieval tool that replaced the keyword file_search.
    """
    return _format_passages(
        retrieve_mod.public_retrieve(query),
        "No relevant passages found in the medical library.",
    )


def retrieve_local(query: str) -> str:
    """Look up relevant passages in the user's UPLOADED files (private, local-only), with sources.

    Backed by the in-process local index over attached files (video 6). Uploaded files never leave
    the machine. Use this for questions about a document the user attached; use retrieve for the
    public medical library.
    """
    return _format_passages(
        local_upload_mod.retrieve_local(query),
        "No uploaded files match that question (nothing has been attached yet).",
    )


# The default toolset for the agent: web_search, the PUBLIC semantic retrieve tool, the PRIVATE
# retrieve_local tool over uploaded files (video 6), plus the small utilities (video 8 of Module 2),
# all by exact name. The keyword file_search is superseded by retrieve and is off the agent.
DEFAULT_TOOLS = [
    web_search,
    retrieve,
    retrieve_local,
    utilities.calculator,
    utilities.now,
    utilities.bmi,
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

    This gives the graph the same simple answer contract the hand loop had (run_loop).
    """
    agent = build_agent(tools=tools)
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content
