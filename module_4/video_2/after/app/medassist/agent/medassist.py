"""medassist.agent.medassist - the ONE integrated MedAssist agent entry point.

Module 4 is the integration module. Modules 2 and 3 grew scattered parts (the LangGraph agent in
agent/graph.py, the tools in tools/, the RAG sources in rag/, mem0 memory, the guardrails, the
tracing). build_medassist() is THE single place those parts are wired together into one coherent
agent. Video 2 establishes the backbone: it builds the Module 3 agent (build_agent) as-is, so nothing
new behaves yet, but every later video in this module hangs its work off this one entry point.

Later videos in Module 4 grow this function:
  v3  registers the full tool set (web + local RAG + remote RAG + utilities + optional specialists)
  v4  tightens each tool's description for reliable selection
  v5  swaps in the one structured SYSTEM_PROMPT from agent/system_prompt.py
  v6  applies the grounding/citation policy
  v7  routes retrieval to local / remote / web
  v8  filters PII before anything is remembered
  v9  wraps guardrails around the whole flow (check_input / check_output on every path)
  v10 records one end-to-end trace per request
  v11 enforces the cost / latency budget
"""

from __future__ import annotations

from medassist.agent.graph import build_agent


def build_medassist(tools: list | None = None):
    """Build THE one integrated MedAssist agent.

    This is the single entry point for the whole app: every tool, RAG source, memory write, and
    guardrail check is reached through the agent built here (the later Module 4 videos attach them).
    Video 2 simply delegates to the Module 3 build_agent so the existing behavior is preserved while
    the backbone is established. Returns a compiled LangGraph react agent; call
    .invoke({"messages": [...]}) to run a turn.
    """
    return build_agent(tools=tools)


def run_medassist(user_message: str) -> str:
    """Build the integrated agent, run one user message, and return the final answer string.

    This is the single answer contract the Gradio app drives (app.respond): one user turn in, one
    answer string out, through the one integrated agent. The later Module 4 videos enrich what
    happens inside build_medassist; this contract stays the same.
    """
    agent = build_medassist()
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content
