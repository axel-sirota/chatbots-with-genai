"""medassist.agents.researcher - the standalone RESEARCHER sub-agent (Module 6 v4).

The researcher is the SECOND agent: its own create_react_agent whose only job is to dig. It has web
search (tools.web_search via agent.graph.web_search) and remote RAG (agent.medassist.remote_retrieve)
as tools, runs several reason-act-observe steps, and returns a synthesized, CITED ResearchBrief in the
typed contract. It is proven in isolation here (v4) before the chatbot ever calls it (v5).

Why a separate agent: subagents are stateless by default (a fresh state per .invoke, a clean context
window), which is exactly the context isolation Module 6 wants - the deep, many-step research does not
bloat the conversational chatbot's context. (Validated 2026-06-24: LangChain subagents pattern, the
researcher is invoked with .invoke({"messages": [...]}) and its result read from
result["messages"][-1].content; create_react_agent from langgraph.prebuilt, langgraph 1.2.6.)

The researcher's tools are the EXACT inherited tool wrappers (web_search from agent.graph,
remote_retrieve from agent.medassist), so the research uses the same web + remote-corpus paths the
single agent had - just isolated in a dedicated agent. research() drives the agent and parses its
output into a ResearchBrief; a malformed result is surfaced through the contract (v7), not silently
used.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from medassist.agent.graph import _model_string, web_search
from medassist.agent.medassist import remote_retrieve
from medassist.agents.contract import Citation, ResearchBrief, ResearchRequest
from medassist.observability import trace
from medassist.observability.langfuse_audit import (
    audit_client,
    audit_context,
    audit_handler,
    audit_metadata,
)

RESEARCHER_PROMPT = (
    "You are MedAssist's research specialist. You dig deeply into a medical question using web search "
    "and the remote medical library, then return a synthesized, CITED brief. Always ground claims in "
    "the sources you retrieved and name those sources. Be thorough but concise. You do not chat; you "
    "research and report."
)

# The researcher's toolset: the same web + remote-corpus tools the single agent used, by exact name.
RESEARCHER_TOOLS = [web_search, remote_retrieve]


def build_researcher(tools: list | None = None):
    """Build the standalone researcher sub-agent (its own create_react_agent).

    tools defaults to RESEARCHER_TOOLS (web_search + remote_retrieve). Returns a compiled react agent;
    call .invoke({"messages": [...]}) to run a research turn. The agent runs stateless per invoke (a
    clean context window), so the chatbot that calls it does not inherit the research context.
    """
    return create_react_agent(
        _model_string(),
        tools=tools if tools is not None else RESEARCHER_TOOLS,
        prompt=RESEARCHER_PROMPT,
    )


def _citations_from_messages(messages: list) -> list[Citation]:
    """Pull citations from the researcher's tool-result messages.

    Each retrieval/web tool returns cited lines like '[source] text...' (the inherited _format_passages
    / web_search formatting). Tool messages are scanned for those source tags so the brief carries the
    sources the researcher actually used.
    """
    citations: list[Citation] = []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "type", None)
        if role not in ("tool", "tool_message"):
            # langchain ToolMessage has type == "tool"; dict messages use role == "tool".
            if getattr(m, "type", None) != "tool":
                continue
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        for line in str(content or "").splitlines():
            line = line.strip()
            if line.startswith("[") and "]" in line:
                source = line[1 : line.index("]")].strip()
                snippet = line[line.index("]") + 1 :].strip()
                if source:
                    citations.append(Citation(source=source, snippet=snippet[:300]))
    return citations


def research(
    request: ResearchRequest,
    agent=None,
    session_id: str | None = None,
    user_id: str | None = None,
    cost_usd: float | None = None,
) -> ResearchBrief:
    """Run the researcher on a ResearchRequest and return a synthesized, cited ResearchBrief.

    agent is the researcher (defaults to build_researcher()); it is injected so the unit layer mocks it
    (no live call). The request is turned into the researcher's user turn (question + any context/focus);
    the agent runs multi-step over web + remote RAG; the final message is the synthesized summary and the
    tool-result messages supply the citations. Returns the result as the typed ResearchBrief contract.

    Module 6.5 (audit trail): the researcher's run is captured by attaching the Langfuse callback handler
    to its invocation (config={"callbacks": [audit_handler()]}), so the researcher agent - the SECOND
    agent - is audited too (its web search, remote retrieval, and synthesis become nested observations).
    audit_context tags the trace with the session + user reference threaded from the chatbot; once the
    brief is built, the sources it cited and the turn cost are written onto the trace as audit metadata
    (V2.3). The lightweight researcher_span stays inside, so both trace surfaces coexist.
    """
    agent = agent if agent is not None else build_researcher()

    parts = [request.question]
    if request.context:
        parts.append(f"Conversation context: {request.context}")
    if request.focus:
        parts.append(f"Focus on: {request.focus}")
    user_turn = "\n".join(parts)

    # Module 6.5: audit_context applies the session + user reference to the trace and every child
    # observation; the handler captures the researcher's steps; the lightweight researcher_span still
    # nests under the chatbot's open delegate span (one cross-agent tree).
    with audit_context(session_id=session_id, user_id=user_id, trace_name="medassist.researcher"):
        with trace.researcher_span("run", question=request.question[:80]):
            result = agent.invoke(
                {"messages": [{"role": "user", "content": user_turn}]},
                config={"callbacks": [audit_handler()]},
            )
        messages = result.get("messages", []) if isinstance(result, dict) else []
        summary = ""
        if messages:
            last = messages[-1]
            summary = last.get("content") if isinstance(last, dict) else getattr(last, "content", "")
        citations = _citations_from_messages(messages)

        # V2.3: attach the sources the researcher used and the turn cost as durable audit metadata on the
        # current trace span (the sources are only known after the run; cost reuses the Module 4 budget
        # figure, BudgetReport.cost_usd, threaded in by the caller).
        sources = [c.source for c in citations]
        audit_client().update_current_span(
            metadata=audit_metadata(sources=sources, cost_usd=cost_usd)
        )

    return ResearchBrief(
        question=request.question,
        summary=str(summary or ""),
        citations=citations,
        confidence=0.8 if citations else 0.4,
    )
