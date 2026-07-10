"""medassist.agents.medassist - the conversational CHATBOT with a delegate-to-researcher tool (M6 v5).

This is the Module 6 chatbot: the SAME inherited integrated agent (medassist.agent.medassist
.build_medassist) given ONE extra tool, delegate_to_researcher. The chatbot stays light and
conversational and calls the researcher only when a question needs a deep dig, folding the returned,
cited brief into its reply.

The delegate tool is the agent-as-tool wrapper (validated 2026-06-24, LangChain subagents pattern): its
body builds a typed ResearchRequest, calls researcher.research (which internally runs the researcher
agent with .invoke({"messages": [...]}) and reads result["messages"][-1].content), and returns the
ResearchBrief's synthesized text with its citations. Because the researcher runs STATELESS per call (a
fresh state, a clean context window), the chatbot's own context does not bloat with the research steps.

The tool's schema is the inherited tools.schemas.tool_spec shape (name + description + typed params);
the executable tool the react agent calls is the langchain @tool form (create_react_agent needs callable
tools, not the OpenAI-format dict). delegate_to_researcher_spec exposes the tool_spec for the trace /
docs by exact name. v6 gates the call behind should_delegate; v7 enforces the typed round-trip; v8 wraps
it in guarded_research.
"""

from __future__ import annotations

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from medassist.agent.medassist import build_medassist as build_integrated_agent
from medassist.agents.contract import ResearchBrief, ResearchRequest
from medassist.agents.researcher import research as researcher_research
from medassist.agents.researcher_guard import guarded_research
from medassist.observability import trace
from medassist.observability.langfuse_audit import audit_context, audit_handler
from medassist.tools.schemas import tool_spec


def _format_brief(brief: ResearchBrief) -> str:
    """Render a ResearchBrief as the text the chatbot weaves into its answer, citations included.

    The summary leads; the cited sources follow as a Sources block so the chatbot can present a
    grounded, cited answer (v5.2). Structured data (the brief's citations) survives the handoff (v7).
    """
    lines = [brief.summary.strip()]
    if brief.citations:
        lines.append("")
        lines.append("Sources:")
        for c in brief.citations:
            lines.append(f"- {c.source}")
    return "\n".join(lines)


def delegate_to_researcher(
    question: str,
    context: str = "",
    focus: str = "",
    session_id: str | None = None,
    user_id: str | None = None,
) -> str:
    """Delegate a deep medical question to MedAssist's research specialist and get a cited brief.

    Use this only when a question needs a deep, multi-source dig (current guidance, conflicting
    evidence, an open-ended literature question) that goes beyond a quick direct answer. Pass the
    question and any relevant conversation context. Returns the researcher's synthesized answer with
    its sources, which you weave into your reply.

    v7 (typed handoff): the chatbot builds a typed ResearchRequest, serializes it with model_dump()
    across the agent boundary, and reconstructs it on the researcher side from the dict - the two
    agents exchange TYPED data, not loose prose. The returned brief is parsed back with
    ResearchBrief.model_validate(...), so a malformed brief raises pydantic.ValidationError and is
    REJECTED here, not silently used; the caller (v8 guard) catches it and falls back.

    Module 6.5 (audit trail): session_id / user_id are threaded through the guard into the researcher
    so the SECOND agent's run is audited under the same session + user reference as the chatbot turn.
    """
    request = ResearchRequest(question=question, context=context, focus=focus)
    # Serialize across the boundary (model_dump) and rebuild the typed request on the other side.
    payload = request.model_dump()
    typed_request = ResearchRequest.model_validate(payload)
    # v9: open the delegate span so the researcher's sub-steps nest UNDER this chatbot call in one
    # cross-agent trace tree (the researcher's run span opens inside this one).
    with trace.delegate_span(question=question):
        # v8: go through the guard (timeout + research budget + fallback) so a slow/failing/over-budget
        # researcher degrades to a fallback brief instead of hanging or crashing the chatbot.
        brief = guarded_research(typed_request, session_id=session_id, user_id=user_id)
    # Enforce the return contract: a non-conforming brief raises ValidationError and is not used.
    brief = ResearchBrief.model_validate(brief)
    return _format_brief(brief)


# The tool the react agent actually calls (create_react_agent needs callable langchain tools). Its
# args_schema mirrors the ResearchRequest boundary so the model passes the question + context cleanly.
class _DelegateArgs(BaseModel):
    question: str = Field(description="The deep medical question to research.")
    context: str = Field(default="", description="Relevant conversation context for the researcher.")
    focus: str = Field(default="", description="An optional narrowing of the research focus.")


@tool("delegate_to_researcher", args_schema=_DelegateArgs)
def delegate_to_researcher_tool(question: str, context: str = "", focus: str = "") -> str:
    """Delegate a deep medical question to MedAssist's research specialist and get a cited brief.

    Use this only when a question needs a deep, multi-source dig that goes beyond a quick direct
    answer. Returns the researcher's synthesized answer with its sources, to weave into your reply.
    """
    return delegate_to_researcher(question, context=context, focus=focus)


def delegate_to_researcher_spec() -> dict:
    """The tool_spec schema (name + description + typed params) for the delegate tool (by exact name).

    This is the inherited tools.schemas.tool_spec shape over delegate_to_researcher, for the trace /
    docs and to show the tool the chatbot exposes; the executable tool is delegate_to_researcher_tool.
    """
    return tool_spec(delegate_to_researcher)


def build_chatbot(tools: list | None = None, specialists: list | None = None):
    """Build the conversational chatbot: the inherited integrated agent + the delegate-to-researcher tool.

    Starts from the EXACT inherited build_medassist (its full Module 4/5 toolset: web + local/remote RAG
    + utilities + optional specialists) and appends delegate_to_researcher_tool, so the chatbot can call
    the researcher as ONE extra tool. Returns a compiled react agent; call .invoke({"messages": [...]}).
    The researcher runs stateless per delegate call, so the chatbot's context stays light.
    """
    # build_medassist defaults its tool list internally; to add the delegate tool we resolve the
    # default toolset and extend it, then pass the combined list through the same entry point.
    from medassist.agent.medassist import default_tools

    base_tools = list(tools) if tools is not None else default_tools()
    base_tools.append(delegate_to_researcher_tool)
    return build_integrated_agent(tools=base_tools, specialists=specialists)


def answer(
    question: str,
    context: str = "",
    agent=None,
    session_id: str | None = None,
    user_id: str | None = None,
) -> str:
    """Answer one turn through the chatbot, delegating to the researcher only when the policy says so.

    The chatbot checks should_delegate(question, context) FIRST (v6.2): a trivial or quick factual
    question is answered DIRECTLY by the chatbot agent (no researcher, so simple chats stay fast); a
    deep / current / open-ended question is sent to delegate_to_researcher, whose cited brief is woven
    into the reply. agent is the chatbot (defaults to build_chatbot()); it is injected so the unit layer
    mocks it (no live call).

    Module 6.5 (audit trail): the chatbot's own model/tool steps are captured by attaching the Langfuse
    callback handler to the invocation (config={"callbacks": [audit_handler()]}), wrapped in
    audit_context so the trace carries the session and user reference. When the turn delegates, the
    researcher path attaches its OWN handler and metadata, so both agents are audited.
    """
    from medassist.agents.delegate_policy import should_delegate

    if should_delegate(question, context):
        return delegate_to_researcher(question, context=context, session_id=session_id, user_id=user_id)

    agent = agent if agent is not None else build_chatbot()
    # Module 6.5: attach the Langfuse handler so every prompt/tool/decision of this chatbot run is one
    # audited trace; audit_context tags it with the session + user reference (the sources/cost for a
    # direct chatbot turn are added by the researcher path when a turn delegates).
    with audit_context(session_id=session_id, user_id=user_id, trace_name="medassist.chatbot"):
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"callbacks": [audit_handler()]},
        )
    messages = result.get("messages", []) if isinstance(result, dict) else []
    if not messages:
        return ""
    last = messages[-1]
    return last.get("content") if isinstance(last, dict) else getattr(last, "content", "")
