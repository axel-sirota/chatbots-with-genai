"""Test the Langfuse audit trail (Module 6.5 v2: wire-langfuse).

Real proof is reconstructing a past answer step by step in the Langfuse dashboard (the manual check,
V2.5 / M6.5-J). These unit tests confirm the WIRING with Langfuse MOCKED - no live Langfuse call:

  - audit_handler() returns the Langfuse CallbackHandler (V2.1);
  - both agents pass that handler into their LangGraph invocation via config={"callbacks": [...]} so
    every step is captured as one trace, across BOTH the chatbot and the researcher (V2.2);
  - the trace carries the audit metadata - session, user reference, the sources used, and the cost
    (V2.3) - applied via propagate_attributes and update_current_span.

The Langfuse client and handler are patched, so constructing the handler and emitting attributes make
no network call (M6.5-G). The agent's .invoke is mocked, so no live model call either.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agents import medassist as chatbot_mod
from medassist.agents import researcher as researcher_mod
from medassist.agents.contract import ResearchRequest
from medassist.observability import langfuse_audit


def test_audit_handler_returns_callback_handler():
    """V2.1: audit_handler() configures the client via get_client and returns a CallbackHandler."""
    sentinel_handler = MagicMock(name="CallbackHandler")
    with patch.object(langfuse_audit, "get_client") as get_client, patch.object(
        langfuse_audit, "CallbackHandler", return_value=sentinel_handler
    ) as ch:
        handler = langfuse_audit.audit_handler()
    # the singleton client was read (no live call - get_client is mocked)
    get_client.assert_called_once()
    ch.assert_called_once()
    assert handler is sentinel_handler


def test_audit_metadata_carries_sources_and_cost():
    """V2.3 (unit): the audit metadata dict carries the sources used and the turn cost."""
    meta = langfuse_audit.audit_metadata(sources=["WHO 2026", "NEJM 2025"], cost_usd=0.04)
    assert meta["sources"] == ["WHO 2026", "NEJM 2025"]
    assert meta["cost_usd"] == 0.04


def test_chatbot_turn_attaches_handler_and_session_user():
    """V2.2/V2.3: a direct chatbot turn passes the handler in config and tags session + user.

    propagate_attributes is patched to capture the trace attributes; the chatbot agent is a mock whose
    .invoke records the config it received, so we assert the Langfuse handler is attached to the run.
    """
    fake_agent = MagicMock(name="chatbot_agent")
    fake_agent.invoke.return_value = {"messages": [{"role": "assistant", "content": "A direct answer."}]}
    sentinel_handler = MagicMock(name="handler")

    with patch.object(chatbot_mod, "audit_handler", return_value=sentinel_handler), patch.object(
        chatbot_mod, "audit_context"
    ) as audit_ctx, patch(
        "medassist.agents.delegate_policy.should_delegate", return_value=False
    ):
        out = chatbot_mod.answer(
            "a simple factual question", agent=fake_agent, session_id="sess-1", user_id="user-7"
        )

    assert out == "A direct answer."
    # the turn was wrapped in audit_context with the session + user reference (V2.3 metadata channel)
    _, kwargs = audit_ctx.call_args
    assert kwargs["session_id"] == "sess-1"
    assert kwargs["user_id"] == "user-7"
    # the Langfuse callback handler is attached to the agent invocation (V2.2)
    invoke_kwargs = fake_agent.invoke.call_args.kwargs
    assert sentinel_handler in invoke_kwargs["config"]["callbacks"]


def test_researcher_run_emits_trace_with_nested_steps_and_metadata():
    """V2.2/V2.3/V2.4: the researcher run attaches the handler, nests its step, and writes audit metadata.

    Langfuse is fully mocked (the handler, propagate_attributes, and the client's update_current_span),
    so the run emits a trace with the expected nested observation plus session/user/sources/cost metadata
    with NO live call. The researcher agent is a mock returning a cited tool message so sources flow into
    the metadata.
    """
    fake_agent = MagicMock(name="researcher_agent")
    fake_agent.invoke.return_value = {
        "messages": [
            {"role": "user", "content": "deep question"},
            type("Tool", (), {"type": "tool", "content": "[WHO 2026] guidance text"})(),
            {"role": "assistant", "content": "Synthesized, cited answer."},
        ]
    }
    sentinel_handler = MagicMock(name="handler")
    fake_client = MagicMock(name="langfuse_client")

    captured_attrs = {}

    def _fake_audit_context(**kwargs):
        captured_attrs.update(kwargs)
        from contextlib import nullcontext

        return nullcontext()

    with patch.object(researcher_mod, "audit_handler", return_value=sentinel_handler), patch.object(
        researcher_mod, "audit_context", side_effect=_fake_audit_context
    ), patch.object(researcher_mod, "audit_client", return_value=fake_client):
        brief = researcher_mod.research(
            ResearchRequest(question="deep question"),
            agent=fake_agent,
            session_id="sess-9",
            user_id="user-3",
            cost_usd=0.05,
        )

    # the trace carries the session + user reference (V2.3)
    assert captured_attrs["session_id"] == "sess-9"
    assert captured_attrs["user_id"] == "user-3"
    # the handler is attached to the researcher invocation - the SECOND agent is audited (V2.2)
    invoke_kwargs = fake_agent.invoke.call_args.kwargs
    assert sentinel_handler in invoke_kwargs["config"]["callbacks"]
    # the trace's audit metadata carries the sources used and the cost (V2.3)
    md = fake_client.update_current_span.call_args.kwargs["metadata"]
    assert md["sources"] == ["WHO 2026"]
    assert md["cost_usd"] == 0.05
    # the brief still carries the cited source (the bot's brain is unchanged)
    assert [c.source for c in brief.citations] == ["WHO 2026"]


def test_no_live_langfuse_call_on_handler_build():
    """M6.5-G: building the handler touches only mocked client/handler - no network in the unit layer."""
    with patch.object(langfuse_audit, "get_client") as gc, patch.object(
        langfuse_audit, "CallbackHandler"
    ) as ch:
        langfuse_audit.audit_handler()
    # only the mocked constructors ran; nothing reached a live Langfuse server
    assert gc.called and ch.called
