"""medassist.observability.langfuse_audit - the compliance-grade AUDIT trail (Module 6.5 v2).

The lightweight observability/trace.py from Module 2 answers "why was this run slow or wrong" - it is a
DEBUGGING tool, an in-memory list of spans gone the moment the process exits. A regulated medical
deployment needs more: a durable, searchable AUDIT trail that records who asked what, what the agent
did (every prompt, tool call, retrieval, specialist call, and decision), what sources it used, and what
it cost - kept after the run for review. Module 6.5 adds that with Langfuse ALONGSIDE the lightweight
tracer; the lightweight tracer stays.

The mechanic is a single LangChain/LangGraph callback handler. Passing it into an agent invocation
(`config={"callbacks": [audit_handler()]}`) makes Langfuse capture every LangChain/LangGraph step of
that run as nested observations under one trace - automatically, with no per-step instrumentation. The
audit metadata (session, user reference, the sources used, the cost) is attached by wrapping the
invocation in `audit_context(...)`, which uses Langfuse's `propagate_attributes()` so the attributes
flow onto the trace and every child observation.

Stack (web-validated 2026-06-24 against the installed langfuse==4.11.0; the imports and patterns match
the DoD's v3 validation unchanged into v4):
    from langfuse import get_client, observe, propagate_attributes
    from langfuse.langchain import CallbackHandler
`get_client()` returns the singleton Langfuse client configured from the environment (LANGFUSE_PUBLIC_KEY
/ LANGFUSE_SECRET_KEY / LANGFUSE_HOST); `CallbackHandler()` reads that same client. `propagate_attributes`
is a keyword-only context manager (user_id, session_id, metadata, tags, trace_name) that applies its
attributes to the current observation and all child observations created in its scope. The @observe
decorator (re-exported here) auto-captures inputs/outputs/timings/errors of any non-LangChain function.

NOTHING here makes a live call on import or in the unit layer: get_client() / CallbackHandler() only
construct a client object; emission is mocked in tests, and a real flush happens only against a live
Langfuse instance with keys (the manual dashboard check).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler

# Re-export @observe so non-LangChain steps can be audited the same way (e.g. a plain Python helper that
# is not a LangChain runnable still lands in the trace). audit() is the audit-trail name for it.
observe = observe
audit = observe


def audit_client():
    """Return the singleton Langfuse client (configured from the environment via get_client()).

    The client is read from LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST. Constructing it
    makes no network call; only emitting / flushing does (mocked in the unit layer). This is the single
    place the rest of the app gets the client, so the CallbackHandler and any direct scoring share one.
    """
    return get_client()


def audit_handler() -> CallbackHandler:
    """Build the Langfuse callback handler to attach to a LangGraph/LangChain agent invocation.

    Pass the returned handler into the agent run as config={"callbacks": [audit_handler()]}; Langfuse
    then captures every step of that run (prompts, tool calls, retrievals, specialist calls, the model's
    decisions) as nested observations under one durable trace - across BOTH the chatbot and the
    researcher. The handler reads the client from get_client(); construction makes no live call.
    """
    # Touch the client so it is configured (and a missing-config error would surface here, not deep in a
    # callback). The handler reads the same singleton internally.
    audit_client()
    return CallbackHandler()


def audit_metadata(sources: list[str] | None = None, cost_usd: float | None = None, **extra) -> dict:
    """Build the audit metadata dict attached to a trace: the sources used and the cost.

    sources is the list of source labels the answer was grounded in (the citations / retrieved sources);
    cost_usd is the dollar cost of the turn (reuse the Module 4 budget figure, BudgetReport.cost_usd).
    Extra keyword pairs are merged in for any additional audit fields. Returns a plain dict suitable for
    propagate_attributes(metadata=...).
    """
    meta: dict = {}
    if sources is not None:
        meta["sources"] = list(sources)
    if cost_usd is not None:
        meta["cost_usd"] = float(cost_usd)
    meta.update(extra)
    return meta


@contextmanager
def audit_context(
    session_id: str | None = None,
    user_id: str | None = None,
    sources: list[str] | None = None,
    cost_usd: float | None = None,
    tags: list[str] | None = None,
    trace_name: str | None = None,
    **extra_metadata,
) -> Iterator[None]:
    """Scope a turn's audit attributes onto the Langfuse trace (session, user, sources, cost).

    Wrap the agent invocation in this so the trace and every child observation carry the audit metadata:

        with audit_context(session_id=sid, user_id=uid, sources=srcs, cost_usd=cost):
            agent.invoke(payload, config={"callbacks": [audit_handler()]})

    It is a thin, named wrapper over Langfuse's propagate_attributes(): session_id and user_id become the
    trace's session / user reference; sources and cost (plus any extra pairs) are merged into the trace
    metadata via audit_metadata(). This is how V2.3's audit metadata reaches the trace.
    """
    metadata = audit_metadata(sources=sources, cost_usd=cost_usd, **extra_metadata)
    with propagate_attributes(
        user_id=user_id,
        session_id=session_id,
        metadata=metadata or None,
        tags=tags,
        trace_name=trace_name,
    ):
        yield
