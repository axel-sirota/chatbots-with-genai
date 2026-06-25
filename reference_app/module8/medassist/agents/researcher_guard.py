"""medassist.agents.researcher_guard - timeout, budget, and fallback around the researcher (M6 v8).

Two agents means a new failure surface: the researcher can be slow, run away on cost, or fail outright,
and the chatbot must never hang or crash because of it. guarded_research wraps the researcher's
research() with:

  - a TIMEOUT: the researcher runs in a worker thread and is given a hard wall-clock budget
    (concurrent.futures future.result(timeout=...) raising TimeoutError; validated 2026-06-24);
  - a research BUDGET: it reuses the inherited agent.budget.budget_guard to bound latency/cost so the
    researcher stays affordable;
  - a FALLBACK: on timeout, failure, over-budget, or a malformed brief, it returns a degraded
    ResearchBrief carrying a fallback note (low confidence, no citations) instead of raising, so the
    chatbot can fall back to its own best direct answer (v8.2) and keep the conversation alive.

The chatbot calls guarded_research instead of research directly when delegating, so a researcher
problem degrades gracefully into a normal chatbot answer rather than a hung or broken turn.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from medassist.agent.budget import BudgetConfig, budget_guard
from medassist.agents.contract import ResearchBrief, ResearchRequest
from medassist.agents.researcher import research as researcher_research

# The default research budget: the researcher digs harder than a chat turn, so a wider latency/cost cap.
DEFAULT_RESEARCH_BUDGET = BudgetConfig(max_cost_usd=0.20, max_calls=8, max_latency_s=20.0)

# The hard wall-clock timeout for one research call (seconds), independent of the budget's soft caps.
DEFAULT_TIMEOUT_S = 20.0


def _bind_audit(research_fn, *, session_id, user_id, cost_usd):
    """Bind the Module 6.5 audit kwargs onto research_fn, tolerating fns that do not accept them.

    The real researcher.research takes session_id / user_id / cost_usd; an injected test mock may take
    only the request. This returns a single-arg callable that passes the audit kwargs when accepted and
    falls back to a bare call (TypeError on the kwargs) otherwise, so the guard's contract is unchanged.
    """

    def _runner(request: ResearchRequest) -> ResearchBrief:
        try:
            return research_fn(
                request, session_id=session_id, user_id=user_id, cost_usd=cost_usd
            )
        except TypeError:
            return research_fn(request)

    return functools.wraps(research_fn)(_runner) if hasattr(research_fn, "__name__") else _runner


def _fallback_brief(request: ResearchRequest, reason: str) -> ResearchBrief:
    """A degraded brief the chatbot can recognize as a fallback (no citations, low confidence)."""
    return ResearchBrief(
        question=request.question,
        summary=f"[researcher unavailable: {reason}] Answering directly without the deep research brief.",
        citations=[],
        confidence=0.0,
    )


def guarded_research(
    request: ResearchRequest,
    research_fn=None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    budget: BudgetConfig | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
) -> ResearchBrief:
    """Run the researcher under a timeout + research budget, returning a fallback brief on any trouble.

    request is the typed research request. research_fn is the researcher (defaults to research); it is
    injected so the unit layer mocks slow/failing/over-budget cases. timeout_s is the hard wall-clock
    cap; budget is the research budget (defaults to DEFAULT_RESEARCH_BUDGET).

    On a clean run it returns the researcher's ResearchBrief. On timeout, exception, over-budget, or a
    malformed/non-brief result it returns a _fallback_brief (low confidence, no citations) so the
    chatbot degrades to its own answer (v8.2) instead of hanging or crashing - it never raises.

    Module 6.5 (audit trail): session_id / user_id are threaded into the researcher's run so the
    audited trace carries the session + user reference. The research budget cap (max_cost_usd) is
    passed as the cost figure so the trace records the turn cost alongside the sources.
    """
    research_fn = research_fn or researcher_research
    budget = budget or DEFAULT_RESEARCH_BUDGET

    guard = budget_guard(budget)
    with guard:
        over, reason = guard.over_budget()
        if over:
            guard.cap(reason)
            return _fallback_brief(request, f"over budget before start: {reason}")
        try:
            # Thread the audit attributes + the budget cost figure into the researcher run. Bound via
            # functools.partial so the ThreadPoolExecutor still submits a single-arg callable; an
            # injected research_fn that does not accept these kwargs is called bare as a fallback.
            runner = _bind_audit(
                research_fn,
                session_id=session_id,
                user_id=user_id,
                cost_usd=budget.max_cost_usd,
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(runner, request)
                brief = future.result(timeout=timeout_s)
        except FutureTimeoutError:
            guard.cap("timeout")
            return _fallback_brief(request, f"timed out after {timeout_s}s")
        except Exception as exc:  # the researcher failed; degrade rather than crash the chatbot
            guard.cap("error")
            return _fallback_brief(request, f"error: {type(exc).__name__}")

    # Enforce the return contract; a non-conforming result degrades to a fallback rather than raising.
    try:
        return ResearchBrief.model_validate(brief)
    except Exception:
        return _fallback_brief(request, "malformed brief")
