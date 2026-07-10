"""medassist.agent.budget - a cost and latency budget for the whole agent (Module 4 video 11).

Integration risk: an agent that can call the model and several tools per turn can quietly get slow and
expensive. budget_guard tracks per-request COST and LATENCY and caps the work against a configured
budget so the integrated agent stays affordable and responsive.

Step 2 web-validation (June 2026): cost and tokens are NOT hand-rolled. LiteLLM already returns a
per-call response_cost (in response._hidden_params) plus a usage object (prompt_tokens /
completion_tokens / total_tokens); litellm.completion_cost(completion_response=...) and
litellm.token_counter(model=..., messages=...) are the fallbacks. LATENCY is hand-rolled with
time.perf_counter(). No new library. (docs.litellm.ai completion/token_usage, count_tokens.)

Use it around a turn:

    guard = budget_guard(BudgetConfig(max_cost_usd=0.05, max_calls=5, max_latency_s=10.0))
    with guard:
        if guard.over_budget():        # cap BEFORE another call
            ... stop gracefully ...
        resp = litellm.completion(...)
        guard.record_call(resp)        # reads response_cost + usage from LiteLLM
    report = guard.report()            # cost, tokens, latency, calls for the trace/panel
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BudgetConfig:
    """The per-request caps. None means uncapped for that dimension."""

    max_cost_usd: float | None = 0.05
    max_calls: int | None = 5
    max_latency_s: float | None = 15.0


@dataclass
class BudgetReport:
    """What a request actually cost: dollars, tokens, wall-clock latency, and call count."""

    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    calls: int = 0
    capped: bool = False
    cap_reason: str = ""


def _cost_from_response(response) -> float:
    """Read the per-call cost from a LiteLLM response, with completion_cost as the fallback.

    LiteLLM puts response_cost in response._hidden_params; if it is missing we ask
    litellm.completion_cost(completion_response=response). Never hand-derived from token math.
    """
    hidden = getattr(response, "_hidden_params", None) or {}
    cost = hidden.get("response_cost")
    if cost is not None:
        return float(cost)
    try:
        import litellm

        return float(litellm.completion_cost(completion_response=response) or 0.0)
    except Exception:
        return 0.0


def _usage_from_response(response) -> tuple[int, int, int]:
    """Read (prompt, completion, total) tokens from a LiteLLM response usage object."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return 0, 0, 0

    def _g(name: str) -> int:
        if isinstance(usage, dict):
            return int(usage.get(name, 0) or 0)
        return int(getattr(usage, name, 0) or 0)

    return _g("prompt_tokens"), _g("completion_tokens"), _g("total_tokens")


class budget_guard:
    """Measure and cap a request's cost + latency. Use as a context manager (Module 4 video 11)."""

    def __init__(self, config: BudgetConfig | None = None):
        self.config = config or BudgetConfig()
        self._report = BudgetReport()
        self._start = 0.0

    def __enter__(self) -> "budget_guard":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._report.latency_s = time.perf_counter() - self._start
        return False

    def _elapsed(self) -> float:
        return time.perf_counter() - self._start if self._start else 0.0

    def record_call(self, response) -> None:
        """Account one model call: add its LiteLLM cost + token usage to the running totals."""
        self._report.calls += 1
        self._report.cost_usd += _cost_from_response(response)
        p, c, t = _usage_from_response(response)
        self._report.prompt_tokens += p
        self._report.completion_tokens += c
        self._report.total_tokens += t

    def over_budget(self) -> tuple[bool, str]:
        """Return (True, reason) if any cap is reached, so the caller stops BEFORE the next call.

        Checks call count, accumulated cost, and elapsed latency against the configured caps.
        """
        cfg = self.config
        if cfg.max_calls is not None and self._report.calls >= cfg.max_calls:
            return True, f"max_calls={cfg.max_calls} reached"
        if cfg.max_cost_usd is not None and self._report.cost_usd >= cfg.max_cost_usd:
            return True, f"max_cost_usd={cfg.max_cost_usd} reached"
        if cfg.max_latency_s is not None and self._elapsed() >= cfg.max_latency_s:
            return True, f"max_latency_s={cfg.max_latency_s} reached"
        return False, ""

    def cap(self, reason: str) -> None:
        """Mark the request as capped/halted with a reason (recorded in the report)."""
        self._report.capped = True
        self._report.cap_reason = reason

    def report(self) -> BudgetReport:
        """Return the accumulated cost/tokens/latency/calls report (for the trace or a UI panel)."""
        if self._report.latency_s == 0.0:
            self._report.latency_s = self._elapsed()
        return self._report
