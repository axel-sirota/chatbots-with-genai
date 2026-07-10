"""Test for the cost and latency budget (Module 4 video 11: cost-latency-budget).

Educational app: real proof is the bot staying responsive with cost/latency visible. These confirm
budget_guard reads cost + token usage from a LiteLLM-style response (response_cost in _hidden_params,
usage with prompt/completion/total tokens - not hand-derived), records latency, and caps a request
that exceeds the budget. LiteLLM is mocked via fake response objects; no live calls.
"""

from __future__ import annotations

from types import SimpleNamespace

from medassist.agent import budget


def _fake_response(cost: float, prompt: int, completion: int):
    """A LiteLLM-style response: response_cost in _hidden_params + a usage object."""
    return SimpleNamespace(
        _hidden_params={"response_cost": cost},
        usage=SimpleNamespace(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
        ),
    )


def test_normal_request_passes_with_cost_and_latency_recorded():
    """V11.2: a normal request is not capped; cost, tokens, latency, and call count are recorded."""
    guard = budget.budget_guard(budget.BudgetConfig(max_cost_usd=0.05, max_calls=5, max_latency_s=30.0))
    with guard:
        over, _ = guard.over_budget()
        assert over is False
        guard.record_call(_fake_response(0.002, 100, 40))
    report = guard.report()
    assert report.capped is False
    assert report.calls == 1
    assert abs(report.cost_usd - 0.002) < 1e-9
    assert report.prompt_tokens == 100
    assert report.completion_tokens == 40
    assert report.total_tokens == 140
    assert report.latency_s >= 0.0


def test_request_over_cost_budget_is_capped_gracefully():
    """V11.2: once accumulated cost reaches the cap, over_budget signals stop and cap() records it."""
    guard = budget.budget_guard(budget.BudgetConfig(max_cost_usd=0.003, max_calls=10, max_latency_s=30.0))
    with guard:
        guard.record_call(_fake_response(0.004, 100, 50))  # one pricey call exceeds the cap
        over, reason = guard.over_budget()
        assert over is True
        guard.cap(reason)
    report = guard.report()
    assert report.capped is True
    assert "max_cost_usd" in report.cap_reason


def test_request_over_call_cap_is_capped():
    """V11.2: reaching the max_calls cap halts before another call."""
    guard = budget.budget_guard(budget.BudgetConfig(max_cost_usd=10.0, max_calls=2, max_latency_s=30.0))
    with guard:
        guard.record_call(_fake_response(0.001, 10, 10))
        guard.record_call(_fake_response(0.001, 10, 10))
        over, reason = guard.over_budget()
    assert over is True
    assert "max_calls" in reason


def test_cost_fallback_to_completion_cost(monkeypatch):
    """V11.1: when response_cost is absent, cost falls back to litellm.completion_cost (mocked)."""
    import sys

    fake_litellm = SimpleNamespace(completion_cost=lambda completion_response=None: 0.007)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    resp = SimpleNamespace(_hidden_params={}, usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2))
    guard = budget.budget_guard()
    with guard:
        guard.record_call(resp)
    assert abs(guard.report().cost_usd - 0.007) < 1e-9
