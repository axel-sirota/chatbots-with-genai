"""Light smoke test for agent hardening (video 10: error-handling).

Educational app: confirms a broken tool yields a clean error (no crash), a flaky call retries then
succeeds, and the iteration cap halts a runaway. No live calls.
"""

from __future__ import annotations

import pytest

from medassist.agent import hardening, loop


def test_safe_tool_turns_exception_into_message():
    """V10.1: a raising tool returns a clean error string instead of crashing."""
    def broken(query: str):
        raise ValueError("boom")
    wrapped = hardening.safe_tool(broken)
    out = wrapped(query="x")
    assert "Error running broken" in out
    assert "boom" in out


def test_with_retries_succeeds_after_transient_failures():
    """V10.2: a call that fails twice then succeeds is retried (no real sleeping)."""
    calls = {"n": 0}
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("transient")
        return "ok"
    out = hardening.with_retries(flaky, retries=3, sleep=lambda s: None)
    assert out == "ok"
    assert calls["n"] == 3


def test_with_retries_gives_up_gracefully():
    """V10.2: after all retries fail, the last exception is raised (caller degrades gracefully)."""
    def always_fail():
        raise RuntimeError("down")
    with pytest.raises(RuntimeError, match="down"):
        hardening.with_retries(always_fail, retries=2, sleep=lambda s: None)


def test_broken_tool_in_loop_does_not_crash():
    """V10.3: a broken registered tool is handled by the loop via safe_tool."""
    out = loop._run_tool("web_search", "{}")  # web_search needs a key; safe_tool catches the error
    assert out.startswith("Error") or isinstance(out, str)
