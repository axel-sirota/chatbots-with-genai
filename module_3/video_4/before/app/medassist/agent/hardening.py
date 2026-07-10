"""medassist.agent.hardening - make the agent not break.

Video 10: real agents face broken tools, transient model errors, and runaway loops. This module adds
three guards the agent path uses:
  - safe_tool: wrap a tool so a raised exception becomes a clean error string, not a crash.
  - with_retries: retry a flaky call with exponential backoff, then give up gracefully.
  - the iteration cap already lives in loop.run_loop / the LangGraph recursion_limit.
"""

from __future__ import annotations

import time
from typing import Callable

DEFAULT_RETRIES = 3
DEFAULT_BASE_DELAY = 0.2


def safe_tool(fn: Callable) -> Callable:
    """Wrap a tool function so any exception is returned as a clean error string."""

    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - tools must never crash the agent
            return f"Error running {getattr(fn, '__name__', 'tool')}: {exc}"

    wrapper.__name__ = getattr(fn, "__name__", "tool")
    wrapper.__doc__ = fn.__doc__
    return wrapper


def with_retries(
    fn: Callable,
    retries: int = DEFAULT_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep: Callable[[float], None] = time.sleep,
):
    """Call fn(), retrying on exception with exponential backoff.

    After `retries` failed attempts it raises the last exception (the agent path turns that into a
    graceful "could not complete" rather than a crash). `sleep` is injectable so tests run fast.
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries - 1:
                sleep(base_delay * (2 ** attempt))
    raise last_exc  # type: ignore[misc]
