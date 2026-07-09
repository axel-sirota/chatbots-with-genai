"""medassist.observability.trace - lightweight tracing hooks.

Video 11: to see inside the agent we record one span per step (model call, tool call) with its name,
latency, and any token/cost info. `trace` works as both a context manager and a decorator. Spans are
collected in an in-memory list you can read after a run; this is the dependency-free version that
Module 6.5 later swaps for Langfuse.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field

# All spans recorded this process. Cleared with reset_traces(); read with get_traces().
_TRACES: list["Span"] = []


@dataclass
class Span:
    """One traced step."""

    name: str
    latency_s: float = 0.0
    info: dict = field(default_factory=dict)


def reset_traces() -> None:
    """Clear the recorded spans (call at the start of a run)."""
    _TRACES.clear()


def get_traces() -> list[Span]:
    """Return the spans recorded so far."""
    return list(_TRACES)


class trace:
    """Trace a step. Use as a context manager or a decorator.

    As a context manager:
        with trace("model_call", model="gpt-4o-mini"):
            ...
    As a decorator:
        @trace("web_search")
        def web_search(query): ...
    Records a Span with the step name, measured latency, and any keyword info passed.
    """

    def __init__(self, name: str, **info):
        self.name = name
        self.info = info
        self._start = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        _TRACES.append(
            Span(name=self.name, latency_s=time.perf_counter() - self._start, info=self.info)
        )
        return False  # do not suppress exceptions

    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with trace(self.name, **self.info):
                return fn(*args, **kwargs)
        return wrapper
