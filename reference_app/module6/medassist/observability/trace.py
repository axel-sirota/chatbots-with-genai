"""medassist.observability.trace - lightweight tracing hooks.

Module 2 video 11: to see inside the agent we record one span per step (model call, tool call) with
its name, latency, and any token/cost info. `trace` works as both a context manager and a decorator.
Spans are collected in an in-memory list you can read after a run; this is the dependency-free version
that Module 6.5 later swaps for Langfuse.

Module 4 video 10 (end-to-end-trace): integration needs ONE trace that spans the WHOLE request, not a
flat list of unrelated steps. A Span now has children, and a context stack nests each span under the
one currently open. request_trace("request") opens a single root span; the components that fire during
the request (routing, retrieval, any specialist, memory, the model call) open child spans inside it,
so the run reads as one story (what fired, in order, with cost). get_trace_tree() returns the root
spans; the flat get_traces() still returns every recorded span for the older callers.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field

# All spans recorded this process, flat (every span, regardless of nesting). Cleared with
# reset_traces(); read with get_traces().
_TRACES: list["Span"] = []
# The root spans (top-level, no parent) recorded this process - the end-to-end trace trees.
_ROOTS: list["Span"] = []
# The stack of currently-open spans; a new span nests under the one on top (Module 4 video 10).
_STACK: list["Span"] = []


@dataclass
class Span:
    """One traced step, with any child steps that fired inside it (Module 4 video 10)."""

    name: str
    latency_s: float = 0.0
    info: dict = field(default_factory=dict)
    children: list["Span"] = field(default_factory=list)


def reset_traces() -> None:
    """Clear the recorded spans + trace trees + open stack (call at the start of a run)."""
    _TRACES.clear()
    _ROOTS.clear()
    _STACK.clear()


def get_traces() -> list[Span]:
    """Return every span recorded so far, flat (each component span, regardless of nesting)."""
    return list(_TRACES)


def get_trace_tree() -> list[Span]:
    """Return the root spans (the end-to-end trace trees); each carries its children."""
    return list(_ROOTS)


class trace:
    """Trace a step. Use as a context manager or a decorator.

    As a context manager:
        with trace("model_call", model="gpt-4o-mini"):
            ...
    As a decorator:
        @trace("web_search")
        def web_search(query): ...
    Records a Span with the step name, measured latency, and any keyword info passed. Module 4: the
    span nests under whichever span is currently open (the request span), so one request produces one
    trace tree.
    """

    def __init__(self, name: str, **info):
        self.name = name
        self.info = info
        self._start = 0.0
        self._span: Span | None = None

    def __enter__(self):
        self._start = time.perf_counter()
        self._span = Span(name=self.name, info=self.info)
        # Nest this span under the currently-open span, else it is a new root.
        if _STACK:
            _STACK[-1].children.append(self._span)
        else:
            _ROOTS.append(self._span)
        _STACK.append(self._span)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._span.latency_s = time.perf_counter() - self._start
        _TRACES.append(self._span)
        if _STACK and _STACK[-1] is self._span:
            _STACK.pop()
        return False  # do not suppress exceptions

    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with trace(self.name, **self.info):
                return fn(*args, **kwargs)
        return wrapper


def request_trace(name: str = "request", **info) -> "trace":
    """Open the single end-to-end span for one request (Module 4 video 10).

    Use as a context manager around a whole turn: with request_trace(): ... . Every span opened inside
    (routing, retrieval, specialist, memory, model) nests under it, so the request is one trace tree.
    """
    return trace(name, **info)


def delegate_span(question: str = "", **info) -> "trace":
    """Open the chatbot's delegate-to-researcher span (Module 6 video 9: two-agent-observability).

    Module 6 has two agents, but a delegated request must still read as ONE story: the researcher's
    sub-steps (its web search, its remote retrieval, its synthesis) nest UNDER the chatbot's delegate
    call rather than scattering into a separate, disconnected trace. Use as a context manager around the
    delegate path:

        with delegate_span(question=q):
            with trace("researcher_web_search"): ...
            with trace("researcher_retrieve"): ...

    Because trace() already nests under whichever span is open, every researcher span opened inside this
    one becomes its child, so the cross-agent traffic is one trace tree spanning both agents (v9.1).
    """
    return trace("delegate_to_researcher", question=question[:80], **info)


def researcher_span(name: str, **info) -> "trace":
    """Open one researcher sub-step span (nests under the open delegate_span -> Module 6 video 9).

    A thin alias over trace() naming the span as a researcher step (e.g. researcher_span("web_search"))
    so a delegated turn's tree clearly shows the researcher's steps as children of the delegate call.
    """
    return trace(f"researcher.{name}", **info)


def find_span(root: "Span", name: str) -> "Span | None":
    """Depth-first search for the first span named `name` in a trace tree (test/inspection helper)."""
    if root.name == name:
        return root
    for child in root.children:
        found = find_span(child, name)
        if found is not None:
            return found
    return None
