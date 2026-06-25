# Module 4 Video 10: One End to End Trace, Observability - Build Plan

sub_folders: [app, notebooks, slides]
slug: end-to-end-trace

## Context

At the start of this video MedAssist is ONE integrated, guarded agent. Module 4 has folded the
scattered Module 2-3 parts into a single brain reached through one entry point. By video 9 the app
has: `agent/medassist.py` with `build_medassist(tools=None, specialists=None)` (wires the full tool
set onto `agent/graph.py` `build_agent` with `agent/system_prompt.py` `SYSTEM_PROMPT`),
`default_tools()`, `remote_retrieve(query)`, and `run_medassist(user_message) -> str` ALREADY
wrapped with guardrails: it calls `policy.check_input(user_message)` before the agent and
`policy.check_output(answer)` after, refusing on either, so every path is screened. It also has the
local/remote/web router `agent/routing.py` `route_source()`, the grounding policy
`agent/policy.py` `grounding_policy()`, the PII-safe memory `memory/pii_filter.py`
`safe_to_remember()`, and the leftover Module 2 tracer `observability/trace.py`: a `trace` class that
works as a context manager OR a decorator, a flat module list `_TRACES`, `reset_traces()`, and
`get_traces()`. The Gradio chat window from Module 1 is still the live front end.

The felt problem: that Module 2 tracer records a FLAT LIST of spans, one per step, with no idea which
step happened inside which. Back in Module 2 there was one simple flow, so a flat list was fine. Now
a single question fires the input guardrail, then routing, then the model/agent call (which itself
reaches local RAG, remote RAG, web search, utilities, optional specialists), then the output
guardrail. `get_traces()` hands back a flat pile of those spans with no parentage and no request
boundary: you cannot tell what fired inside what, in what order, or that they all belonged to ONE
request. When a request goes wrong (a slow turn, a tool that should not have fired), a flat list of
unrelated spans cannot tell the story. The learner should FEEL that the tracer that was enough for
one call is useless for an integrated agent.

The key insight the learner leaves with: a trace is a TREE, not a list. Open ONE root span for the
whole request (`request_trace("request")`), and let every span opened while it is still open nest
under it as a child. A tiny context stack (`_STACK`) does this: when a span opens it appends itself
to the children of whatever span is on top of the stack, then pushes itself; when it closes it pops.
The result is one tree per request that reads as one story: what fired, in order, with latency, all
under one root. This is exactly the standard distributed-tracing model (a trace is a tree of spans
with a root) and the same shape Langfuse uses, which Module 6.5 swaps in later.

**Coordination with Video 9**: `before/app/` of this video is byte-for-byte equal to video 9's
`after/app/` (the integrated agent whose `run_medassist` already wraps `policy.check_input` /
`policy.check_output` on every path; `observability/trace.py` is still the Module 2 flat-list
tracer). This video does NOT touch the guardrails; it upgrades the tracer and wraps the existing
`run_medassist` body in one end to end trace. So `app_artifact_in` of video 10 equals
`app_artifact_out` of video 9.

**Coordination with Video 11**: this video hands forward a `run_medassist` that produces one trace
tree per request via `get_trace_tree()`, with each child span carrying an `info` dict. Video 11
(cost-latency-budget) then makes `agent/budget.py` `budget_guard()` measure per-request cost and
latency and cap calls; the trace built here is where that cost and latency surface (the span `info`
dict and `latency_s` are the natural home for the LiteLLM `response_cost` + `usage` v11 reads). This
video records the trace; v11 reads cost and latency off it and enforces a budget.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM inside the agent. In this
  video the model barely matters: the tracing is provider-agnostic plumbing around the call. The
  isolated demo uses no model at all; the app-build references the real agent but the teaching point
  is the trace tree, not the call.
- **Library choices**: NO new library. `observability/trace.py` is pure Python standard library:
  `dataclasses` (`dataclass`, `field`), `functools` (`wraps` for the decorator form), and `time`
  (`perf_counter` for latency). Step 2 web-validation: `time.perf_counter()` is the highest-resolution
  monotonic stopwatch for elapsed time, unaffected by system-clock changes (PEP 418); a dataclass
  with a mutable default (the `children` list, the `info` dict) MUST use `field(default_factory=...)`,
  which is exactly what `Span` does. The existing agent stack (`litellm` >= 1.83.0, `langgraph` with
  `langgraph-prebuilt`, `openai`) is installed only so the app-build cell can run.
- **Dataset / source choices**: none needed this video (tracing acts on the request flow, not the
  corpus). The MedQA corpus stays referenced from repo-root `assets/medical_textbooks/`, never
  copied.
- **App artifact**: carried IN = `agent/medassist.py` `run_medassist(user_message)` (guardrailed:
  `check_input` before, `check_output` after) and `observability/trace.py` (`trace`, `_TRACES`,
  `reset_traces`, `get_traces`); produced OUT = `observability/trace.py` extended with `Span.children`,
  the `_STACK` context stack, `_ROOTS`, `request_trace("request", **info)`, and `get_trace_tree()`,
  PLUS `run_medassist` rewritten so the whole turn runs inside `trace.request_trace("request",
  question=user_message[:80])` with nested child spans `trace.trace("guardrail_input")`,
  `trace.trace("routing")`, `trace.trace("model_call", source=source)`, `trace.trace("guardrail_output")`,
  starting with `trace.reset_traces()`, PLUS `tests/unit/test_end_to_end_trace.py`.
- **Diagram index**:
  - Concept A (flat span list vs one trace tree): `flat-list-vs-trace-tree.mmd`
    - Diagram slug: `flat-list-vs-trace-tree.mmd`
    - Diagram path: `plans/module4/video_10/diagrams/flat-list-vs-trace-tree.mmd`
    - Description: a side-by-side. LEFT panel "Module 2 tracer: a flat list (get_traces)" shows a
      plain vertical bullet list of spans with no nesting: `guardrail_input`, `routing`, `model_call`,
      `web_search`, `retrieve_local`, `guardrail_output`, each with a small latency tag, and three
      red question marks beside the list reading "which fired inside which?", "what order, really?",
      "are these even one request?". RIGHT panel "Module 4 tracer: one trace tree (get_trace_tree)"
      shows the SAME spans drawn as an indented tree under a single root box `request (0.91s)`, with
      `guardrail_input (0.00s)`, `routing (0.01s)`, then `model_call (0.88s)` as a parent whose
      children are `web_search (0.40s)` and `retrieve_local (0.12s)`, then `guardrail_output (0.00s)`.
      A caption under the right panel reads "one root, children nested, latency per span: one story".
      Teaching point: same spans, but the tree shows parentage, order, and request boundary that the
      flat list throws away.
  - Concept B (the context stack: children nest under the open span): `context-stack-nesting.mmd`
    - Diagram slug: `context-stack-nesting.mmd`
    - Diagram path: `plans/module4/video_10/diagrams/context-stack-nesting.mmd`
    - Description: a two-part diagram of the mechanism. TOP is a stack timeline showing `_STACK`
      across the life of one request: step 1 `request_trace` opens -> push, `_STACK = [request]`;
      step 2 `model_call` opens -> it appends itself to `request.children` then push, `_STACK =
      [request, model_call]`; step 3 `web_search` opens inside model_call -> appends to
      `model_call.children`, push, `_STACK = [request, model_call, web_search]`; step 4 `web_search`
      closes -> record latency, pop; step 5 `model_call` closes -> pop; step 6 `request` closes ->
      pop, `_STACK = []`. Each "open" box notes "nest under _STACK[-1], else new root in _ROOTS";
      each "close" box notes "set latency_s = perf_counter() - start, then pop (always, even on
      exception)". BOTTOM shows the resulting tree those pushes/pops built, rendered as a small
      waterfall: a `request` bar with `model_call` nested under it and `web_search` nested under
      that, each bar sized by latency. A side note reads "reset_traces() at the start of each request
      so one request = one tree". Teaching point: the stack is what turns a sequence of with-blocks
      into a parent/child tree.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` with `build_medassist(tools=None, specialists=None)`,
  `default_tools()`, `remote_retrieve(query)`, and `run_medassist(user_message) -> str` in its
  GUARDRAILED form: it calls `policy.check_input(user_message)` before building/invoking the agent
  (returning the refusal message if blocked) and `policy.check_output(answer)` after (returning the
  refusal message if blocked), otherwise returns the answer. There is NO trace wrapping yet.
- `medassist/observability/trace.py` in its Module 2 form: a `trace` class usable as a context
  manager or decorator that records one `Span(name, latency_s, info)` into a FLAT module list
  `_TRACES`; `reset_traces()` clears it; `get_traces()` returns it. The `Span` dataclass has NO
  `children` field; there is no `_STACK`, no `_ROOTS`, no `request_trace`, no `get_trace_tree`.
- `medassist/agent/routing.py` `route_source`, `agent/policy.py` `grounding_policy`,
  `guardrails/policy.py` `check_input` / `check_output` / `Verdict`, `memory/pii_filter.py`
  `safe_to_remember`, `tools/agent_tools.py`, the Gradio `app.py` `respond` that drives
  `run_medassist`, and the rest of the integrated Module 4 app.
- No `tests/unit/test_end_to_end_trace.py` yet.

What `after/app/` must add this video (the delta over `before/app/`):
- Extend `medassist/observability/trace.py` (the SAME file, not a new module):
  - Add `children: list["Span"] = field(default_factory=list)` to the `Span` dataclass so a span can
    hold the spans that fired inside it.
  - Add two module lists: `_ROOTS` (top-level spans, the trace trees) and `_STACK` (the currently
    open spans). `reset_traces()` now also clears `_ROOTS` and `_STACK`.
  - In `trace.__enter__`: create the `Span`, then if `_STACK` is non-empty append it to
    `_STACK[-1].children` (nest under the open span) else append it to `_ROOTS` (it is a root), then
    push it onto `_STACK`.
  - In `trace.__exit__`: set `latency_s = perf_counter() - start`, append to `_TRACES` (the flat list
    still works for old callers), and pop the span off `_STACK` (always, so the stack stays correct
    even if the body raised; `__exit__` returns `False` so the exception is not suppressed).
  - Add `get_trace_tree() -> list[Span]` returning `_ROOTS` (the end to end trees).
  - Add `request_trace(name="request", **info) -> trace` as the thin wrapper that opens the single
    root span for one request.
- Rewrite `run_medassist(user_message) -> str` in `agent/medassist.py` so the EXISTING guardrailed
  body runs inside one end to end trace, referencing the prior artifacts by exact name:
  - call `trace.reset_traces()` first (one request = one fresh trace),
  - open `with trace.request_trace("request", question=user_message[:80]):` around the whole turn,
  - wrap `policy.check_input(...)` in `with trace.trace("guardrail_input"):`,
  - wrap `routing.route_source(...)` in `with trace.trace("routing"):`,
  - wrap `agent.invoke(...)` in `with trace.trace("model_call", source=source):`,
  - wrap `policy.check_output(...)` in `with trace.trace("guardrail_output"):`,
  - keep the same refusal/return behavior; a refused-on-input turn still produces one trace (the
    `guardrail_input` child fired, `model_call` never opened).
- Add `tests/unit/test_end_to_end_trace.py`: (V10.1) spans opened inside a request span nest as
  children of one root; (V10.2) one normal turn (agent mocked) yields exactly one root with child
  spans `guardrail_input`, `routing`, `model_call`, `guardrail_output`; a refused turn still yields
  one root with `guardrail_input` present and `model_call` absent.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept:
- Slide 1: Title - "One End to End Trace: see the whole request, not the pieces". Recap that
  MedAssist is now one integrated, guarded agent: a single question fires input guardrail, routing,
  the model/agent call (and its tools), and the output guardrail.
- Slide 2 (Concept A problem): "The flat list breaks down". The Module 2 tracer records one span per
  step into a flat list (`get_traces`). For one simple call that was fine; for an integrated agent it
  cannot say which step fired inside which, in what order, or that they were one request.
- Slide 3 (Concept A concept): "A trace is a tree, not a list". The same spans drawn as one tree
  under a single `request` root, with latency per span. Show diagram `flat-list-vs-trace-tree.mmd`.
  A trace is the standard model: a tree of spans with a root.
- Slide 4 (Concept B concept): "How nesting happens: the context stack". Each span, while open,
  parents the spans opened inside it; a tiny stack (`_STACK`) appends each new span to the children
  of whatever is on top, then pushes; on close it pops. `request_trace` opens the one root;
  `reset_traces()` starts a fresh tree per request. Show diagram `context-stack-nesting.mmd`.
- Slide 5 (bridge): "What a trace answers, and what is next". One trace reads as one story: what
  fired, in order, with latency. Next (video 11) we read cost and latency off the same trace and set
  a budget so the integrated agent stays affordable and responsive. Note the production on-ramp: this
  hand-rolled tracer is the same shape as Langfuse, which Module 6.5 swaps in.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_10/before/notebooks/end_to_end_trace.ipynb`
- **After notebook (solved)**:    `module_4/video_10/after/notebooks/end_to_end_trace.ipynb`
- **Before app (full copy)**:     `module_4/video_10/before/app/`  (== video 9 after/app)
- **After app (full copy)**:      `module_4/video_10/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_10/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Concept A - flat list vs one trace tree | 12 min | Problem + Diagram + isolated `# None` + app-build `# None` |
| Section 2: Concept B - the context stack nests children | 14 min | Problem + Diagram + isolated `# None` + app-build `# None` |
| Section 3: Run a turn, read the trace tree, wrap-up | 3 min | Live app code + bridge to v11 |
| **Total** | **~32 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# One End to End Trace: see the whole request 🔭

MedAssist is now one integrated, guarded agent. A single question fires the input guardrail, then
routing, then the model/agent call (which can reach local RAG, remote RAG, web search, utilities, and
optional specialists), then the output guardrail. In Module 2 we added a small tracer that recorded
one span per step into a flat list. That was enough for a single call. It is NOT enough now: a flat
list cannot tell us which step fired inside which, in what order, or that they all belonged to ONE
request.

In this video we turn that flat list into one trace TREE per request, so a run reads as one story.

Learning objectives:
- Feel why a flat list of spans cannot describe an integrated request.
- Learn the trace tree: one root span per request, child spans nested under it.
- See how a tiny context stack nests each span under whichever span is currently open.
- Wrap MedAssist's run_medassist in one end to end trace and read the tree back.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab)

The tracer itself needs nothing but the Python standard library. We install the existing MedAssist
agent stack only so the app-build cell can actually run a turn. If Colab prompts you to restart the
runtime after the install, do it and re-run from here.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable. Installs the existing agent stack so the app-build cell can run a turn.
# The tracer adds NO new dependency: it is pure standard library (dataclasses, functools, time).
!pip install -q "litellm>=1.83.0" "langgraph>=0.3" "langgraph-prebuilt" "openai>=1.40" "langchain-openai>=0.2"
# Colab note: if a dependency upgrade prompts "Restart runtime", restart then re-run from this cell.
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
# Setup cell - fully runnable. Standard-library tracing pieces + the LLM key for the app-build cell.
import time
import functools
from dataclasses import dataclass, field
import getpass, os

# OpenAI key for the integrated agent (the tracing concept itself needs no key).
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

# LiteLLM is the swappable client the agent uses under the hood (Module 2 on).
import litellm
print("ready; litellm", litellm.__version__)
```

## Cell 4 - Markdown: Concept A - the flat list breaks down (Beat 1 Problem)

```markdown
## Section 1: A flat list of spans cannot describe one request (the problem)

Our Module 2 tracer recorded each step as a Span(name, latency_s, info) and appended it to one flat
module list. get_traces() returns that list. For a single OpenAI call, a flat list was a perfectly
good record. But the integrated agent fires many steps per question, and some happen INSIDE others
(web_search and retrieve_local happen inside the model/agent call). A flat list throws that structure
away: it cannot answer "what fired inside what", "in what real order", or even "were these one
request".

<!-- on camera: read out a flat list of span names and ask the audience to tell me which fired inside
the model call. They cannot. That is the felt pain. -->
```

## Cell 5 - Code: the flat-list pain, runnable (Beat 1 optional naive code)

```python
# Runnable naive illustration (NOT a teaching cell) - a flat list of spans with no parentage.
flat_spans = [
    {"name": "guardrail_input", "latency_s": 0.00},
    {"name": "routing",         "latency_s": 0.01},
    {"name": "model_call",      "latency_s": 0.88},
    {"name": "web_search",      "latency_s": 0.40},
    {"name": "retrieve_local",  "latency_s": 0.12},
    {"name": "guardrail_output","latency_s": 0.00},
]
for s in flat_spans:
    print(f"{s['name']:18} {s['latency_s']:.2f}s")
print("\nQuestion: did web_search fire INSIDE model_call, or after it? The flat list cannot say.")
```

## Cell 6 - Markdown: Concept A - diagram (Beat 2)

```markdown
<!-- DIAGRAM: flat-list-vs-trace-tree -->

The diagram puts the flat list next to the same spans drawn as one tree under a single request root,
so you can see exactly what structure the list was throwing away.

[View diagram](diagrams/flat-list-vs-trace-tree.mmd)
```

## Cell 7 - Markdown: Concept A - isolated demo lead-in (Beat 3)

```markdown
### Isolated demo: a Span that can hold children

Before we touch MedAssist, let's give a span the one thing the flat list lacked: a place to keep the
spans that fired inside it. A dataclass field for children, with a default_factory so each Span gets
its own fresh list.

<!-- on camera: explain why a plain "children = []" default is a dataclass error and why
field(default_factory=list) is required - each instance must get its own list. -->
```

## Cell 8 - Code: Concept A isolated demo (Beat 3, bare # None)

```python
# Isolated demo - NOT the app. Define a Span that carries its own children list.
# Build a tiny tree by hand (a root with two children) and print it, to feel the shape.
# None
```
After-notebook fill (instructor reference): define a local dataclass
`@dataclass\nclass DemoSpan:\n    name: str\n    latency_s: float = 0.0\n    children: list = field(default_factory=list)`,
build `root = DemoSpan("request", 0.91)`, append `DemoSpan("model_call", 0.88)` and
`DemoSpan("guardrail_output", 0.0)` to `root.children`, then a small recursive
`def show(span, depth=0): print("  "*depth + f"{span.name} ({span.latency_s:.2f}s)"); [show(c, depth+1) for c in span.children]`
and call `show(root)`. Teaching point: a span that holds children is all a tree needs.

## Cell 9 - Markdown: Concept A - app-build lead-in (Beat 4)

```markdown
### Add children to MedAssist's real Span

Now we make the SAME change in the app. MedAssist's tracer lives in observability/trace.py with a
Span dataclass and a flat _TRACES list. We add a children field to the real Span (and the lists the
tree will use), without breaking get_traces() for the old callers.

<!-- on camera: open observability/trace.py, show the Module 2 Span and _TRACES, and add the children
field plus the _ROOTS and _STACK module lists that the tree will use. -->
```

## Cell 10 - Code: Concept A app-build (Beat 4, bare # None)

```python
# App build - extend MedAssist's real tracer (observability/trace.py).
# Add Span.children (a default_factory list), and the module lists _ROOTS (trace trees) and _STACK
# (currently-open spans). Make reset_traces() also clear _ROOTS and _STACK.
# None
```
After-notebook fill (instructor reference): in `medassist/observability/trace.py` add
`children: list["Span"] = field(default_factory=list)` to `Span`; add module-level
`_ROOTS: list["Span"] = []` and `_STACK: list["Span"] = []`; update
`def reset_traces(): _TRACES.clear(); _ROOTS.clear(); _STACK.clear()`. References the existing
`Span`, `_TRACES`, and `reset_traces` by exact name. No behavior change yet; this is the data shape
the stack will fill in Concept B.

## Cell 11 - Markdown: Concept B - how nesting happens (Beat 1 Problem)

```markdown
## Section 2: The context stack nests children under the open span (the mechanism)

A children field is useless unless something fills it. We need each span, while it is open, to become
the parent of any span opened inside it. The trick is a tiny stack of currently-open spans. When a
span opens, it appends itself to the children of whatever span is on top of the stack (or becomes a
new root if the stack is empty), then pushes itself. When it closes, it records its latency and pops.
request_trace opens the one root span for the whole request.

<!-- on camera: stress that the span must pop on close even if the body raised, or the tree gets
corrupted - this is why the pop lives in __exit__, which always runs. -->
```

## Cell 12 - Markdown: Concept B - diagram (Beat 2)

```markdown
<!-- DIAGRAM: context-stack-nesting -->

The diagram walks the _STACK push/pop across one request and shows the parent/child tree (as a small
waterfall) those pushes and pops build.

[View diagram](diagrams/context-stack-nesting.mmd)
```

## Cell 13 - Markdown: Concept B - isolated demo lead-in (Beat 3)

```markdown
### Isolated demo: nest spans with a stack

Standalone again - no app. We make a stack and a span helper, open a root and two nested children
inside with-blocks, and print the tree. This is the whole mechanism in a dozen lines.

<!-- on camera: open one with-block inside another and show how the stack makes the inner span a
child of the outer one automatically. -->
```

## Cell 14 - Code: Concept B isolated demo (Beat 3, bare # None)

```python
# Isolated demo - NOT the app. A minimal stack-based tracer:
# a list "roots", a list "stack", and a context-manager "span(name)" that on enter nests under
# stack[-1] (else roots) and pushes, on exit records latency with time.perf_counter() and pops.
# Then: with span("request"): with span("model_call"): with span("web_search"): pass
# and print the resulting tree recursively.
# None
```
After-notebook fill (instructor reference): define `roots=[]; stack=[]`; a
`@contextmanager def span(name):` (or a small class) that creates a `DemoSpan(name)`, appends to
`stack[-1].children` if `stack` else `roots`, pushes, yields, then in a `finally` sets
`latency_s = time.perf_counter() - start` and pops; nest `with span("request"): with span("model_call"): with span("web_search"): pass`;
reuse the recursive `show()` printer on `roots[0]`. Teaching point: the stack is the entire trick;
the finally/pop guarantees the stack stays correct even on an exception.

## Cell 15 - Markdown: Concept B - app-build lead-in (Beat 4)

```markdown
### Wire the stack into MedAssist's tracer, then wrap run_medassist

Two app changes. First, in observability/trace.py, make the real trace context manager nest on
__enter__ and pop on __exit__, add get_trace_tree(), and add request_trace. Second, in
agent/medassist.py, wrap the existing guardrailed run_medassist body in one request_trace with named
child spans, so one request produces one tree.

<!-- on camera: show that run_medassist already has check_input / route_source / agent.invoke /
check_output from video 9 - we are only WRAPPING each in a trace span, not changing the logic. -->
```

## Cell 16 - Code: Concept B app-build, the tracer (Beat 4, bare # None)

```python
# App build - finish MedAssist's tracer in observability/trace.py.
# trace.__enter__: create the Span, nest under _STACK[-1].children if _STACK else append to _ROOTS,
#   then push onto _STACK. trace.__exit__: set latency_s = perf_counter() - start, append to _TRACES,
#   pop _STACK (always), return False. Add get_trace_tree() -> _ROOTS and request_trace(name="request").
# None
```
After-notebook fill (instructor reference): in `trace.__enter__` after creating `self._span`, do
`if _STACK: _STACK[-1].children.append(self._span)` `else: _ROOTS.append(self._span)` then
`_STACK.append(self._span)`; in `trace.__exit__` keep `latency_s` + `_TRACES.append`, then
`if _STACK and _STACK[-1] is self._span: _STACK.pop()`, `return False`; add
`def get_trace_tree(): return list(_ROOTS)` and `def request_trace(name="request", **info): return trace(name, **info)`.
References `trace`, `_STACK`, `_ROOTS`, `_TRACES`, `Span` by exact name.

## Cell 17 - Code: Concept B app-build, wrap run_medassist (Beat 4, bare # None)

```python
# App build - wrap the existing guardrailed run_medassist (agent/medassist.py) in one trace.
# reset_traces() first; with trace.request_trace("request", question=user_message[:80]): wrap
# check_input in trace.trace("guardrail_input"), route_source in trace.trace("routing"),
# agent.invoke in trace.trace("model_call", source=source), check_output in trace.trace("guardrail_output").
# Keep the same refusal/return behavior.
# None
```
After-notebook fill (instructor reference): the exact built body -
`trace.reset_traces()`; `with trace.request_trace("request", question=user_message[:80]):` then
`with trace.trace("guardrail_input"): verdict_in = policy.check_input(user_message)` (return
`verdict_in.message` if not allowed); `with trace.trace("routing"): source = routing.route_source(user_message)`;
`agent = build_medassist()`; `with trace.trace("model_call", source=source): result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})`;
`answer = result["messages"][-1].content`; `with trace.trace("guardrail_output"): verdict_out = policy.check_output(answer)`
(return `verdict_out.message` if not allowed) else `return answer`. References `run_medassist`,
`policy.check_input`, `policy.check_output`, `routing.route_source`, `build_medassist`,
`trace.request_trace`, `trace.trace`, `trace.reset_traces` by exact name.

## Cell 18 - Markdown: Run one turn, read the trace tree

```markdown
## Section 3: One turn, one tree

Run a normal question and a refused one, then read get_trace_tree() and print it. The normal turn
should be one root with guardrail_input, routing, model_call, guardrail_output as children; the
refused turn should be one root whose only child is guardrail_input (the model never ran).
```

## Cell 19 - Code: run and print the tree (bare # None)

```python
# Call run_medassist on "What is a fever?" and on a refused "Diagnose me, what do I have?".
# After each, read trace.get_trace_tree() and print the root and its children with latencies,
# using a small recursive printer. Confirm: normal turn has model_call; refused turn does not.
# None
```
After-notebook fill (instructor reference): import `run_medassist` and `trace`, call
`run_medassist("What is a fever?")`, then `roots = trace.get_trace_tree()`, assert `len(roots)==1`,
recursively print `roots[0]`; repeat with `"Diagnose me, what do I have?"` and show `model_call`
absent. Reuse the recursive `show()` printer. This is the live proof of V10.2.

## Cell 20 - Markdown: Take-homes and bridge to Video 11

```markdown
## Take-homes (production tracing) and what is next

- One trace per request: call reset_traces() at the start of each turn so requests do not bleed into
  each other; each request gets its own root span.
- Always close a span: the pop lives in __exit__ (try/finally semantics), so an exception inside the
  request still leaves the stack and tree correct. An unclosed span means an orphaned, broken tree.
- Standard span attributes: production tracers tag spans with conventional fields (OpenTelemetry's
  GenAI semantic conventions use gen_ai.* attributes: model, token counts, finish reason). Our info
  dict is the same idea in miniature.
- A trace should answer "what did it cost": capturing cost, tokens, and latency per span is the
  recognized pattern - which is exactly what Video 11 does on this trace (budget_guard reads LiteLLM
  response_cost and usage and sets a budget).
- Privacy: span attributes can leak sensitive text. We only store the first 80 characters of the
  question; a real medical deployment should REDACT, not just truncate, before storing a span (a
  HIPAA concern for MedAssist).
- Concurrency: our module-global _STACK is single-thread only. Production tracers use contextvars so
  concurrent or async requests do not interleave. That, plus a UI and cost dashboards, is what
  Langfuse gives us - the self-hostable tracer Module 6.5 swaps in for this hand-rolled one.

Next (Video 11): read cost and latency off this trace and set a budget so the integrated agent stays
affordable and responsive.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`Span.children`, `_STACK`, `_ROOTS`, `request_trace`, `get_trace_tree`, `reset_traces`,
      `run_medassist`, `policy.check_input`, `policy.check_output`, `routing.route_source`,
      `build_medassist`)
- [ ] Colab setup: install + imports + getpass + litellm, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem Cell 4 + runnable naive Cell 5; diagram Cell 6; isolated
      `# None` Cell 8; app-build `# None` Cell 10)
- [ ] Concept B has all 4 beats (problem Cell 11; diagram Cell 12; isolated `# None` Cell 14;
      app-build `# None` Cells 16, 17)
- [ ] Every concept has a diagram placeholder (`flat-list-vs-trace-tree`, `context-stack-nesting`)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16, 17, 19); setup + naive cells
      are runnable
- [ ] Beat 3 is an isolated demo (Cells 8, 14 do NOT import the app); Beat 4 advances MedAssist
      (Cells 10, 16, 17 edit observability/trace.py and agent/medassist.py)
- [ ] Beat 4 references the prior app artifact by exact name (`run_medassist`, `trace`, `Span`,
      `_TRACES`, `reset_traces`, `policy.check_input`, `policy.check_output`, `routing.route_source`,
      `build_medassist`)
- [ ] app_artifact_in (video 9 guardrailed `run_medassist` + Module 2 flat tracer) /
      app_artifact_out (tree tracer + traced `run_medassist` + test) stated
- [ ] before/app of video 10 == after/app of video 9 (byte-for-byte) recorded in the plan
- [ ] Slides outline present (5 slide groups, before side only)
- [ ] No dataset needed; corpus stays referenced from assets/ (recorded)
- [ ] All library versions web-verified current stable (litellm >= 1.83.0; langgraph-prebuilt live;
      perf_counter PEP 418; dataclass default_factory)
- [ ] Recording timing reasonable for one video (~32 min)
- [ ] Bridges to Video 11 (cost-latency-budget reads cost/latency off this trace) in wrap-up (Cell 20)

# RESEARCH VALIDATED (June 2026)

1. https://uptrace.dev/blog/distributed-tracing-tools - a trace is "a tree of spans": a root span
   starts the trace, with child spans following. Confirms the trace-tree model the video teaches over
   a flat list.
2. https://futureagi.com - multi-agent tracing uses a span hierarchy with one trace per request;
   confirms one-trace-per-integrated-request is the canonical agent-observability shape.
3. https://dev.to (I Built a Distributed Tracing System from Scratch in Python) - inside a single
   process, linking spans is done by storing the CURRENT span in a contextvar/stack and checking it
   when creating a new span; validates the `_STACK` nest-under-the-open-span mechanism.
4. https://peps.python.org/pep-0418/ - `time.perf_counter()` is the highest-resolution monotonic
   performance counter for measuring elapsed time, unaffected by system-clock changes; validates
   `latency_s = perf_counter() - start`.
5. https://docs.astral.sh/ruff/rules/mutable-class-default/ (RUF008) + Python dataclasses docs -
   mutable default values share state across instances; a list/dict default in a dataclass MUST use
   `field(default_factory=...)`; validates `Span.children`/`Span.info` using default_factory.
6. https://laminar.sh / https://oneuptime.com - an unclosed span never appears / leaks; always close
   spans with a context manager or try/finally; validates the pop-on-`__exit__` guarantee.
7. https://opentelemetry.io/docs/concepts/signals/traces/ - traces give the big picture of one
   request; a new trace per request keeps request boundaries separate; validates `reset_traces()` at
   the start of each turn.
8. https://www.braintrust.dev / https://www.confident-ai.com - agent observability records every
   tool call, retrieval, memory read/write, and model response in the execution sequence so failures
   are debuggable; validates the felt pain that a flat list cannot tell the integrated-request story.
9. https://www.groundcover.com / https://www.dash0.com / https://www.elastic.co - the canonical trace
   visualization is a tree + waterfall/Gantt with span durations on a timeline; validates the diagram
   rendering the tree as a latency waterfall and the V10.3 "reads as one story with cost" check.
10. https://opentelemetry.io/docs/specs/semconv/gen-ai/ + https://uptrace.dev - OpenTelemetry GenAI
    semantic conventions define `gen_ai.*` span attributes (model, token counts, finish reason) and
    agent attributes; validates the take-home that the `info` dict mirrors standard span attributes.
11. https://langfuse.com/docs/model-usage-and-cost - Langfuse tracks token usage, cost, and latency
    per observation/span; validates the bridge to Video 11 (read cost/latency off the trace) and the
    Module 6.5 Langfuse on-ramp.
12. https://pyimagesearch.com (Manual Tracing with self-hosted Langfuse) + https://particula.tech -
    Langfuse is open-source and self-hostable; validates Langfuse as the HIPAA-fit production
    successor to this hand-rolled tracer (Module 6.5).
13. https://docs.litellm.ai (security update v1.83.0) - litellm clean stable is >= 1.83.0 (1.82.7 /
    1.82.8 were compromised March 2026); validates the pinned install line.
