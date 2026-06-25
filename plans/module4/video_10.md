# Module 4 Video 10: One End to End Trace, Observability - Build Plan

sub_folders: [app, notebooks, slides]
slug: end-to-end-trace

## Context

At the start of this video MedAssist is the ONE integrated agent built across Module 4. Every turn
now flows through a single entry point, `medassist/agent/medassist.py` `run_medassist(user_message)`,
which: screens the message with `guardrails/policy.py` `check_input` (video 9), routes the question
with `agent/routing.py` `route_source` (video 7), builds the one agent with `build_medassist()` (which
wires the full tool set from `tools/agent_tools.py`, the one `agent/system_prompt.py` `SYSTEM_PROMPT`,
the grounding policy, and PII-safe memory), invokes it, then screens the reply with `check_output`
(video 9). Observability already exists as a flat list: `medassist/observability/trace.py` from Module
2 video 11 records one `Span` per step (name, latency, info) into a single module-level list, read with
`get_traces()` and cleared with `reset_traces()`; `trace` works as a context manager and a decorator.
The Gradio chat window from Module 1 is still the live front end.

The felt problem: a request now touches the input guardrail, routing, the agent/model call, and the
output guardrail (and inside the agent, retrieval, any specialist, and memory). But the trace is a
FLAT list. `get_traces()` hands back `[Span(guardrail_input), Span(routing), Span(model_call),
Span(guardrail_output)]` with no relationships: nothing says these four belong to the SAME turn, and
nothing says routing happened inside this request rather than a previous one. If two turns run, the
list is eight unrelated spans in a heap. You cannot read "what happened on this request, in order,
nested inside one root, with the cost." That is the difference between a pile of timers and an
observable system. As the practitioner literature puts it, for LLM apps you want one trace per
request (auth, guardrails, the model call, downstream writes) so the whole turn reads as one story,
and when an answer is wrong the root cause is often an intermediate step several hops back, which a
flat list of timers cannot show you.

The key insight the learner leaves with: an end-to-end trace is a TREE, not a list. You open one root
span for the whole request and every step that runs inside it nests underneath as a child. The
standard way to build that tree in plain Python is a stack of currently-open spans: when a span opens
it appends itself to whatever span is on top of the stack (as a child) and pushes itself; when it
closes it pops. The root span has no parent, so it becomes a top-level trace tree. This is exactly how
OpenTelemetry, Langfuse, and LangSmith model a trace: a parent span (invoke_agent / request) with
child spans for routing, retrieval, tools, memory, and the model call, each carrying its own latency
and cost. We add this to MedAssist's existing `trace.py` and wrap `run_medassist` in one
`request_trace`, so a turn becomes one readable tree.

**Coordination with Video 9**: `before/app/` of this video is byte-for-byte equal to video 9's
`after/app/` (the integrated agent whose `run_medassist` already wraps `check_input` / `check_output`
on every path, with the FLAT Module-2 `trace.py`). This video does not change guardrails, routing,
tools, the system prompt, or memory; it upgrades observability only. So `app_artifact_in` of video 10
equals `app_artifact_out` of video 9: `run_medassist` plus the flat `observability/trace.py`
(`Span`, `trace`, `reset_traces`, `get_traces`).

**Coordination with Video 11**: this video hands forward one end-to-end trace per request
(`get_trace_tree()` returns one root `Span` with `children`). Video 11 (cost-latency-budget) reads the
per-span latency this trace already records and adds the per-call cost/token accounting from LiteLLM,
then sets budgets and caps; the budget guard sits in the SAME nested-span flow this video establishes,
so a run's cost is a property of the trace tree, not a separate measurement. The nesting added here is
what lets video 11 talk about "end-to-end" cost and latency at all.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM inside the agent. This video
  does not make a model call in the concept notebook beyond a tiny mocked stand-in; tracing is a plain
  Python mechanic, so the isolated demos are deterministic and offline. On camera the integrated app
  uses the real model; the unit layer mocks `build_medassist` so there are no live calls.
- **Library choices**: no new dependency. The trace tree is built with the Python standard library
  only (`dataclasses` for `Span`, a module-level list as the open-span stack, `time.perf_counter` for
  latency, `functools.wraps` for the decorator form). LangGraph / LiteLLM / mem0 are already present
  and untouched. This is the dependency-free tracer Module 6.5 later swaps for Langfuse, so the
  parent/child shape we build here is deliberately the same shape Langfuse uses.
- **Dataset / source choices**: none new. The corpus stays referenced from repo-root
  `assets/medical_textbooks/` (gitignored); this video adds no data.
- **App artifact**: carried IN = `agent/medassist.py` `run_medassist` (guardrails on every path) +
  `observability/trace.py` flat tracer (`Span`, `trace`, `reset_traces`, `get_traces`); produced OUT =
  the nested `observability/trace.py` (`Span` gains `children`; a module-level open-span stack so
  `trace` nests under the currently-open span; new `request_trace(name)` to open the one root span;
  new `get_trace_tree()` returning the root spans) and `run_medassist` wrapped in `request_trace`
  with child spans for `guardrail_input`, `routing`, `model_call`, `guardrail_output`; plus
  `tests/unit/test_end_to_end_trace.py`.
- **Diagram index**:
  - Concept A (flat list vs one nested trace tree): `flat-list-vs-trace-tree.mmd`
    - Diagram slug: `flat-list-vs-trace-tree.mmd`
    - Diagram path: `plans/module4/video_10/diagrams/flat-list-vs-trace-tree.mmd`
    - Description: a side-by-side contrast diagram. LEFT, titled "Module 2: flat list", shows
      `get_traces()` returning a flat sequence of four disconnected boxes `Span(guardrail_input)`,
      `Span(routing)`, `Span(model_call)`, `Span(guardrail_output)` with no arrows between them and a
      caption "no relationships: which turn? what order? nested in what?". RIGHT, titled "Module 4:
      one trace tree", shows a single root box `Span(request)` with four child boxes nested under it
      via parent-to-child arrows in order: `guardrail_input` -> `routing` -> `model_call` ->
      `guardrail_output`, and notes that `model_call` itself can hold deeper children (retrieval,
      specialist, memory). A caption reads "get_trace_tree() returns the one root; it reads as one
      story, in order, with each span's latency". Teaching point: the same four steps, but a tree
      carries the relationships a list throws away.
  - Concept B (the open-span stack that builds the tree): `open-span-stack-nesting.mmd`
    - Diagram slug: `open-span-stack-nesting.mmd`
    - Diagram path: `plans/module4/video_10/diagrams/open-span-stack-nesting.mmd`
    - Description: a sequence/stack diagram showing how the tree is built as spans open and close. A
      vertical "open-span stack (_STACK)" column on the right; a timeline on the left. Step 1:
      `request_trace("request")` enters, stack = [request], request becomes a root. Step 2:
      `trace("routing")` enters, it appends itself to `_STACK[-1].children` (request.children) then
      pushes, stack = [request, routing]. Step 3: routing exits, records its latency, pops, stack =
      [request]. Step 4: `trace("model_call")` enters, appends to request.children, pushes, stack =
      [request, model_call]; exits, pops. Step 5: request exits, pops, stack = []. A side note: "a new
      span nests under whoever is on top of the stack; the root has no parent so it is a top-level
      tree; __exit__ pops even on an exception, so the stack stays balanced". Teaching point: a
      context-manager + open-span stack is the standard way every tracer (OpenTelemetry, Langfuse,
      LangSmith) turns nested `with` blocks into a parent/child tree.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` with `build_medassist(tools=None, specialists=None)` (the one
  integrated agent: full tool set, `SYSTEM_PROMPT`, grounding policy, routing, PII-safe memory) and
  `run_medassist(user_message) -> str` that already wraps `guardrails/policy.py` `check_input` before
  and `check_output` after on every path (video 9), returning the refusal message when a verdict is
  not allowed. At this point `run_medassist` does NOT open any trace; it just calls the four steps.
- `medassist/observability/trace.py` (Module 2 video 11, FLAT): `Span(name, latency_s, info)` with NO
  `children`; a single module-level `_TRACES` list; `reset_traces()` clears it; `get_traces()` returns
  it; `trace` is a context-manager/decorator that on `__enter__` starts a timer and on `__exit__`
  appends one `Span` to `_TRACES`. No open-span stack, no roots list, no `request_trace`, no
  `get_trace_tree`.
- The rest of the Module 4 app (tools, RAG sources, routing, system prompt, mem0 + PII filter,
  guardrails) and the Gradio app, all unchanged by this video.

What `after/app/` must add this video (the delta over `before/app/`):
- Upgrade `medassist/observability/trace.py` to build a TREE instead of a flat list, keeping the flat
  API working for older callers:
  - `Span` gains `children: list[Span] = field(default_factory=list)` (one traced step plus the steps
    that fired inside it).
  - Add two module-level structures next to `_TRACES`: `_ROOTS: list[Span]` (the top-level trace
    trees) and `_STACK: list[Span]` (the stack of currently-open spans).
  - `reset_traces()` now clears `_TRACES`, `_ROOTS`, and `_STACK` (a fresh trace per run).
  - `trace.__enter__` creates its `Span`, then nests it: if `_STACK` is non-empty it appends itself to
    `_STACK[-1].children` (child of the currently-open span), else it appends to `_ROOTS` (a new root);
    then it pushes itself onto `_STACK`. `trace.__exit__` records latency, appends to `_TRACES` (so the
    flat `get_traces()` still works), and pops itself off `_STACK`; it returns `False` so exceptions
    are not suppressed and the stack stays balanced even on error.
  - Add `request_trace(name="request", **info) -> trace`: opens the single end-to-end root span for one
    request (just `trace(name, **info)`, named for intent).
  - Add `get_trace_tree() -> list[Span]`: returns the root spans (each carrying its `children`).
- Wrap `medassist/agent/medassist.py` `run_medassist` in the one end-to-end trace: call
  `trace.reset_traces()` at the start, open `with trace.request_trace("request", question=...):`, and
  put each existing step inside its own child span: `with trace.trace("guardrail_input"):` around
  `check_input`, `with trace.trace("routing"):` around `route_source`, `with trace.trace("model_call",
  source=source):` around `agent.invoke`, and `with trace.trace("guardrail_output"):` around
  `check_output`. The control flow (early-return on a disallowed verdict) is unchanged; only the spans
  are added. After the call, `get_trace_tree()` returns the single tree for that turn.
- Add `tests/unit/test_end_to_end_trace.py` (agent mocked at `build_medassist`, no live call):
  - `test_span_nesting_builds_one_tree` (V10.1): spans opened inside a `request_trace` nest as children
    of one root; `get_trace_tree()` has length 1 and the root's children include `routing` and
    `model_call`.
  - `test_one_turn_produces_single_trace_with_child_spans` (V10.2): one normal turn through
    `run_medassist` yields exactly one root whose children include `guardrail_input`, `routing`,
    `model_call`, `guardrail_output`.
  - `test_refused_turn_still_one_trace` (V10.2): a diagnosis request still produces one root with a
    `guardrail_input` child and NO `model_call` child, and `build_medassist` is never called.
- `after/app/` stays a FULL runnable copy of the whole package.

This delta exactly realizes Beat 4 of both concepts: Concept A wires the nested-span shape into
`Span.children` + `get_trace_tree`; Concept B wires the open-span stack (`_STACK`) so `trace` nests
under the currently-open span and `request_trace` opens the one root that `run_medassist` wraps every
turn in. Both reference the prior `observability/trace.py` `Span` / `trace` / `reset_traces` /
`get_traces` and `agent/medassist.py` `run_medassist` by exact name.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - One trace per request, not a pile of timers:
- Slide 1: "Four spans, no story" - the hook. A turn now records `guardrail_input`, `routing`,
  `model_call`, `guardrail_output`, but `get_traces()` hands them back as a flat list with nothing
  tying them to the same request or to each other.
- Slide 2: The problem felt - run two turns and you get eight unrelated spans in a heap. You cannot
  read what happened on THIS request, in order, or which step ran inside which. When an answer is
  wrong, the cause is often an intermediate step several hops back, and a flat list cannot show it.
- Slide 3: The concept + diagram - an end-to-end trace is a TREE: one root span for the whole request
  with the steps that ran inside it nested as children, each with its own latency. This is how
  OpenTelemetry, Langfuse, and LangSmith model a request (invoke_agent / request with child spans for
  routing, retrieval, tools, memory, and the model). Presents `flat-list-vs-trace-tree.mmd`.
- Slide 4: Bridge into the build - we give `Span` a `children` list and add `get_trace_tree()` so the
  trace becomes one readable tree per request.

Group 2 - Building the tree with an open-span stack:
- Slide 5: "How does a `with` block know its parent?" - the hook. We want each nested `with trace(...)`
  to attach under whichever span is currently open, automatically, without passing a parent around.
- Slide 6: The problem felt - if every span just appends to one global list, there is no parent/child
  relationship; the nesting we drew on the diagram never actually gets recorded.
- Slide 7: The concept + diagram - keep a stack of currently-open spans. On enter, a span attaches to
  the span on top of the stack (its parent) and pushes itself; on exit it records latency and pops.
  The root has no parent, so it is a top-level tree. `__exit__` pops even on an exception, so the stack
  stays balanced. This is the standard context-manager + context-stack pattern every tracer uses.
  Presents `open-span-stack-nesting.mmd`.
- Slide 8: Bridge into the build - we add `_STACK` and `request_trace` to `trace.py`, then wrap
  `run_medassist` in one `request_trace` with a child span per step. Then we name the limit: this is
  the dependency-free tracer; Module 6.5 swaps it for Langfuse, which uses the same parent/child shape,
  and video 11 reads these spans' latency to add cost and budgets.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_10/before/notebooks/end_to_end_trace.ipynb`
- **After notebook (solved)**:    `module_4/video_10/after/notebooks/end_to_end_trace.ipynb`
- **Before app (full copy)**:     `module_4/video_10/before/app/`  (== video 9 after/app)
- **After app (full copy)**:      `module_4/video_10/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_10/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, flat-tracer recap) | 5 min | Code (runnable) |
| Section 1: Concept A - One trace per request, not a list (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - The open-span stack (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta) + wrap-up | 7 min | Live app code + bridge |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `end_to_end_trace.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before
and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills
each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is
preceded by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - One End to End Trace, Observability 🔭

MedAssist is now one integrated agent: a turn flows through the input guardrail, source routing, the
model call, and the output guardrail (and inside the agent, retrieval, any specialist, and memory).
We already record a span per step, but as a FLAT LIST: four spans in a heap with nothing tying them to
the same request or to each other. In this notebook we turn that pile of timers into one readable
trace per request: a tree with a single root and the steps that ran inside it nested as children.

What we cover:
1. One trace per request, not a list: give a span CHILDREN and read the whole turn as one tree.
2. The open-span stack: the standard context-manager pattern that makes each nested `with` block
   attach under whichever span is currently open, so the tree builds itself.

Learning objective: record one end-to-end trace per request that spans routing, retrieval, any
specialist, memory, and the model, so a run reads as one story (what fired, in order, with each step's
latency), then wire it into MedAssist's one entry point `run_medassist`.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

Tracing here is pure standard-library Python (dataclasses, a list as a stack, `time.perf_counter`), so
there is nothing heavy to install. We bring in `getpass` for the OpenAI key only because the real
integrated agent uses the model on camera; the tracing mechanic itself makes no model call, so the
demos below are deterministic and offline. We also recreate MedAssist's CURRENT flat tracer (the
Module 2 version) so we can feel its limitation before we fix it.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q litellm langgraph
```

## Cell 3 - Code: Imports + key (RUNNABLE in before and after)

```python
import os
import time
import functools
from getpass import getpass
from dataclasses import dataclass, field

# The integrated MedAssist agent uses the OpenAI model on camera (via LiteLLM). The tracing mechanic in
# this notebook is plain Python and makes no model call, so the key is only for the live app demo.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

MODEL = "gpt-4o-mini"
```

## Cell 4 - Code: The CURRENT flat tracer recap (RUNNABLE in before and after)

```markdown
This is MedAssist's tracer as it exists today (Module 2 video 11), in miniature so the notebook stands
alone. A `Span` holds a name, a latency, and some info. `trace` is a context manager that times a step
and appends one span to a single flat list. In the real app this lives in
`medassist/observability/trace.py`; here we recreate just enough to feel its limitation.
```

```python
_FLAT = []

@dataclass
class FlatSpan:
    name: str
    latency_s: float = 0.0
    info: dict = field(default_factory=dict)

class flat_trace:
    def __init__(self, name, **info):
        self.name = name
        self.info = info
    def __enter__(self):
        self._start = time.perf_counter()
        return self
    def __exit__(self, et, e, tb):
        _FLAT.append(FlatSpan(self.name, time.perf_counter() - self._start, self.info))
        return False

def flat_get():
    return list(_FLAT)
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (four spans, no story)

```markdown
## Section 1 - One trace per request, not a list

Let us trace one MedAssist turn with the flat tracer: the input guardrail, routing, the model call, the
output guardrail. We get four spans back. But look at what we DON'T get: nothing says these four belong
to the same request, nothing records that they happened in this order, and nothing says the model call
ran INSIDE this turn rather than a previous one. Run two turns and you have eight spans in a heap.

<!-- on camera: this is the felt pain. The flat list is a pile of timers. We can see each step's latency, but not the request it belongs to or what ran inside what. For an agent that calls many things per turn, that is unreadable. -->
```

## Cell 6 - Code: Concept A Beat 1 - the flat-list demo (RUNNABLE, not # None)

This is the felt-pain demo, so it is fully runnable in BOTH before and after (it is NOT a teaching
`# None`). It runs two fake turns through the flat tracer so the learner SEES a flat heap of spans with
no relationships.

```python
_FLAT.clear()
for turn in ("What is a fever?", "What is a normal heart rate?"):
    with flat_trace("guardrail_input"):
        pass
    with flat_trace("routing"):
        pass
    with flat_trace("model_call"):
        pass
    with flat_trace("guardrail_output"):
        pass

print("Flat tracer after TWO turns:")
for s in flat_get():
    print(" -", s.name)
print("\n8 spans in one heap. Which turn? What order? Nested in what? The list cannot say.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (flat list vs one trace tree)

```markdown
The fix is to stop storing a list and start storing a TREE. We open ONE root span for the whole
request, and every step that runs inside it becomes a CHILD of that root, each keeping its own latency.
One request becomes one tree you can read top to bottom: what fired, in order, nested correctly. This
is exactly how OpenTelemetry, Langfuse, and LangSmith model a request: a parent span (they call it
invoke_agent, we call it request) with child spans for routing, retrieval, tools, memory, and the
model.

<!-- DIAGRAM: left, the flat list of four disconnected spans; right, one root request span with the four steps nested as children in order. -->

[View diagram](video_10/diagrams/flat-list-vs-trace-tree.mmd)
```

- Diagram slug: `flat-list-vs-trace-tree.mmd`
- Diagram path: `plans/module4/video_10/diagrams/flat-list-vs-trace-tree.mmd`
- Description: a side-by-side contrast diagram. LEFT, "Module 2: flat list", four disconnected boxes
  `Span(guardrail_input)`, `Span(routing)`, `Span(model_call)`, `Span(guardrail_output)`, no arrows,
  caption "no relationships: which turn? what order? nested in what?". RIGHT, "Module 4: one trace
  tree", one root `Span(request)` with four children nested under it in order `guardrail_input` ->
  `routing` -> `model_call` -> `guardrail_output`, noting `model_call` can hold deeper children
  (retrieval, specialist, memory), caption "get_trace_tree() returns the one root; reads as one story,
  in order, with each span's latency".

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us build the tree shape in isolation, with no app and no stack machinery yet, just to see what a
parent-with-children span buys us. We make a `Span` that can hold `children`, build one root by hand,
hang two child spans off it, and walk the tree to print it indented. This is the data structure; the
next concept makes it build itself.

<!-- on camera: fill this live. The whole point is the children list on Span. A flat list becomes a tree the moment a span can contain other spans. Walk it recursively to print the story. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
@dataclass
class TreeSpan:
    name: str
    latency_s: float = 0.0
    children: list = field(default_factory=list)

# Build one request tree by hand to see the shape.
root = TreeSpan("request")
root.children.append(TreeSpan("guardrail_input"))
root.children.append(TreeSpan("model_call"))

def show(span, depth=0):
    print("  " * depth + "- " + span.name)
    for child in span.children:
        show(child, depth + 1)

show(root)
# request
#   - guardrail_input
#   - model_call
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (uses observability/trace.py Span)

```markdown
Now we put the tree shape into MedAssist's real tracer, `medassist/observability/trace.py`. The
carried-in `Span` had only name, latency, and info; we add a `children` list to it. We add a `_ROOTS`
list to hold the top-level trees, and a `get_trace_tree()` that returns them, while keeping the flat
`_TRACES` / `get_traces()` working so older callers do not break. This is the data half of the after/app
delta; the next concept makes spans nest themselves.

<!-- on camera: this is the after/app observability/trace.py change. Span gains children; _ROOTS holds the top-level trees; get_trace_tree() returns the roots. get_traces() (the flat list) stays, so nothing that used it breaks. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the Span + roots half of the after/app trace.py):

```python
# In medassist/observability/trace.py: Span gains children; a roots list holds the trace trees.
_TRACES = []   # every span, flat (kept so the old get_traces() still works)
_ROOTS = []    # the top-level trace trees (root spans, no parent)

@dataclass
class Span:
    name: str
    latency_s: float = 0.0
    info: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

def get_traces():
    return list(_TRACES)        # flat, for older callers

def get_trace_tree():
    return list(_ROOTS)         # the end-to-end trees, each carrying its children
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (how does a child find its parent?)

```markdown
## Section 2 - Building the tree with an open-span stack

A span with a `children` list is only half the story. When the code runs `with trace("routing"):`
inside `with request_trace("request"):`, how does the routing span know that `request` is its parent?
We never pass a parent in. If every span just appends itself to one global list like before, the
nesting we drew never actually gets recorded: we are back to a flat heap.

<!-- on camera: show the gap. We have a Span that CAN hold children, but nothing decides WHO the parent is when a new with-block opens. Without that, the tree never forms. -->
```

## Cell 13 - Code: Concept B Beat 1 - the no-parent demo (RUNNABLE, not # None)

This is the felt-pain demo for the nesting problem, fully runnable in BOTH before and after (not a
teaching `# None`). It shows that appending every span to one list gives no parent/child links.

```python
spans = []
class naive_trace:
    def __init__(self, name): self.name = name
    def __enter__(self):
        spans.append(TreeSpan(self.name)); return self
    def __exit__(self, et, e, tb): return False

with naive_trace("request"):
    with naive_trace("routing"):
        pass
    with naive_trace("model_call"):
        pass

print("Spans recorded:", [s.name for s in spans])
print("request.children:", [c.name for c in spans[0].children])
print("Empty. Appending to one flat list never links a child to its parent.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the open-span stack)

```markdown
The standard fix, used by every tracer (OpenTelemetry, Langfuse, LangSmith), is an OPEN-SPAN STACK.
Keep a stack of the spans that are currently open. When a span enters, it looks at the top of the
stack: that is its parent, so it appends itself to that parent's `children`, then pushes itself onto the
stack. When it exits, it records its latency and pops itself off. The first span (the request) finds an
empty stack, so it has no parent and becomes a root. Because exit pops even when an exception is thrown,
the stack stays balanced.

<!-- DIAGRAM: a timeline on the left and the open-span stack on the right, showing push on enter (nest under top), pop on exit, request as the root. -->

[View diagram](video_10/diagrams/open-span-stack-nesting.mmd)
```

- Diagram slug: `open-span-stack-nesting.mmd`
- Diagram path: `plans/module4/video_10/diagrams/open-span-stack-nesting.mmd`
- Description: a sequence/stack diagram. A vertical "open-span stack (_STACK)" column on the right; a
  timeline on the left. Step 1: `request_trace("request")` enters, stack = [request], request is a
  root. Step 2: `trace("routing")` enters, appends to `_STACK[-1].children` (request.children) then
  pushes, stack = [request, routing]. Step 3: routing exits, records latency, pops, stack = [request].
  Step 4: `trace("model_call")` enters, appends to request.children, pushes; exits, pops. Step 5:
  request exits, pops, stack = []. Side note: "a new span nests under whoever is on top; the root has
  no parent so it is a top-level tree; __exit__ pops even on an exception, so the stack stays
  balanced".

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us build the stack-based tracer in isolation. We keep a `_stack` and a `_roots` list. On enter, a
span nests under `_stack[-1]` if there is one, else it joins `_roots`, then it pushes itself. On exit it
pops. Then we run a nested set of `with` blocks and print the resulting tree to confirm the nesting is
real this time.

<!-- on camera: fill this live. The two lines that matter: nest under _stack[-1] (or become a root), then push. On exit, pop. That is the whole mechanism. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
_stack = []
_roots = []

class stack_trace:
    def __init__(self, name): self.name = name
    def __enter__(self):
        span = TreeSpan(self.name)
        (_stack[-1].children if _stack else _roots).append(span)
        _stack.append(span)
        self._span = span
        return self
    def __exit__(self, et, e, tb):
        _stack.pop()
        return False

with stack_trace("request"):
    with stack_trace("routing"):
        pass
    with stack_trace("model_call"):
        pass

print("roots:", [s.name for s in _roots])
print("request.children:", [c.name for c in _roots[0].children])
# roots: ['request']
# request.children: ['routing', 'model_call']
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (request_trace wraps run_medassist)

```markdown
Now we finish MedAssist's real tracer and wire it into the one entry point. In
`medassist/observability/trace.py` we add the `_STACK`, make `trace.__enter__` nest under
`_STACK[-1].children` (or `_ROOTS`) and push, make `trace.__exit__` record latency, append to the flat
`_TRACES`, and pop, and add `request_trace(name)` to open the one root. Then in
`medassist/agent/medassist.py` we wrap `run_medassist` in `reset_traces()` + `with
request_trace("request"):` and put each existing step (`check_input`, `route_source`, `agent.invoke`,
`check_output`) inside its own `with trace(...)` child span. The guardrail control flow is unchanged;
we only add spans. After a turn, `get_trace_tree()` returns the single tree.

<!-- on camera: this is the finished after/app. trace.py gets _STACK + request_trace; run_medassist gets reset_traces() + request_trace wrapping with a child span per step. We do NOT touch the guardrail early-returns; we just trace them. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the finished after/app trace.py stack + run_medassist):

```python
# --- medassist/observability/trace.py: the open-span stack completes the tracer ---
_STACK = []   # spans currently open; a new span nests under the one on top

def reset_traces():
    _TRACES.clear(); _ROOTS.clear(); _STACK.clear()

class trace:
    def __init__(self, name, **info):
        self.name = name; self.info = info; self._span = None
    def __enter__(self):
        self._start = time.perf_counter()
        self._span = Span(name=self.name, info=self.info)
        (_STACK[-1].children if _STACK else _ROOTS).append(self._span)
        _STACK.append(self._span)
        return self
    def __exit__(self, et, e, tb):
        self._span.latency_s = time.perf_counter() - self._start
        _TRACES.append(self._span)
        if _STACK and _STACK[-1] is self._span:
            _STACK.pop()
        return False  # do not suppress exceptions; the pop above keeps the stack balanced
    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            with trace(self.name, **self.info):
                return fn(*a, **k)
        return wrapper

def request_trace(name="request", **info):
    return trace(name, **info)

# --- medassist/agent/medassist.py: wrap the one entry point in one end-to-end trace ---
# from medassist.observability import trace
# def run_medassist(user_message):
#     trace.reset_traces()
#     with trace.request_trace("request", question=user_message[:80]):
#         with trace.trace("guardrail_input"):
#             verdict_in = policy.check_input(user_message)
#         if not verdict_in.allowed:
#             return verdict_in.message
#         with trace.trace("routing"):
#             source = routing.route_source(user_message)
#         agent = build_medassist()
#         with trace.trace("model_call", source=source):
#             result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
#         answer = result["messages"][-1].content
#         with trace.trace("guardrail_output"):
#             verdict_out = policy.check_output(answer)
#         if not verdict_out.allowed:
#             return verdict_out.message
#         return answer
```

## Cell 19 - Code: Read one turn's trace tree (RUNNABLE in before and after)

```markdown
To make the payoff concrete we walk a request tree built with the finished stack tracer and print it
as one story, with each span's latency. This is what the instructor reads off the Gradio trace panel on
camera: one root, the steps in order, nested, timed.
```

```python
reset_traces()
with request_trace("request", question="What is a fever?"):
    with trace("guardrail_input"):
        pass
    with trace("routing"):
        pass
    with trace("model_call", source="remote"):
        pass
    with trace("guardrail_output"):
        pass

def show_tree(span, depth=0):
    print("  " * depth + f"- {span.name} ({span.latency_s*1000:.1f} ms)")
    for child in span.children:
        show_tree(child, depth + 1)

for root in get_trace_tree():
    show_tree(root)
print("\nOne request, one tree: what fired, in order, with each step's latency.")
```

## Cell 20 - Markdown: Wrap-up and bridge to video 11

```markdown
## Wrap-up

MedAssist now records ONE end-to-end trace per request. `medassist/observability/trace.py` `Span` gained
a `children` list; a module-level `_STACK` of open spans makes each `trace` nest under the span on top
(or become a root); `request_trace("request")` opens the one root; and `get_trace_tree()` returns it,
while the flat `get_traces()` still serves older callers. `run_medassist` wraps the whole turn in
`reset_traces()` + `request_trace`, with a child span for `guardrail_input`, `routing`, `model_call`,
and `guardrail_output`. A run now reads as one story: what fired, in order, nested, with each step's
latency.

A few things worth keeping in mind:
- A trace is a tree, the same shape OpenTelemetry, Langfuse, and LangSmith use (a parent span with
  child spans for routing, retrieval, tools, memory, and the model). We built the dependency-free
  version on purpose, so Module 6.5 can swap it for Langfuse without changing how we instrument.
- Balance the stack. The span must pop on EVERY exit, including when the wrapped code raises. Our
  `__exit__` pops and returns False (it does not swallow the exception), so one failing step does not
  leave the stack unbalanced and corrupt the next request's tree.
- Reset per request. `reset_traces()` at the start of `run_medassist` clears the roots and the stack so
  each turn is its own tree; without it, turns would pile up or nest into each other.
- Trace boundaries, not every line. We span the meaningful steps (guardrails, routing, the model call),
  not every function. Too few spans and you cannot localize a problem; too many and the trace is noise.
- The deeper children come for free. Because retrieval, any specialist, and memory already run inside
  the `model_call` step using the same `trace` context manager, they will nest under `model_call`
  automatically, no extra wiring, the moment those paths open a span.

Next up is video 11, a cost and latency budget for the whole agent. We already record each span's
latency in this trace; video 11 adds the per-call cost and token counts from LiteLLM to the same spans,
sums them across the tree, and sets budgets and caps, so the integrated agent stays affordable and
responsive. End-to-end cost is only meaningful because we now have one end-to-end trace to attach it to.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (record one end-to-end trace per request that nests routing, retrieval, specialist, memory, and the model under one root, then wire it into `run_medassist`)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`observability/trace.py` `Span`/`trace`/`reset_traces`/`get_traces`; new `Span.children`, `_ROOTS`, `_STACK`, `request_trace`, `get_trace_tree`; `agent/medassist.py` `run_medassist` wrapped in `request_trace`)
- [ ] Colab setup: install + imports + key + flat-tracer recap, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`flat-list-vs-trace-tree.mmd`, `open-span-stack-nesting.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain demos (cells 6, 13) and the read-the-tree demo (cell 19) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (plain dataclass/stack, no app import); Beat 4 advances MedAssist (`observability/trace.py` tree + `run_medassist` wrapping)
- [ ] Beat 4 references the prior app artifact by exact name (`observability/trace.py` `Span`, `trace`, `reset_traces`, `get_traces`; `agent/medassist.py` `run_medassist`, `policy.check_input`/`check_output`, `routing.route_source`, `build_medassist`)
- [ ] app_artifact_in / app_artifact_out stated (in = `run_medassist` + flat `trace.py`; out = nested `trace.py` with `Span.children`/`_STACK`/`request_trace`/`get_trace_tree` + `run_medassist` wrapped in `request_trace`)
- [ ] Slides outline present (two groups: one trace per request not a list; building the tree with an open-span stack)
- [ ] Dataset: none new; corpus referenced from `assets/medical_textbooks/`, never copied
- [ ] All library versions: no new dependency (stdlib tracer); install line keeps litellm + langgraph already in the stack, unpinned by design
- [ ] Recording timing reasonable for one video (~36 min, within 20-40)
- [ ] Bridges to next video in wrap-up (video 11 cost-latency-budget: attach LiteLLM cost/tokens to these spans, sum across the tree, set budgets/caps)
- [ ] before/app == video 9 after/app, byte-for-byte (the integrated agent with guardrails on every path and the FLAT Module-2 tracer, no nesting)
- [ ] after/app is a FULL runnable copy adding the nested `observability/trace.py`, the `run_medassist` trace wrapping, and `tests/unit/test_end_to_end_trace.py`
- [ ] INTEGRATION VIDEO: primary check is manual via Gradio (the run's trace reads as one story, V10.3 on-camera); the automated rows V10.1/V10.2 are unit-tested with the agent mocked (no live call)
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM inside the agent; tracing is stdlib; no Bedrock/SageMaker on the main path
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/ - The OpenTelemetry GenAI semantic conventions model an agent run as a top-level `invoke_agent` span with child `chat` spans (one per LLM call) and `execute_tool` spans (one per tool call), each tool call / LLM invocation / retrieval step becoming a child span of the orchestrator span; this is the exact parent-with-children shape MedAssist's `request` root + `routing`/`model_call`/etc. child spans mirror. (GenAI semconv in Development status as of mid-2026.)
2. https://uptrace.dev/blog/opentelemetry-ai-systems - For agents, each tool call, LLM invocation, and retrieval step becomes a child span, producing a full trace of the reasoning chain (Orchestrator span containing Tool Execution, LLM Call/Inference, and Memory Retrieval spans); per-span attributes include `gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens`. Confirms the nested-span tree is the standard for routing/retrieval/specialist/memory/model.
3. https://langfuse.com/docs/observability/sdk/advanced-features - Langfuse spans nest to represent hierarchical operations; the context manager creates a span and sets it as the currently active observation for its duration, so all observations created inside that block automatically become its children. This is precisely the open-span-stack / currently-open-span pattern in MedAssist's `_STACK` + `trace.__enter__` nesting.
4. https://cresta.com/blog/observability-for-ai-agents-tracing-multi-service-llm-pipelines-with-langfuse - Each service initializes its own root span and any observations it creates nest under that root; Langfuse reconstructs the full tree from matching trace/span ids. Validates "one root span per request, children nest under it, the run reads as one tree".
5. https://opentelemetry-python.readthedocs.io/en/latest/api/trace.html - In OpenTelemetry Python, new spans are created as children of the currently active span via `start_as_current_span`, and exiting the context manager ends the span and restores the previous active span. This is the context-manager + context-stack mechanism MedAssist implements with `_STACK.append` on enter and `_STACK.pop` on exit (the parent becomes active again after the child exits).
6. https://ddtrace.readthedocs.io/en/stable/advanced_usage.html - ddtrace uses contextvars to store the active context per execution; when a child span is created inside a parent span context it automatically inherits from the parent, and after the child exits the parent becomes active again. Confirms "a new span nests under whoever is on top of the stack" as the cross-library norm (we use a module-level list rather than contextvars for the dependency-free version).
7. https://docs.langchain.com/langsmith/cost-tracking - The LangSmith trace tree shows total usage for the entire trace and aggregated values for each parent run, with token and cost breakdowns per child run; for multi-step agents you see the exact sequence, inputs/outputs at each node, latency, and token cost per step. This is the "one story, in order, with each step's latency/cost" payoff, and the basis for video 11 summing cost across the tree.
8. https://www.langchain.com/langsmith/observability - LangSmith now aggregates cost across the full agent workflow (retrieval, tool execution, and downstream API spend), not just per-LLM-call. Validates that end-to-end cost is a property of the whole trace, justifying why nesting (this video) must precede the budget (video 11).
9. https://oneuptime.com/blog/post/2026-02-06-fix-not-calling-span-end/view - The most common tracing bug is creating a span and forgetting to end it; using a language's resource-management features (context managers, try/finally) makes span closure automatic rather than relying on manual calls that get forgotten on error paths. Justifies MedAssist's `trace.__exit__` always popping the stack and returning False (not suppressing the exception), keeping the stack balanced even when a step raises.
10. https://www.splunk.com/en_us/blog/learn/llm-observability.html - For LLM applications the opt-in OpenTelemetry v2 integration produces one trace per request (HTTP -> auth -> guardrails -> LLM call -> DB writes); the felt-pain framing that an LLM app wants one trace per request spanning guardrails and the model call, matching `run_medassist`'s `request -> guardrail_input -> routing -> model_call -> guardrail_output`.
