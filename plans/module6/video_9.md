# Module 6 Video 9: Observability Across Two Agents - Build Plan

sub_folders: [app, notebooks, slides]
slug: observability-two-agents

## Context

At the start of this video MedAssist is a TWO-AGENT system. The conversational CHATBOT
(`medassist/agents/medassist.py` `build_chatbot()` / `delegate_to_researcher(...)`) answers most turns
directly, and when a question needs a deep dig it calls the RESEARCHER sub-agent
(`medassist/agents/researcher.py` `build_researcher()` / `research(request) -> ResearchBrief`) as ONE
tool. A delegation policy (`agents/delegate_policy.py` `should_delegate`) keeps simple chats fast; a
typed contract (`agents/contract.py` `ResearchRequest` / `ResearchBrief`) carries structured data
across the boundary (v7); and a guard (`agents/researcher_guard.py` `guarded_research(request)`) wraps
the researcher with a timeout, a research budget, and a fallback (v8) so the chatbot never hangs. The
observability surface is `medassist/observability/trace.py` from Module 4 video 10: a `Span` with
`children`, a module-level open-span stack (`_STACK`), a `_ROOTS` list, `request_trace(name)` to open
the one root, `get_trace_tree()` to read it, and `trace` as a context manager / decorator that nests
each span under whichever one is currently open. The Gradio chat window from Module 1 is still the live
front end.

The felt problem: a request now spans TWO agents. The chatbot opens a turn, decides to delegate, calls
the researcher, and the researcher runs its OWN multi-step loop (its web search, its remote retrieval,
its synthesis) before handing a brief back. But the researcher is a SEPARATE agent invoked statelessly
with `researcher.invoke({"messages": [...]})` for a clean context window (the very property that keeps
the chatbot light). The cost of that isolation is the trace: by default the researcher's steps either
scatter into a disconnected second trace or vanish entirely, so you get the chatbot's spans in one
place and the researcher's spans in another, with nothing tying them to the same request. When a
delegated answer is slow or wrong, you cannot tell from the trace WHICH agent caused it: did the
chatbot pick the wrong question to delegate, or did the researcher dig down the wrong path? As the
multi-agent literature puts it, the common failure is Agent A passes thin context to Agent B, Agent B
returns a confident wrong answer, and no exception is raised, so without one unified trace spanning
both agents you are debugging blind. (Studies put multi-agent LLM failure rates at 41 to 86 percent in
production, and the diagnosis almost always starts at the trace.)

The key insight the learner leaves with: a multi-agent request must still read as ONE trace. The trace
tree does not stop at the agent boundary; the sub-agent's spans nest UNDER the parent agent's delegate
call, so a delegated turn is one story spanning both agents. Because MedAssist's `trace` already nests
under whichever span is open (the open-span stack from video 10), the fix is small and elegant: the
chatbot opens a `delegate_to_researcher` span around the delegate path, the researcher opens a
`researcher.run` span around its own loop, and since the researcher's span opens while the delegate
span is still on the stack, it becomes the delegate span's CHILD automatically. No parent ids passed
around, no second trace. This is exactly how OpenTelemetry, Langfuse, and LangSmith keep a multi-agent
run in one tree: the sub-agent's observations nest inside the currently-active span. We add three thin
helpers to `trace.py` (`delegate_span`, `researcher_span`, `find_span`) and wrap the two existing
delegate / research call sites in them.

**Coordination with Video 8**: `before/app/` of this video is byte-for-byte equal to video 8's
`after/app/` (the two agents with the typed handoff and the `researcher_guard.py` timeout / budget /
fallback, and the Module 4 nested `observability/trace.py`, but with NO cross-agent span helpers and
the delegate / research paths NOT yet trace-wrapped). This video does not change the agents, the
policy, the contract, or the guard; it upgrades observability only. So `app_artifact_in` of video 9
equals `app_artifact_out` of video 8: `delegate_to_researcher` + `guarded_research` + `research` plus
the Module 4 `observability/trace.py` (`Span`, `trace`, `request_trace`, `get_trace_tree`, `_STACK`,
`_ROOTS`).

**Coordination with Video 10**: this video hands forward one cross-agent trace per delegated request
(`get_trace_tree()` returns one root whose `delegate_to_researcher` span holds the researcher's
`researcher.run` span as a child, with the researcher's own steps under that). Video 10
(two-agent-scored) runs the chatbot + researcher together in Gradio and re-runs the deep + simple
probes against the Module 4 single-agent baseline; the unified trace built here is what lets the
scorecard attribute latency / behavior to the right agent when it explains why the two-agent setup is
stronger on deep questions without slowing simple ones.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue / deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM inside both agents. This video
  makes no real model call in the concept notebook: cross-agent tracing is a plain Python mechanic, so
  the isolated demos are deterministic and offline. On camera the two real agents use the model; the
  unit layer mocks the researcher at the guard's call site so there are no live calls.
- **Library choices**: no new dependency. The cross-agent span helpers are built with the Python
  standard library only, on top of the existing video-10 tracer (`dataclasses` `Span`, the module-level
  `_STACK` open-span stack, `time.perf_counter` for latency). LangGraph (`create_react_agent` from
  `langgraph.prebuilt`) and LiteLLM are already present and untouched. This stays the dependency-free
  tracer Module 6.5 swaps for Langfuse, whose nested-observation context-manager shape is the same one
  we use, so the swap does not change how we instrument the two agents.
- **Dataset / source choices**: none new. The corpus stays referenced from repo-root
  `assets/medical_textbooks/` (gitignored); this video adds no data.
- **App artifact**: carried IN = `medassist/observability/trace.py` (`Span` with `children`, `_STACK`,
  `_ROOTS`, `trace`, `request_trace`, `get_trace_tree`, `reset_traces`, `get_traces`) +
  `agents/medassist.py` `delegate_to_researcher` + `agents/researcher.py` `research` +
  `agents/researcher_guard.py` `guarded_research`. Produced OUT = `observability/trace.py` gains
  `delegate_span(question)` (opens the chatbot's `delegate_to_researcher` span), `researcher_span(name)`
  (opens a `researcher.<name>` span that nests under the open delegate span), and `find_span(root,
  name)` (depth-first lookup helper); `delegate_to_researcher` now wraps `guarded_research` in `with
  trace.delegate_span(question=question):`; `research` now wraps the agent loop in `with
  trace.researcher_span("run", ...):`; plus `tests/unit/test_two_agent_trace.py`.
- **Diagram index**:
  - Concept A (two agents, two disconnected traces vs one cross-agent tree): `two-traces-vs-one-cross-agent-tree.mmd`
    - Diagram slug: `two-traces-vs-one-cross-agent-tree.mmd`
    - Diagram path: `plans/module6/video_9/diagrams/two-traces-vs-one-cross-agent-tree.mmd`
    - Description: a side-by-side contrast diagram. LEFT, titled "Default: two disconnected traces",
      shows TWO separate boxes with no link between them. Box 1, labelled "chatbot trace", has a root
      `Span(request)` with children `should_delegate` and `delegate_to_researcher`, and the delegate
      child is a dead end (no children). Box 2, labelled "researcher trace (separate / lost)", floats
      apart with its own `researcher.run` over children `researcher.web_search` and
      `researcher.retrieve`. A caption reads "two agents, two traces: which one made the answer slow or
      wrong? the link is gone". RIGHT, titled "Module 6 v9: one cross-agent tree", shows a SINGLE root
      `Span(request)` with `should_delegate` then `delegate_to_researcher`, and UNDER
      `delegate_to_researcher` the researcher subtree nests: `researcher.run` with children
      `researcher.web_search` and `researcher.retrieve`. A caption reads "the sub-agent's spans nest
      under the delegate call: one tree spanning both agents, read top to bottom". Teaching point: the
      trace tree does not stop at the agent boundary; the researcher's steps become children of the
      chatbot's delegate span.
  - Concept B (how the sub-agent span finds its parent across the agent boundary): `delegate-span-nesting-across-agents.mmd`
    - Diagram slug: `delegate-span-nesting-across-agents.mmd`
    - Diagram path: `plans/module6/video_9/diagrams/delegate-span-nesting-across-agents.mmd`
    - Description: a sequence / stack diagram showing how the researcher's span nests under the
      delegate span using the existing open-span stack (`_STACK`). A vertical "open-span stack
      (_STACK)" column on the right; a timeline on the left. Step 1: the chatbot's `run_medassist`
      opens `request`, stack = [request]. Step 2: `delegate_to_researcher` enters `with
      trace.delegate_span(question=q)`, which appends to `request.children` and pushes, stack =
      [request, delegate_to_researcher]. Step 3: still inside that block, `guarded_research` runs the
      researcher in a worker thread (note: same process, so the module-level `_STACK` is shared) and
      `research()` enters `with trace.researcher_span("run")`, which appends to
      `_STACK[-1].children` (the delegate span) and pushes, stack = [request, delegate_to_researcher,
      researcher.run]. Step 4: the researcher's own steps (`researcher.web_search`,
      `researcher.retrieve`) open inside `researcher.run`, nesting deeper, then pop. Step 5:
      `researcher.run` exits, pops; `delegate_to_researcher` exits, pops; `request` exits, pops, stack
      = []. A side note: "the sub-agent does NOT pass a parent id: it just opens a span while the
      delegate span is on the stack, so trace() nests it as a child automatically; this is the
      OpenTelemetry / Langfuse currently-active-span rule applied across the agent boundary". Teaching
      point: cross-agent nesting reuses the SAME open-span stack from video 10; the only new thing is
      naming the two boundary spans (`delegate_span`, `researcher_span`) so the tree reads clearly.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/observability/trace.py` (Module 4 video 10): `Span(name, latency_s, info, children)`;
  module-level `_TRACES` (flat), `_ROOTS` (top-level trees), `_STACK` (open-span stack);
  `reset_traces()`, `get_traces()`, `get_trace_tree()`; `trace` as a context manager / decorator that
  on `__enter__` nests under `_STACK[-1].children` (or `_ROOTS`) and pushes, on `__exit__` records
  latency, appends to `_TRACES`, and pops; `request_trace(name="request")`. It has NO `delegate_span`,
  NO `researcher_span`, NO `find_span`.
- `medassist/agents/medassist.py` `delegate_to_researcher(question, context, focus) -> str`: builds a
  typed `ResearchRequest`, serializes / rebuilds it across the boundary (v7), calls
  `guarded_research(typed_request)` (v8), validates the returned `ResearchBrief`, and formats it. At
  this point the delegate path does NOT open any trace span (no `with trace.delegate_span(...)`).
- `medassist/agents/researcher.py` `research(request, agent=None) -> ResearchBrief`: turns the request
  into the researcher's user turn, calls `agent.invoke({"messages": [...]})`, and parses the synthesized
  cited brief. At this point the researcher run does NOT open any trace span (no `with
  trace.researcher_span(...)`).
- `medassist/agents/researcher_guard.py` `guarded_research(request, ...)`: timeout + budget + fallback
  around `research` (the chatbot calls this, not `research` directly). Unchanged by this video.
- The rest of the Module 6 app (the contract, the delegate policy, the chatbot / researcher build) and
  the Gradio app, all unchanged by this video.

What `after/app/` must add this video (the delta over `before/app/`):
- Add three helpers to `medassist/observability/trace.py`, each a thin wrapper over the existing
  `trace` so cross-agent spans use the SAME open-span stack (no new tracing machinery):
  - `delegate_span(question: str = "", **info) -> trace`: returns `trace("delegate_to_researcher",
    question=question[:80], **info)`. Opened by the chatbot around the delegate path; the researcher's
    spans, opened while this is on `_STACK`, become its children.
  - `researcher_span(name: str, **info) -> trace`: returns `trace(f"researcher.{name}", **info)`. A
    named alias so a delegated turn's tree clearly shows the researcher's steps (e.g.
    `researcher.run`) as children of the delegate call.
  - `find_span(root: Span, name: str) -> Span | None`: depth-first search for the first span named
    `name` in a trace tree (a test / inspection helper used to assert the researcher span is nested
    under the delegate span).
- Wrap the existing delegate call site in `medassist/agents/medassist.py` `delegate_to_researcher`: put
  the `guarded_research(typed_request)` call inside `with trace.delegate_span(question=question):` so
  the whole delegate path is one span. The typed-handoff and validation logic (v7) is unchanged; only
  the span is added.
- Wrap the existing researcher loop in `medassist/agents/researcher.py` `research`: put the
  `agent.invoke({"messages": [...]})` call inside `with trace.researcher_span("run",
  question=request.question[:80]):` so the researcher's run is one span that nests under the delegate
  span when called through the chatbot, and stands as its own root when the researcher is run
  standalone (v4). The parsing / contract logic is unchanged; only the span is added.
- Add `tests/unit/test_two_agent_trace.py` (researcher mocked at the guard's call site, no live call):
  - `test_delegated_turn_nests_researcher_under_delegate` (V9.1 / V9.2): patch
    `researcher_guard.researcher_research` with a function that calls the REAL `researcher.research`
    (with a mock agent) so its `researcher.run` span opens inside the delegate span; call
    `delegate_to_researcher(...)`; assert `get_trace_tree()` has a root named `delegate_to_researcher`
    and that `find_span(delegate, "researcher.run")` returns a span that is NOT the delegate span (the
    researcher run nests UNDER the delegate call: one cross-agent tree).
- `after/app/` stays a FULL runnable copy of the whole package.

This delta exactly realizes Beat 4 of both concepts: Concept A names the two boundary spans
(`delegate_span` over `delegate_to_researcher`, `researcher_span` over `research`) so a delegated turn
is one tree spanning both agents; Concept B wires those spans onto the EXISTING open-span stack so the
researcher's span nests under the open delegate span automatically. Both reference the prior
`observability/trace.py` (`Span`, `trace`, `request_trace`, `get_trace_tree`, `_STACK`), the prior
`agents/medassist.py` `delegate_to_researcher`, and the prior `agents/researcher.py` `research` by
exact name.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - One request, two agents, but two disconnected traces:
- Slide 1: "Who made it slow, the chatbot or the researcher?" - the hook. A delegated turn touches the
  chatbot (decide, delegate) AND the researcher (its own multi-step loop), but the trace splits at the
  agent boundary: the chatbot's spans in one place, the researcher's in another.
- Slide 2: The problem felt - the researcher is invoked statelessly for a clean context window (the
  same property that keeps the chatbot light), so its steps either scatter into a separate trace or
  vanish. When a delegated answer is slow or wrong you cannot tell which agent caused it; the common
  multi-agent failure is Agent A passes thin context to Agent B, Agent B answers confidently wrong, and
  no exception is raised. (Multi-agent LLM systems fail 41 to 86 percent of the time in production, and
  the diagnosis starts at the trace.)
- Slide 3: The concept + diagram - a multi-agent request must still read as ONE trace: the sub-agent's
  spans nest UNDER the parent's delegate call, so a delegated turn is one story spanning both agents.
  This is how OpenTelemetry, Langfuse, and LangSmith keep a multi-agent run in one tree. Presents
  `two-traces-vs-one-cross-agent-tree.mmd`.
- Slide 4: Bridge into the build - we add `delegate_span` and `researcher_span` to name the two
  boundary spans, so the researcher's `researcher.run` nests under the chatbot's
  `delegate_to_researcher`.

Group 2 - Nesting across the agent boundary with the existing stack:
- Slide 5: "How does the researcher's span find the delegate span as its parent?" - the hook. We never
  pass a parent id from the chatbot into the researcher; the agents are decoupled on purpose.
- Slide 6: The problem felt - if the researcher just opened a span on its own, it would be a fresh root
  (a disconnected trace), because nothing told it which span it is running inside.
- Slide 7: The concept + diagram - reuse the open-span stack from video 10. The chatbot opens the
  delegate span (it goes on `_STACK`); while it is still on the stack, the researcher opens its
  `researcher.run` span, which `trace()` nests under `_STACK[-1]` (the delegate span) automatically.
  Same process, shared stack, so the cross-agent nesting is free; the only new thing is naming the two
  boundary spans. This is the OpenTelemetry / Langfuse currently-active-span rule applied across the
  agent boundary. Presents `delegate-span-nesting-across-agents.mmd`.
- Slide 8: Bridge into the build - we wrap `delegate_to_researcher` in `delegate_span` and `research`
  in `researcher_span("run")`, then name the limit: this is still the dependency-free tracer; Module
  6.5 swaps it for Langfuse, which nests observations the same way (a context manager sets the active
  observation; everything opened inside becomes its child), and video 10 reads this unified trace to
  attribute the two-agent scorecard's behavior to the right agent.

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_9/before/notebooks/observability_two_agents.ipynb`
- **After notebook (solved)**:    `module_6/video_9/after/notebooks/observability_two_agents.ipynb`
- **Before app (full copy)**:     `module_6/video_9/before/app/`  (== video 8 after/app)
- **After app (full copy)**:      `module_6/video_9/after/app/`
- **Before slides (HTML deck)**:  `module_6/video_9/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, two-agent trace recap) | 5 min | Code (runnable) |
| Section 1: Concept A - one request, two agents, two traces (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - nesting across the agent boundary (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta) + wrap-up | 7 min | Live app code + bridge |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `observability_two_agents.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the
before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy
fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is
preceded by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Observability Across Two Agents 🔭

MedAssist is now two agents: a conversational CHATBOT that answers most turns directly, and a
RESEARCHER sub-agent it calls as one tool when a question needs a deep dig. That split made the chatbot
light, but it broke the trace: the chatbot's spans land in one place and the researcher's multi-step
loop lands in another (or vanishes), because the researcher runs as a separate, stateless agent. When a
delegated answer is slow or wrong, the trace cannot tell you WHICH agent caused it. In this notebook we
make a delegated request read as ONE trace again: the researcher's steps nest UNDER the chatbot's
delegate call, so the whole two-agent turn is one story you can read top to bottom.

What we cover:
1. One request, two agents, two traces: see the trace split at the agent boundary, then nest the
   sub-agent's spans under the parent's delegate call so the run is one cross-agent tree.
2. Nesting across the agent boundary: reuse the open-span stack from the integration video so the
   researcher's span finds the delegate span as its parent automatically, with no parent id passed
   around.

Learning objective: trace a request across the chatbot and the researcher in ONE view, then wire the
two boundary spans into MedAssist's real delegate path (`delegate_to_researcher`) and researcher loop
(`research`).
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

Cross-agent tracing here is pure standard-library Python (the same `Span` + open-span stack from the
integration video). There is nothing heavy to install. We bring in `getpass` for the OpenAI key only
because the two real agents use the model on camera; the tracing mechanic itself makes no model call,
so the demos below are deterministic and offline. We also recreate MedAssist's CURRENT tracer (the
nested `Span` + stack from Module 4 video 10) in miniature so the notebook stands alone and we can feel
the two-agent gap before we close it.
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

# The two real MedAssist agents (chatbot + researcher) use the OpenAI model on camera (via LiteLLM).
# The cross-agent tracing mechanic in this notebook is plain Python and makes no model call, so the key
# is only for the live two-agent demo.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

MODEL = "gpt-4o-mini"
```

## Cell 4 - Code: The CURRENT nested tracer recap (RUNNABLE in before and after)

```markdown
This is MedAssist's tracer as it exists today (Module 4 video 10), in miniature so the notebook stands
alone. A `Span` holds a name, a latency, and a `children` list. A module-level `_STACK` of currently
open spans makes each `trace` nest under whoever is on top (or become a root). In the real app this
lives in `medassist/observability/trace.py`; here we recreate just enough to build a cross-agent tree
on top of it.
```

```python
_ROOTS = []
_STACK = []

@dataclass
class Span:
    name: str
    latency_s: float = 0.0
    info: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

def reset_traces():
    _ROOTS.clear(); _STACK.clear()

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
        if _STACK and _STACK[-1] is self._span:
            _STACK.pop()
        return False

def get_trace_tree():
    return list(_ROOTS)

def show_tree(span, depth=0):
    print("  " * depth + f"- {span.name} ({span.latency_s*1000:.1f} ms)")
    for child in span.children:
        show_tree(child, depth + 1)
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (two agents, two traces)

```markdown
## Section 1 - One request, two agents, two traces

Let us trace one DELEGATED MedAssist turn the way it works before this video. The chatbot opens the
request, decides to delegate, and opens a delegate span. Then it hands off to the researcher, which is
a SEPARATE agent: it runs its own loop (web search, retrieval, synthesis) and records its own spans.
The trouble is the researcher's spans do not land inside the chatbot's tree. Below we simulate that
split: the chatbot's spans go into one tree, and the researcher's spans go into a second, disconnected
tree, with nothing tying them to the same turn.

<!-- on camera: this is the felt pain. We have two agents and, by default, two traces. The delegate span is a dead end on the chatbot's side, and the researcher's real work is off in its own trace. When a delegated answer is slow, which agent do we blame? The split trace cannot say. -->
```

## Cell 6 - Code: Concept A Beat 1 - the split-trace demo (RUNNABLE, not # None)

This is the felt-pain demo, so it is fully runnable in BOTH before and after (it is NOT a teaching
`# None`). It simulates the chatbot tree and a SEPARATE researcher tree to show the trace splits at the
agent boundary.

```python
# The chatbot's trace: the delegate call is a dead end (the researcher runs elsewhere).
reset_traces()
with trace("request", question="latest guidance on statins?"):
    with trace("should_delegate"):
        pass
    with trace("delegate_to_researcher"):
        pass  # the researcher actually runs here, but in a different trace...
print("CHATBOT trace:")
for root in get_trace_tree():
    show_tree(root)

# The researcher's trace: a separate root, disconnected from the request above.
reset_traces()
with trace("researcher.run"):
    with trace("researcher.web_search"):
        pass
    with trace("researcher.retrieve"):
        pass
print("\nRESEARCHER trace (separate root):")
for root in get_trace_tree():
    show_tree(root)

print("\nTwo trees, no link. Which agent made the answer slow or wrong? The split cannot say.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (two traces vs one cross-agent tree)

```markdown
The fix is to stop letting the trace split at the agent boundary. The researcher's spans should nest
UNDER the chatbot's delegate call, so a delegated turn is ONE tree: request -> delegate_to_researcher
-> researcher.run -> (web_search, retrieve). Read top to bottom you see exactly what each agent did, in
order, with each step's latency. This is how OpenTelemetry, Langfuse, and LangSmith keep a multi-agent
run in one trace: the sub-agent's observations nest inside the currently-active span rather than
starting a fresh, disconnected trace.

<!-- DIAGRAM: left, two disconnected trees (chatbot tree with a dead-end delegate, separate researcher tree); right, one cross-agent tree where the researcher subtree nests under delegate_to_researcher. -->

[View diagram](video_9/diagrams/two-traces-vs-one-cross-agent-tree.mmd)
```

- Diagram slug: `two-traces-vs-one-cross-agent-tree.mmd`
- Diagram path: `plans/module6/video_9/diagrams/two-traces-vs-one-cross-agent-tree.mmd`
- Description: side-by-side contrast. LEFT "Default: two disconnected traces": a chatbot tree (root
  `request` with children `should_delegate` and a dead-end `delegate_to_researcher`) and a SEPARATE
  floating researcher tree (`researcher.run` over `researcher.web_search`, `researcher.retrieve`),
  caption "two agents, two traces: which one made it slow or wrong? the link is gone". RIGHT "Module 6
  v9: one cross-agent tree": one root `request` -> `should_delegate`, `delegate_to_researcher`, and
  UNDER the delegate the researcher subtree `researcher.run` -> `researcher.web_search`,
  `researcher.retrieve`, caption "the sub-agent's spans nest under the delegate call: one tree spanning
  both agents".

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us build the cross-agent nesting in isolation, with no app, just two `with` blocks standing in for
the two agents. We open a `delegate_to_researcher` span (the chatbot's side), and INSIDE it open a
`researcher.run` span (the researcher's side) with two child steps. Because the researcher span opens
while the delegate span is still on the stack, it should nest underneath. We walk the tree to confirm
the researcher's work is now a child of the delegate call.

<!-- on camera: fill this live. The whole trick is: open the researcher span INSIDE the delegate block. Nothing else. The stack from the recap does the nesting for us. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
reset_traces()
# The chatbot's side opens the delegate span; the researcher's side opens its run span INSIDE it.
with trace("delegate_to_researcher", question="latest guidance on statins?"):
    with trace("researcher.run"):
        with trace("researcher.web_search"):
            pass
        with trace("researcher.retrieve"):
            pass

for root in get_trace_tree():
    show_tree(root)
# - delegate_to_researcher
#   - researcher.run
#     - researcher.web_search
#     - researcher.retrieve
print("\nOne tree: the researcher's steps are children of the delegate call.")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (names the two boundary spans)

```markdown
Now we put the two boundary spans into MedAssist's real tracer, `medassist/observability/trace.py`. We
add `delegate_span(question)` (a thin wrapper that opens a span named `delegate_to_researcher`) and
`researcher_span(name)` (a wrapper that opens a span named `researcher.<name>`). Both are just `trace`
under the hood, so they use the SAME open-span stack; naming them gives a delegated turn's tree clear,
readable labels. We also add `find_span(root, name)` to look a span up in a tree (we will use it in the
test). This is the naming half of the after/app delta; the next concept wires them onto the real call
sites.

<!-- on camera: this is the after/app observability/trace.py addition. delegate_span and researcher_span are thin aliases over trace() so cross-agent spans reuse the existing stack; find_span is a depth-first lookup for the test. No new tracing machinery. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the helpers added to observability/trace.py):

```python
# In medassist/observability/trace.py: name the two cross-agent boundary spans + a lookup helper.
def delegate_span(question="", **info):
    # The chatbot's delegate-to-researcher span; the researcher's spans nest under it (v9).
    return trace("delegate_to_researcher", question=question[:80], **info)

def researcher_span(name, **info):
    # One researcher sub-step span; nests under the open delegate_span automatically.
    return trace(f"researcher.{name}", **info)

def find_span(root, name):
    # Depth-first search for the first span named `name` in a trace tree (test / inspection helper).
    if root.name == name:
        return root
    for child in root.children:
        found = find_span(child, name)
        if found is not None:
            return found
    return None
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (how does the researcher's span find its parent?)

```markdown
## Section 2 - Nesting across the agent boundary

We named the two spans, but here is the subtle part: the chatbot and the researcher are decoupled on
purpose. The chatbot never passes a parent id into the researcher; the researcher does not know which
turn it is serving. So when the researcher opens `researcher.run`, how does that span know to attach
under the chatbot's `delegate_to_researcher` span rather than starting a fresh, disconnected root? If we
get this wrong, we are right back to two traces.

<!-- on camera: show the gap. The agents are deliberately decoupled, no parent passed across. Yet we need the researcher's span to land under the delegate span. What makes that happen without coupling the two agents? -->
```

## Cell 13 - Code: Concept B Beat 1 - the lost-parent demo (RUNNABLE, not # None)

This is the felt-pain demo for the nesting problem, fully runnable in BOTH before and after (not a
teaching `# None`). It shows that opening the researcher span OUTSIDE the delegate block makes it a
separate root.

```python
reset_traces()
# Wrong: the researcher span opens AFTER the delegate block has closed -> a separate root.
with trace("delegate_to_researcher"):
    pass
with trace("researcher.run"):
    with trace("researcher.web_search"):
        pass

print("Roots recorded:", [r.name for r in get_trace_tree()])
# Roots recorded: ['delegate_to_researcher', 'researcher.run']
print("Two roots again. The researcher span was opened when the delegate span was no longer on the stack.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (nesting across agents via the open-span stack)

```markdown
The answer needs no new mechanism: it reuses the open-span stack from the integration video. When the
chatbot opens `delegate_span`, that span goes ON the stack. The researcher runs WHILE that span is
still on the stack (same process, same module-level `_STACK`), so when it opens `researcher_span("run")`
the tracer nests it under `_STACK[-1]` (the delegate span) automatically. No parent id crosses the
agent boundary; the shared stack carries the relationship. This is the OpenTelemetry / Langfuse
currently-active-span rule, applied across two agents.

<!-- DIAGRAM: a timeline plus the open-span stack, showing the delegate span pushed by the chatbot, then the researcher span opening while the delegate span is on top, so it nests as a child. -->

[View diagram](video_9/diagrams/delegate-span-nesting-across-agents.mmd)
```

- Diagram slug: `delegate-span-nesting-across-agents.mmd`
- Diagram path: `plans/module6/video_9/diagrams/delegate-span-nesting-across-agents.mmd`
- Description: a sequence / stack diagram. A vertical "open-span stack (_STACK)" column on the right; a
  timeline on the left. Step 1: the chatbot opens `request`, stack = [request]. Step 2:
  `delegate_to_researcher` enters via `delegate_span`, appends to `request.children`, pushes, stack =
  [request, delegate_to_researcher]. Step 3: still inside, the researcher runs (same process, shared
  `_STACK`) and `researcher.run` enters via `researcher_span`, appends to `_STACK[-1].children` (the
  delegate span), pushes, stack = [request, delegate_to_researcher, researcher.run]. Step 4: the
  researcher's own steps open inside `researcher.run`, nest deeper, then pop. Step 5: `researcher.run`,
  then `delegate_to_researcher`, then `request` exit and pop, stack = []. Side note: "no parent id
  crosses the agent boundary; the researcher span just opens while the delegate span is on the stack,
  so trace() nests it as a child. Same currently-active-span rule OpenTelemetry / Langfuse use."

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us prove the nesting with the boundary helpers in isolation. Using `delegate_span` and
`researcher_span` from the recap-style tracer, we open the delegate span and, INSIDE it, run a tiny
stand-in researcher that opens `researcher_span("run")` and a couple of sub-steps. Then we use
`find_span` to confirm the researcher run really is nested under the delegate span (and is not the
delegate span itself).

<!-- on camera: fill this live. Open delegate_span, then INSIDE it call a function that opens researcher_span("run"). Use find_span to confirm researcher.run sits under delegate_to_researcher. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; assumes delegate_span/researcher_span/find_span from the recap):

```python
# Recap-local versions of the helpers from Cell 11, on this notebook's trace()/Span.
def delegate_span(question="", **info):
    return trace("delegate_to_researcher", question=question[:80], **info)
def researcher_span(name, **info):
    return trace(f"researcher.{name}", **info)

def fake_researcher_run():
    with researcher_span("run"):
        with researcher_span("web_search"):
            pass
        with researcher_span("retrieve"):
            pass

reset_traces()
with delegate_span(question="latest guidance on statins?"):
    fake_researcher_run()   # opens its spans while the delegate span is on the stack

delegate = get_trace_tree()[0]
run = find_span(delegate, "researcher.run")
print("delegate root:", delegate.name)
print("researcher.run found under delegate:", run is not None and run is not delegate)
# delegate root: delegate_to_researcher
# researcher.run found under delegate: True
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (wrap the real delegate + research call sites)

```markdown
Now we wire the boundary spans onto MedAssist's real call sites. In `medassist/agents/medassist.py`
`delegate_to_researcher` we wrap the `guarded_research(typed_request)` call in `with
trace.delegate_span(question=question):` so the whole delegate path is one span. In
`medassist/agents/researcher.py` `research` we wrap the `agent.invoke({"messages": [...]})` call in
`with trace.researcher_span("run", question=request.question[:80]):`. Because the researcher runs while
the delegate span is on the stack, its `researcher.run` span nests under the delegate call: a delegated
turn is one cross-agent tree. We change NO other logic (the typed handoff, the guard, the parsing all
stay); we only add the two spans.

<!-- on camera: this is the finished after/app. delegate_to_researcher wraps guarded_research in delegate_span; research wraps agent.invoke in researcher_span("run"). The researcher still runs stateless; the shared _STACK is what stitches the trace across the boundary. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; the two real call sites wrapped):

```python
# --- medassist/agents/medassist.py: wrap the delegate path in the delegate span ---
# from medassist.observability import trace
# def delegate_to_researcher(question, context="", focus=""):
#     request = ResearchRequest(question=question, context=context, focus=focus)
#     typed_request = ResearchRequest.model_validate(request.model_dump())
#     with trace.delegate_span(question=question):          # v9: open the chatbot's delegate span
#         brief = guarded_research(typed_request)           # v8 guard runs the researcher inside it
#     brief = ResearchBrief.model_validate(brief)
#     return _format_brief(brief)

# --- medassist/agents/researcher.py: wrap the researcher loop in the researcher span ---
# from medassist.observability import trace
# def research(request, agent=None):
#     agent = agent if agent is not None else build_researcher()
#     user_turn = _build_user_turn(request)
#     with trace.researcher_span("run", question=request.question[:80]):   # nests under delegate_span
#         result = agent.invoke({"messages": [{"role": "user", "content": user_turn}]})
#     messages = result.get("messages", []) if isinstance(result, dict) else []
#     summary = messages[-1].get("content") if messages else ""
#     citations = _citations_from_messages(messages)
#     return ResearchBrief(question=request.question, summary=str(summary or ""),
#                          citations=citations, confidence=0.8 if citations else 0.4)
```

## Cell 19 - Code: Read one delegated turn's cross-agent trace (RUNNABLE in before and after)

```markdown
To make the payoff concrete we walk a delegated turn's tree built with the boundary helpers and print
it as one story. This is what the instructor reads off the Gradio trace panel on camera: one root, the
chatbot's decision, the delegate call, and the researcher's steps all nested underneath, in order,
timed.
```

```python
reset_traces()
with trace("request", question="latest guidance on statins?"):
    with trace("should_delegate"):
        pass
    with delegate_span(question="latest guidance on statins?"):
        fake_researcher_run()

for root in get_trace_tree():
    show_tree(root)
print("\nOne delegated turn, one tree spanning both agents: what each agent did, in order, with latency.")
```

## Cell 20 - Markdown: Wrap-up and bridge to video 10

```markdown
## Wrap-up

A delegated MedAssist turn now reads as ONE trace spanning both agents.
`medassist/observability/trace.py` gained three thin helpers: `delegate_span(question)` opens the
chatbot's `delegate_to_researcher` span, `researcher_span(name)` opens a `researcher.<name>` span, and
`find_span(root, name)` looks a span up in a tree. `agents/medassist.py` `delegate_to_researcher` wraps
`guarded_research` in `delegate_span`; `agents/researcher.py` `research` wraps the agent loop in
`researcher_span("run")`. Because both reuse the existing open-span stack, the researcher's span nests
under the delegate call automatically: the cross-agent traffic is one tree.

A few things worth keeping in mind:
- The trace tree does not stop at the agent boundary. The sub-agent's spans nest under the parent's
  delegate call, the same way OpenTelemetry, Langfuse, and LangSmith keep a multi-agent run in one
  trace (the sub-agent's observations nest inside the currently-active span).
- No parent id crosses the boundary. The agents stay decoupled; the shared open-span stack carries the
  parent / child relationship for free, so we add no coupling between the chatbot and the researcher.
- Same-process matters. The researcher runs in a worker thread inside the guard, but in the SAME
  process, so the module-level `_STACK` is shared and the nesting holds. If the researcher ever moved
  to another process or service, you would propagate the trace context explicitly (a trace / span id),
  which is exactly what Langfuse and OpenTelemetry do across services.
- One unified trace is how you debug two agents. The common multi-agent failure (Agent A hands thin
  context to Agent B, Agent B answers confidently wrong, no exception raised) is invisible in split
  traces; the cross-agent tree shows whether the chatbot delegated badly or the researcher dug wrong.
- This is still the dependency-free tracer. Module 6.5 swaps it for Langfuse, which nests observations
  the same way (a context manager sets the active observation; everything opened inside becomes its
  child), so the instrumentation does not change.

Next up is video 10, running the two-agent MedAssist in Gradio and scoring it against the Module 4
single-agent baseline on deep and simple probes. The unified cross-agent trace we built here is what
lets the scorecard attribute behavior to the right agent, showing the two-agent setup is stronger on
deep questions without slowing simple ones.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (trace a request across the chatbot and the researcher in ONE view, then wire the two boundary spans into `delegate_to_researcher` and `research`)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`observability/trace.py` adds `delegate_span`, `researcher_span`, `find_span`; `agents/medassist.py` `delegate_to_researcher` wraps `guarded_research` in `delegate_span`; `agents/researcher.py` `research` wraps `agent.invoke` in `researcher_span("run")`)
- [ ] Colab setup: install + imports + key + nested-tracer recap, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`two-traces-vs-one-cross-agent-tree.mmd`, `delegate-span-nesting-across-agents.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain demos (cells 6, 13) and the read-the-tree demo (cell 19) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (plain trace()/Span, no app import); Beat 4 advances MedAssist (`observability/trace.py` helpers + the two real call sites wrapped)
- [ ] Beat 4 references the prior app artifact by exact name (`observability/trace.py` `Span`, `trace`, `_STACK`, `get_trace_tree`; `agents/medassist.py` `delegate_to_researcher`, `guarded_research`; `agents/researcher.py` `research`, `agent.invoke`)
- [ ] app_artifact_in / app_artifact_out stated (in = `observability/trace.py` nested tracer + `delegate_to_researcher` + `research` + `guarded_research`; out = `trace.py` with `delegate_span`/`researcher_span`/`find_span` + the two call sites trace-wrapped)
- [ ] Slides outline present (two groups: one request two agents two traces; nesting across the agent boundary with the existing stack)
- [ ] Dataset: none new; corpus referenced from `assets/medical_textbooks/`, never copied
- [ ] All library versions: no new dependency (stdlib helpers over the video-10 tracer); install line keeps litellm + langgraph already in the stack
- [ ] Recording timing reasonable for one video (~36 min, within 20-40)
- [ ] Bridges to next video in wrap-up (video 10 two-agent-scored: the unified trace attributes scorecard behavior to the right agent)
- [ ] before/app == video 8 after/app, byte-for-byte (the two agents + typed handoff + guard + Module 4 nested tracer, with NO cross-agent span helpers and the delegate / research paths not yet trace-wrapped)
- [ ] after/app is a FULL runnable copy adding the three trace helpers, the two trace-wrapped call sites, and `tests/unit/test_two_agent_trace.py`
- [ ] INTEGRATION VIDEO: primary check is manual via Gradio (a delegated run's trace reads as one story across both agents, V9.3 on-camera); the automated row V9.1/V9.2 is unit-tested with the researcher mocked at the guard's call site (no live call)
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM inside both agents; tracing is stdlib; no Bedrock / SageMaker on the main path
- [ ] AI-tells clean (plain ASCII, no em / en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers / Pluralsight / etc.)

# RESEARCH VALIDATED (June 2026)

1. https://forum.langchain.com/t/how-do-i-filter-traces-to-a-sub-agent-in-a-multi-agent-system - In a LangGraph multi-agent system, a sub-agent (a `create_react_agent`, e.g. `planner_expert`) is traced as a child run inside the parent's trace; you scope to the sub-agent by tagging the agent's graph (`.with_config(tags=[...])`) and filtering on the tag plus `langgraph_node`. Confirms the sub-agent's spans live UNDER the parent run in one trace, which is the cross-agent nesting MedAssist's `delegate_span` / `researcher_span` reproduce.
2. https://edgedelta.com/company/blog/what-is-context-propagation-in-distributed-tracing - Context propagation passes the trace context along a request's execution path as it moves between components, building the causal parent / child relationships so the spans correlate into one trace; a trace context is the breadcrumb (trace + span ids) that links a child span to its parent. This is the rule MedAssist's shared open-span stack applies across the agent boundary (same process, so the stack stands in for explicit id propagation).
3. https://www.manageengine.com/.../context-propagation-failures-in-distributed-tracing.html (search snippet) - When parent span context is lost (often with stateless sub-services), spans become ORPHANS and the trace record is incomplete; the reliability of a distributed trace depends entirely on context propagation linking spans. This is exactly the felt pain: a statelessly-invoked researcher produces an orphan / disconnected trace unless its spans nest under the delegate span.
4. https://www.linkedin.com/.../how-to-trace-and-debug-multi-agent-systems (search snippet) - A core multi-agent failure mode: Agent A passes incomplete or irrelevant context to Agent B, Agent B produces a confident but wrong response, and no exception is raised, no error surfaces. Justifies why one unified cross-agent trace (not a split per-agent trace) is required to localize which agent caused a wrong / slow delegated answer.
5. https://futureagi.substack.com/p/why-do-multi-agent-llm-systems-fail - Research shows multi-agent LLM systems fail 41 to 86 percent of the time in production, broken down into root-cause failure modes; diagnosing them starts at the trace. The stat that motivates this video's felt-pain framing (a request now spans two agents, so the trace must too).
6. https://langfuse.com/docs/observability/features/instrumentation (search snippet) - Langfuse lets you nest a decorator-created observation inside a context manager (and mix manual spans with native integrations); a context manager creates a span and sets it as the active observation, so observations created inside become its children. This is the same context-manager / currently-active-span nesting MedAssist uses, and confirms Module 6.5's Langfuse swap will not change how the two agents are instrumented.
7. https://pypi.org/project/langgraph-prebuilt/ - `create_react_agent` is provided by `langgraph.prebuilt` (langgraph-prebuilt, latest release May 11, 2026); confirms the researcher and chatbot agent constructors MedAssist imports are current and the import path is unchanged for this slice.

