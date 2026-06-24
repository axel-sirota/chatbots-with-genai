# Module 2 Video 11: See Inside the Agent, Observability - Cell-by-Cell Plan

sub_folders: [app, notebooks, slides]
slug: observability

## Context

By the start of this video MedAssist is a production-leaning LangGraph agent. The prior video (v10
error-handling) produced the hardened agent: `medassist/agent/graph.py` exposes `build_agent(...)`
and `run_agent(user_message)` (the LangGraph react agent over `web_search`, `file_search`, and the
small utilities), every model call routes through `medassist/llm/client.py` `chat()` (LiteLLM), and
`medassist/agent/hardening.py` wraps tools in `safe_tool` and the model call in `with_retries` plus
an iteration cap. The agent retries, degrades gracefully, and will not loop forever.

What it still cannot do is tell you what it did. When a run is slow, wrong, or expensive, the agent
is a black box: you cannot see which step ran, how long each took, or how many tokens (and dollars)
the model call burned. You are debugging by print statement and guesswork.

This video adds the one capability that turns the black box into glass: lightweight tracing. We add
a new `medassist/observability/` package whose `trace.py` records one Span per step (a model call, a
tool call) with the step name, its measured latency, and any token/cost info we have. `trace` works
as BOTH a context manager (wrap a model call inline) and a decorator (wrap a whole tool function).
Spans collect in an in-memory list you read after a run with `get_traces()`, cleared per run with
`reset_traces()`. It is deliberately dependency-free; Module 6.5 later swaps this exact surface for a
compliance-grade Langfuse audit trail without changing how the agent is instrumented.

The key insight the learner leaves with: observability is not a heavy platform you bolt on at the
end. It is one small span per step (name, latency, tokens, cost) captured where the work happens. A
trace is just a list of those spans, and once you have it you can debug and budget the agent instead
of guessing.

**Coordination with Video 10**: `before/app/` for this video equals `after/app/` of video 10,
byte-for-byte. It contains the hardened LangGraph agent (`build_agent`, `run_agent`, `graph.py`),
the LiteLLM `chat()` call layer, and `agent/hardening.py` (`safe_tool`, `with_retries`, the
iteration cap). We do not change the agent's behavior here; we only observe it.
`app_artifact_in` of this video equals `app_artifact_out` of video 10 (the hardened
`run_agent` agent path).

**Coordination with Video 12**: this video hands forward the instrumented agent. Video 12 points the
Module 1 Gradio UI at `run_agent` and scores it against the Module 1 baseline; the traces captured
here are what would let you inspect latency and cost behind that scored run. The Module 6.5 epilogue
later upgrades `observability/trace.py` to Langfuse, keeping the same `trace` surface.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work)
- **LLM**: OpenAI gpt-4o-mini per the manifest, via LiteLLM (`litellm.completion`) from Module 2 on
- **Library choices**: standard library only for the tracer (`time.perf_counter`, `functools`,
  `dataclasses`); `litellm` (already in the app) exposes `response.usage` and
  `litellm.completion_cost(response)` so a span can record real token/cost. No new third-party
  dependency this video; `langgraph` and `litellm` are already installed from earlier videos.
- **Dataset / source choices**: no dataset this video. The medical corpus under repo-root `assets/`
  is referenced only by `file_search` as before; tracing does not touch it.
- **App artifact**: carried IN = `run_agent`, `build_agent`, `graph.py`, `chat()` (LiteLLM),
  `safe_tool`, `with_retries`; produced OUT = the same `run_agent` agent now instrumented, plus a
  new `medassist/observability/` package (`trace.py` exposing `trace`, `Span`, `reset_traces`,
  `get_traces`; `__init__.py`).
- **Diagram index**:
  - Diagram slug: `agent_black_box.mmd`
  - Diagram path: `plans/module2/video_11/diagrams/agent_black_box.mmd`
  - Description: a before/after side-by-side. Left ("black box"): a user question goes into one
    opaque box labeled "agent run" and an answer comes out; a magnifying glass bounces off the box,
    with question marks for "which step? how long? how many tokens? what cost?". Right ("traced"):
    the same run with the box opened into an ordered list of spans (model_call, tool:web_search,
    model_call, tool:file_search, model_call -> answer), each span annotated with latency and
    tokens/cost, so the same questions now have answers.
  - Diagram slug: `span_capture.mmd`
  - Diagram path: `plans/module2/video_11/diagrams/span_capture.mmd`
  - Description: a flowchart of one step being traced. Enter `with trace("model_call", model=...)`
    -> record `start = perf_counter()` -> run the wrapped work (the LiteLLM call or the tool) ->
    on exit compute `latency = perf_counter() - start` -> build a `Span(name, latency_s, info)` ->
    append it to the in-memory `_TRACES` list. A side branch shows the decorator form
    (`@trace("web_search")`) reaching the same append path via `__call__`. A note shows `info`
    carrying `tokens` and `cost` pulled from `response.usage` / `completion_cost`.
  - Diagram slug: `trace_hooks_in_graph.mmd`
  - Diagram path: `plans/module2/video_11/diagrams/trace_hooks_in_graph.mmd`
  - Description: a diagram of WHERE the trace hooks sit in the agent path. The LangGraph react agent
    loop is drawn (agent node -> model call -> optional tool node -> observe -> back), and overlaid
    are the trace points: a context-manager span around each model call in `chat()`, and a decorator
    span around each tool function (`web_search`, `file_search`, utilities). An arrow shows every
    span flowing into the one `_TRACES` list that `get_traces()` returns after `run_agent` finishes,
    with `reset_traces()` called at the start of the run.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- The hardened LangGraph agent: `medassist/agent/graph.py` with `build_agent(tools, prompt)` and
  `run_agent(user_message)`, over `web_search`, `file_search`, and the utilities.
- `medassist/llm/client.py` `chat(messages)` and `chat_with_tools(messages, tools)` routing every
  model call through `litellm.completion` (provider swappable by the config model string).
- `medassist/agent/hardening.py`: `safe_tool` (a raising tool yields a clean error string),
  `with_retries` (retry-with-backoff around the model call), and the iteration cap.
- The Module 1 tools and memory unchanged: `web_search`, `file_search`, `SYSTEM_PROMPT`,
  the messages-list helpers.

What `after/app/` must add this video:
- A new package `medassist/observability/`:
  - `observability/__init__.py`: a docstring stating Module 2 ships a small dependency-free tracer
    (step name, latency, optional token/cost) that Module 6.5 upgrades to Langfuse; the trace
    surface stays.
  - `observability/trace.py`: a module-level in-memory `_TRACES: list[Span]`; a `@dataclass Span`
    with `name: str`, `latency_s: float = 0.0`, `info: dict` (default factory); `reset_traces()`
    (clears `_TRACES`); `get_traces() -> list[Span]` (returns a copy); and a `trace` class that is
    BOTH a context manager (`__enter__`/`__exit__` measure latency with `time.perf_counter()` and
    append a `Span`) AND a decorator (`__call__` wraps a function so each call is traced). `trace`
    takes `name` plus arbitrary `**info` keyword metadata (for example `model=...`, `tokens=...`,
    `cost=...`).
- Instrument the existing agent path (V11.2): wrap the model call inside `chat()` /
  `chat_with_tools()` in `llm/client.py` with `with trace("model_call", model=settings.model_id, ...)`
  pulling token/cost from the LiteLLM response, and decorate the agent's tool functions in
  `graph.py` with `@trace("web_search")` / `@trace("file_search")` (and the utilities), so running a
  turn through `run_agent` populates `_TRACES` with one span per model call and per tool call. The
  new pieces build on the prior artifacts by exact name: `chat()` and `chat_with_tools()` in
  `llm/client.py`, and the tool functions registered in `graph.py` build_agent's `DEFAULT_TOOLS`.

app_artifact_in: run_agent, build_agent, graph.py, chat (LiteLLM), safe_tool, with_retries
app_artifact_out: run_agent (now instrumented), medassist.observability.trace (trace, Span, reset_traces, get_traces)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept,
plus a hook, a take-home, and a bridge.

- Slide 1 (hook): "Your agent works. But when it misbehaves, can you see why?" One line: a hardened
  agent that still cannot tell you which step ran, how long, or what it cost.
- Slide 2 (problem felt): the black box. A slow or expensive run with no way to attribute the time
  or the dollars. The learner should feel that retries and guardrails did not make the agent
  inspectable.
- Slide 3 (Concept A, the agent as a black box): observability means one span per step (name,
  latency, tokens, cost); a trace is just the ordered list of those spans. Carries the
  `agent_black_box` diagram.
- Slide 4 (Concept B, capturing a span): a context manager or decorator measures latency with
  `perf_counter`, reads token/cost from the LiteLLM response, and appends a `Span` to an in-memory
  list you read after the run. Carries the `span_capture` diagram.
- Slide 5 (where the hooks sit): the trace points in the LangGraph agent path, a span around each
  model call and each tool call, all flowing into one `_TRACES` list. Carries the
  `trace_hooks_in_graph` diagram.
- Slide 6 (take-home): production observability practices. Attribute latency per step, attach token
  and cost to the model span, correlate across the agent chain, and use a real backend
  (OpenTelemetry GenAI conventions, Langfuse) when you outgrow an in-memory list. Instrument one
  workflow end to end first.
- Slide 7 (bridge): next we run the whole agent in Gradio and score it against the Module 1 baseline
  (Video 12); the traces here are what let you inspect latency and cost behind that scored run.
  Module 6.5 later upgrades this tracer to Langfuse without changing the trace surface.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_11/before/notebooks/observability.ipynb`
- **After notebook (solved)**:    `module_2/video_11/after/notebooks/observability.ipynb`
- **Before app (full copy)**:     `module_2/video_11/before/app/`  (== video 10 after/app)
- **After app (full copy)**:      `module_2/video_11/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_11/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, keys) | 3 min | Code (runnable) |
| Section 1: Concept A - the agent is a black box | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept B - capture a span (latency, tokens, cost) | 11 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Wire trace into the agent path (after/app delta) | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 4: Wrap-up and bridge to Gradio scoring | 3 min | Markdown + run by hand |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `observability`. The before copy ships every teaching code cell as a bare
`# None`; the after copy fills each one with the runnable reference shown below under "after fill".
Setup cells (installs, imports, keys) are fully runnable in BOTH copies. The notebook is the
explainer layer; the real instrumentation lands in `after/app/` (the App Delta above).

## Cell 0 - Markdown: Title and Overview

```markdown
# 🔭 MedAssist Video 11: See Inside the Agent with Observability

Our agent retries, refuses unsafe requests, and will not loop forever. But when a run is slow,
wrong, or expensive, it is a black box: we cannot see which step ran, how long it took, or how many
tokens and dollars it cost. In this notebook we add lightweight tracing, one small span per step,
that turns the agent from a black box into something we can debug and budget.

**Learning objectives**
- Feel why a hardened agent is still hard to debug without tracing (the black box problem).
- Build a `trace` that works as a context manager and a decorator, recording a span with the step
  name, its latency, and token/cost from the LiteLLM response.
- Wire `trace` into the MedAssist agent path so running a turn produces one span per model call and
  per tool call, readable with `get_traces()`.

MedAssist answers are informational, not diagnostic. Tracing records timing and cost, not patient
content; in Module 6.5 we upgrade it to a compliance-grade Langfuse audit trail.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

Tracing itself needs no new library, it is pure standard library. We install the agent stack we have
used all along (LiteLLM and LangGraph) so the notebook can run a real agent turn, then load the
OpenAI key with getpass so nothing secret is typed into a cell.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# The tracer is standard-library only. We install the agent stack so we can trace a real turn.
!pip install -q "litellm>=1.55" "langgraph>=0.6"
```

## Cell 3 - Code: Imports + key + LiteLLM client (runnable in before and after)

```python
import os
import time
import getpass
import functools
from dataclasses import dataclass, field

import litellm
from litellm import completion

# Load the OpenAI key with getpass so it never appears in the notebook.
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")

MODEL = "openai/gpt-4o-mini"  # LiteLLM model string (provider/model), per the manifest
print("Setup complete. LiteLLM ready; tracer uses only the standard library.")
```

## Cell 4 - Markdown: Concept A Beat 1 - Problem (the agent is a black box)

```markdown
## Section 1: The agent is a black box

We hardened the agent in the last video: it retries, refuses, and caps its own iterations. But run
it on a real question and ask the obvious operational questions, which step was slow? how many
tokens did the model call use? what did this turn cost? You cannot answer any of them. The agent
returns one final string and nothing about how it got there.

Let us feel that. We will run a normal model call and see that all we get back is the answer text,
no timing, no per-step breakdown, no cost we can act on.

<!-- on camera: stress that retries and guardrails made the agent SAFE, not OBSERVABLE. Those are
     different problems, and this video fixes the second one. -->
```

## Cell 5 - Code: Concept A Beat 1 - runnable naive example (NOT # None, it runs)

```python
# A normal model call. Notice what we get back, and what we do NOT get back.
resp = completion(
    model=MODEL,
    messages=[{"role": "user", "content": "In one sentence, what is hypertension?"}],
)
print("ANSWER:", resp.choices[0].message.content)
# We have an answer. But how long did it take? How many tokens? What did it cost?
# Nothing in this print tells us. That is the black box we are about to open.
```

## Cell 6 - Markdown: Concept A Beat 2 - Diagram (the black box)

```markdown
<!-- DIAGRAM: agent_black_box -->

The diagram below contrasts the agent as a black box (a question in, an answer out, every internal
step invisible) with the same run traced (the box opened into an ordered list of spans, each with its
latency and token/cost). Observability is the move from the left picture to the right one.

[View diagram](diagrams/agent_black_box.mmd)
```

## Cell 7 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: time one call by hand

Before any structure, let us answer just one of those questions by hand: how long did the call take?
We wrap the same model call in a manual `perf_counter` timer. This is the raw idea a span will
package up. No app, no decorator, just a start time, the work, and an elapsed time.

<!-- on camera: perf_counter is the monotonic, high-precision clock; time.time can go backwards and
     must not be used for latency. Keep it to the two lines and the subtraction. -->
```

## Cell 8 - Code: Concept A Beat 3 - isolated demo (bare # None teaching cell)

```python
# None
```

```
# after fill (instructor reference):
start = time.perf_counter()
resp = completion(
    model=MODEL,
    messages=[{"role": "user", "content": "In one sentence, what is a fever?"}],
)
latency_s = time.perf_counter() - start
print(f"latency: {latency_s:.3f}s")
print("answer:", resp.choices[0].message.content)
# That elapsed time is the first thing a span will capture, automatically, for every step.
```

## Cell 9 - Markdown: Concept A Beat 4 - app-build lead-in (the Span shape)

```markdown
### Build the Span the app will use

Now we give that idea a shape MedAssist can reuse everywhere. A `Span` is one traced step: a `name`,
its `latency_s`, and an open `info` dict for extras like the model, token counts, and cost. We also
add a module-level list `_TRACES` to collect spans, plus `reset_traces()` to clear it at the start of
a run and `get_traces()` to read it after. This is exactly what lands in
`medassist/observability/trace.py` in the app.

<!-- on camera: this is the data model. The dataclass is the same one the app ships; we are writing
     the app's Span here in the notebook first so the idea is concrete before we wire it in. -->
```

## Cell 10 - Code: Concept A Beat 4 - app build (bare # None teaching cell)

```python
# None
```

```
# after fill (instructor reference; mirrors medassist/observability/trace.py):
_TRACES = []

@dataclass
class Span:
    """One traced step."""
    name: str
    latency_s: float = 0.0
    info: dict = field(default_factory=dict)

def reset_traces():
    """Clear the recorded spans (call at the start of a run)."""
    _TRACES.clear()

def get_traces():
    """Return the spans recorded so far."""
    return list(_TRACES)

print("Span model ready. This is the in-memory trace store the app will use.")
```

## Cell 11 - Markdown: Concept B Beat 1 - Problem (timing every step by hand does not scale)

```markdown
## Section 2: One trace tool for every step

Timing one call by hand was fine. But the agent makes many model calls and many tool calls per turn,
and we want a span for each without copying `perf_counter` lines everywhere, and without forgetting
to record tokens and cost. We need ONE reusable thing we can wrap around any step: a model call
inline, or a whole tool function.

Let us feel the duplication first: imagine adding the manual timer to the model call AND to
web_search AND to file_search AND to every utility. That is the boilerplate a single `trace` removes.

<!-- on camera: name the two ergonomics we want, a context manager for an inline block, and a
     decorator for a whole function. One class will do both. -->
```

## Cell 12 - Markdown: Concept B Beat 2 - Diagram (capturing a span)

```markdown
<!-- DIAGRAM: span_capture -->

The diagram below shows one step being traced: enter the trace, record the start time, run the
wrapped work, on exit compute the latency, build a Span with the name and any info (tokens, cost),
and append it to the in-memory list. The decorator form reaches the same append path.

[View diagram](diagrams/span_capture.mmd)
```

## Cell 13 - Markdown: Concept B Beat 3 - isolated demo lead-in (LiteLLM gives us tokens and cost)

```markdown
### Isolated demo: read tokens and cost from one response

Latency we can measure ourselves; tokens and cost we read from the response. LiteLLM returns
`response.usage` (prompt, completion, and total tokens) on every call, and
`litellm.completion_cost(response)` returns the dollar cost. In isolation, let us pull both off a
single call, the `info` a span will carry for a model step.

<!-- on camera: point out this is provider-agnostic; LiteLLM normalizes usage and cost across
     OpenAI, Anthropic, Bedrock, so the same span fields work after a provider swap. -->
```

## Cell 14 - Code: Concept B Beat 3 - isolated demo (bare # None teaching cell)

```python
# None
```

```
# after fill (instructor reference):
resp = completion(
    model=MODEL,
    messages=[{"role": "user", "content": "Name one symptom of dehydration."}],
)
usage = resp.usage
cost = litellm.completion_cost(resp)
print("total_tokens:", usage.total_tokens)
print("cost_usd:", round(cost, 6))
# These two values are exactly what a model_call span records in its info dict.
```

## Cell 15 - Markdown: Concept B Beat 4 - app-build lead-in (the trace context manager + decorator)

```markdown
### Build the trace tool the app ships

Now the reusable tool. `trace` is a small class that is BOTH a context manager and a decorator. As a
context manager it times the block and appends a Span on exit; as a decorator it wraps a function so
every call is traced. It takes a `name` and arbitrary `**info` (so a model span can pass
`model=`, `tokens=`, `cost=`). This is the `trace` in `medassist/observability/trace.py`.

<!-- on camera: __enter__ records start, __exit__ appends the Span (and returns False so it never
     swallows an exception), __call__ wraps a function by reusing the context manager. Same object,
     two ways to use it. -->
```

## Cell 16 - Code: Concept B Beat 4 - app build (bare # None teaching cell)

```python
# None
```

```
# after fill (instructor reference; mirrors medassist/observability/trace.py trace):
class trace:
    """Trace a step. Use as a context manager or a decorator."""

    def __init__(self, name, **info):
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

# Quick proof both forms record a span:
reset_traces()
with trace("model_call", model=MODEL):
    completion(model=MODEL, messages=[{"role": "user", "content": "say ok"}])

@trace("fake_tool")
def fake_tool(q):
    return "ok"

fake_tool("hi")
for s in get_traces():
    print(s.name, round(s.latency_s, 3), s.info)
```

## Cell 17 - Markdown: Section 3 Beat 1 - Problem (a span tool nobody calls traces nothing)

```markdown
## Section 3: Wire trace into the MedAssist agent

A trace tool that nobody calls records nothing. To make the real agent observable we have to put the
hooks where the work happens: a span around each model call, and a span around each tool. We do not
change what the agent does, only observe it. This is the after/app delta for this video.

Recall the agent path we are instrumenting: `run_agent(user_message)` builds the LangGraph agent in
`medassist/agent/graph.py`, whose tools are `web_search`, `file_search`, and the utilities, and whose
model calls go through `medassist.llm.client.chat()` (LiteLLM). Those are the exact names the hooks
attach to.

<!-- on camera: stress that instrumentation is additive. The agent behaves identically; we only
     learn what it did. -->
```

## Cell 18 - Markdown: Section 3 Beat 2 - Diagram (where the hooks sit)

```markdown
<!-- DIAGRAM: trace_hooks_in_graph -->

The diagram below shows where the trace hooks sit in the agent path: a context-manager span around
each model call in `chat()`, a decorator span around each tool function in `graph.py`, all flowing
into the one `_TRACES` list that `get_traces()` returns after `run_agent` finishes (with
`reset_traces()` at the start of the run).

[View diagram](diagrams/trace_hooks_in_graph.mmd)
```

## Cell 19 - Markdown: Section 3 Beat 3 - isolated demo lead-in (a model span carrying tokens and cost)

```markdown
### Isolated demo: a model_call span with real token and cost info

Let us combine the pieces in isolation before touching the app: wrap a single model call in
`with trace("model_call", ...)` and pass the tokens and cost from the response into the span's info,
so the recorded span tells the full story of that step. This is exactly what the instrumented
`chat()` will do inside the app.

<!-- on camera: this is the shape of the model_call hook; in the app it lives inside chat() in
     llm/client.py. -->
```

## Cell 20 - Code: Section 3 Beat 3 - isolated demo (bare # None teaching cell)

```python
# None
```

```
# after fill (instructor reference):
reset_traces()
with trace("model_call", model=MODEL) as span:
    resp = completion(model=MODEL, messages=[{"role": "user", "content": "what is a calorie?"}])
    span.info["tokens"] = resp.usage.total_tokens
    span.info["cost"] = round(litellm.completion_cost(resp), 6)

recorded = get_traces()[0]
print(recorded.name, round(recorded.latency_s, 3), recorded.info)
# One span now carries name, latency, tokens, and cost: the whole story of that step.
```

## Cell 21 - Markdown: Section 3 Beat 4 - app-build lead-in (instrument the agent path)

```markdown
### Now we add this to MedAssist

In the app this is two edits, no behavior change. In `medassist/llm/client.py`, `chat()` (and
`chat_with_tools()`) wrap their `litellm.completion(...)` call in `with trace("model_call",
model=settings.model_id)` and record tokens/cost into the span. In `medassist/agent/graph.py`, the
tool functions `web_search` and `file_search` (and the utilities) are decorated with
`@trace("web_search")` / `@trace("file_search")`. Then `run_agent` calls `reset_traces()` at the
start so each turn produces one span per model call and per tool call, readable with `get_traces()`.

The cell below is the in-notebook stand-in: a tiny `run_agent`-style function that calls a traced
model step and a traced tool step, then prints the trace, proving the wiring records a span for each.

<!-- on camera: the real edits live in llm/client.py and graph.py; this cell mirrors them at
     notebook scale using the existing run_agent, chat(), web_search, file_search names. -->
```

## Cell 22 - Code: Section 3 Beat 4 - app build (bare # None teaching cell)

```python
# None
```

```
# after fill (instructor reference; mirrors the after/app instrumentation of run_agent):
@trace("web_search")
def web_search(query):
    return f"(stub results for: {query})"

def traced_run_agent(user_message):
    reset_traces()  # what run_agent does at the start of a turn
    with trace("model_call", model=MODEL) as span:
        resp = completion(model=MODEL, messages=[{"role": "user", "content": user_message}])
        span.info["tokens"] = resp.usage.total_tokens
        span.info["cost"] = round(litellm.completion_cost(resp), 6)
    web_search(user_message)  # a traced tool step
    return resp.choices[0].message.content

answer = traced_run_agent("latest guidance on staying hydrated")
print("ANSWER:", answer, "\n")
for s in get_traces():
    print(f"- {s.name}: {s.latency_s:.3f}s {s.info}")
# In the app, run_agent does exactly this: every model call and tool call leaves a span behind.
```

## Cell 23 - Markdown: Wrap-up and bridge

```markdown
## Wrap-up: the agent is no longer a black box

MedAssist now records a trace for every run: one span per model call and per tool call, each with a
name, a latency, and (for model calls) token and cost info. We can finally answer which step was
slow, how many tokens a turn used, and what it cost, by reading `get_traces()` after the run. The
agent behaves exactly as before; we only made it observable.

**Take-homes for production**
- Attribute latency per step, and attach token and cost to the model span. These are the numbers you
  debug and budget with.
- Keep the trace surface small and stable. Our in-memory list is process-local; a real deployment
  exports spans to a backend.
- When you outgrow the list, adopt OpenTelemetry GenAI conventions or Langfuse. Module 6.5 swaps
  `observability/trace.py` for Langfuse without changing how the agent is instrumented.
- Instrument one workflow end to end before adding dashboards.

**Next (Video 12)**: we point the Module 1 Gradio UI at `run_agent` and score the agent against the
Module 1 baseline on a probe set, in the same chat window we have used all along. The traces we added
here are what let us inspect the latency and cost behind that scored run.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] Colab setup: install + imports + LiteLLM client + getpass, all runnable (Cells 2-3)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 diagrams indexed and referenced in cells)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16, 20, 22)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (run_agent, chat, web_search, file_search, graph.py)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (before-side concept deck)
- [ ] No dataset needed this video; corpus referenced only by file_search as before
- [ ] All library versions pinned to web-verified current stable (litellm, langgraph)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 12 (Gradio scoring) in wrap-up
- [ ] before/app == video 10 after/app, byte-for-byte (recorded above)

# RESEARCH VALIDATED (June 2026)

1. https://docs.litellm.ai/docs/completion/token_usage - LiteLLM returns token usage on every
   completion; `response.usage` exposes prompt_tokens, completion_tokens, total_tokens; the
   `completion_cost` helper returns the USD cost of a call (combining token_counter + cost_per_token).
2. https://docs.litellm.ai/docs/completion/usage - response cost is available via
   `response._hidden_params["response_cost"]` and the response object; usage is returned by default,
   so a span can record real token/cost from a model call.
3. https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/ - the OpenTelemetry GenAI
   semantic conventions standardize per-step spans for model calls and tool calls with name, latency,
   and usage tokens; our in-memory Span(name, latency_s, info) is a teaching-scale version of one
   such span.
4. https://opentelemetry.io/blog/2026/genai-observability/ - in agent traces each tool call, LLM
   invocation, and retrieval step becomes a child span with gen_ai attributes (model, input/output
   tokens, finish reason); this is the production model the course's tracer foreshadows.
5. https://langfuse.com/docs/sdk/python/decorators - Langfuse's Python SDK uses an `@observe`
   decorator AND a context manager that capture inputs, outputs, timings, and errors; identical
   ergonomics to the app's `trace`, validating the Module 6.5 upgrade promise (same trace surface).
6. https://superfastpython.com/time-time-vs-time-perf_counter/ - `time.perf_counter()` is monotonic
   and high-precision and is the correct clock for latency; `time.time()` is non-monotonic and must
   not be used for benchmarking. The app's `trace` uses `perf_counter`, which is correct.
7. https://mlflow.org/articles/top-llm-observability-tools-in-2026-a-pro-guide/ - production
   observability attributes latency per step and attaches token/cost to LLM operations, correlated
   across the agent chain; the take-home guidance to instrument one workflow end to end first.
