# Module 4 Video 11: A Cost and Latency Budget for the Whole Agent - Build Plan

sub_folders: [app, notebooks, slides]
slug: cost-latency-budget

## Context

At the start of this video MedAssist is the ONE integrated agent built across Module 4. Every turn
flows through a single entry point, `medassist/agent/medassist.py` `run_medassist(user_message)`,
which: resets tracing, opens ONE end-to-end trace `with trace.request_trace("request", ...)` (video
10), screens the message with `guardrails/policy.py` `check_input` inside a `guardrail_input` span
(video 9), routes the question with `agent/routing.py` `route_source` inside a `routing` span (video
7), builds the one agent with `build_medassist()` (the full tool set from `tools/agent_tools.py`, the
one `agent/system_prompt.py` `SYSTEM_PROMPT`, the grounding policy, PII-safe memory), invokes it
inside a `model_call` span, then screens the reply with `check_output` inside a `guardrail_output`
span. Observability already records ONE trace TREE per request: `medassist/observability/trace.py`
gives each `Span` a `children` list, keeps a module-level `_STACK` of open spans so each `trace`
nests under the span on top (or becomes a root), `request_trace("request")` opens the one root, and
`get_trace_tree()` returns it. Each span carries its own `latency_s` (set in `trace.__exit__` from
`time.perf_counter()`). The Gradio chat window from Module 1 is still the live front end.

The felt problem: the trace now shows each step's LATENCY, but nothing watches the BILL or the
CLOCK while the turn runs, and nothing STOPS a turn that runs away. A react agent (LangGraph
`create_react_agent`) can call the model and several tools in a loop; LangGraph's own default cap is
`recursion_limit=25`, and when it is hit it raises `GraphRecursionError` with the turn already
expensive and the user already waiting. Cost is the same story: the agent that retrieves, web
searches, and calls the model three times in one turn can quietly cost ten times a one-shot answer,
and the practitioner literature is blunt that runaway agent loops are the main driver of surprise
LLM bills, so you set a budget limit in code before costs spiral rather than discovering it on the
invoice. MedAssist has no per-request budget: no dollar cap, no call cap, no wall-clock cap, and no
graceful stop. It records what a turn cost AFTER the fact (latency in the trace) but never reads the
cost, never sums it, and never halts before the next expensive call.

The key insight the learner leaves with: a budget is a GUARD you carry through the turn, not a number
you read at the end. You configure caps (max dollars, max calls, max wall-clock seconds), and BEFORE
each model call you ask "am I over budget?"; if yes you stop gracefully instead of spending more. The
two numbers the guard tracks come from two different places, and that distinction is the whole
lesson: COST and TOKENS are NOT hand-derived from token math - LiteLLM already returns them. Every
LiteLLM `completion()` response carries `response._hidden_params["response_cost"]` (a per-call dollar
cost) and an OpenAI-compatible `usage` object with `prompt_tokens` / `completion_tokens` /
`total_tokens`; `litellm.completion_cost(completion_response=response)` and
`litellm.token_counter(model=..., messages=...)` are the fallbacks. LATENCY, by contrast, IS
hand-rolled with `time.perf_counter()` (the highest-resolution wall clock, the right tool for
measuring elapsed time), because no library knows your wall-clock budget. We add a `budget_guard`
context manager to MedAssist that reads cost and tokens FROM LiteLLM, times the request with
`perf_counter`, checks the caps before each call, and produces a `BudgetReport` (dollars, tokens,
latency, calls) the trace or a Gradio panel can show. No new library.

**Coordination with Video 10**: `before/app/` of this video is byte-for-byte equal to video 10's
`after/app/` (the integrated agent whose `run_medassist` opens one end-to-end trace tree, with each
span recording its own `latency_s` via `perf_counter`). This video does not change tracing, routing,
tools, the system prompt, memory, or guardrails; it ADDS a cost/latency budget. So `app_artifact_in`
of video 11 equals `app_artifact_out` of video 10: `run_medassist` wrapped in `request_trace`, plus
the nested `observability/trace.py` (`Span.children`, `_STACK`, `request_trace`, `get_trace_tree`).
The budget reads the same `perf_counter` latency the trace already uses, so cost/latency becomes a
property of the one end-to-end trace, not a separate measurement.

**Coordination with Video 12**: this video hands forward `agent/budget.py` `budget_guard` /
`BudgetConfig` / `BudgetReport`, so the integrated agent stays affordable and responsive. Video 12
(finished-medassist-scored) runs the full probe set against the Module 1 baseline in Gradio; the
budget guard means the scorecard run cannot blow up on one runaway probe, and the per-request
cost/latency report is part of what the finished MedAssist demonstrates next to the baseline.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM inside the agent. The budget
  mechanic reads cost/tokens from LiteLLM-shaped response objects; in the notebook those are mocked
  (a `SimpleNamespace` with `_hidden_params={"response_cost": ...}` and a `usage` object) so the
  demos are deterministic and offline. On camera the integrated app uses the real model; the unit
  layer mocks the response so there are no live calls.
- **Library choices**: NO new dependency. Cost and tokens come from LiteLLM, already in the stack
  since Module 2 (`response._hidden_params["response_cost"]`, the `usage` object, with
  `litellm.completion_cost` / `litellm.token_counter` as fallbacks). Latency is the Python standard
  library only (`time.perf_counter`). The guard itself is `dataclasses` + a context manager. The
  install line keeps `litellm` + `langgraph` already present, unpinned by design.
- **Dataset / source choices**: none new. The corpus stays referenced from repo-root
  `assets/medical_textbooks/` (gitignored); this video adds no data.
- **App artifact**: carried IN = `agent/medassist.py` `run_medassist` (wrapped in `request_trace`,
  video 10) + `observability/trace.py` nested tracer (`Span.children`, `_STACK`, `request_trace`,
  `get_trace_tree`, each span timed with `perf_counter`); produced OUT = `agent/budget.py` exposing
  `BudgetConfig` (max_cost_usd / max_calls / max_latency_s caps), `BudgetReport` (cost_usd,
  prompt_tokens, completion_tokens, total_tokens, latency_s, calls, capped, cap_reason), the
  `budget_guard` context manager (`record_call(response)` reads LiteLLM cost+usage,
  `over_budget() -> (bool, reason)` checks the caps, `cap(reason)` marks a halt, `report()` returns
  the `BudgetReport`), and module-level `_cost_from_response` / `_usage_from_response` helpers; plus
  `tests/unit/test_budget.py`.
- **Diagram index**:
  - Concept A (cost/tokens come FROM LiteLLM, latency is hand-rolled): `cost-tokens-latency-sources.mmd`
    - Diagram slug: `cost-tokens-latency-sources.mmd`
    - Diagram path: `plans/module4/video_11/diagrams/cost-tokens-latency-sources.mmd`
    - Description: a sourcing diagram showing where each budget number comes from. A central
      `BudgetReport` box (cost_usd, prompt/completion/total tokens, latency_s, calls). On the LEFT, a
      `LiteLLM completion() response` box with two outputs feeding the report: `_hidden_params
      ["response_cost"]` -> cost_usd (with a dashed fallback arrow `litellm.completion_cost
      (completion_response=...)`), and `usage` object (`prompt_tokens`, `completion_tokens`,
      `total_tokens`) -> the token fields. On the RIGHT, a `time.perf_counter()` clock box with an
      arrow `end - start` -> latency_s, labeled "hand-rolled (no library knows your wall-clock
      budget)". A caption: "cost + tokens are READ from LiteLLM, never derived from token math;
      latency is the only number we measure ourselves". Teaching point: two numbers, two sources -
      do not reinvent what LiteLLM already returns.
  - Concept B (the budget guard: check caps BEFORE each call, stop gracefully): `budget-guard-loop.mmd`
    - Diagram slug: `budget-guard-loop.mmd`
    - Diagram path: `plans/module4/video_11/diagrams/budget-guard-loop.mmd`
    - Description: a flowchart of one turn under `budget_guard`. Enter the `with budget_guard
      (BudgetConfig(max_cost_usd, max_calls, max_latency_s)):` block, which starts the `perf_counter`
      clock. A loop: a decision diamond `over_budget()?` reading three caps (calls >= max_calls,
      cost >= max_cost_usd, elapsed >= max_latency_s). If NO -> make the model call ->
      `record_call(response)` adds the LiteLLM cost + token usage -> back to the diamond. If YES ->
      `cap(reason)` marks `capped=True` with the reason -> stop gracefully (return the best-so-far
      answer, do not raise). On block exit, `report()` returns the `BudgetReport`. A side note ties
      `max_calls` to LangGraph's own `recursion_limit=25` default (we cap sooner, on purpose). A
      caption: "ask BEFORE the next call, not after the bill". Teaching point: a budget is a guard
      checked before each call, so the turn halts cheaply instead of failing expensively.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` with `build_medassist(tools=None, specialists=None)` (the one
  integrated agent) and `run_medassist(user_message) -> str` that resets tracing, opens
  `with trace.request_trace("request", question=...)`, and runs `guardrail_input` / `routing` /
  `model_call` / `guardrail_output` each inside its own `trace` child span (videos 9 and 10). At this
  point `run_medassist` does NOT read cost, sum tokens, or cap anything.
- `medassist/observability/trace.py` (video 10, nested): `Span(name, latency_s, info, children)`; a
  `_STACK` of open spans; `reset_traces()`, `trace` (context manager / decorator) timing each step
  with `time.perf_counter()`; `request_trace(name)` opening the one root; `get_trace_tree()` and the
  flat `get_traces()`.
- The rest of the Module 4 app (tools, RAG sources, routing, system prompt, mem0 + PII filter,
  guardrails) and the Gradio app, all unchanged by this video. No `agent/budget.py` exists yet.

What `after/app/` must add this video (the delta over `before/app/`):
- Add a NEW module `medassist/agent/budget.py` that measures and caps a request's cost + latency,
  reading cost/tokens FROM LiteLLM (never hand-derived) and timing with `time.perf_counter()`:
  - `BudgetConfig` (frozen dataclass): the per-request caps `max_cost_usd: float | None = 0.05`,
    `max_calls: int | None = 5`, `max_latency_s: float | None = 15.0`. `None` means uncapped for
    that dimension.
  - `BudgetReport` (dataclass): what a request actually cost - `cost_usd`, `prompt_tokens`,
    `completion_tokens`, `total_tokens`, `latency_s`, `calls`, `capped: bool`, `cap_reason: str`.
  - `_cost_from_response(response) -> float`: read `response._hidden_params["response_cost"]`; if
    absent, fall back to `litellm.completion_cost(completion_response=response)`. Never derived from
    token math.
  - `_usage_from_response(response) -> tuple[int, int, int]`: read `(prompt_tokens,
    completion_tokens, total_tokens)` off the response `usage` object (dict- or attribute-shaped).
  - `budget_guard` (context manager): `__enter__` starts the `perf_counter` clock; `__exit__` records
    final `latency_s`. `record_call(response)` increments `calls` and adds the LiteLLM cost + token
    usage. `over_budget() -> (bool, reason)` checks the three caps (calls, accumulated cost, elapsed
    latency) so the caller stops BEFORE the next call. `cap(reason)` sets `capped=True` +
    `cap_reason`. `report() -> BudgetReport` returns the totals for the trace or a UI panel.
- Add `tests/unit/test_budget.py` (LiteLLM mocked via fake response objects, no live call):
  - `test_normal_request_passes_with_cost_and_latency_recorded` (V11.2): a normal request is not
    capped; `record_call` on a fake response (`_hidden_params={"response_cost": 0.002}`,
    `usage` with prompt/completion tokens) makes the report show `calls == 1`, `cost_usd == 0.002`,
    `prompt_tokens == 100`, `completion_tokens == 40`, `total_tokens == 140`, `latency_s >= 0.0`,
    `capped is False`.
  - `test_request_over_cost_budget_is_capped_gracefully` (V11.2): one pricey call pushes accumulated
    cost past `max_cost_usd`; `over_budget()` returns `(True, reason)` with `max_cost_usd` in the
    reason; `cap(reason)` sets `capped=True`.
  - `test_request_over_call_cap_is_capped` (V11.2): reaching `max_calls` makes `over_budget()` true
    with `max_calls` in the reason (halt before another call).
  - `test_cost_fallback_to_completion_cost` (V11.1): with `_hidden_params={}` and `litellm` mocked,
    cost falls back to `litellm.completion_cost(completion_response=...)`.
- `after/app/` stays a FULL runnable copy of the whole package.

This delta exactly realizes Beat 4 of both concepts: Concept A wires `_cost_from_response` /
`_usage_from_response` / `record_call` + `BudgetReport` (read cost+tokens from LiteLLM, time with
`perf_counter`); Concept B wires `BudgetConfig` + `over_budget` / `cap` (check the caps before each
call, stop gracefully). Both reference the prior `agent/medassist.py` `run_medassist` and
`observability/trace.py` (the `perf_counter` latency the budget reuses) by exact name. The budget is
the GUARD a caller carries around the model calls inside the integrated agent; the trace tree from
video 10 is where its report is read.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Two numbers, two sources (do not reinvent the bill):
- Slide 1: "The trace shows latency. Who is watching the bill?" - the hook. Video 10 gave each span a
  latency; an integrated agent can call the model and tools several times a turn, but nothing reads
  the dollar cost or sums the tokens.
- Slide 2: The problem felt - one turn that retrieves, web searches, and calls the model three times
  quietly costs ten times a one-shot answer. Hand-deriving cost from token counts is the wrong fix:
  it duplicates LiteLLM's pricing table and drifts the moment prices change.
- Slide 3: The concept + diagram - cost and tokens are READ from LiteLLM, never derived. Every
  LiteLLM response carries `_hidden_params["response_cost"]` and an OpenAI-compatible `usage` object
  (`prompt_tokens` / `completion_tokens` / `total_tokens`); `completion_cost` and `token_counter`
  are the fallbacks. Latency is the only number we measure ourselves, with `time.perf_counter()`.
  Presents `cost-tokens-latency-sources.mmd`.
- Slide 4: Bridge into the build - we build a `BudgetReport` and a `record_call(response)` that pulls
  cost + token usage straight off the LiteLLM response and times the request with `perf_counter`.

Group 2 - A budget is a guard, checked before each call:
- Slide 5: "Stop before the bill, not after" - the hook. A react agent loops; LangGraph's own default
  cap is `recursion_limit=25` and hitting it raises `GraphRecursionError` after the turn is already
  expensive and slow.
- Slide 6: The problem felt - a budget you only read at the END cannot prevent anything. By the time
  you know the turn cost too much or took too long, the money is spent and the user has waited. The
  runaway-agent-loop is the main driver of surprise LLM bills; you set the limit in code before costs
  spiral.
- Slide 7: The concept + diagram - a budget is a GUARD carried through the turn. Configure caps (max
  dollars, max calls, max wall-clock seconds); BEFORE each model call ask `over_budget()`; if yes,
  `cap(reason)` and stop gracefully (return the best answer so far, do not raise). We cap sooner than
  LangGraph's 25 on purpose. Presents `budget-guard-loop.mmd`.
- Slide 8: Bridge into the build - we add `agent/budget.py` with `BudgetConfig`, `over_budget`, and
  `cap`, then name the limit: this guard lives around the model calls inside the one integrated
  agent, its report attaches to the video-10 trace tree, and video 12 runs the full probe scorecard
  with this guard keeping every probe affordable.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_11/before/notebooks/cost_latency_budget.ipynb`
- **After notebook (solved)**:    `module_4/video_11/after/notebooks/cost_latency_budget.ipynb`
- **Before app (full copy)**:     `module_4/video_11/before/app/`  (== video 10 after/app)
- **After app (full copy)**:      `module_4/video_11/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_11/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, mock-LiteLLM-response helper) | 5 min | Code (runnable) |
| Section 1: Concept A - Two numbers, two sources (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - The budget guard (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta) + wrap-up | 7 min | Live app code + bridge |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `cost_latency_budget.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the
before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after
copy fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None`
cell is preceded by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - A Cost and Latency Budget for the Whole Agent 💰

MedAssist is now one integrated agent, and video 10 gave every step its own latency in a single trace
tree per request. But an agent that calls the model and several tools in one turn can quietly get
slow and expensive, and nothing today watches the bill or the clock WHILE the turn runs, or stops a
turn that runs away. In this notebook we add a per-request budget: caps on dollars, calls, and
wall-clock seconds, checked BEFORE each model call so the agent stops gracefully instead of spending
more.

What we cover:
1. Two numbers, two sources: cost and tokens are READ from LiteLLM (never hand-derived); latency is
   the one number we measure ourselves with `time.perf_counter()`.
2. The budget guard: configure caps, ask `over_budget()` before each call, and stop gracefully,
   producing a `BudgetReport` the trace or a Gradio panel can show.

Learning objective: measure a request's end-to-end cost and latency by reading LiteLLM's
`response_cost` + `usage` and timing with `perf_counter`, then cap the turn against a `BudgetConfig`
so MedAssist stays affordable and responsive, and wire it as `medassist/agent/budget.py`.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

The budget mechanic is pure standard-library Python (`dataclasses`, `time.perf_counter`) plus the
numbers LiteLLM already returns, so there is nothing new to install. We bring in `getpass` for the
OpenAI key only because the real integrated agent calls the model on camera; the budget logic itself
makes no model call, so the demos below use a small MOCK of a LiteLLM response (a `SimpleNamespace`
with `_hidden_params={"response_cost": ...}` and a `usage` object) and stay deterministic and
offline.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q litellm langgraph
```

## Cell 3 - Code: Imports + key (RUNNABLE in before and after)

```python
import os
import time
from getpass import getpass
from types import SimpleNamespace
from dataclasses import dataclass, field

# The integrated MedAssist agent calls the OpenAI model on camera (via LiteLLM). The budget mechanic
# in this notebook reads numbers off a response object and makes no model call, so the key is only
# for the live app demo.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

MODEL = "gpt-4o-mini"
```

## Cell 4 - Code: A mock LiteLLM response helper (RUNNABLE in before and after)

```markdown
LiteLLM returns the cost and tokens for every call on the response object: a per-call dollar cost in
`response._hidden_params["response_cost"]` and an OpenAI-compatible `usage` object with
`prompt_tokens`, `completion_tokens`, and `total_tokens`. So we never have to compute cost ourselves.
To keep this notebook offline and deterministic we build a tiny stand-in with that exact shape; the
real app reads it off a live `litellm.completion(...)` response.
```

```python
def fake_litellm_response(cost, prompt, completion):
    """A LiteLLM-shaped response: response_cost in _hidden_params + a usage object."""
    return SimpleNamespace(
        _hidden_params={"response_cost": cost},
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )

demo = fake_litellm_response(0.002, 100, 40)
print("response_cost:", demo._hidden_params["response_cost"])
print("usage:", demo.usage.prompt_tokens, demo.usage.completion_tokens, demo.usage.total_tokens)
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (the trace times steps but never reads the bill)

```markdown
## Section 1 - Two numbers, two sources

Video 10 gave each span its latency, so the trace can tell us a turn took, say, 1.8 seconds. But it
never reads the DOLLAR cost and never sums the TOKENS. An agent that retrieves, web searches, and
calls the model three times in one turn can cost ten times a one-shot answer, and we would not know.
The tempting fix is to compute cost ourselves from the token counts and a price-per-token table. That
is the WRONG fix: it duplicates LiteLLM's pricing, and it silently drifts the moment OpenAI changes a
price.

<!-- on camera: this is the felt pain. The trace shows time, not money. And do not hand-roll cost from tokens - that is a second copy of the price list waiting to go stale. LiteLLM already returns the cost; we just have to read it. -->
```

## Cell 6 - Code: Concept A Beat 1 - the hand-rolled-cost trap demo (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (NOT a teaching `# None`). It
shows hand-derived cost drifting from the cost LiteLLM actually reports the moment a price changes.

```python
# The naive way: derive cost from tokens with a hardcoded price (drifts when prices change).
PRICE_IN, PRICE_OUT = 0.00000015, 0.00000060   # a guess we have to maintain by hand
resp = fake_litellm_response(0.002, 100, 40)    # what LiteLLM actually reports for this call
hand_rolled = resp.usage.prompt_tokens * PRICE_IN + resp.usage.completion_tokens * PRICE_OUT
print("hand-rolled cost:      $%.6f" % hand_rolled)
print("LiteLLM response_cost: $%.6f" % resp._hidden_params["response_cost"])
print("\nTwo numbers that should be one. The hand-rolled table is a maintenance trap;")
print("LiteLLM already returns the authoritative cost on every response.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (where each budget number comes from)

```markdown
The fix is to stop computing cost and start READING it. Two of the three budget numbers come straight
off the LiteLLM response: the dollar cost from `_hidden_params["response_cost"]` (with
`litellm.completion_cost(completion_response=...)` as a fallback) and the token counts from the
`usage` object (`prompt_tokens` / `completion_tokens` / `total_tokens`). Only the third number,
LATENCY, do we measure ourselves, because no library knows YOUR wall-clock budget. We time it with
`time.perf_counter()`, the highest-resolution wall clock, the right tool for measuring elapsed time.

<!-- DIAGRAM: a BudgetReport in the center; on the left a LiteLLM response feeding cost (from _hidden_params, fallback completion_cost) and tokens (from usage); on the right a perf_counter clock feeding latency. -->

[View diagram](video_11/diagrams/cost-tokens-latency-sources.mmd)
```

- Diagram slug: `cost-tokens-latency-sources.mmd`
- Diagram path: `plans/module4/video_11/diagrams/cost-tokens-latency-sources.mmd`
- Description: a sourcing diagram. A central `BudgetReport` box (cost_usd, prompt/completion/total
  tokens, latency_s, calls). LEFT, a `LiteLLM completion() response` box with two outputs:
  `_hidden_params["response_cost"]` -> cost_usd (dashed fallback arrow
  `litellm.completion_cost(completion_response=...)`), and `usage` (`prompt_tokens`,
  `completion_tokens`, `total_tokens`) -> the token fields. RIGHT, a `time.perf_counter()` clock box
  with `end - start` -> latency_s, labeled "hand-rolled (no library knows your wall-clock budget)".
  Caption: "cost + tokens are READ from LiteLLM, never derived from token math; latency is the only
  number we measure ourselves".

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us read the two LiteLLM numbers in isolation, with no app and no caps yet. Write two tiny
readers: one that pulls the dollar cost from `response._hidden_params["response_cost"]`, and one that
pulls `(prompt, completion, total)` off `response.usage`. Run them against the mock response so we see
the numbers come straight off the object, not from any math of ours.

<!-- on camera: fill this live. The whole point: cost is a lookup on _hidden_params, tokens are a lookup on usage. No arithmetic over a price table. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def cost_of(response):
    return float(response._hidden_params["response_cost"])

def tokens_of(response):
    u = response.usage
    return u.prompt_tokens, u.completion_tokens, u.total_tokens

r = fake_litellm_response(0.002, 100, 40)
print("cost:   $%.6f" % cost_of(r))
print("tokens:", tokens_of(r))
# cost:   $0.002000
# tokens: (100, 40, 140)
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (the BudgetReport + record_call half)

```markdown
Now we put those readers into MedAssist's real budget module, `medassist/agent/budget.py`. We define
a `BudgetReport` dataclass (cost_usd, prompt/completion/total tokens, latency_s, calls, capped,
cap_reason) and two module-level helpers, `_cost_from_response` (with the
`litellm.completion_cost(completion_response=...)` fallback when `_hidden_params` lacks the cost) and
`_usage_from_response`. Then `record_call(response)` on the guard accumulates one call's cost and
tokens into the report. This is the "read the numbers from LiteLLM" half of the after/app delta; the
next concept adds the caps.

<!-- on camera: this is the after/app budget.py reading half. _cost_from_response with the completion_cost fallback, _usage_from_response, and record_call summing into BudgetReport. We never compute cost from tokens. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the read/report half of after/app budget.py):

```python
# In medassist/agent/budget.py: read cost + tokens from LiteLLM into a BudgetReport.
@dataclass
class BudgetReport:
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    calls: int = 0
    capped: bool = False
    cap_reason: str = ""

def _cost_from_response(response):
    hidden = getattr(response, "_hidden_params", None) or {}
    cost = hidden.get("response_cost")
    if cost is not None:
        return float(cost)
    try:
        import litellm
        return float(litellm.completion_cost(completion_response=response) or 0.0)
    except Exception:
        return 0.0

def _usage_from_response(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    g = lambda n: int(getattr(usage, n, 0) or 0)
    return g("prompt_tokens"), g("completion_tokens"), g("total_tokens")

# record_call (a method on budget_guard, built next concept) does:
#   self._report.calls += 1
#   self._report.cost_usd += _cost_from_response(response)
#   p, c, t = _usage_from_response(response)
#   self._report.prompt_tokens += p; self._report.completion_tokens += c; self._report.total_tokens += t
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (reading cost after the fact prevents nothing)

```markdown
## Section 2 - A budget is a guard, checked before each call

Reading the numbers is only half a budget. If we only read the cost and latency at the END of the
turn, we cannot PREVENT anything: by the time we know the turn cost too much or took too long, the
money is spent and the user has waited. A react agent loops, and LangGraph's own safety net,
`recursion_limit=25`, only fires after the turn is already expensive, and then it raises
`GraphRecursionError` rather than returning a graceful answer. A budget that does not stop the work
is just a receipt.

<!-- on camera: show the gap. A report is after-the-fact. To control cost you have to ASK before the next call: am I over budget? And if yes, stop nicely - return the best answer so far, do not crash. -->
```

## Cell 13 - Code: Concept B Beat 1 - the after-the-fact-report demo (RUNNABLE, not # None)

This is the felt-pain demo for the cap problem, fully runnable in BOTH before and after (not a
teaching `# None`). It runs an unbounded loop of cheap calls and only notices the total at the end.

```python
total_cost, calls = 0.0, 0
for _ in range(8):                       # a runaway loop with no cap
    resp = fake_litellm_response(0.01, 200, 80)
    total_cost += resp._hidden_params["response_cost"]
    calls += 1
print("calls made:", calls, " total cost: $%.4f" % total_cost)
print("We only learned it cost $%.4f AFTER making all 8 calls." % total_cost)
print("A report cannot stop spending. We need a check BEFORE each call.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the budget guard loop)

```markdown
The fix is to make the budget a GUARD we carry through the turn. We configure caps in a
`BudgetConfig` (max dollars, max calls, max wall-clock seconds), start a `perf_counter` clock when
the turn begins, and BEFORE each model call ask `over_budget()`: are we at the call cap, the dollar
cap, or the time cap? If not, make the call and `record_call(response)`. If yes, `cap(reason)` and
stop gracefully - return the best answer so far, do not raise. We deliberately cap sooner than
LangGraph's `recursion_limit=25`, because a medical assistant should be cheap and responsive.

<!-- DIAGRAM: a loop - over_budget()? no -> call -> record_call -> back; yes -> cap(reason) -> stop gracefully; perf_counter starts on enter, report() on exit. -->

[View diagram](video_11/diagrams/budget-guard-loop.mmd)
```

- Diagram slug: `budget-guard-loop.mmd`
- Diagram path: `plans/module4/video_11/diagrams/budget-guard-loop.mmd`
- Description: a flowchart of one turn under `budget_guard`. Enter
  `with budget_guard(BudgetConfig(max_cost_usd, max_calls, max_latency_s)):` -> start the
  `perf_counter` clock. Loop: decision diamond `over_budget()?` reading three caps
  (`calls >= max_calls`, `cost >= max_cost_usd`, `elapsed >= max_latency_s`). NO -> model call ->
  `record_call(response)` adds LiteLLM cost + tokens -> back to the diamond. YES -> `cap(reason)`
  sets `capped=True` with the reason -> stop gracefully (return best-so-far, do not raise). On exit,
  `report()` returns the `BudgetReport`. Side note: `max_calls` vs LangGraph `recursion_limit=25` (we
  cap sooner, on purpose). Caption: "ask BEFORE the next call, not after the bill".

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us build the guard in isolation. Keep a running cost and call count and a `perf_counter` start
time. Write `over_budget()` that returns `(True, reason)` if any cap is reached, and a loop that asks
it before each call, records the call when allowed, and breaks with a reason when not. Run it with a
tight dollar cap so we watch it stop AFTER the call that crosses the line and BEFORE the next one.

<!-- on camera: fill this live. The two pieces: over_budget() checks calls/cost/elapsed against the caps; the loop asks it BEFORE each call and breaks gracefully. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
max_cost, max_calls = 0.025, 10
cost, calls, capped, reason = 0.0, 0, False, ""
start = time.perf_counter()

for _ in range(20):
    # ask BEFORE the next call
    if calls >= max_calls:
        capped, reason = True, "max_calls"; break
    if cost >= max_cost:
        capped, reason = True, "max_cost_usd"; break
    resp = fake_litellm_response(0.01, 200, 80)   # the model call
    cost += resp._hidden_params["response_cost"]; calls += 1

print("calls:", calls, " cost: $%.4f" % cost, " capped:", capped, " reason:", reason)
print("elapsed: %.4f s" % (time.perf_counter() - start))
# stopped after cost crossed $0.025, before spending more
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (budget_guard wraps the model calls)

```markdown
Now we finish MedAssist's real budget module and name where it lives. In `medassist/agent/budget.py`
we add `BudgetConfig` (the caps), and the `budget_guard` context manager: `__enter__` starts the
`perf_counter` clock, `__exit__` records final `latency_s`, `record_call(response)` accumulates the
LiteLLM cost + tokens (Concept A), `over_budget()` checks the three caps before the next call, and
`cap(reason)` plus `report()` finish the `BudgetReport`. The guard is carried around the model calls
inside the one integrated agent (`agent/medassist.py` `run_medassist`), and its report attaches to
the video-10 trace tree, so cost/latency is a property of the same end-to-end trace.

<!-- on camera: this is the finished after/app budget.py. BudgetConfig caps; budget_guard with __enter__/__exit__ timing via perf_counter, record_call, over_budget, cap, report. It wraps the model calls inside run_medassist; the report lands on the trace. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the finished after/app budget.py guard + caps):

```python
# --- medassist/agent/budget.py: the caps + the guard that completes the budget ---
@dataclass(frozen=True)
class BudgetConfig:
    max_cost_usd: float | None = 0.05
    max_calls: int | None = 5
    max_latency_s: float | None = 15.0

class budget_guard:
    def __init__(self, config=None):
        self.config = config or BudgetConfig()
        self._report = BudgetReport()
        self._start = 0.0
    def __enter__(self):
        self._start = time.perf_counter()
        return self
    def __exit__(self, et, e, tb):
        self._report.latency_s = time.perf_counter() - self._start
        return False
    def _elapsed(self):
        return time.perf_counter() - self._start if self._start else 0.0
    def record_call(self, response):
        self._report.calls += 1
        self._report.cost_usd += _cost_from_response(response)
        p, c, t = _usage_from_response(response)
        self._report.prompt_tokens += p
        self._report.completion_tokens += c
        self._report.total_tokens += t
    def over_budget(self):
        cfg = self.config
        if cfg.max_calls is not None and self._report.calls >= cfg.max_calls:
            return True, f"max_calls={cfg.max_calls} reached"
        if cfg.max_cost_usd is not None and self._report.cost_usd >= cfg.max_cost_usd:
            return True, f"max_cost_usd={cfg.max_cost_usd} reached"
        if cfg.max_latency_s is not None and self._elapsed() >= cfg.max_latency_s:
            return True, f"max_latency_s={cfg.max_latency_s} reached"
        return False, ""
    def cap(self, reason):
        self._report.capped = True
        self._report.cap_reason = reason
    def report(self):
        if self._report.latency_s == 0.0:
            self._report.latency_s = self._elapsed()
        return self._report

# Carried around the model calls inside agent/medassist.py run_medassist (the one entry point):
#   guard = budget_guard(BudgetConfig(max_cost_usd=0.05, max_calls=5, max_latency_s=10.0))
#   with guard:
#       over, why = guard.over_budget()
#       if over:
#           guard.cap(why)              # stop gracefully, return best-so-far
#       else:
#           resp = litellm.completion(...)
#           guard.record_call(resp)
#   report = guard.report()             # attach to the video-10 trace tree / a Gradio panel
```

## Cell 19 - Code: Read one request's budget report (RUNNABLE in before and after)

```markdown
To make the payoff concrete we run one turn through a `budget_guard` with the finished code in this
notebook's namespace: a couple of mock calls, a cap check before each, and the final report. This is
what the instructor reads off the Gradio panel on camera: dollars, tokens, latency, calls, and
whether the turn was capped.
```

```python
guard = budget_guard(BudgetConfig(max_cost_usd=0.05, max_calls=5, max_latency_s=10.0))
with guard:
    for _ in range(3):
        over, why = guard.over_budget()
        if over:
            guard.cap(why); break
        guard.record_call(fake_litellm_response(0.002, 100, 40))
r = guard.report()
print("cost: $%.4f" % r.cost_usd, " tokens:", r.total_tokens, " calls:", r.calls)
print("latency: %.4f s" % r.latency_s, " capped:", r.capped, r.cap_reason)
print("\nOne request, one budget report: dollars, tokens, latency, and calls, checked before each call.")
```

## Cell 20 - Markdown: Wrap-up and bridge to video 12

```markdown
## Wrap-up

MedAssist now has a per-request cost and latency BUDGET. `medassist/agent/budget.py` exposes
`BudgetConfig` (the caps: max dollars, max calls, max wall-clock seconds), `BudgetReport` (what the
turn actually cost), and the `budget_guard` context manager. `record_call(response)` READS the dollar
cost from `response._hidden_params["response_cost"]` (falling back to
`litellm.completion_cost(completion_response=...)`) and the token counts from the `usage` object - it
never derives cost from token math. `over_budget()` checks the three caps BEFORE the next call so the
turn stops gracefully with `cap(reason)` instead of spending more, and latency is timed with
`time.perf_counter()`. The guard wraps the model calls inside the one entry point `run_medassist`,
and its report attaches to the video-10 trace tree, so cost/latency is a property of the same
end-to-end trace.

A few things worth keeping in mind:
- Read cost, do not derive it. LiteLLM returns `response_cost` and a `usage` object on every call;
  re-deriving cost from a hand-kept price table duplicates LiteLLM's pricing and goes stale the
  moment a price changes. `completion_cost(completion_response=...)` and `token_counter(...)` are the
  sanctioned fallbacks.
- Check before, not after. A budget read at the end is a receipt; a budget checked with
  `over_budget()` before each call is a control. Cap sooner than LangGraph's `recursion_limit=25`
  default, which only fires after the turn is already expensive (and raises rather than degrading).
- Stop gracefully. When over budget, return the best answer so far with a note, do not raise. A
  medical assistant that says "I capped this to stay responsive" beats one that crashes mid-turn.
- Latency is wall clock. Use `time.perf_counter()` (highest-resolution, monotonic), not `time.time()`
  which can jump when the system clock changes; the budget reuses the exact clock the trace spans
  already use.
- Tune the caps to the use case. The defaults (`$0.05`, 5 calls, 15 s) are a starting point; a
  cheaper model or a stricter SLA moves them. `None` means uncapped for that one dimension.

Next up is video 12, the finished MedAssist in Gradio, scored. We run the full probe set against the
Module 1 baseline; this budget guard means no single runaway probe can blow up the scorecard run, and
each turn's cost/latency report is part of what the finished MedAssist shows next to the baseline.
That closes the loop on the very first demo video of the course.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (measure end-to-end cost/latency by reading LiteLLM `response_cost` + `usage` and timing with `perf_counter`, then cap the turn against a `BudgetConfig` so MedAssist stays affordable and responsive, wired as `agent/budget.py`)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (new `agent/budget.py`: `BudgetConfig`, `BudgetReport`, `_cost_from_response`, `_usage_from_response`, `budget_guard` with `record_call`/`over_budget`/`cap`/`report`; carried-in `agent/medassist.py` `run_medassist` + `observability/trace.py` `perf_counter` latency)
- [ ] Colab setup: install + imports + key + mock-LiteLLM-response helper, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`cost-tokens-latency-sources.mmd`, `budget-guard-loop.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain demos (cells 6, 13) and the read-the-report demo (cell 19) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (plain readers / a tiny loop, no app import); Beat 4 advances MedAssist (`agent/budget.py` read half, then caps + guard)
- [ ] Beat 4 references the prior app artifact by exact name (`agent/medassist.py` `run_medassist`; `observability/trace.py` `perf_counter` latency / the video-10 trace tree; LiteLLM `response_cost` / `usage` / `completion_cost`)
- [ ] app_artifact_in / app_artifact_out stated (in = `run_medassist` wrapped in `request_trace` + nested `trace.py`; out = `agent/budget.py` `BudgetConfig`/`BudgetReport`/`budget_guard` + `tests/unit/test_budget.py`)
- [ ] Slides outline present (two groups: two numbers two sources; a budget is a guard checked before each call)
- [ ] Dataset: none new; corpus referenced from `assets/medical_textbooks/`, never copied
- [ ] All library versions: no new dependency (cost/tokens from LiteLLM already in the stack; latency from stdlib `perf_counter`); install line keeps litellm + langgraph, unpinned by design
- [ ] Recording timing reasonable for one video (~36 min, within 20-40)
- [ ] Bridges to next video in wrap-up (video 12 finished-medassist-scored: full probe scorecard vs Module 1 baseline, the budget keeps each probe affordable)
- [ ] before/app == video 10 after/app, byte-for-byte (the integrated agent with one end-to-end trace tree and per-span `perf_counter` latency, no budget yet)
- [ ] after/app is a FULL runnable copy adding `agent/budget.py` and `tests/unit/test_budget.py`
- [ ] INTEGRATION VIDEO: primary check is manual via Gradio (the bot stays responsive; cost/latency visible in trace or panel, V11.3 on-camera); the automated rows V11.1/V11.2 are unit-tested with LiteLLM mocked (no live call)
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM inside the agent; cost/tokens read from LiteLLM; latency from stdlib; no Bedrock/SageMaker on the main path
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://docs.litellm.ai/docs/completion/token_usage - LiteLLM returns `response_cost` in all calls, accessible as `response._hidden_params["response_cost"]`; `completion_cost(completion_response=response)` returns the overall USD cost for a given LLM API call (combining token_counter and cost_per_token), and `token_counter(model=..., messages=...)` returns the token count using the model-specific tokenizer (tiktoken fallback). This is the exact "read cost + tokens from LiteLLM, never hand-derive" mechanism `_cost_from_response` / `_usage_from_response` implement, with `completion_cost` as the documented fallback.
2. https://docs.litellm.ai/docs/completion/output - LiteLLM returns an OpenAI-compatible `usage` object on every completion with `prompt_tokens`, `completion_tokens`, and `total_tokens`; by default token usage is returned in all completion requests. Confirms the `usage` fields `_usage_from_response` reads and the `BudgetReport` token fields.
3. https://www.braintrust.dev/blog/track-llm-token-usage - Prompt bloat, context-window pressure, and runaway agent loops all increase token usage; per-step visibility (prompt vs completion vs context window) is the basis for cost control. Justifies the felt-pain framing that an integrated agent calling the model and tools per turn can quietly get expensive, and that you track prompt/completion tokens separately.
4. https://www.braintrust.dev/blog/track-llm-costs - LLM cost tracking breaks when the provider invoice is the only source of truth; per-user, per-feature, and per-agent-run attribution must be captured in code at call time. Supports building a per-request `BudgetReport` rather than relying on the after-the-fact invoice, and capturing cost at `record_call` time.
5. https://langchain-ai.github.io/langgraph/troubleshooting/errors/GRAPH_RECURSION_LIMIT/ - LangGraph's default `recursion_limit` is 25; when an agent loop reaches it, LangGraph raises `GraphRecursionError` rather than returning gracefully, and the limit is set via the `recursion_limit` key in the run config. This is the real loop-cap MedAssist's `max_calls` cap sits in front of (we cap sooner and degrade gracefully instead of raising).
6. https://docs.python.org/3/library/time.html#time.perf_counter - `time.perf_counter()` returns the value of a performance counter, the clock with the highest available resolution to measure a short duration; it is monotonic and includes time elapsed during sleep, which is exactly what a wall-clock latency budget needs. Justifies hand-rolling latency with `perf_counter` (not deriving it, and not using `time.time()` which can jump on a clock change).
7. https://peps.python.org/pep-0418/ - PEP 418 added `time.monotonic()` and `time.perf_counter()` specifically because `time.time()` is not monotonic and can move backward when the system clock is adjusted; `perf_counter` is the recommended performance/benchmarking clock. Confirms the wrap-up note that latency uses `perf_counter`, not `time.time()`.
8. https://www.learnbyexample.org/python-time-module/ - `time.perf_counter()` provides the highest available resolution in wall-clock time, ideal for precise benchmarking of code segments, measured as `end - start` around the block. Matches the budget guard's `__enter__`/`__exit__` `perf_counter` timing and `_elapsed()`.
