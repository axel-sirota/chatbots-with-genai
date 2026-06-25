# Module 4 Video 11: A Cost and Latency Budget for the Whole Agent - Build Plan

sub_folders: [app, notebooks, slides]
slug: cost-latency-budget

## Context

By the start of this video the integrated MedAssist agent is complete and observable, but blind to
what it spends. From video 2 there is ONE entry point, `agent/medassist.py` `build_medassist()`,
driven through `run_medassist(user_message)` (the single answer contract `app.py` `respond()` calls).
From videos 3 to 9 that one agent carries the full tool set (`web_search`, `retrieve`,
`remote_retrieve`, the utilities, optional specialist slots), the one `agent/system_prompt.py`
`SYSTEM_PROMPT`, the grounding/citation policy (`agent/policy.py` `grounding_policy`), source routing
(`agent/routing.py` `route_source`), PII-safe memory (`memory/pii_filter.py` `safe_to_remember`), and
whole-flow guardrails (`guardrails/policy.py` `check_input`/`check_output`). From video 10 the whole
turn already runs inside ONE end-to-end trace: `observability/trace.py` `request_trace`/`trace`/
`reset_traces`/`get_trace_tree`, where each `Span` carries `latency_s`, an `info` dict, and nested
`children`, so a request reads as one story of what fired and in what order.

The gap this video closes: that one trace shows the SHAPE of a request but puts no number on what it
COST or how LONG it took end to end, and sets no ceiling. An integrated agent can call the model and
several tools per question, so it can quietly get slow and expensive without anyone noticing until the
bill arrives. The key insight the learner leaves with: you do not hand-derive cost from token math.
LiteLLM already returns the true per-call cost (`response._hidden_params["response_cost"]`, with
`litellm.completion_cost(completion_response=...)` as the fallback) and the token `usage`
(`prompt_tokens` / `completion_tokens` / `total_tokens`); LATENCY is the one thing you measure
yourself, with `time.perf_counter()` around the turn. You read those true numbers, accumulate them per
request, and set per-request caps (cost, calls, latency) that halt gracefully BEFORE the next call so
the finished system stays affordable and responsive.

**Coordination with Video 10**: `before/app/` of this video is byte-for-byte equal to video 10's
`after/app/`. That state is: the one entry point `agent/medassist.py` `build_medassist`/`run_medassist`
with guardrails wrapping every path; `agent/system_prompt.py` `SYSTEM_PROMPT`; `agent/policy.py`
`grounding_policy`; `agent/routing.py` `route_source`; `memory/pii_filter.py` `safe_to_remember`;
`guardrails/policy.py` `check_input`/`check_output`; and the end-to-end tracing in
`observability/trace.py` (`Span` with `latency_s`/`info`/`children`, `request_trace`, `trace`,
`reset_traces`, `get_trace_tree`). This video ADDS a new module `agent/budget.py`; it reuses the
LiteLLM cost/usage data and the `time.perf_counter` pattern already seen in `trace.py`. None of the
prior modules change. `app_artifact_in` of this video equals `app_artifact_out` of video 10.

**Coordination with Video 12**: this video hands forward `agent/budget.py` with `budget_guard`,
`BudgetConfig`, and `BudgetReport` (the per-request cost/latency surface plus its caps). Video 12
(finished-medassist-scored) runs the full probe set in Gradio against the Module 1 baseline; it adds
`eval/probes.py` and the scorecard view in `app.py`. It does not change `budget.py`; the budget report
is one of the things the finished, scored agent can now show per request.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM (inherited). This video reads LiteLLM's cost and token
  accounting; the notebook MOCKS LiteLLM responses (fake objects with `_hidden_params` and `usage`) so
  it is deterministic and needs no live key, no network, and no spend.
- **Library choices**: this video adds NO new library. Cost and tokens come from LiteLLM (already
  pinned in Module 2); LATENCY uses Python's stdlib `time.perf_counter`. (Step 2 web-validation,
  June 2026, confirmed: cost/tokens are NOT hand-rolled; LiteLLM exposes `response_cost` plus
  `completion_cost`/`token_counter` and the `usage` object.)
- **Dataset / source choices**: none. The notebook uses a couple of fake LiteLLM-style response
  objects so the focus stays on the accounting and the caps, not the corpus.
- **App artifact**: carried IN = `agent/medassist.py` `run_medassist`, `observability/trace.py`
  `request_trace`/`trace`/`Span` (the end-to-end trace the budget numbers attach to). Produced OUT =
  `agent/budget.py` `budget_guard` (context manager) plus `BudgetConfig` (the caps) and `BudgetReport`
  (cost, tokens, latency, calls, capped, cap_reason).
- **Diagram index**:
  - Concept A (where time and tokens go, and reading the true cost from LiteLLM):
    - Diagram slug: `cost-token-waterfall.mmd`
    - Diagram path: `plans/module4/video_11/diagrams/cost-token-waterfall.mmd`
    - Description: A request waterfall showing where latency and tokens go in one MedAssist turn, top
      to bottom: input guardrail (fast, no tokens), source routing (fast, no model tokens), retrieval
      / tool calls (variable latency, on the critical path), the model call (the dominant latency and
      where prompt_tokens + completion_tokens are spent, output tokens costing several times input),
      output guardrail (fast). Beside the model-call row, a callout: cost is NOT hand-derived; it is
      read from LiteLLM as `response._hidden_params["response_cost"]` with
      `litellm.completion_cost(completion_response=...)` as the fallback, and tokens from the response
      `usage` (prompt_tokens / completion_tokens / total_tokens). A side note: latency is the one
      number you measure yourself, with `time.perf_counter()` around the whole turn.
  - Concept B (a per-request budget guard with caps that halt gracefully):
    - Diagram slug: `budget-guard.mmd`
    - Diagram path: `plans/module4/video_11/diagrams/budget-guard.mmd`
    - Description: A loop diagram of one request inside `budget_guard`. ENTER starts the
      `time.perf_counter` clock. Before each model/tool call a decision gate `over_budget()` checks the
      three caps from `BudgetConfig` (max_calls, max_cost_usd, max_latency_s); if any is reached, the
      flow takes the STOP branch to `cap(reason)` (graceful halt, recorded in `BudgetReport`) instead
      of making another call. If under budget, the call runs and `record_call(response)` adds the
      LiteLLM cost + token usage to the running totals; the loop repeats. EXIT stamps the final
      latency. `report()` emits the `BudgetReport` (cost_usd, tokens, latency_s, calls, capped,
      cap_reason) for the trace or a UI panel.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `agent/medassist.py`: `build_medassist()` (the one integrated agent) and `run_medassist(user_message)`
  (the single answer contract), with guardrails wrapping every path and the whole turn already running
  inside `observability/trace.py` `request_trace`.
- `observability/trace.py`: `Span` (with `name`, `latency_s`, `info`, `children`), `request_trace`,
  `trace` (context manager + decorator), `reset_traces`, `get_traces`, `get_trace_tree`.
- `agent/system_prompt.py` `SYSTEM_PROMPT`, `agent/policy.py` `grounding_policy`, `agent/routing.py`
  `route_source`, `memory/pii_filter.py` `safe_to_remember`, `guardrails/policy.py`
  `check_input`/`check_output`; `app.py` `respond()` driving `run_medassist`.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/agent/budget.py` exposing:
  - `BudgetConfig` (frozen dataclass): the per-request caps `max_cost_usd` (default 0.05), `max_calls`
    (default 5), `max_latency_s` (default 15.0); `None` means uncapped for that dimension.
  - `BudgetReport` (dataclass): `cost_usd`, `prompt_tokens`, `completion_tokens`, `total_tokens`,
    `latency_s`, `calls`, `capped`, `cap_reason` - what a request actually spent.
  - `_cost_from_response(response) -> float`: reads `response._hidden_params["response_cost"]`; if
    absent, falls back to `litellm.completion_cost(completion_response=response)`. Never hand-derived.
  - `_usage_from_response(response) -> (prompt, completion, total)`: reads the response `usage` object
    (`prompt_tokens` / `completion_tokens` / `total_tokens`), tolerant of dict or attribute access.
  - `budget_guard` (context manager): `__enter__` starts `time.perf_counter`; `record_call(response)`
    adds one call's LiteLLM cost + tokens to the running totals; `over_budget() -> (bool, reason)`
    checks the caps so the caller stops BEFORE the next call; `cap(reason)` marks a graceful halt;
    `report() -> BudgetReport`; `__exit__` stamps the final `latency_s`.
- `budget.py` imports `litellm` lazily ONLY inside the cost fallback, so the package imports with no
  side effects. It reuses the `time.perf_counter` pattern already in `trace.py`; it reimplements
  nothing. None of the prior modules change. `after/app/` stays a FULL runnable copy.

These map to the DoD V-rows for video 11:
- V11.1: `agent/budget.py` `budget_guard()` measures per-request cost + latency and caps calls
  (model/retrieval/specialist) against a configured budget. Cost/tokens are read from LiteLLM
  (`response_cost` + `usage`, with `completion_cost`/`token_counter` fallbacks), not re-derived;
  LATENCY is hand-rolled with `time.perf_counter()`. No new library.
- V11.2: test - a request over budget is capped/halted gracefully; a normal request passes with its
  cost/latency recorded (`tests/unit/test_budget.py`, LiteLLM mocked via fake response objects).
- V11.3: manual Gradio check (on camera): the bot stays responsive; cost/latency are visible in the
  trace or a panel.

before/app == video 10 after/app byte-for-byte; `app_artifact_in` (this video) == `app_artifact_out`
(video 10). The new `budget.py` builds strictly on top of `run_medassist` and the `time.perf_counter`
pattern from `trace.py`, reading cost/tokens from the LiteLLM responses the agent already produces.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Where time and tokens go (read the true cost from LiteLLM):
- Slide 1: "Our agent works, our trace is beautiful, and we have no idea what it costs." - the hook.
  One question can fan out to the model plus several tool and retrieval calls.
- Slide 2: The problem felt - an integrated agent quietly gets slow and expensive; a single runaway
  session has hit thousands of dollars before anyone noticed. The video 10 trace shows the SHAPE of a
  request but puts no number on cost or end-to-end latency.
- Slide 3: The concept + diagram - break a request down: where does the latency go (model inference
  dominates, retrieval/tool calls sit on the critical path) and where do the tokens go (output tokens
  cost several times input). Do NOT hand-derive cost: read it from LiteLLM. Presents
  `cost-token-waterfall.mmd`.
- Slide 4: Bridge into the build - we read `response._hidden_params["response_cost"]` (with
  `completion_cost` as the fallback) and the `usage` tokens, and time the turn with `perf_counter`.

Group 2 - A budget guard with caps that halt gracefully:
- Slide 5: "Knowing the cost is not enough; you need a ceiling." - the hook.
- Slide 6: The problem felt - without a hard cap, "I'll just check one more time" loops can burn the
  budget; the fix is a token/cost budget per task, not merely an iteration count.
- Slide 7: The concept + diagram - a per-request guard that checks the caps BEFORE the next call and
  halts gracefully (returns a clean stop, not a crash). Presents `budget-guard.mmd`.
- Slide 8: Bridge into the build - we add `agent/budget.py` `budget_guard` with `BudgetConfig` caps and
  a `BudgetReport`; then we see cost/latency for a turn in Gradio.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_11/before/notebooks/cost-latency-budget.ipynb`
- **After notebook (solved)**:    `module_4/video_11/after/notebooks/cost-latency-budget.ipynb`
- **Before app (full copy)**:     `module_4/video_11/before/app/`  (== video 10 after/app)
- **After app (full copy)**:      `module_4/video_11/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_11/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (imports, fake LiteLLM responses) | 3 min | Code (runnable) |
| Section 1: Concept A - where time and tokens go, true cost from LiteLLM (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - a budget guard with caps that halt gracefully (problem + diagram + 2 live-fill cells) | 14 min | Problem + Diagram + 2 `# None` |
| Section 3: Wrap-up, caps in production, take-homes | 4 min | Bridge |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `cost-latency-budget.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the
before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy
fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is
preceded by a short markdown lead-in and an HTML-comment narration cue. To teach the accounting without
a live key or any spend, the notebook uses tiny FAKE LiteLLM-style response objects (with
`_hidden_params` and a `usage` object) so the cost/token reads and the caps are deterministic.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - A Cost and Latency Budget for the Whole Agent 🩺

Our integrated agent answers one question by calling the model and, often, several tools and retrieval
steps. It works, and from the last video we can trace exactly what fired. What we still cannot see is
what a request COST or how LONG it took end to end, and there is no ceiling stopping a request from
quietly getting slow and expensive.

What we cover:
1. Break a request down: where the latency goes (the model call dominates, tool/retrieval calls sit on
   the critical path) and where the tokens go. Read the TRUE per-call cost and token usage from
   LiteLLM instead of hand-deriving them, and time the turn with `time.perf_counter`.
2. Build `agent/budget.py` `budget_guard`: a per-request guard that accumulates cost + tokens + latency
   and caps the work (cost, calls, latency) so the agent halts gracefully before it overruns the budget.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

This notebook is about ACCOUNTING for a request, not about making live calls, so we mock LiteLLM with
tiny fake response objects that carry the same two things a real response carries: a cost in
`_hidden_params["response_cost"]` and a `usage` object with `prompt_tokens`, `completion_tokens`, and
`total_tokens`. In MedAssist these are the real responses returned by `litellm.completion` inside the
agent. We only need the standard library here: `time` for latency and `types.SimpleNamespace` to build
the fakes.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
# Nothing to install for this notebook: the accounting uses only the standard library (time).
# In the real app the cost/token numbers come from litellm (installed back in Module 2); here we mock
# litellm responses so the notebook runs with no key, no network, and no spend.
print("No extra installs needed for the budget notebook.")
```

## Cell 3 - Code: Imports + fake-response helper (RUNNABLE in before and after)

```python
import time
from types import SimpleNamespace

# A LiteLLM-style response carries a per-call cost in _hidden_params and a usage object with token
# counts. We build fakes with exactly that shape so our cost/token reads match the real thing.
def fake_litellm_response(cost, prompt_tokens, completion_tokens):
    return SimpleNamespace(
        _hidden_params={"response_cost": cost},
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )

print("Ready. Using time.perf_counter for latency and fake LiteLLM responses for cost/tokens.")
```

## Cell 4 - Code: A sample request's calls (RUNNABLE in before and after)

```python
# One MedAssist turn can produce several model/tool calls. We stage a few fake responses to stand in
# for the calls a single request makes (a retrieval-grounding call, then the answer call).
sample_calls = [
    fake_litellm_response(cost=0.0018, prompt_tokens=900, completion_tokens=60),   # grounding step
    fake_litellm_response(cost=0.0021, prompt_tokens=1100, completion_tokens=180), # answer step
]
print(f"Staged {len(sample_calls)} fake calls for one request.")
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (a working agent, no price tag)

```markdown
## Section 1 - Where the time and tokens go

Our agent answers, and the trace from last video shows the shape of the request. But the trace puts no
number on the bill. A single question can fan out to the model plus retrieval and tool calls, and
without a price tag a chatty or looping agent gets expensive quietly. A naive instinct is to estimate
cost by counting characters or guessing a token price. Watch why that is the wrong move: the real cost
depends on the model's own pricing and on prompt-vs-completion token split, which LiteLLM already knows.

<!-- on camera: show that eyeballing "this prompt looks short so it is cheap" is guesswork; the model call is where both the latency and the tokens actually go, and LiteLLM already returns the exact cost. -->
```

## Cell 6 - Code: Concept A Beat 1 - guessing cost is wrong (RUNNABLE, not # None)

```python
# The tempting-but-wrong way: guess cost from text length.
prompt_text = "What is a normal resting heart rate?"
guessed = len(prompt_text) / 4 * 0.000001  # a made-up per-"token" price
print(f"Naive guess for the whole request: ${guessed:.6f}")
print("But one request is several calls, output tokens cost several times input, and the price is the")
print("model's, not ours. The real number for one fake call is already on the response:")
print("  response_cost =", sample_calls[0]._hidden_params["response_cost"])
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (the request waterfall + read cost from LiteLLM)

```markdown
So where does it all go? Lay one request out top to bottom: the input guardrail and routing are fast
and spend no model tokens; retrieval and tool calls add variable latency on the critical path; the
model call is the dominant latency and where the prompt and completion tokens are spent (output tokens
cost several times input); the output guardrail is fast again. The crucial habit: do not hand-derive
cost. Read it from LiteLLM - `response._hidden_params["response_cost"]`, with
`litellm.completion_cost(completion_response=...)` as the fallback - and read tokens from the response
`usage`. Latency is the one number you measure yourself.

<!-- DIAGRAM: see cost-token-waterfall.mmd. Walk the request top to bottom (guardrail, routing, retrieval/tools, model call, output guardrail), mark where latency and tokens concentrate, and call out reading cost from LiteLLM and timing with perf_counter. -->

[View diagram](video_11/diagrams/cost-token-waterfall.mmd)
```

- Diagram slug: `cost-token-waterfall.mmd`
- Diagram path: `plans/module4/video_11/diagrams/cost-token-waterfall.mmd`
- Description: A request waterfall showing where latency and tokens go in one MedAssist turn, top to
  bottom: input guardrail (fast, no tokens), source routing (fast, no model tokens), retrieval / tool
  calls (variable latency, on the critical path), the model call (the dominant latency and where
  prompt_tokens + completion_tokens are spent, output tokens costing several times input), output
  guardrail (fast). Beside the model-call row, a callout: cost is NOT hand-derived; it is read from
  LiteLLM as response._hidden_params["response_cost"] with
  litellm.completion_cost(completion_response=...) as the fallback, and tokens from the response usage
  (prompt_tokens / completion_tokens / total_tokens). A side note: latency is the one number you
  measure yourself, with time.perf_counter() around the whole turn.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in (read cost + tokens off a response)

```markdown
Let us read the real numbers off a single response in isolation, no MedAssist app yet. Given one
LiteLLM-style response, pull the cost from `_hidden_params["response_cost"]` and the token counts from
`usage`. This is the exact accounting the budget guard will do per call.

<!-- on camera: fill this live. Read response._hidden_params["response_cost"] for cost and usage.prompt_tokens / completion_tokens / total_tokens for the tokens, then print them. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def read_cost_and_tokens(response):
    cost = response._hidden_params.get("response_cost", 0.0)
    usage = response.usage
    return cost, usage.prompt_tokens, usage.completion_tokens, usage.total_tokens

cost, p, c, t = read_cost_and_tokens(sample_calls[1])
print(f"cost = ${cost:.6f}")
print(f"prompt_tokens = {p}, completion_tokens = {c}, total_tokens = {t}")
print("Read straight from the response. No guessing, no character counting.")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (the cost/usage readers in budget.py)

```markdown
Now the real thing in MedAssist. We start `medassist/agent/budget.py` with the two readers the budget
guard depends on: `_cost_from_response` (reads `response._hidden_params["response_cost"]`, falling back
to `litellm.completion_cost(completion_response=response)` when it is absent, for example in streaming),
and `_usage_from_response` (reads `prompt_tokens` / `completion_tokens` / `total_tokens` off the
response `usage`). These are exactly what `run_medassist` will feed with the responses the agent
already produces.

<!-- on camera: this is the start of after/app budget.py. Point out the cost read with its completion_cost fallback, the usage read tolerant of dict or attribute, and that litellm is imported lazily only inside the fallback so the package imports clean. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app agent/budget.py readers):

```python
def _cost_from_response(response):
    # Read the per-call cost from LiteLLM; completion_cost is the fallback. Never hand-derived.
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
    # Read (prompt, completion, total) tokens from the response usage object.
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return 0, 0, 0
    def _g(name):
        if isinstance(usage, dict):
            return int(usage.get(name, 0) or 0)
        return int(getattr(usage, name, 0) or 0)
    return _g("prompt_tokens"), _g("completion_tokens"), _g("total_tokens")
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (no ceiling, runaway cost)

```markdown
## Section 2 - A budget with caps that halt gracefully

Reading the true cost is half the job. The other half is a ceiling. Most agent loops run "keep calling
tools until the model says it is done", which falls apart when the model is unsure: "I'll just check one
more time" can repeat until the budget is gone. Runaway sessions costing thousands of dollars are a
documented 2026 production reality. Watch a request with no cap accumulate cost call after call, with
nothing to stop it.

<!-- on camera: loop over several fake calls adding up cost with no ceiling; point out there is no point at which anything says "stop, that is enough". -->
```

## Cell 13 - Code: Concept B Beat 1 - unbounded accumulation (RUNNABLE, not # None)

```python
# No ceiling: keep accounting calls and the total just grows.
runaway = [fake_litellm_response(0.02, 2000, 800) for _ in range(6)]
total = 0.0
for i, resp in enumerate(runaway, 1):
    total += resp._hidden_params["response_cost"]
    print(f"after call {i}: ${total:.4f}")
print("Nothing here ever says 'stop'. That is how a request quietly overruns its budget.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the budget guard loop)

```markdown
The fix is a guard around the request that checks the caps BEFORE each call and halts gracefully when
any is reached. We set three caps in a `BudgetConfig`: a max cost, a max number of calls, and a max
latency. Entering the guard starts a `perf_counter` clock; before each call `over_budget()` checks the
caps; if one is hit we take the stop branch and record a graceful cap rather than crash; otherwise the
call runs and we add its LiteLLM cost and tokens to the running total. On exit we stamp the latency and
emit a report.

<!-- DIAGRAM: see budget-guard.mmd. Trace one request: enter (start clock) -> over_budget? -> if yes cap() and stop; if no, run the call, record_call(), loop -> exit (stamp latency) -> report(). -->

[View diagram](video_11/diagrams/budget-guard.mmd)
```

- Diagram slug: `budget-guard.mmd`
- Diagram path: `plans/module4/video_11/diagrams/budget-guard.mmd`
- Description: A loop diagram of one request inside budget_guard. ENTER starts the time.perf_counter
  clock. Before each model/tool call a decision gate over_budget() checks the three caps from
  BudgetConfig (max_calls, max_cost_usd, max_latency_s); if any is reached, the flow takes the STOP
  branch to cap(reason) (graceful halt, recorded in BudgetReport) instead of making another call. If
  under budget, the call runs and record_call(response) adds the LiteLLM cost + token usage to the
  running totals; the loop repeats. EXIT stamps the final latency. report() emits the BudgetReport
  (cost_usd, tokens, latency_s, calls, capped, cap_reason) for the trace or a UI panel.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in (a tiny guard with one cost cap)

```markdown
Let us build the guard idea in isolation first: a tiny class that accumulates cost as calls are
recorded and answers `over_budget()` against a single cost cap. We drive it over the runaway calls and
watch it say "stop" the moment the cap is reached, instead of letting the total grow forever.

<!-- on camera: fill this live. Keep a running cost, add each recorded call's cost, and return True from over_budget once the running cost reaches the cap; loop until it trips, then stop. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
class TinyGuard:
    def __init__(self, max_cost):
        self.max_cost = max_cost
        self.cost = 0.0
    def record(self, response):
        self.cost += response._hidden_params["response_cost"]
    def over_budget(self):
        return self.cost >= self.max_cost

guard = TinyGuard(max_cost=0.05)
for i, resp in enumerate(runaway, 1):
    if guard.over_budget():
        print(f"STOP before call {i}: ${guard.cost:.4f} reached the ${guard.max_cost} cap.")
        break
    guard.record(resp)
    print(f"call {i} ok, running cost ${guard.cost:.4f}")
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (agent/budget.py budget_guard)

```markdown
Now the real budget guard in MedAssist. We finish `medassist/agent/budget.py` with `BudgetConfig` (the
three caps), `BudgetReport` (what a request spent), and `budget_guard`, a context manager that times the
turn with `time.perf_counter`, accumulates cost + tokens through `record_call` (reusing
`_cost_from_response` and `_usage_from_response` from Concept A), checks all three caps in
`over_budget()`, halts gracefully with `cap()`, and emits a `report()`. This is the surface `run_medassist`
wraps a turn in, so cost and latency are visible per request.

<!-- on camera: this is the after/app budget.py. Show __enter__ starting the clock, record_call reusing the Concept A readers, over_budget checking max_calls / max_cost_usd / elapsed latency, cap() recording the reason, and report() returning the BudgetReport. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app agent/budget.py core):

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class BudgetConfig:
    max_cost_usd: float | None = 0.05
    max_calls: int | None = 5
    max_latency_s: float | None = 15.0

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

class budget_guard:
    def __init__(self, config=None):
        self.config = config or BudgetConfig()
        self._report = BudgetReport()
        self._start = 0.0
    def __enter__(self):
        self._start = time.perf_counter()
        return self
    def __exit__(self, exc_type, exc, tb):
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
```

## Cell 19 - Markdown: Drive the real guard over one request (lead-in)

```markdown
With `budget_guard` written, we drive it the way `run_medassist` will: open the guard, check
`over_budget()` before each call, record the call, and read the report at the end. We use the staged
sample calls so it runs deterministically; in the app the same guard wraps the real `litellm.completion`
responses.
```

## Cell 20 - Code: Drive budget_guard over the sample request (RUNNABLE, not # None)

```python
guard = budget_guard(BudgetConfig(max_cost_usd=0.05, max_calls=5, max_latency_s=30.0))
with guard:
    for resp in sample_calls:
        over, reason = guard.over_budget()
        if over:
            guard.cap(reason)
            break
        guard.record_call(resp)
report = guard.report()
print(f"calls={report.calls}  cost=${report.cost_usd:.4f}  total_tokens={report.total_tokens}")
print(f"latency={report.latency_s:.4f}s  capped={report.capped}  reason='{report.cap_reason}'")
```

## Cell 21 - Markdown: Wrap-up and bridge to Video 12

```markdown
## Wrap-up

MedAssist now has a cost and latency budget. We added `medassist/agent/budget.py` with `budget_guard`,
`BudgetConfig`, and `BudgetReport`. The guard reuses the TRUE numbers LiteLLM already returns - the
per-call `response_cost` (with `litellm.completion_cost` as the fallback) and the `usage` tokens - and
measures latency itself with `time.perf_counter`. It checks three caps (cost, calls, latency) BEFORE
each call and halts gracefully with `cap()` rather than crashing, then `report()` gives the trace or a
UI panel the per-request cost, tokens, latency, and call count.

A few things worth keeping in mind:
- Set a budget per task, not just an iteration count. A loop that fits in five calls but each pulls a
  50k-token document is just as dangerous as an infinite loop; cost and tokens are the real ceiling.
- Cost from streaming or some providers may not populate `response_cost`; that is exactly why we keep
  the `litellm.completion_cost(completion_response=...)` fallback. For non-streaming `gpt-4o-mini`
  calls the cost is on the response directly.
- Latency is a distribution, not one number. A single timed turn is illustrative; in production track
  p50 and p99 and watch tail latency separately, and remember tool/retrieval calls sit on the critical
  path.
- Prompt caching is the biggest single cost lever: a properly instrumented, cache-aware agent can cost
  several times less than a naive one. The budget makes the savings visible.
- In production the cap usually lives at a gateway/proxy with per-tenant ceilings and alerts at 50, 80,
  and 100 percent of budget; the per-request guard here is the same idea at the single-request scale.

Next video: we run the FULLY integrated MedAssist on the entire probe set in Gradio, side by side with
the Module 1 baseline, paying off the demo from the very first video of the course. The budget report
from this video is one of the things that finished, scored agent can now show per request.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (measure end-to-end cost + latency from LiteLLM, set per-request caps that halt gracefully)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`agent/budget.py`, `budget_guard`, `BudgetConfig`, `BudgetReport`, `_cost_from_response`, `_usage_from_response`; reuses `run_medassist`, `time.perf_counter` from `trace.py`)
- [ ] Colab setup: imports + fake LiteLLM response helper + staged sample calls, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`cost-token-waterfall.mmd`, `budget-guard.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and proof demos (cells 6, 13, 20) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (read cost/tokens off one response; a TinyGuard with one cost cap, no MedAssist app); Beat 4 advances MedAssist (`agent/budget.py` readers, then `budget_guard`/`BudgetConfig`/`BudgetReport`)
- [ ] Beat 4 references the prior app artifact by exact name (`agent/medassist.py` `run_medassist`, `observability/trace.py` `time.perf_counter` pattern)
- [ ] app_artifact_in / app_artifact_out stated (in = `run_medassist` + `request_trace`/`trace`/`Span`; out = `agent/budget.py` `budget_guard` + `BudgetConfig` + `BudgetReport`)
- [ ] Slides outline present (two groups: where time/tokens go + read cost from LiteLLM; a budget guard with caps that halt gracefully)
- [ ] No new library; uses stdlib `time.perf_counter` + LiteLLM cost/usage (already pinned); notebook mocks LiteLLM responses so it needs no live key or spend
- [ ] LiteLLM cost/token APIs validated against current docs (response_cost in _hidden_params; completion_cost(completion_response=...); token_counter; usage prompt/completion/total)
- [ ] Recording timing reasonable for one video (~34 min, within 20-40)
- [ ] Bridges to next video in wrap-up (finished-medassist-scored)
- [ ] before/app == video 10 after/app, byte-for-byte (one entry point + end-to-end trace present)
- [ ] after/app is a FULL runnable copy with `agent/budget.py` added and the prior modules unchanged

# RESEARCH VALIDATED (June 2026)

1. https://docs.litellm.ai/docs/completion/token_usage - Official LiteLLM docs confirm cost is read via `response._hidden_params["response_cost"]`, `litellm.completion_cost(completion_response=response)` (and the prompt/completion-string form), and `litellm.token_counter(model=, messages=)`; usage carries prompt_tokens/completion_tokens/total_tokens. Basis for `_cost_from_response` and `_usage_from_response` reading from LiteLLM rather than hand-deriving.
2. https://github.com/BerriAI/litellm/issues/16021 - response_cost is NOT reliably populated for streaming (and some providers): in non-streaming mode cost is on the response, in streaming it can be missing. Basis for keeping the `litellm.completion_cost(...)` fallback in `_cost_from_response` and for the notebook using non-streaming responses.
3. https://streamkap.com/resources-and-guides/agent-decision-latency-budget - An agent request's latency breaks down across routing, context retrieval (variable, on the critical path), the model call (the dominant contributor, gpt-4o-mini 150-500ms), and tool execution; retrieval/tool calls can be 40-50% of execution time. Basis for the cost-token-waterfall diagram and Concept A's "where the time and tokens go".
4. https://relayplane.com/blog/agent-runaway-costs-2026 - Runaway cost is a real failure mode (a documented single session reaching thousands of dollars); the fix is a token/cost budget per task, not just an iteration count, with hard caps that return a clean stop so the planner terminates instead of looping. Basis for Concept B's felt pain and the three-cap (cost/calls/latency) BudgetConfig with graceful cap().
5. https://dev.to/alanwest/how-to-stop-your-llm-agent-from-looping-itself-into-oblivion-27eh - Hard iteration caps plus a token budget per task, with the budget hit returning an error to the agent so the bill stops growing, are the standard guardrails against agent loops. Basis for over_budget() being checked BEFORE the next call and cap() recording a graceful halt.
6. https://www.truefoundry.com/blog/rate-limiting-ai-agents-preventing-llm-api-exhaustion - Production budget enforcement uses per-request/per-trace token-budget caps and alerts at 50/80/100 percent of budget at a gateway layer; the same idea scales down to a per-request guard. Basis for the wrap-up take-home on where caps live in production.
