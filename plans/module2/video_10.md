# Module 2 Video 10: Make It Not Break, Errors, Retries, and Limits - Build Plan

## Context

By video 10 MedAssist is already a real agent. From Module 1 it has the persona `SYSTEM_PROMPT`,
the messages-list memory (`new_conversation`, `add_user`, `add_assistant`), and the two tool
functions `web_search` and `file_search`. Module 2 has turned that into an agent: the hand-rolled
loop `run_loop(user_message, max_steps=...)` in `medassist/agent/loop.py`, the LangGraph react agent
`build_agent` / `run_agent` in `medassist/agent/graph.py`, the LiteLLM call layer `chat` /
`chat_with_tools` in `medassist/llm/client.py`, mem0 memory, the small utilities, and, in video 9,
the guardrails `check_input` / `check_output` (returning a `Verdict`) in
`medassist/guardrails/policy.py`. The agent works when everything behaves.

The key insight the learner leaves with: a demo agent assumes the happy path; a production agent
assumes things fail. Tools raise, the API times out or rate-limits, the model emits malformed
arguments, and a loop with no cap quietly burns money forever. We harden the agent against all three
without changing what it can do. We add ONE new module, `medassist/agent/hardening.py`, with two
small helpers (`safe_tool`, `with_retries`), wire `safe_tool` into the loop's tool dispatch, and make
the iteration cap that already exists (the loop's `max_steps`, the LangGraph `recursion_limit`)
explicit and graceful.

**Coordination with Video 9**: `before/app` of video 10 equals `after/app` of video 9 byte-for-byte.
Video 9 added `medassist/guardrails/policy.py` (`check_input`, `check_output`, `Verdict`) wrapping
the agent on input and output. Video 10 carries that whole app in unchanged and adds hardening
beside it; the guardrails and the hardening are independent layers (safety vs reliability).

**Coordination with Video 11**: Video 10 hands forward an agent that does not crash, retries
transient failures, and caps its own iterations. Video 11 (observability) then instruments that same
hardened agent with tracing so every model call, tool call, latency, and cost is visible; the trace
hooks sit around the exact same call sites video 10 just made safe.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM (`from litellm import completion`)
- **Library choices**: litellm (current stable), langgraph 1.x (`from langgraph.prebuilt import
  create_react_agent`, `from langgraph.errors import GraphRecursionError`), openai (current stable);
  no new dependency is added this video (hardening is plain Python: `time`, `typing.Callable`)
- **Dataset / source choices**: none new this video; the agent still uses the MedRAG/textbooks
  corpus through `file_search`, referenced from repo-root `assets/`
- **App artifact**: carried IN = `medassist.guardrails.policy` (`check_input`, `check_output`,
  `Verdict`), `medassist.agent.loop` (`run_loop`, `_run_tool`, `TOOLS`, `DEFAULT_MAX_STEPS`),
  `medassist.agent.graph` (`build_agent`, `run_agent`), `medassist.llm.client` (`chat`,
  `chat_with_tools`); produced OUT = `medassist.agent.hardening` (`safe_tool`, `with_retries`,
  `DEFAULT_RETRIES`, `DEFAULT_BASE_DELAY`) plus `loop._run_tool` now wrapping each tool in `safe_tool`
- **Diagram index**:
  - Diagram slug: `failure_paths.mmd`
    Diagram path: `plans/module2/video_10/diagrams/failure_paths.mmd`
    Description: a flow of an agent turn with the three failure paths branching off and each routing
    to its fallback. The happy path goes user -> agent -> tool -> observe -> answer. Branch A: the
    tool raises, safe_tool catches it and returns a clean "Error running <tool>" string back into
    the loop so the model can react. Branch B: the model call errors transiently, with_retries waits
    base_delay * 2**attempt and retries, then after the cap re-raises into a graceful "could not
    complete". Branch C: the loop never converges, max_steps (loop) or recursion_limit (graph) halts
    it. Show that all three branches rejoin a single graceful-degradation outcome rather than a crash.
  - Diagram slug: `retry_backoff.mmd`
    Diagram path: `plans/module2/video_10/diagrams/retry_backoff.mmd`
    Description: a timeline of with_retries against a transient model error. Attempt 1 fails, wait
    0.2s; attempt 2 fails, wait 0.4s; attempt 3 succeeds (return). A parallel track shows the
    all-fail case: attempt 1, 2, 3 all fail and the last exception is re-raised so the caller can
    degrade gracefully. Label the doubling backoff base_delay * 2**attempt and note that production
    adds jitter and a max cap.
  - Diagram slug: `iteration_cap.mmd`
    Diagram path: `plans/module2/video_10/diagrams/iteration_cap.mmd`
    Description: side-by-side of the two spines and where the cap lives. Left: the hand loop counting
    steps 1..max_steps, returning the last message when the cap is hit. Right: the LangGraph react
    agent with recursion_limit (default 25), raising GraphRecursionError which we catch and turn into
    a clear "could not complete in N steps" message. Show that without a cap both run forever and
    burn cost; the cap is the safety valve.

## App Delta

What `before/app/` already contains (== video 9 `after/app/`, byte-for-byte):
- `medassist/agent/loop.py`: `run_loop(user_message, max_steps=DEFAULT_MAX_STEPS)`, `_run_tool(name,
  arguments)`, the `TOOLS` registry (`web_search`, `file_search`), `DEFAULT_MAX_STEPS = 6`.
- `medassist/agent/graph.py`: `build_agent(tools, prompt)`, `run_agent(user_message)` using
  `create_react_agent` from `langgraph.prebuilt`.
- `medassist/llm/client.py`: `chat(messages)` and `chat_with_tools(messages, tools)` over
  `litellm.completion`.
- `medassist/guardrails/policy.py`: `check_input`, `check_output`, `Verdict` (video 9).
- `medassist/memory/conversation.py`: `SYSTEM_PROMPT`, `new_conversation`, `add_user`,
  `add_assistant`; mem0 store and the utilities tools.

What `after/app/` must add this video:
- NEW file `medassist/agent/hardening.py` exposing:
  - `safe_tool(fn)`: returns a wrapper that calls `fn(*args, **kwargs)`, catches any `Exception`, and
    returns the string `f"Error running {fn.__name__}: {exc}"` instead of raising; copies `__name__`
    and `__doc__` through so the wrapped tool still presents its schema.
  - `with_retries(fn, retries=DEFAULT_RETRIES, base_delay=DEFAULT_BASE_DELAY, sleep=time.sleep)`:
    calls `fn()`, on `Exception` sleeps `base_delay * (2 ** attempt)` and retries up to `retries`
    attempts, then re-raises the last exception. `sleep` is injectable so tests do not really wait.
  - module constants `DEFAULT_RETRIES = 3`, `DEFAULT_BASE_DELAY = 0.2`.
- EDIT `medassist/agent/loop.py`: `_run_tool` wraps the dispatched tool with `safe_tool` by exact
  name: `result = safe_tool(fn)(**kwargs)` so a raising tool yields a clean error string into the
  loop rather than crashing the run. (The unknown-tool guard and the `json.loads` argument guard from
  video 4 stay.) The existing `max_steps` cap in `run_loop` is named in the video as the iteration
  cap; on the graph side the cap is the LangGraph `recursion_limit` (default 25, surfaced via
  `config={"recursion_limit": N}` and `GraphRecursionError`).
- `app_artifact_in`: `medassist.guardrails.policy` + the agent spine (`agent.loop`, `agent.graph`,
  `llm.client`) carried from video 9. `app_artifact_out`: `medassist.agent.hardening` (`safe_tool`,
  `with_retries`) plus `loop._run_tool` now hardened.
- Unit test (already green in the reference app, `tests/unit/test_agent_hardening.py`): a raising tool
  becomes an error string (`safe_tool`), a flaky call retries then succeeds, an always-failing call
  re-raises after the cap, and a broken registered tool in `loop._run_tool` does not crash.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept:
- Slide 1: title / hook - "Make It Not Break: Errors, Retries, and Limits". A demo agent assumes the
  happy path; a real one assumes failure.
- Slide 2: the problem felt - three ways a working agent dies in production: a tool raises, the API
  times out or rate-limits, the loop never stops and burns money.
- Slide 3: concept 1 - broken tools. Wrap every tool so an exception becomes a clean message the
  model can read and recover from. Shows `failure_paths.mmd`.
- Slide 4: concept 2 - transient failures and retries. Exponential backoff, then give up gracefully.
  Shows `retry_backoff.mmd`.
- Slide 5: concept 3 - the iteration cap. max_steps for the hand loop, recursion_limit for the graph,
  so a runaway halts with a clear message instead of looping forever. Shows `iteration_cap.mmd`.
- Slide 6: bridge into the build - we add `medassist/agent/hardening.py` (safe_tool, with_retries),
  wire safe_tool into the loop's tool dispatch, and surface the cap. Guardrails kept us safe; this
  keeps us standing.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_10/before/notebooks/error_handling.ipynb`
- **After notebook (solved)**:    `module_2/video_10/after/notebooks/error_handling.ipynb`
- **Before app (full copy)**:     `module_2/video_10/before/app/`  (== video 9 after/app)
- **After app (full copy)**:      `module_2/video_10/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_10/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Broken tools -> safe_tool | 10 min | Problem + Diagram + isolated # None + app # None |
| Section 2: Transient failures -> with_retries | 10 min | Problem + Diagram + isolated # None + app # None |
| Section 3: The iteration cap (max_steps / recursion_limit) | 9 min | Problem + Diagram + isolated # None + app # None |
| Section 4: Wrap-up and bridge to observability | 3 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Video 10: Make It Not Break - Errors, Retries, and Limits

Our agent works when everything behaves. Today we make it survive when things do not.

By the end of this notebook you can:
- wrap any tool so a raised exception becomes a clean message instead of a crash
- retry a transient model or API failure with exponential backoff, then give up gracefully
- cap the agent's own iterations so a runaway loop cannot burn money forever

We add ONE small module to MedAssist, `medassist/agent/hardening.py`, and wire it into the agent we
already built. Guardrails (video 9) keep the agent safe; this keeps it standing.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We are still on the same agent stack: LiteLLM for the model call, LangGraph for the react agent. No
new dependency this video - hardening is plain Python. Run the next two cells to install and import,
then paste your OpenAI key when prompted.
```

## Cell 2 - Code: Installs

```python
!pip install -q "litellm" "openai" "langgraph>=1.0,<2.0" "langchain"
```

## Cell 3 - Code: Imports + LiteLLM client + getpass

```python
import os
import time
import json
import getpass
from typing import Callable

from litellm import completion

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai/gpt-4o-mini"  # LiteLLM model string; provider swaps by the prefix

def chat(messages, tools=None):
    """Minimal LiteLLM call used by the isolated demos in this notebook."""
    kwargs = {"model": MODEL, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    return completion(**kwargs)

print("ready")
```

## Cell 4 - Markdown: Concept 1 Beat 1 - Problem: a tool that raises kills the whole run

```markdown
## Section 1: Broken tools

Our loop calls a tool, reads the result, and continues. But a tool is just Python, and Python
raises. A network blip in `web_search`, a missing file in `file_search`, a bad argument - any of
these throws, and right now that exception travels straight up and kills the entire agent run. One
flaky tool call and the user sees a stack trace instead of an answer.

<!-- on camera: run the next cell and let it actually crash, so the pain is real before we fix it -->
```

## Cell 5 - Code: Beat 1 runnable naive example (a raising tool with no protection)

```python
# Runnable on purpose: this shows the pain. A tool raises and nothing catches it.
def flaky_tool(query: str):
    raise ConnectionError("upstream timed out")

# Calling it the naive way crashes the run:
try:
    flaky_tool(query="normal heart rate")
except Exception as exc:
    print("UNHANDLED:", type(exc).__name__, "-", exc)
    print("In the real loop there is no try/except here, so the whole agent dies.")
```

## Cell 6 - Markdown: Concept 1 Beat 2 - Diagram

```markdown
The fix is to wrap each tool so a raised exception becomes a clean string the model can read, instead
of an exception that ends the run. The diagram below shows the happy path plus the three failure
paths we harden against today, and how each one routes to a graceful fallback rather than a crash.

<!-- DIAGRAM: agent turn happy path plus three failure branches (broken tool -> safe_tool clean string; transient model error -> with_retries backoff then graceful give-up; runaway loop -> max_steps/recursion_limit), all rejoining one graceful-degradation outcome -->

[View diagram](diagrams/failure_paths.mmd)
```

## Cell 7 - Markdown: Concept 1 Beat 3 - Isolated demo lead-in

```markdown
Let's build the wrapper in isolation first. `safe_tool` takes any function and returns a new function
that does the same thing, except a raised exception comes back as a readable error string. We keep
the original name and docstring so the wrapped tool still looks the same to the model.

<!-- on camera: fill safe_tool live; emphasize we RETURN the error, not raise it, so the model can react -->
```

## Cell 8 - Code: Beat 3 isolated demo (build safe_tool standalone)

```python
# Wrap any function so a raised exception becomes a clean error string instead of a crash.
# Keep the wrapped function's __name__ and __doc__ so its tool schema is unchanged.
# None
```

## Cell 9 - Markdown: Concept 1 Beat 4 - App build lead-in

```markdown
Now we add this to MedAssist. We put `safe_tool` in a new module `medassist/agent/hardening.py`, then
wire it into the loop's tool dispatch, `loop._run_tool`, so every tool the model calls is protected.
The existing unknown-tool guard and the `json.loads` argument guard stay; we only add the safe_tool
wrap around the actual call: `result = safe_tool(fn)(**kwargs)`.

<!-- on camera: reference the real loop._run_tool and the TOOLS registry by exact name; show safe_tool wrapping the dispatched fn -->
```

## Cell 10 - Code: Beat 4 app build (safe_tool into loop._run_tool)

```python
# In medassist/agent/hardening.py: define safe_tool(fn) (as above).
# In medassist/agent/loop.py _run_tool(name, arguments): look up fn in TOOLS by exact name,
#   keep the unknown-tool guard and the json.loads(arguments) guard, then dispatch the tool
#   wrapped in safe_tool so a raising tool returns a clean error string into the loop.
# None
```

## Cell 11 - Markdown: Concept 2 Beat 1 - Problem: transient failures deserve a retry

```markdown
## Section 2: Transient failures and retries

Not every failure is permanent. The model API times out, hits a rate limit, or returns a 5xx for a
moment and then is fine. If we crash on the first blip we throw away an answer that a one-second wait
would have given us. But we also cannot retry forever - a permanent failure must eventually give up
cleanly. We need retry with backoff, and a hard stop.

<!-- on camera: contrast a transient 429/timeout (retry) with a permanent 400/auth error (do not retry) -->
```

## Cell 12 - Markdown: Concept 2 Beat 2 - Diagram

```markdown
The pattern is exponential backoff: wait a little, then twice as long, then twice again, and after a
fixed number of attempts give up by re-raising so the caller can degrade gracefully. The timeline
below shows a flaky call that succeeds on attempt 3, and the all-fail case that re-raises.

<!-- DIAGRAM: with_retries timeline - attempt 1 fail wait 0.2s, attempt 2 fail wait 0.4s, attempt 3 succeed; parallel all-fail track re-raises last exception after the cap; label base_delay * 2**attempt and note production adds jitter and a max cap -->

[View diagram](diagrams/retry_backoff.mmd)
```

## Cell 13 - Markdown: Concept 2 Beat 3 - Isolated demo lead-in

```markdown
Let's build `with_retries` in isolation against a fake flaky function that fails twice then succeeds.
We make the `sleep` function injectable so our demo (and the real tests) do not actually wait.

<!-- on camera: fill with_retries live; point out base_delay * 2**attempt and the re-raise after the last attempt -->
```

## Cell 14 - Code: Beat 3 isolated demo (build with_retries standalone)

```python
# Build a flaky function that fails the first two calls then returns "ok".
# Build with_retries(fn, retries, base_delay, sleep): call fn(); on Exception sleep
#   base_delay * (2 ** attempt) and retry up to `retries` times; after the last failed
#   attempt re-raise the last exception. Use an injectable sleep so the demo does not wait.
# None
```

## Cell 15 - Markdown: Concept 2 Beat 4 - App build lead-in

```markdown
Now into MedAssist. `with_retries` joins `safe_tool` in `medassist/agent/hardening.py`, with module
defaults `DEFAULT_RETRIES = 3` and `DEFAULT_BASE_DELAY = 0.2`. The agent path wraps the model call in
`with_retries` so a transient LiteLLM error retries with backoff and, only if it keeps failing,
surfaces as a graceful "could not complete" instead of a crash. We reference the real model call
`client.chat_with_tools` that `run_loop` already uses.

<!-- on camera: name medassist/agent/hardening.py, DEFAULT_RETRIES, DEFAULT_BASE_DELAY, and client.chat_with_tools by exact name -->
```

## Cell 16 - Code: Beat 4 app build (with_retries around the model call)

```python
# In medassist/agent/hardening.py: define with_retries(fn, retries=DEFAULT_RETRIES,
#   base_delay=DEFAULT_BASE_DELAY, sleep=time.sleep) with constants DEFAULT_RETRIES = 3
#   and DEFAULT_BASE_DELAY = 0.2.
# In the agent path: wrap the client.chat_with_tools(...) model call in with_retries(...) so a
#   transient failure retries with backoff; if it still fails, the caller degrades to a clear
#   "could not complete" message rather than crashing.
# None
```

## Cell 17 - Markdown: Concept 3 Beat 1 - Problem: a loop with no cap burns money forever

```markdown
## Section 3: The iteration cap

The most expensive failure is the quiet one. If the model keeps asking for tools and never decides it
is done, the loop runs forever - every step is another paid API call. A real agent must cap its own
iterations: stop after N steps with a clear message rather than looping until someone notices the
bill.

<!-- on camera: note this is the failure that does not crash and does not error - it just silently keeps spending -->
```

## Cell 18 - Markdown: Concept 3 Beat 2 - Diagram

```markdown
We already have caps in both spines: the hand loop counts up to `max_steps`, and the LangGraph react
agent has a `recursion_limit` (default 25) that raises `GraphRecursionError`. The diagram shows both
and where each cap halts a runaway, turning an infinite spend into a clean "could not complete".

<!-- DIAGRAM: side-by-side caps - left hand loop counting 1..max_steps returning last message at the cap; right LangGraph react agent with recursion_limit 25 raising GraphRecursionError that we catch into a clear message; both contrasted with the no-cap forever-loop that burns cost -->

[View diagram](diagrams/iteration_cap.mmd)
```

## Cell 19 - Markdown: Concept 3 Beat 3 - Isolated demo lead-in

```markdown
Let's feel the cap in isolation with a tiny loop that would run forever, and a counter that stops it.
This is exactly the mechanic inside `run_loop`: a `for _ in range(max_steps)` that guarantees the
loop ends even if the stop condition never fires.

<!-- on camera: fill the bounded loop live; stress that the cap GUARANTEES termination regardless of model behavior -->
```

## Cell 20 - Code: Beat 3 isolated demo (bounded loop with a cap)

```python
# Build a fake "always asks for another step" agent step, then run it inside a loop that is
# capped at max_steps. Show that without the cap it would run forever, and with the cap it
# stops after max_steps and returns a clear "could not complete in N steps" message.
# None
```

## Cell 21 - Markdown: Concept 3 Beat 4 - App build lead-in

```markdown
Now in MedAssist. The hand loop already caps itself: `run_loop(user_message, max_steps=...)` with
`DEFAULT_MAX_STEPS = 6` in `medassist/agent/loop.py`. On the graph side, we cap the LangGraph react
agent built by `build_agent` with a `recursion_limit` at invoke time and catch `GraphRecursionError`
so a runaway turns into a graceful message. We reference `run_loop`, `DEFAULT_MAX_STEPS`, and
`build_agent` / `run_agent` by exact name.

<!-- on camera: show run_loop's max_steps cap and the graph's config={"recursion_limit": N} + GraphRecursionError catch, by exact name -->
```

## Cell 22 - Code: Beat 4 app build (surface the cap on loop and graph)

```python
# Hand loop: run_loop already caps with max_steps (DEFAULT_MAX_STEPS = 6) - name it as the cap.
# Graph: invoke the agent from build_agent with config={"recursion_limit": N}; wrap in
#   try/except GraphRecursionError (from langgraph.errors) and return a clear
#   "could not complete in N steps" message so a runaway degrades gracefully.
# None
```

## Cell 23 - Markdown: Wrap-up and bridge to Video 11

```markdown
## Wrap-up

MedAssist is now hardened. We added `medassist/agent/hardening.py` with `safe_tool` (a raising tool
becomes a clean message) and `with_retries` (transient failures retry with backoff, then give up
gracefully), wired `safe_tool` into `loop._run_tool`, and made the iteration cap explicit on both the
hand loop (`max_steps`) and the LangGraph agent (`recursion_limit` + `GraphRecursionError`). The
agent no longer crashes on a broken tool, no longer dies on a transient blip, and can no longer loop
forever.

Take-homes for production: classify errors (retry transient 5xx and timeouts, never retry permanent
4xx and auth errors); add jitter and a max cap to backoff to avoid a thundering herd; LiteLLM has
`num_retries` and a `RetryPolicy`, and tenacity gives a decorator-based version of `with_retries`.

Next video: we can keep the agent alive, but when a run misbehaves we still cannot SEE which step
failed, how long it took, or what it cost. Video 11 adds observability - tracing around these exact
call sites - so the agent stops being a black box.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] Colab setup: install + imports + LiteLLM client + getpass, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated # None, app-build # None)
- [ ] Every concept has a diagram placeholder
- [ ] Every teaching code cell is a bare # None (no leaked solution)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (loop._run_tool, run_loop,
      DEFAULT_MAX_STEPS, build_agent, client.chat_with_tools, guardrails.policy)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present
- [ ] All dataset URLs / dataset ids verified working (none new this video; corpus from assets/)
- [ ] All library versions pinned to web-verified current stable
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to next video (observability) in wrap-up
- [ ] before/app of video 10 == after/app of video 9, byte-for-byte (recorded in plan)
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent - create_react_agent is in langgraph.prebuilt; the app uses it and it still works in LangGraph v1 (deprecated toward langchain.agents.create_agent, removed in v2).
2. https://github.com/langchain-ai/langgraph/issues/5548 - LangGraph default recursion_limit is 25; exceeding it raises GraphRecursionError, which is the graph-side iteration cap surfaced via config={"recursion_limit": N}.
3. https://github.com/langchain-ai/langgraph/issues/6486 - LangGraph ToolNode error handling changed to off-by-default after 1.0.1, confirming that tool errors must be handled explicitly (the app does this with its own safe_tool rather than relying on framework defaults).
4. https://docs.litellm.ai/docs/completion/reliable_completions - LiteLLM offers num_retries and a RetryPolicy with per-exception retry counts; used as the production take-home alternative to the hand-rolled with_retries.
5. https://tenacity.readthedocs.io/ - tenacity provides decorator-based retry with wait_exponential; cited as the production-grade version of the with_retries we build by hand.
6. https://callsphere.ai/blog/retry-strategies-llm-api-calls-exponential-backoff-jitter-tenacity - exponential backoff doubles the wait each attempt (1s, 2s, 4s); 3 attempts is typical for user-facing LLM calls; add jitter to avoid a thundering herd - validates base_delay * 2**attempt and the take-home notes.
7. https://medium.com/@komalbaparmar007/llm-tool-calling-in-production-rate-limits-retries-and-the-infinite-loop-failure-mode-you-must-2a1e2a1e84c8 - the infinite-loop / runaway-cost failure mode is a primary production risk for tool-calling agents, motivating the iteration cap as a felt problem.
8. https://medium.com/@Micheal-Lanham/stop-blaming-the-llm-json-schema-is-the-cheapest-fix-for-flaky-ai-agents-00ebcecefff8 - malformed tool arguments are common; validate before calling and feed a clean error back to the model (the loop's json.loads guard plus safe_tool error string).
