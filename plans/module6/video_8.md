# Module 6 Video 8: Errors, Timeouts, and Cost Across Two Agents - Build Plan

sub_folders: [app, notebooks, slides]
slug: errors-timeouts-cost-two-agents

## Context

By the start of this video MedAssist is TWO agents. The conversational CHATBOT
(`agents/medassist.py` `build_chatbot()` / `answer()`) is the inherited integrated agent
(`agent/medassist.py` `build_medassist`) given one extra tool, `delegate_to_researcher`. A standalone
RESEARCHER (`agents/researcher.py` `build_researcher()` / `research(request)`) digs with web search and
remote RAG and returns a synthesized, cited brief. The handoff is TYPED: the chatbot builds a
`ResearchRequest`, serializes it with `model_dump()` across the boundary, and parses the result back
with `ResearchBrief.model_validate(...)` (`agents/contract.py` `ResearchRequest` / `ResearchBrief` /
`Citation`). From video 6, `agents/delegate_policy.py` `should_delegate(question, context)` gates the
delegate so simple chats stay fast and only deep questions reach the researcher. From Module 4 the app
already has `agent/budget.py` `budget_guard` / `BudgetConfig` / `BudgetReport`, a per-request cost +
latency guard that checks caps BEFORE the next call and halts gracefully.

The gap this video closes: a second agent is a NEW failure surface. The researcher runs many steps over
the live web and a remote index, so it can be SLOW (a deep dig can run for minutes), EXPENSIVE (a deep
research sub-agent burns several times the tokens of a normal turn), or it can simply FAIL (a tool
errors, the model returns junk, the brief comes back malformed). With the wiring from videos 5 to 7, a
researcher problem propagates straight into the chatbot: a hung researcher hangs the whole turn, a
runaway researcher blows the budget, a crash crashes the conversation. The key insight the learner
leaves with: when one agent calls another, you must put a GUARD on the second agent - a hard timeout, a
research budget, and a fallback - so the chatbot DEGRADES to its own best direct answer instead of
hanging, overrunning, or crashing. A failing dependency must never take down the agent that depends on
it.

**Coordination with Video 7**: `before/app/` of this video is byte-for-byte equal to video 7's
`after/app/`. That state is the typed two-agent setup: `agents/medassist.py` (`build_chatbot`, `answer`,
`delegate_to_researcher`, `delegate_to_researcher_tool`, `delegate_to_researcher_spec`),
`agents/researcher.py` (`build_researcher`, `research`), `agents/contract.py` (`ResearchRequest`,
`ResearchBrief`, `Citation`), `agents/delegate_policy.py` (`should_delegate`), and the inherited
`agent/budget.py` (`budget_guard`, `BudgetConfig`, `BudgetReport`). In video 7 the delegate path calls
`research` (via the contract) directly, with a bare `model_validate`. This video ADDS one new module,
`agents/researcher_guard.py` `guarded_research`, and re-points the delegate path at it. None of the prior
modules change in behavior. `app_artifact_in` of this video equals `app_artifact_out` of video 7.

**Coordination with Video 9**: this video hands forward `agents/researcher_guard.py` `guarded_research`
(the timeout + research budget + fallback wrapper) and the delegate path now routing through it. Video 9
(two-agent-observability) makes one trace follow a request from the chatbot INTO the researcher and its
sub-steps; it nests the researcher span under the delegate span. It does not change the guard; the guard
is one of the things the trace will show (a capped/timed-out delegate reads as a degraded turn in the
trace tree).

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM (inherited). This video is about GUARDING the second agent,
  not calling the model; the notebook MOCKS the researcher with tiny Python functions (a fast/good one,
  a slow one, a failing one, a malformed one) so it is deterministic and needs no live key, no network,
  and no spend.
- **Library choices**: this video adds NO new library. The timeout is the standard library
  `concurrent.futures` (`ThreadPoolExecutor` + `future.result(timeout=...)` raising
  `concurrent.futures.TimeoutError`); the research budget reuses the inherited `agent/budget.py`
  `budget_guard` / `BudgetConfig`. (Step 2 web-validation, June 2026: `Future.result(timeout=...)` is
  the canonical Python wall-clock timeout and raises `TimeoutError` on expiry; it does NOT cancel the
  still-running worker, a caveat the take-homes record.)
- **Dataset / source choices**: none. The notebook stands in fake researcher functions for the live
  researcher, so the focus stays on the guard (timeout, budget, fallback), not the corpus.
- **App artifact**: carried IN = `agents/researcher.py` `research` (+ the `ResearchRequest` /
  `ResearchBrief` / `Citation` contract), `agents/medassist.py` `delegate_to_researcher`,
  `agent/budget.py` `budget_guard` / `BudgetConfig`. Produced OUT = `agents/researcher_guard.py`
  `guarded_research` (+ the `_fallback_brief` helper and the `DEFAULT_TIMEOUT_S` /
  `DEFAULT_RESEARCH_BUDGET` defaults), and the delegate path in `agents/medassist.py` re-pointed from
  `research` to `guarded_research`.
- **Diagram index**:
  - Concept A (the new failure surface: a second agent that can be slow, expensive, or break):
    - Diagram slug: `two-agent-failure-surface.mmd`
    - Diagram path: `plans/module6/video_8/diagrams/two-agent-failure-surface.mmd`
    - Description: A two-lane diagram. Top lane (UNGUARDED, the video 7 state): User -> Chatbot ->
      delegate_to_researcher -> research() -> Researcher (web search + remote RAG, many steps). Three
      red fault arrows hang off the researcher box: SLOW (a deep dig runs for minutes; the
      future.result() call blocks, so the whole chatbot turn hangs), EXPENSIVE (a deep research
      sub-agent burns several times the tokens of a normal turn; with no cap the cost runs away), FAIL
      (a tool errors or the brief comes back malformed; the exception / ValidationError propagates up
      and crashes the turn). Each fault arrow points to the same outcome on the chatbot box: the user
      gets a hang, a huge bill, or a crash. Bottom callout: a failing dependency must not take down the
      agent that depends on it.
  - Concept B (the guard: timeout + research budget + fallback wrapping the researcher):
    - Diagram slug: `researcher-guard.mmd`
    - Diagram path: `plans/module6/video_8/diagrams/researcher-guard.mmd`
    - Description: A flow of one delegated call inside guarded_research. ENTER opens a budget_guard with
      DEFAULT_RESEARCH_BUDGET (max_cost_usd, max_calls, max_latency_s). Gate 1: over_budget BEFORE start
      - if the budget is already exhausted, cap(reason) and return a fallback brief (skip the
      researcher entirely). Otherwise submit research_fn(request) to a single-worker ThreadPoolExecutor
      and call future.result(timeout=DEFAULT_TIMEOUT_S). Three branches out of the run: (1) clean
      result -> ResearchBrief.model_validate -> return the real brief; (2) future.result raises
      concurrent.futures.TimeoutError -> cap("timeout") -> return a fallback brief ("timed out after Ns");
      (3) the researcher raises any other exception -> cap("error") -> return a fallback brief
      ("error: <type>"). A fourth branch: a non-conforming result fails model_validate -> return a
      fallback brief ("malformed brief"). Every non-clean path ends at the SAME node: a _fallback_brief
      (confidence 0.0, no citations, a "researcher unavailable: <reason>" summary). guarded_research
      NEVER raises; the chatbot reads the (possibly degraded) brief and answers either way. A side note:
      future.result(timeout) unblocks the chatbot but the worker thread may keep running - the timeout
      bounds the WAIT, not the work.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `agents/researcher.py`: `build_researcher()` and `research(request: ResearchRequest) -> ResearchBrief`
  (the standalone researcher; multi-step over `web_search` + `remote_retrieve`, returns a cited brief).
- `agents/contract.py`: `ResearchRequest`, `ResearchBrief` (with `summary`, `citations`, `confidence`,
  `cited_sources()`), and `Citation` (Pydantic v2 models, the typed handoff).
- `agents/medassist.py`: `build_chatbot()`, `answer()`, and `delegate_to_researcher(question, context,
  focus)` whose body calls `research` via the contract and parses the brief with `model_validate`;
  `delegate_to_researcher_tool` (the langchain `@tool`), `delegate_to_researcher_spec`.
- `agents/delegate_policy.py`: `should_delegate(question, context)` gating the delegate.
- `agent/budget.py`: `budget_guard` (context manager with `over_budget()` / `record_call()` / `cap()` /
  `report()`), `BudgetConfig` (`max_cost_usd`, `max_calls`, `max_latency_s`), `BudgetReport`.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/agents/researcher_guard.py` exposing:
  - `DEFAULT_RESEARCH_BUDGET = BudgetConfig(max_cost_usd=0.20, max_calls=8, max_latency_s=20.0)`: a
    research budget LARGER than a normal chatbot turn (deep research legitimately costs more) but still
    bounded.
  - `DEFAULT_TIMEOUT_S = 20.0`: the hard wall-clock cap on one delegated research call.
  - `_fallback_brief(request, reason) -> ResearchBrief`: a degraded brief the chatbot can recognize as a
    fallback - `summary="[researcher unavailable: <reason>] Answering directly without the deep research
    brief."`, `citations=[]`, `confidence=0.0`.
  - `guarded_research(request, research_fn=None, timeout_s=DEFAULT_TIMEOUT_S, budget=None) ->
    ResearchBrief`: wraps the researcher's `research` with a TIMEOUT (run `research_fn` in a
    single-worker `ThreadPoolExecutor` and call `future.result(timeout=timeout_s)`, catching
    `concurrent.futures.TimeoutError`), a research BUDGET (open `budget_guard(budget)`, check
    `over_budget()` before start, `cap(reason)` on any trip), and a FALLBACK (on timeout, any exception,
    over-budget, or a malformed result, return `_fallback_brief` instead of raising). `research_fn` is
    injected so the unit layer mocks slow / failing / over-budget cases; it defaults to the real
    `research`. On a clean run it returns the researcher's `ResearchBrief` after `model_validate`.
- `medassist/agents/medassist.py` `delegate_to_researcher` re-points its inner call from
  `research(typed_request)` to `guarded_research(typed_request)`, so the delegate path degrades
  gracefully. The surrounding contract (build the `ResearchRequest`, `model_dump` across the boundary,
  `model_validate` the returned brief, `_format_brief`) is unchanged; only the researcher invocation now
  goes through the guard.
- `researcher_guard.py` imports only the standard library `concurrent.futures` plus the inherited
  `agent/budget.py` and `agents/contract.py` / `agents/researcher.py`; it adds NO new library and imports
  with no side effects. None of the prior modules change. `after/app/` stays a FULL runnable copy.

These map to the DoD V-rows for video 8:
- V8.1: `agents/researcher_guard.py` exposes `guarded_research(request)` wrapping `research` with a
  timeout, a research budget (reuses `budget_guard`), and a fallback.
- V8.2: on researcher timeout / failure / over-budget the chatbot degrades to its own answer (no hang,
  no crash) - `guarded_research` returns a degraded brief and `delegate_to_researcher` consumes it.
- V8.3: test (mocked) - a slow / failing / over-budget researcher triggers the fallback; the chatbot
  still answers (`tests/unit/test_agents_researcher_guard.py`; the researcher is a fake function, no
  live call).
- V8.4: manual Gradio check (on camera) - kill / slow the researcher; the chatbot recovers gracefully.

before/app == video 7 after/app byte-for-byte; `app_artifact_in` (this video) == `app_artifact_out`
(video 7). The new `researcher_guard.py` builds strictly on top of `research`, the `ResearchRequest` /
`ResearchBrief` contract, and `budget_guard` / `BudgetConfig` from Module 4 - it reimplements nothing.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - A second agent is a new failure surface:
- Slide 1: "Our two agents work together. Now: what happens when the second one does not?" - the hook.
  The researcher digs over the live web and a remote index; it is the slowest, priciest, most
  failure-prone part of a turn.
- Slide 2: The problem felt - three ways the researcher hurts the chatbot. SLOW: a deep dig runs for
  minutes and the whole turn hangs behind it. EXPENSIVE: a deep research sub-agent burns several times
  the tokens of a normal turn (Anthropic measured their multi-agent research system at about 15x the
  tokens of a single agent), so with no cap the cost runs away. FAIL: a tool errors or the brief comes
  back malformed and the exception crashes the conversation.
- Slide 3: The concept + diagram - a failing dependency must NOT take down the agent that depends on it.
  Presents `two-agent-failure-surface.mmd`: the unguarded delegate path and the three fault arrows that
  all reach the user as a hang, a bill, or a crash.
- Slide 4: Bridge into the build - the fix is a GUARD on the second agent: a hard timeout, a research
  budget, and a fallback, so the chatbot always has a clean answer to fall back to.

Group 2 - The researcher guard: timeout, budget, fallback:
- Slide 5: "Bound the wait, bound the spend, always have a Plan B." - the hook for the three guards.
- Slide 6: The problem felt - retries and "just one more search" do not help if the call never returns
  or never stops spending. You need a HARD wall-clock cap and a HARD cost cap, and a degraded-but-usable
  answer when either trips. (Resilience patterns: timeout + fallback, not just retry.)
- Slide 7: The concept + diagram - one delegated call inside `guarded_research`: check the budget before
  starting, run the researcher under `future.result(timeout=...)`, and on timeout / error / over-budget
  / malformed brief return a fallback brief (confidence 0, no citations) the chatbot recognizes.
  Presents `researcher-guard.mmd`. Note the caveat: the timeout bounds the WAIT, not the worker thread.
- Slide 8: Bridge into the build - we add `agents/researcher_guard.py` `guarded_research` and re-point
  `delegate_to_researcher` at it, then in Gradio we slow / kill the researcher and watch the chatbot
  answer anyway.

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_8/before/notebooks/errors-timeouts-cost-two-agents.ipynb`
- **After notebook (solved)**:    `module_6/video_8/after/notebooks/errors-timeouts-cost-two-agents.ipynb`
- **Before app (full copy)**:     `module_6/video_8/before/app/`  (== video 7 after/app)
- **After app (full copy)**:      `module_6/video_8/after/app/`
- **Before slides (HTML deck)**:  `module_6/video_8/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (imports, fake researcher functions, the contract types) | 4 min | Code (runnable) |
| Section 1: Concept A - a second agent is a new failure surface (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - the researcher guard (timeout + budget + fallback) (problem + diagram + 2 live-fill cells) | 15 min | Problem + Diagram + 2 `# None` |
| Section 3: Wrap-up, the timeout caveat, two-agent cost in production, take-homes | 4 min | Bridge |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `errors-timeouts-cost-two-agents.ipynb`. Setup cells (0 to 4) are fully runnable in
BOTH the before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the
after copy fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each
`# None` cell is preceded by a short markdown lead-in and an HTML-comment narration cue. To teach the
guard without a live key, network, or spend, the notebook stands in tiny FAKE researcher functions for
the real `research` (a fast/good one, a slow one, a failing one, a malformed one) so timeout, budget,
and fallback are deterministic.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Errors, Timeouts, and Cost Across Two Agents 🩺

MedAssist is two agents now: a light conversational chatbot that delegates deep questions to a research
specialist, exchanging a typed brief. It works when the researcher behaves. But the researcher is the
slowest, priciest, most failure-prone part of a turn - it runs many steps over the live web and a remote
index. Right now, if the researcher hangs, the whole chat hangs; if it runs away, the cost runs away; if
it crashes, the conversation crashes.

What we cover:
1. See the new failure surface a second agent creates: a researcher that is SLOW, EXPENSIVE, or FAILS,
   and how each fault reaches the user through the chatbot when nothing guards the call.
2. Build `agents/researcher_guard.py` `guarded_research`: a hard timeout (concurrent.futures), a research
   budget (the inherited `budget_guard`), and a fallback brief, so the chatbot degrades to its own best
   answer instead of hanging, overrunning, or crashing.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

This notebook is about GUARDING the second agent, not about making live calls, so we mock the researcher
with tiny Python functions that stand in for `agents/researcher.research`: a fast good one, a slow one,
a failing one, and one that returns a malformed result. We reuse the real typed contract
(`ResearchRequest` / `ResearchBrief` / `Citation`) and the real `BudgetConfig` so the guard we build is
the exact one the app uses. We only need the standard library here: `time` to simulate slowness and
`concurrent.futures` for the timeout.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
# Nothing to install for this notebook: the guard uses only the standard library
# (time, concurrent.futures). In the real app the researcher is agents/researcher.research and the
# research budget reuses agent/budget.py budget_guard (both already in MedAssist). Here we mock the
# researcher so the notebook runs with no key, no network, and no spend.
print("No extra installs needed for the researcher-guard notebook.")
```

## Cell 3 - Code: Imports + the typed contract + fake researchers (RUNNABLE in before and after)

```python
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pydantic import BaseModel, Field

# The real typed handoff (a tiny copy of agents/contract.py so the notebook is self-contained).
class Citation(BaseModel):
    source: str
    snippet: str = ""

class ResearchRequest(BaseModel):
    question: str
    context: str = ""
    focus: str = ""

class ResearchBrief(BaseModel):
    question: str
    summary: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.5

print("Contract ready: ResearchRequest in, ResearchBrief out.")
```

## Cell 4 - Code: Fake researcher functions (RUNNABLE in before and after)

```python
# Four stand-ins for agents/researcher.research, so we can drive every failure path deterministically.
def good_researcher(request):
    return ResearchBrief(
        question=request.question,
        summary="A solid, cited brief on the question.",
        citations=[Citation(source="Cardiology_Tiny.txt", snippet="...")],
        confidence=0.8,
    )

def slow_researcher(request):
    time.sleep(0.5)            # stands in for a deep dig that runs for minutes
    return good_researcher(request)

def failing_researcher(request):
    raise RuntimeError("a research tool exploded")

def malformed_researcher(request):
    return {"question": "q"}   # not a ResearchBrief: a malformed handoff

req = ResearchRequest(question="What is the current first-line treatment for stable angina?")
print("Four fake researchers ready: good, slow, failing, malformed.")
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (the second agent breaks the first)

```markdown
## Section 1 - A second agent is a new failure surface

When the chatbot was the only agent, a slow or failing tool was a local problem. Now the chatbot
DELEGATES to a researcher that runs many steps over the live web and a remote index - the slowest,
priciest, most failure-prone part of the turn. With the wiring from the last few videos, the chatbot
calls the researcher directly and waits. Watch what that direct call does to the chatbot when the
researcher misbehaves: a researcher that fails throws straight through the delegate and crashes the
turn, and a researcher that is slow makes the chatbot wait the whole time.

<!-- on camera: call the failing researcher straight, the way the delegate does today, and show the exception propagating up; then note that the slow one would simply block the turn. The point: nothing stands between the researcher's trouble and the user. -->
```

## Cell 6 - Code: Concept A Beat 1 - the unguarded call crashes the turn (RUNNABLE, not # None)

```python
# Today's delegate calls the researcher directly. A failing researcher crashes the whole turn:
try:
    brief = failing_researcher(req)        # this is what delegate_to_researcher does today (no guard)
    print(brief.summary)
except Exception as exc:
    print(f"CRASH: the chatbot turn died with {type(exc).__name__}: {exc}")
print("A slow researcher would not crash - it would just make the user wait the entire dig.")
print("Either way, the researcher's trouble reaches the user unfiltered.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (the two-agent failure surface)

```markdown
Lay the unguarded delegate path out. The chatbot calls `delegate_to_researcher`, which calls `research`,
which runs the researcher over web search and remote RAG across many steps. Three faults hang off that
researcher box: SLOW (a deep dig runs for minutes; the direct call blocks, so the whole turn hangs),
EXPENSIVE (a deep research sub-agent burns several times the tokens of a normal turn; with no cap the
cost runs away), and FAIL (a tool errors or the brief comes back malformed; the exception propagates up
and crashes the turn). Every fault arrow lands on the user as a hang, a bill, or a crash. The rule a
two-agent system must follow: a failing dependency must not take down the agent that depends on it.

<!-- DIAGRAM: see two-agent-failure-surface.mmd. Two lanes: the unguarded delegate path (chatbot -> delegate -> research -> researcher over web + remote RAG), with three red fault arrows (slow -> hang, expensive -> runaway cost, fail -> crash) all reaching the user, and the rule that a failing dependency must not take down its caller. -->

[View diagram](video_8/diagrams/two-agent-failure-surface.mmd)
```

- Diagram slug: `two-agent-failure-surface.mmd`
- Diagram path: `plans/module6/video_8/diagrams/two-agent-failure-surface.mmd`
- Description: A two-lane diagram. Top lane (UNGUARDED, the video 7 state): User -> Chatbot ->
  delegate_to_researcher -> research() -> Researcher (web search + remote RAG, many steps). Three red
  fault arrows hang off the researcher box: SLOW (a deep dig runs for minutes; the future.result() call
  blocks, so the whole chatbot turn hangs), EXPENSIVE (a deep research sub-agent burns several times the
  tokens of a normal turn; with no cap the cost runs away), FAIL (a tool errors or the brief comes back
  malformed; the exception / ValidationError propagates up and crashes the turn). Each fault arrow points
  to the same outcome on the chatbot box: the user gets a hang, a huge bill, or a crash. Bottom callout:
  a failing dependency must not take down the agent that depends on it.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in (a hard timeout with future.result)

```markdown
The first guard we need is a hard wall-clock timeout, so a slow researcher cannot hang the turn. Python
gives us exactly this in the standard library: run the call in a `ThreadPoolExecutor`, get a `Future`,
and call `future.result(timeout=...)`. If the work finishes in time you get the value; if not,
`future.result` raises `concurrent.futures.TimeoutError` and you stop waiting. Build that wrapper in
isolation over the `slow_researcher`, with a timeout shorter than its sleep, and watch it cut the wait.

<!-- on camera: fill this live. Submit slow_researcher to a single-worker ThreadPoolExecutor, call future.result(timeout=...) with a small timeout, catch concurrent.futures.TimeoutError, and print that we stopped waiting instead of hanging. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def call_with_timeout(fn, request, timeout_s):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, request)
        return future.result(timeout=timeout_s)   # raises concurrent.futures.TimeoutError on expiry

try:
    brief = call_with_timeout(slow_researcher, req, timeout_s=0.05)   # slow sleeps 0.5s
    print("Got a brief:", brief.summary)
except FutureTimeoutError:
    print("TIMEOUT: stopped waiting after 0.05s instead of hanging for the full dig.")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (the fallback brief in researcher_guard.py)

```markdown
Now the app. A timeout that raises is not enough on its own: the chatbot still needs SOMETHING to say.
So we start `medassist/agents/researcher_guard.py` with the piece every failure path returns - a
`_fallback_brief`: a real `ResearchBrief` the chatbot can recognize as degraded (confidence 0.0, no
citations, a "researcher unavailable: <reason>" summary). When the guard cannot get a real brief, it
returns this instead of raising, so the chatbot falls back to its own best direct answer (V8.2). We also
pin the two defaults: a research BUDGET larger than a normal turn (deep research legitimately costs
more) and a hard TIMEOUT.

<!-- on camera: this is the start of after/app researcher_guard.py. Build _fallback_brief returning a ResearchBrief with confidence 0.0, empty citations, and a reason-bearing summary; set DEFAULT_TIMEOUT_S and DEFAULT_RESEARCH_BUDGET (reusing the inherited BudgetConfig). Point out the brief is in the SAME contract type, so the chatbot does not special-case it. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app researcher_guard.py fallback + defaults):

```python
# In the app these reuse the real BudgetConfig from medassist.agent.budget; here we mirror it.
@dataclass(frozen=True)
class BudgetConfig:
    max_cost_usd: float | None = 0.05
    max_calls: int | None = 5
    max_latency_s: float | None = 15.0

# A research budget LARGER than a normal turn (deep research legitimately costs more) but still bounded.
DEFAULT_RESEARCH_BUDGET = BudgetConfig(max_cost_usd=0.20, max_calls=8, max_latency_s=20.0)
DEFAULT_TIMEOUT_S = 20.0

def _fallback_brief(request, reason):
    # A degraded brief the chatbot recognizes as a fallback (no citations, low confidence).
    return ResearchBrief(
        question=request.question,
        summary=f"[researcher unavailable: {reason}] Answering directly without the deep research brief.",
        citations=[],
        confidence=0.0,
    )

print(_fallback_brief(req, "timed out after 20.0s").summary)
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (a timeout alone does not bound cost or catch crashes)

```markdown
## Section 2 - The researcher guard: timeout, budget, fallback

A timeout bounds how long we WAIT, but it does not bound how much the researcher SPENDS, and it does not
catch a researcher that fails fast or returns junk. A deep research sub-agent is genuinely expensive -
Anthropic measured their multi-agent research system at roughly 15x the tokens of a single-agent chat -
so an unbounded researcher can be cheap to wait for and ruinous to pay for. And a researcher that throws
or returns a malformed brief needs a clean answer too, not a stack trace. Watch the gaps: a failing
researcher and a malformed result both need handling the timeout never sees.

<!-- on camera: call the failing researcher and the malformed researcher; show that a timeout wrapper alone would let the exception through and would hand the chatbot a non-brief. We need budget + fallback around ALL of it. -->
```

## Cell 13 - Code: Concept B Beat 1 - timeout alone leaves gaps (RUNNABLE, not # None)

```python
# A timeout wrapper handles SLOW, but not FAIL or MALFORMED:
try:
    call_with_timeout(failing_researcher, req, timeout_s=1.0)
except FutureTimeoutError:
    print("(would be a timeout)")
except Exception as exc:
    print(f"FAIL leaks through the timeout wrapper: {type(exc).__name__}")

result = call_with_timeout(malformed_researcher, req, timeout_s=1.0)
print("MALFORMED leaks through too: got", type(result).__name__, "not a ResearchBrief.")
print("And nothing here caps COST. We need budget + fallback wrapping every path.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the researcher guard)

```markdown
The full guard wraps the researcher in three things at once. Open a `budget_guard` with the research
budget and check `over_budget()` BEFORE we even start - if the budget is already spent, cap and return a
fallback. Otherwise run the researcher under `future.result(timeout=...)`. Three things can happen: a
clean result (validate it and return the real brief), a timeout (`concurrent.futures.TimeoutError` ->
cap "timeout" -> fallback), or any other exception (cap "error" -> fallback). And if the result is not a
valid brief, `model_validate` fails -> fallback "malformed brief". Every non-clean path returns a
`_fallback_brief`; `guarded_research` never raises. The chatbot reads whatever brief comes back and
answers either way.

<!-- DIAGRAM: see researcher-guard.mmd. One delegated call inside guarded_research: enter -> open budget_guard -> over_budget? (yes -> cap -> fallback) -> run research_fn under future.result(timeout) -> clean (validate -> real brief) / TimeoutError (cap -> fallback) / Exception (cap -> fallback) / malformed (validate fails -> fallback). Every non-clean path ends at one _fallback_brief node; the guard never raises. -->

[View diagram](video_8/diagrams/researcher-guard.mmd)
```

- Diagram slug: `researcher-guard.mmd`
- Diagram path: `plans/module6/video_8/diagrams/researcher-guard.mmd`
- Description: A flow of one delegated call inside guarded_research. ENTER opens a budget_guard with
  DEFAULT_RESEARCH_BUDGET (max_cost_usd, max_calls, max_latency_s). Gate 1: over_budget BEFORE start - if
  the budget is already exhausted, cap(reason) and return a fallback brief (skip the researcher
  entirely). Otherwise submit research_fn(request) to a single-worker ThreadPoolExecutor and call
  future.result(timeout=DEFAULT_TIMEOUT_S). Three branches out of the run: (1) clean result ->
  ResearchBrief.model_validate -> return the real brief; (2) future.result raises
  concurrent.futures.TimeoutError -> cap("timeout") -> return a fallback brief ("timed out after Ns");
  (3) the researcher raises any other exception -> cap("error") -> return a fallback brief
  ("error: <type>"). A fourth branch: a non-conforming result fails model_validate -> return a fallback
  brief ("malformed brief"). Every non-clean path ends at the SAME node: a _fallback_brief (confidence
  0.0, no citations, a "researcher unavailable: <reason>" summary). guarded_research NEVER raises; the
  chatbot reads the (possibly degraded) brief and answers either way. A side note: future.result(timeout)
  unblocks the chatbot but the worker thread may keep running - the timeout bounds the WAIT, not the work.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in (timeout + catch-all + fallback together)

```markdown
Before the real guard, assemble the three behaviors in isolation: run a researcher under a timeout, and
on a `TimeoutError` OR any other exception, return a fallback brief instead of raising. Drive it over the
good, slow, and failing fakes and confirm one wrapper turns every bad path into a usable (if degraded)
brief, while the good path returns the real one.

<!-- on camera: fill this live. Try the timeout call; on FutureTimeoutError return a fallback "timed out", on any other Exception return a fallback "error", otherwise return the brief. Run it over good / slow / failing and print each summary. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def guard_simple(fn, request, timeout_s):
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(fn, request).result(timeout=timeout_s)
    except FutureTimeoutError:
        return _fallback_brief(request, f"timed out after {timeout_s}s")
    except Exception as exc:
        return _fallback_brief(request, f"error: {type(exc).__name__}")

for name, fn in [("good", good_researcher), ("slow", slow_researcher), ("failing", failing_researcher)]:
    out = guard_simple(fn, req, timeout_s=0.05)
    print(f"{name:8s} -> confidence={out.confidence}  summary={out.summary[:55]}")
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (agents/researcher_guard.py guarded_research)

```markdown
Now the real thing in MedAssist. We finish `medassist/agents/researcher_guard.py` with
`guarded_research`: it opens the inherited `budget_guard(DEFAULT_RESEARCH_BUDGET)`, checks `over_budget()`
before starting (cap + fallback if already spent), runs `research_fn` under
`future.result(timeout=timeout_s)`, falls back on `TimeoutError` and on any other exception, and finally
runs `ResearchBrief.model_validate` on the result - a malformed brief becomes a fallback rather than a
raise. `research_fn` defaults to the real `agents/researcher.research` and is injected so the unit layer
mocks the failure cases. Then we re-point `agents/medassist.py` `delegate_to_researcher` from `research`
to `guarded_research`, so the live delegate path degrades gracefully. The chatbot never hangs, never
overruns, never crashes on the researcher (V8.2).

<!-- on camera: this is the after/app researcher_guard.py guarded_research, then the one-line change in delegate_to_researcher (research -> guarded_research). Walk the budget_guard open, the over_budget pre-check, the ThreadPoolExecutor + future.result(timeout), the two except branches each calling cap() + _fallback_brief, and the final model_validate-or-fallback. Stress it NEVER raises. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app agents/researcher_guard.py core; in the app
budget_guard / BudgetConfig come from medassist.agent.budget and research from medassist.agents.researcher):

```python
def guarded_research(request, research_fn=None, timeout_s=DEFAULT_TIMEOUT_S, budget=None):
    research_fn = research_fn or good_researcher          # in the app: agents.researcher.research
    budget = budget or DEFAULT_RESEARCH_BUDGET

    guard = budget_guard(budget)                          # in the app: agent.budget.budget_guard
    with guard:
        over, reason = guard.over_budget()
        if over:
            guard.cap(reason)
            return _fallback_brief(request, f"over budget before start: {reason}")
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(research_fn, request)
                brief = future.result(timeout=timeout_s)
        except FutureTimeoutError:
            guard.cap("timeout")
            return _fallback_brief(request, f"timed out after {timeout_s}s")
        except Exception as exc:                          # degrade rather than crash the chatbot
            guard.cap("error")
            return _fallback_brief(request, f"error: {type(exc).__name__}")

    try:
        return ResearchBrief.model_validate(brief)        # malformed -> fallback, not a raise
    except Exception:
        return _fallback_brief(request, "malformed brief")

# And the one-line change in agents/medassist.py delegate_to_researcher:
#     brief = guarded_research(typed_request)   # was: brief = research(typed_request)
```

## Cell 19 - Markdown: Drive the real guard over every failure path (lead-in)

```markdown
With `guarded_research` written, drive it the way the delegate path will, over all four fakes plus an
exhausted budget. The good run returns the real brief; slow, failing, malformed, and over-budget all
return a degraded fallback - and not one of them raises. This is exactly what lets the chatbot answer
every turn.
```

## Cell 20 - Code: Drive guarded_research over good / slow / failing / malformed / over-budget (RUNNABLE)

```python
# A tiny budget_guard so this cell runs standalone; in the app this is agent.budget.budget_guard.
class budget_guard:
    def __init__(self, config=None):
        self.config = config or BudgetConfig()
        self.calls = 0
        self.capped = False
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def over_budget(self):
        if self.config.max_calls is not None and self.calls >= self.config.max_calls:
            return True, f"max_calls={self.config.max_calls} reached"
        return False, ""
    def cap(self, reason): self.capped = True

cases = [
    ("good", good_researcher, DEFAULT_RESEARCH_BUDGET, 1.0),
    ("slow", slow_researcher, DEFAULT_RESEARCH_BUDGET, 0.05),
    ("failing", failing_researcher, DEFAULT_RESEARCH_BUDGET, 1.0),
    ("malformed", malformed_researcher, DEFAULT_RESEARCH_BUDGET, 1.0),
    ("over-budget", good_researcher, BudgetConfig(max_calls=0), 1.0),
]
for name, fn, bud, t in cases:
    out = guarded_research(req, research_fn=fn, timeout_s=t, budget=bud)
    print(f"{name:11s} -> confidence={out.confidence}  {out.summary[:60]}")
print("Every path returned a brief. guarded_research never raised; the chatbot can always answer.")
```

## Cell 21 - Markdown: Wrap-up and bridge to Video 9

```markdown
## Wrap-up

MedAssist now guards its second agent. We added `medassist/agents/researcher_guard.py` `guarded_research`
- a hard wall-clock TIMEOUT (`concurrent.futures` `ThreadPoolExecutor` + `future.result(timeout=...)`),
a research BUDGET (the inherited `agent/budget.py` `budget_guard` with a larger-but-bounded
`DEFAULT_RESEARCH_BUDGET`), and a FALLBACK brief - and re-pointed `delegate_to_researcher` at it. A slow,
failing, malformed, or over-budget researcher now degrades to a low-confidence "researcher unavailable"
brief, and the chatbot answers from its own knowledge instead of hanging, overrunning, or crashing.

A few things worth keeping in mind:
- The timeout bounds the WAIT, not the work. `future.result(timeout=...)` stops the chatbot from
  blocking, but the worker thread keeps running until it finishes - Python cannot forcibly kill a
  thread. In production you also want the researcher to cancel its in-flight HTTP calls (a per-tool
  timeout / cancellation token) so the abandoned work stops spending too.
- Deep research is genuinely expensive: a multi-agent research system can use on the order of 15x the
  tokens of a single-agent turn for much better answers. That is why the researcher gets its OWN, larger
  budget rather than the chatbot's - and why it still gets a budget at all.
- Fallback over retry. Blindly retrying a slow or failing researcher multiplies the cost and the wait;
  the resilience pattern here is timeout + a degraded-but-usable answer, with retry reserved for clearly
  transient errors and bounded by the same budget.
- The fallback brief stays IN the contract type (a real `ResearchBrief`, just low-confidence with no
  citations), so the chatbot does not special-case failure - it weaves whatever brief it gets and is
  honest about confidence.

Next video: we make ONE trace follow a request from the chatbot INTO the researcher and its sub-steps,
so a delegated turn - including a capped or timed-out one - reads as a single story spanning both agents
in `observability/trace.py`.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (guard the second agent: a hard timeout, a research budget, and a fallback, so the chatbot degrades instead of hanging/overrunning/crashing)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`agents/researcher_guard.py`, `guarded_research`, `_fallback_brief`, `DEFAULT_TIMEOUT_S`, `DEFAULT_RESEARCH_BUDGET`; re-points `delegate_to_researcher` from `research` to `guarded_research`; reuses `budget_guard`/`BudgetConfig`, `research`, `ResearchRequest`/`ResearchBrief`)
- [ ] Colab setup: imports + the typed contract + four fake researchers, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`two-agent-failure-surface.mmd`, `researcher-guard.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and proof demos (cells 6, 13, 20) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (a timeout wrapper with `future.result`; then a timeout+catch-all+fallback wrapper - no MedAssist app); Beat 4 advances MedAssist (`_fallback_brief` + defaults, then `guarded_research` and the delegate re-point)
- [ ] Beat 4 references the prior app artifact by exact name (`agents/researcher.py` `research`, `agents/medassist.py` `delegate_to_researcher`, `agent/budget.py` `budget_guard`/`BudgetConfig`, the `ResearchBrief` contract)
- [ ] app_artifact_in / app_artifact_out stated (in = `research` + the contract + `delegate_to_researcher` + `budget_guard`/`BudgetConfig`; out = `agents/researcher_guard.py` `guarded_research` + `_fallback_brief` + defaults, delegate re-pointed)
- [ ] Slides outline present (two groups: a second agent is a new failure surface; the researcher guard - timeout, budget, fallback)
- [ ] No new library; uses stdlib `concurrent.futures` (timeout) + the inherited `budget_guard` (budget); notebook mocks the researcher so it needs no live key, network, or spend
- [ ] concurrent.futures timeout API validated against current docs (`future.result(timeout=...)` raises `concurrent.futures.TimeoutError` and does NOT cancel the running worker)
- [ ] Recording timing reasonable for one video (~36 min, within 20-40)
- [ ] Bridges to next video in wrap-up (two-agent-observability: one cross-agent trace)
- [ ] before/app == video 7 after/app, byte-for-byte (typed two-agent setup + delegate policy + inherited budget present)
- [ ] after/app is a FULL runnable copy with `agents/researcher_guard.py` added and the delegate re-pointed; prior modules unchanged

# RESEARCH VALIDATED (June 2026)

1. https://docs.python.org/3/library/concurrent.futures.html - Official Python docs: `Future.result(timeout=...)` returns the value if the call completes within `timeout` seconds, otherwise raises `concurrent.futures.TimeoutError`; the timeout does not cancel the still-running call. Basis for the timeout in `guarded_research` (ThreadPoolExecutor + `future.result(timeout=timeout_s)` catching `TimeoutError`) and for the take-home that the timeout bounds the WAIT, not the worker thread.
2. https://www.augmentcode.com/blog/multi-agent-ai-systems-why-they-fail - Multi-agent LLM systems fail in production at high rates (reported 41 to 86.7 percent) from unstructured coordination and unhandled sub-agent failures; the fixes are structured contracts plus fault tolerance. Basis for Concept A's "a second agent is a new failure surface" framing and the rule that a failing dependency must not take down its caller.
3. https://www.codecentric.de/knowledge-hub/blog/resilience-design-patterns-retry-fallback-timeout-circuit-breaker - The resilience design patterns timeout, fallback, and circuit breaker: a timeout bounds how long you wait on a dependency, and a fallback returns a degraded-but-usable result when the dependency fails or times out, instead of propagating the failure. Basis for `guarded_research` combining a timeout with a `_fallback_brief` (fallback over blind retry).
4. https://www.anthropic.com/engineering/built-multi-agent-research-system - Anthropic's multi-agent research system uses roughly 15x more tokens than a single-agent chat (and about 90 percent better results on research tasks); token usage explains most of the cost/performance variance. Basis for giving the researcher its OWN, larger-but-bounded `DEFAULT_RESEARCH_BUDGET` and for the cost felt-pain in Concept B.
5. https://relayplane.com/blog/agent-runaway-costs-2026 - Runaway agent cost is a real production failure mode; the fix is a cost/token budget PER TASK with hard caps that halt gracefully, not just an iteration count. Basis for reusing `budget_guard` with `over_budget()` checked before start and `cap()` on a trip inside the researcher guard.
6. https://dev.to/alanwest/how-to-stop-your-llm-agent-from-looping-itself-into-oblivion-27eh - Hard caps plus a clean stop (return a degraded result rather than raise) keep an agent from looping or hanging itself into oblivion. Basis for `guarded_research` never raising and always returning a brief the chatbot can use.
