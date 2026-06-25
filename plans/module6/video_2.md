# Module 6 Video 2: Watch the Single Agent Struggle on Deep Research - Build Plan

> Title (recording): "Watch the Single Agent Struggle on Deep Research"
> Slug: single-agent-struggles-deep-research
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Module 5, MedAssist is ONE integrated agent that does everything: conversation, web
search, local and remote RAG, the fine-tuned specialists, memory, guardrails, source routing,
tracing, and a budget guard, all wired through a single entry point. As code, the inherited finished
Module 5 app exposes `agent/medassist.py` `build_medassist(tools=None, specialists=None)` (THE single
place every tool, RAG source, memory write, and guardrail is wired) and `run_medassist(user_message)`
(the one answer contract the Gradio app drives via `app.py` `respond`). It also has the agent factory
`agent/graph.py` `build_agent(tools, prompt)` (which calls `create_react_agent` from
`langgraph.prebuilt`), the tool registry `agent/medassist.py` `default_tools()`, the web tool
`tools/web_search.py` `web_search()`, remote RAG `rag/remote.py` `remote_retrieve()`, the tool schema
helper `tools/schemas.py` `tool_spec()`, the cost and latency accounting `agent/budget.py`
`budget_guard()` (reads LiteLLM `response_cost`), the lightweight tracing `observability/trace.py`
`trace`, and `config` (LiteLLM since Module 2, default `openai/gpt-4o-mini`).

Module 6 splits that one agent into TWO: a conversational CHATBOT (the inherited integrated agent) and
a dedicated RESEARCHER sub-agent the chatbot calls only when a question needs deep digging, with a
typed handoff, a delegation policy, and timeout/budget/fallback around the second agent. But you do
not reach for a second agent on faith. Video 1 was the slides-only concept opener (the supervisor and
sub-agent pattern; split only when one agent visibly struggles). Video 2 is the first build of the
module, and it builds the thing that EARNS the split: a felt-pain MEASURE. We give the single Module 5
agent a genuinely research-heavy question and record what it costs - the step count, the wall-clock
latency, and how big its running context grew - so the cost of NOT splitting is a number, not a
feeling.

The key insight the learner leaves with: a single agent doing deep multi-step research INLINE pays a
compounding price. Each ReAct step appends the model's reasoning and the raw tool results to the same
running message list, so the context window grows step by step; every later model call then reprocesses
that whole history, which is why the agent gets slow, costly, and unfocused on a deep question. You do
not split on a hunch; you first MEASURE the single agent so the v10 two-agent scorecard has a real
baseline. This is the problem-first move of the whole module: feel the pain (the single agent straining
on a deep question) before any fix arrives.

The learner should FEEL the problem first. On a simple question the single agent is fine and fast. The
pain only shows on a research-heavy question, where it loops many times, its context fills with raw
intermediate results, and every turn gets slower. Video 2 makes that pain visible by recording it,
which is exactly what motivates the chatbot/researcher split in videos 3 through 10.

**Coordination with Video 1 (one-agent-not-enough)**: Video 1 is the slides-only concept opener of
Module 6 (it frames the supervisor and sub-agent pattern and writes no code). Module 6's app dir began
as a byte-for-byte copy of the finished Module 5 app, and Video 1 added nothing (DoD V1.0: "No app
delta. before/app == after/app == the finished Module 5 app."), so `before/app` of THIS video equals
Video 1's `after/app` equals the finished Module 5 app. The continuity gate is satisfied:
`app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1 (the finished Module 5 symbols,
unchanged).

**Coordination with Video 3 (design-two-agent-split)**: This video hands forward the recorded struggle
measure (`agents/struggle_probe.py` `deep_probe` plus the new `agents/` package) and, more importantly,
the MOTIVATION for the split (a concrete, slow, context-bloated number). Video 3 starts the design by
adding `agents/contract.py` (the typed `ResearchRequest` / `ResearchBrief` boundary between the chatbot
and the researcher), extending the SAME `agents/` package this video creates. So `app_artifact_out` of
Video 2 (`agents/__init__.py` + `agents/struggle_probe.py` `deep_probe`) is part of `app_artifact_in`
of Video 3.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook runs on Colab (installs + imports
  + a tiny mock). Bedrock appears only in the Module 6 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2; `config`). In this
  video the model is NOT actually called in the notebook teaching cells: the isolated demo uses a
  scripted fake `messages` result, and the app-build beat runs `deep_probe` with the single agent
  MOCKED (a `MagicMock` whose `.invoke` returns a scripted multi-step result), so the concept is taught
  with zero token spend. The real single-agent struggle is shown on camera in Gradio (DoD V2.3,
  MANUAL/LIVE).
- **Library choices**: no NEW library this video. It is pure measurement over the inherited Module 2
  through 5 stack: LiteLLM and LangGraph `create_react_agent` (both inherited, both mocked in the
  notebook), plus Python standard library `time.perf_counter` for latency, `dataclasses` for the
  recorded result, and `unittest.mock` for the mocked run. The chatbot/researcher split machinery
  (contract, researcher, delegate tool) arrives in Videos 3 and after, NOT here. Notebook installs:
  `litellm==1.89.3` and `langgraph==0.3.*` (inherited from Modules 2 and 4; web-validated current
  stable, June 2026), present only so the notebook mirrors the app environment.
- **Dataset / source choices**: none loaded this video. The deep question is a single inline medical
  string (a guideline-heavy research question such as the latest management of resistant hypertension);
  the medical corpus (MedQA via the HF mirror `MedRAG/textbooks`, referenced from repo-root
  `assets/medical_textbooks/`) is named only as what the single agent would retrieve from during a deep
  run, not loaded here.
- **App artifact**: carried IN = the finished Module 5 symbols [`agent/medassist.py` `build_medassist`,
  `run_medassist`, `default_tools`, `agent/graph.py` `build_agent`, `tools/web_search.py` `web_search`,
  `rag/remote.py` `remote_retrieve`, `tools/schemas.py` `tool_spec`, `agent/budget.py` `budget_guard`,
  `observability/trace.py` `trace`, `config`]; produced OUT = NEW `medassist/agents/__init__.py` and
  `medassist/agents/struggle_probe.py` `deep_probe(question, agent=None) -> dict` (with the
  `StruggleReport` dataclass), the recorded single-agent struggle that motivates the two-agent split.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `context_bloat_per_step.mmd`
  - Diagram path: `plans/module6/video_2/diagrams/context_bloat_per_step.mmd`
  - Description: The felt-pain core of the video, as a left-to-right ReAct loop showing the context
    window filling step by step. A row of boxes "Step 1: model reasons -> tool call", "Step 2: tool
    returns raw results", "Step 3: model reasons again", "Step 4: tool returns more raw results",
    "Step 5: model synthesizes", each with an attached growing bar labeled "running context (messages
    list)" that gets taller at every step (short at step 1, tall and red by step 5). A caption under
    the bars reads "every step appends the model's reasoning AND the raw tool results to the SAME
    message list; the window only grows". A side note points at the last step: "every later model call
    reprocesses the whole history, so each turn is slower and costlier (Lost in the Middle, context
    rot)". A footnote: "one agent doing deep research inline pays a compounding price". This is the
    primary teaching device of the video.
  - Diagram slug: `measure_then_split.mmd`
  - Diagram path: `plans/module6/video_2/diagrams/measure_then_split.mmd`
  - Description: The "measure before you split" discipline, as a left-to-right flow. STEP 1 box "run a
    deep question through the SINGLE agent (build_medassist)" -> STEP 2 box "RECORD steps, latency
    (time.perf_counter), and context size (sum of message content)" -> STEP 3 box "this is the
    STRUGGLE baseline" -> a dashed forward arrow to a faded box "v3 to v10: split off a researcher with
    its OWN isolated context, then score the two-agent setup against THIS baseline (v10)". A caption
    under STEP 2 reads "you reach for a second agent only when one visibly struggles, and struggle is a
    number, not a feeling". A side note points at STEP 1: "the SAME single agent the running bot uses
    (build_medassist), so the measure is honest". This is the second teaching device: it teaches WHY we
    measure the struggle before splitting.
  - Diagram slug: `where_struggle_probe_lives.mmd`
  - Diagram path: `plans/module6/video_2/diagrams/where_struggle_probe_lives.mmd`
  - Description: The app-level view (Beat 4 motivation), showing where the struggle probe and the
    coming two-agent machinery live relative to the Module 5 agent. CENTER box "agent/medassist.py
    build_medassist() (the ONE Module 5 integrated agent)" drawn unchanged and highlighted, captioned
    "Module 6 does not change this agent yet; v2 only MEASURES it". Off to the side, a NEW box "agents/
    package (new this video)" containing one filled item "struggle_probe.py -> deep_probe() (the
    struggle number)" and several faded items "contract.py (v3)", "researcher.py (v4)", "medassist.py
    delegate_to_researcher (v5)", "delegate_policy.py (v6)", "researcher_guard.py (v8)", with a solid
    arrow from deep_probe to build_medassist labeled "deep_probe RUNS build_medassist and records the
    cost" and a dashed arrow from the faded items to build_medassist labeled "v5 to v9 wire the
    researcher onto the chatbot". A footnote: "Video 2 only creates the agents/ package and records the
    struggle; nothing is split yet". This is the diagram for the app-build beat and shows the package
    the two-agent split starts.

## App Delta

This video DOES change `app`. It adds a NEW `agents/` package whose first member RECORDS the single
agent's struggle on a deep question. It does NOT touch `build_medassist`, `run_medassist`,
`build_agent`, or `app.py` `respond` (the agent behaves exactly as in Module 5; it is only measured,
not changed). This matches DoD Video 2 rows V2.1 (`agents/struggle_probe.py` exposes `deep_probe(
question) -> dict` recording steps, latency, and context size for the single agent) and V2.2 (a
model-mocked multi-step scripted run reports a high step count / growing context). V2.3 is the
on-camera Gradio check (MANUAL/LIVE).

What `before/app/` already contains (== Video 1 `after/app/` == finished Module 5 app, byte-for-byte):
- `medassist/agent/medassist.py` `build_medassist(tools=None, specialists=None)` (the ONE integrated
  agent; every tool, RAG source, memory write, and guardrail is reached through it),
  `run_medassist(user_message)` (the single answer contract `app.py` `respond` drives), and
  `default_tools()` (the registered tool set: web + local RAG + remote RAG + utilities).
- `medassist/agent/graph.py` `build_agent(tools, prompt)` (the agent factory; calls
  `create_react_agent` from `langgraph.prebuilt`). Calling `.invoke({"messages": [...]})` runs a turn
  and returns a dict whose `"messages"` list is the running context.
- `medassist/tools/web_search.py` `web_search()`, `medassist/rag/remote.py` `remote_retrieve()` (the
  research tools the single agent loops over on a deep question), `medassist/tools/schemas.py`
  `tool_spec()`.
- `medassist/agent/budget.py` `budget_guard` (the Module 4 cost and latency accounting; reads LiteLLM
  `response_cost`), `medassist/observability/trace.py` `trace`, `config`.
- `medassist/app.py` `respond(message, history)` driving `run_medassist` behind the Gradio `demo`.

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- NEW file `medassist/agents/__init__.py`: the package docstring naming the two-agent machinery Module
  6 builds (struggle_probe v2, contract v3/v7, researcher v4, medassist delegate v5, delegate_policy
  v6, researcher_guard v8) and noting that importing the package has NO side effects (no model call, no
  network). It is the package the rest of Module 6 grows.
- NEW file `medassist/agents/struggle_probe.py` exposing:
  - a `StruggleReport` dataclass: `question` (str), `steps` (int), `latency_s` (float), `context_chars`
    (int), `messages` (int), `notes` (list[str]) - what the single agent cost on one deep question.
  - a module-private `_context_size(messages) -> int` helper that sums the character length of every
    message's content (the running context window the single agent carries), handling both dict
    messages (`m.get("content")`) and object messages (`getattr(m, "content", "")`).
  - `deep_probe(question, agent=None) -> dict`: `agent` defaults to
    `medassist.agent.medassist.build_medassist()` (referenced by exact name) and is INJECTED so the unit
    layer mocks it with a scripted multi-step run (no live call). It times `agent.invoke({"messages":
    [{"role": "user", "content": question}]})` with `time.perf_counter()`, reads `result["messages"]`,
    computes `steps = max(len(messages) - 1, 0)` (each model/tool turn after the user turn is one step),
    `context_chars = _context_size(messages)`, appends a note when `steps >= 4` ("single agent took N
    steps on a deep question") and another when `context_chars >= 1000` ("context grew to N chars in one
    turn"), and returns `{"question", "steps", "latency_s", "context_chars", "messages", "notes"}`. The
    single agent is the inherited `build_medassist`, so the struggle measure is honest (mocked in the
    unit layer, no live call).
- Light test (agent mocked): `tests/unit/test_agents_struggle_probe.py` with
  `test_deep_probe_reports_high_step_count` (V2.2: a `MagicMock` agent whose `.invoke` returns a
  six-message scripted deep run; asserts `out["steps"] >= 4` and `out["messages"] == 6`) and
  `test_deep_probe_reports_growing_context` (V2.1/V2.2: the same scripted run with a long retrieved
  passage; asserts `out["context_chars"] >= 1000`, that a "context grew" note is present, and
  `out["latency_s"] >= 0.0`). No live calls.

Beat 4 references the prior artifact by EXACT name: `deep_probe` defaults its `agent` to
`medassist.agent.medassist.build_medassist()` (the inherited Module 5 one integrated agent) and reads
the `result["messages"]` list that `build_agent`'s `create_react_agent` returns. The package exists so
videos 3 through 10 can build the researcher and split the deep research off the single agent that
`deep_probe` just measured.

- **app_artifact_in** = the finished Module 5 symbols (listed in Context; the key one Beat 4 names is
  `agent/medassist.py` `build_medassist`, with `build_agent` named as what produces the
  `result["messages"]` the probe measures).
- **app_artifact_out** = NEW `medassist/agents/__init__.py` and `medassist/agents/struggle_probe.py`
  `deep_probe()` (+ the `StruggleReport` dataclass): the recorded single-agent struggle the two-agent
  split is motivated by and (in v10) scored against.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 2 is
byte-for-byte equal to `after/app` of Video 1 (which equals the finished Module 5 app, since Video 1
has no app delta). `app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1.

## Slides Outline

BEFORE-side concept deck (`module_6/video_2/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the felt pain (one agent doing deep research inline gets slow
and bloated), delivers the three diagrams, and bridges into the build (record the struggle). Two
concepts: (A) why a single agent's context window bloats and slows step by step on a deep question, and
(B) why we MEASURE the struggle first, before splitting into two agents. Target ~12 slides.

- Slide 1: Title and hook - "Watch the Single Agent Struggle on Deep Research". MedAssist answers
  simple questions fast today. So why split into two agents? Visual: the Gradio window mid-answer on a
  deep question, with a slow clock and a growing stack of raw results floating beside it.
- Slide 2: Where we are on the journey - Module 5 left us ONE integrated agent that does everything,
  including deep research inline. Module 6 splits the deep work off. Visual: the one
  `build_medassist` box doing conversation AND research.
- Slide 3: The problem, felt - on a research-heavy question the single agent loops many times: search,
  retrieve, reason, search again. On a simple question it is fine. Visual: a simple question answered in
  one hop next to a deep question spawning many hops.
- Slide 4: The problem, named - a single agent doing deep research INLINE pays a compounding price: its
  context fills with raw intermediate results, and every later model call reprocesses the whole history.
  Visual: a definition card "deep research inline + one growing context = slow, costly, unfocused".
- Slide 5: Diagram - the context window fills step by step (the primary teaching device).
  `<!-- DIAGRAM: context_bloat_per_step -->` Visual: the ReAct loop with a context bar growing at every
  step.
- Slide 6: Why it hurts - a bloated context is not just slow and costly, it is WORSE: the model loses
  relevant facts in the middle of a long window (Lost in the Middle, context rot). Visual: a long
  context strip with the key fact buried and faded in the middle.
- Slide 7: The discipline - you reach for a second agent only when one VISIBLY struggles. So first
  MEASURE the single agent; struggle has to be a number, not a feeling. Visual: a "measure first" stamp
  over the single agent.
- Slide 8: Diagram - measure before you split (the second teaching device).
  `<!-- DIAGRAM: measure_then_split -->` Visual: run -> record steps + latency + context -> struggle
  baseline -> faded v3 to v10 split and v10 scorecard.
- Slide 9: What we record - for one deep question we count the steps, time the call
  (time.perf_counter), and measure the running context size (sum of message content). Visual: a small
  recorded row (question, steps, latency, context_chars).
- Slide 10: Diagram - where the struggle probe and the coming two-agent machinery slot in (the app
  view). `<!-- DIAGRAM: where_struggle_probe_lives -->` Visual: the unchanged `build_medassist` and the
  new `agents/` package with `deep_probe` filled and the future split items faded.
- Slide 11: Honest note - the single agent is not bad; it is the right DEFAULT. Multi-agent adds
  coordination overhead and often underperforms a single agent, so you split only when you can show the
  pain. We are about to show it with numbers, not vibes. Visual: a balance scale, "single agent
  (default) vs two agents (earned by a measured struggle)".
- Slide 12: Where we go next - Video 3 designs the two-agent split: the chatbot/researcher boundary and
  the handoff contract drawn before any wiring. Visual: the new package with the next item
  ("contract") lighting up, "you are here" marker.

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_2/before/notebooks/single_agent_struggles.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_6/video_2/after/notebooks/single_agent_struggles.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_6/video_2/before/app/`  (== Video 1 after/app == finished
  Module 5 app)
- **After app (full copy)**:      `module_6/video_2/after/app/`   (adds `agents/__init__.py` and
  `agents/struggle_probe.py`)
- **Before slides (HTML deck)**:  `module_6/video_2/before/slides/`  (the ~12-slide deck above)
- **Diagram 1**: `plans/module6/video_2/diagrams/context_bloat_per_step.mmd`
- **Diagram 2**: `plans/module6/video_2/diagrams/measure_then_split.mmd`
- **Diagram 3**: `plans/module6/video_2/diagrams/where_struggle_probe_lives.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 4: hook, the deep-research pain, the inline-research naming | 5 min | Slides (presented) |
| Slides 5 to 11: the three diagrams + lost-in-the-middle + measure-first + the honest caution | 7 min | Slides + diagrams |
| Section 0: Colab setup (install + imports) | 2 min | Code (runnable) |
| Concept A: one growing context is slow and lossy - problem + diagram + isolated `# None` | 9 min | Problem + Diagram + 1 live-fill cell |
| Concept B: record the single-agent struggle (the app build) - diagram + isolated `# None` + app-build `# None` | 11 min | Diagram + 2 live-fill cells |
| Wrap-up + bridge to Video 3 | 2 min | Markdown |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `single_agent_struggles`. It teaches two concepts with the 4-beat arc each. Concept A
is the generic idea (a single agent's running context grows step by step on a deep task, which makes it
slow, costly, and lossy; you have to MEASURE it to see the pain) in isolation. Concept B is the app
build (the new `agents/` package and `deep_probe()` over the inherited `build_medassist`). Setup cells
(0 to 3) are fully runnable in both before and after; every teaching code cell is a bare `# None` in
the before notebook and the filled, runnable implementation in the after notebook. The after-fill
reference for each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 6, Video 2: Watch the Single Agent Struggle on Deep Research

MedAssist answers simple questions fast today. So why would we split it into two agents? Because a
single agent doing deep, multi-step research INLINE pays a compounding price. Every research step
appends the model's reasoning AND the raw tool results to the same running message list, so the
context window only grows; every later model call then reprocesses that whole history, which is why
the agent gets slow, costly, and unfocused on a research-heavy question. Before we split anything, we
have to EARN the decision by measuring what the single agent costs on a deep question. That recorded
number is the struggle the rest of this module fixes and (in Video 10) scores against.

**Learning objectives**
- Understand why a single agent's context window grows step by step on a deep research task and why
  that makes it slow, costly, and lossy.
- Learn the discipline of measuring a struggle BASELINE (steps, latency, context size) before
  reaching for a second agent.
- Build a new `agents/` package and `deep_probe()` that runs a deep question through the inherited
  single agent (`build_medassist`) and records the struggle metrics.

Nothing the bot does CHANGES this video. The single agent answers exactly as in Module 5; we only
MEASURE it. The win is a recorded number, the struggle that videos 3 through 10 split off into a
dedicated researcher and prove the gain against.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the agent stack we have used since Modules 2 and 4
(LiteLLM and LangGraph) and import what we need. We will NOT spend any tokens in this notebook: the
isolated demo uses a scripted fake run, and the app-build beat runs `deep_probe` with the single
agent MOCKED, so the real model is never called here. The live single-agent struggle is shown on
camera in the Gradio app.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new library this video; this is the inherited
# Module 2 and Module 4 agent stack (LiteLLM + LangGraph). web-validated current stable, June 2026.
!pip install -q litellm==1.89.3 "langgraph==0.3.*"
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
# Setup cell - fully runnable in before and after.
import getpass
import os
import time
from dataclasses import dataclass, field
from unittest.mock import MagicMock

# MedAssist routes every model call through LiteLLM (since Module 2). The single agent is the
# inherited build_medassist on openai/gpt-4o-mini. We set the key so a real call WOULD resolve, even
# though this notebook mocks the agent and never calls the model.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai/gpt-4o-mini"  # the LiteLLM provider-prefixed form the inherited agent uses
print("setup ok; single-agent model:", MODEL)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - one growing context on a deep task

```markdown
## Concept A: one agent's context grows step by step on a deep task

Our single agent does deep research INLINE: on a research-heavy question it searches, retrieves,
reasons, searches again, all in one loop. On a simple question that loop is one or two hops and it is
fast. The pain only shows on a deep question, where every step appends the model's reasoning AND the
raw tool results to the SAME running message list. The window only grows, and every later model call
reprocesses the whole thing.

<!-- on camera: ask the room - the bot is fast on a simple question, so what is the problem? The
problem is depth. On a deep question the single agent loops many times and its context fills with raw
results, so each turn is slower and costlier than the last. Let me show the shape of the pain with a
tiny generic example first, away from the app. -->

To SEE the pain you have to measure it. Below is a stand-in for "a single agent's run on a deep
question": a scripted list of messages that grows step by step, the way a real ReAct loop's context
does. We cannot judge it until we count the steps and measure how big the context got.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable scripted deep run (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): a scripted single-agent run on a deep question.
# Each entry is one message in the running context; tool messages carry big raw results that bloat it.
long_passage = "retrieved guideline text " * 80  # a big raw result, like a real retrieval

scripted_run = {
    "messages": [
        {"role": "user", "content": "What is the latest guidance on managing resistant hypertension?"},
        {"role": "assistant", "content": "I should search and retrieve the guidelines."},
        {"role": "tool", "content": long_passage},
        {"role": "assistant", "content": "Let me look deeper at the drug classes."},
        {"role": "tool", "content": long_passage},
        {"role": "assistant", "content": "Here is a synthesized answer with the findings."},
    ]
}

# It "ran" and produced an answer; but we have no idea what it COST until we measure the run.
print("messages in the run:", len(scripted_run["messages"]))
print("last message:", scripted_run["messages"][-1]["content"])
# Looks fine on the surface. The pain (many steps, a bloated context) is invisible until we MEASURE it.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - the context window fills step by step

```markdown
<!-- DIAGRAM: a left-to-right ReAct loop (reason -> tool -> reason -> tool -> synthesize) with a
"running context (messages list)" bar that grows taller at every step (short at step 1, tall and red
by step 5); caption: every step appends reasoning AND raw tool results to the same list, the window
only grows; side note: every later model call reprocesses the whole history, so each turn is slower
and costlier (Lost in the Middle, context rot) -->

The picture below is the whole problem in one image. Each ReAct step appends the model's reasoning and
the raw tool results to the same message list, so the running context bar grows at every step. By the
last step the window is large, every model call has reprocessed all of it, and the model can even lose
the relevant fact in the middle of a long context. Video 2 records this struggle as a number.

[View diagram](video_2/diagrams/context_bloat_per_step.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: count the steps and measure the context size

Let us write the measuring discipline in isolation, with no MedAssist code at all. Given a run's
`messages` list, we count the steps (every message after the initial user turn is one step) and sum
the character length of every message's content (the running context the agent carries). This is the
exact move `deep_probe` will use on the real single agent: you cannot claim a struggle without a
number.

<!-- on camera: I fill the counting live. Two numbers: steps = messages after the user turn, and
context size = total characters across all message contents. Once they are numbers, the pain (and
later the improvement) is real, not a vibe. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). From a run's messages list, count the steps and the context size.
# None
# <!-- after-fill reference:
# def measure_run(messages):
#     """Return (steps, context_chars) from a run's messages list. The measuring discipline."""
#     steps = max(len(messages) - 1, 0)          # every message after the user turn is one step
#     context_chars = sum(len(str(m.get("content") or "")) for m in messages)  # total running context
#     return steps, context_chars
#
# steps, context_chars = measure_run(scripted_run["messages"])
# print("steps:", steps)                  # 5: the single agent looped many times on a deep question
# print("context_chars:", context_chars)  # large: the window filled with raw retrieved results
# -->
```

## Cell 9 - Markdown: Concept B, Beat 1 (Problem) - MedAssist has no recorded struggle

```markdown
## Concept B: record the single-agent struggle (the app build)

Now we do the same move on the real app. MedAssist's single agent is the inherited
`build_medassist()` (the ONE integrated agent from Modules 4 and 5), and it does deep research inline.
Today we have NO recorded number for what a deep question COSTS it: how many steps it takes and how
big its context grows. Without that number, the Video 10 two-agent scorecard ("did the split help?")
has nothing to compare against, and the decision to split is a hunch.

<!-- on camera: this is the exact discipline from Concept A, now on the real single agent. I run a
deep question through build_medassist, time it, count the steps, and measure the context. I do NOT
change the agent - Module 6 splits it later; v2 only measures it. We are creating the struggle number
that earns the split. -->

We add a new `agents/` package (the home for everything the two-agent split builds) and its first
member, `deep_probe()`, which runs a deep question through the single agent and records the struggle.
```

## Cell 10 - Markdown: Concept B, Beat 2 (Diagram) - where the struggle probe and the split slot in

```markdown
<!-- DIAGRAM: the unchanged build_medassist() (the one Module 5 integrated agent) highlighted, and a
NEW agents/ package with struggle_probe.py -> deep_probe() filled plus faded future items (contract
v3, researcher v4, medassist delegate v5, delegate_policy v6, researcher_guard v8); a solid arrow
deep_probe -> build_medassist labeled "deep_probe RUNS the single agent and records the cost", and a
dashed arrow from the faded items to build_medassist labeled "v5 to v9 wire the researcher onto the
chatbot" -->

The picture below shows where this lives in the app. The Module 5 `build_medassist` agent is
unchanged. We create the new `agents/` package and put the struggle probe in it. Nothing is split
yet, videos 3 through 9 build the researcher and wire it onto the chatbot.

[View diagram](video_2/diagrams/where_struggle_probe_lives.mmd)
```

## Cell 11 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a struggle runner over a fake agent

Before we touch the app, let us practice the exact shape with a FAKE agent, so the idea is clear and
no tokens are spent. We write a small runner that takes an agent, invokes it on a question while
timing the call, then counts the steps and measures the context from the returned messages. This is
exactly the shape `deep_probe` will use, just with the real `build_medassist`.

<!-- on camera: I fill the runner live. Note it times the invoke, reads result["messages"], counts
steps, and measures context size. Same shape as the app function, with a fake agent so we spend
nothing. -->
```

## Cell 12 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A fake agent, then a struggle runner in the real shape (timed, counted).
fake_agent = MagicMock()
fake_agent.invoke.return_value = scripted_run  # the scripted multi-step deep run from Cell 5

# None
# <!-- after-fill reference:
# def run_struggle(agent, question):
#     """Invoke the agent on the question, timing it, and return (steps, latency_s, context_chars)."""
#     start = time.perf_counter()
#     result = agent.invoke({"messages": [{"role": "user", "content": question}]})
#     latency = time.perf_counter() - start
#     messages = result["messages"]
#     steps = max(len(messages) - 1, 0)
#     context_chars = sum(len(str(m.get("content") or "")) for m in messages)
#     return steps, latency, context_chars
#
# steps, latency, context_chars = run_struggle(fake_agent, "deep hypertension question")
# print("steps:", steps, "latency_s:", round(latency, 4), "context_chars:", context_chars)
# -->
```

## Cell 13 - Markdown: Concept B, Beat 4 (App build) lead-in - the agents package and StruggleReport

```markdown
### App build: create the agents package and the StruggleReport

Now we add it to MedAssist for real. We create `medassist/agents/` (the package for the whole
two-agent split) and start `agents/struggle_probe.py`. First the `StruggleReport` dataclass (what the
single agent cost on one deep question: steps, latency, context size, message count, and notes), then
a helper that sums the running context size from a messages list.

<!-- on camera: I write the StruggleReport dataclass and the context-size helper. The dataclass is
the record of the struggle. The helper sums the content length across all messages, handling both
dict messages and LangGraph message objects, because the real agent returns objects. -->
```

## Cell 14 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (StruggleReport + helper)

```python
# App build: the start of medassist/agents/struggle_probe.py.
@dataclass
class StruggleReport:
    question: str
    steps: int = 0
    latency_s: float = 0.0
    context_chars: int = 0
    messages: int = 0
    notes: list = field(default_factory=list)

# None
# <!-- after-fill reference:
# def _context_size(messages):
#     """Total character size of the running message context (the window the single agent carries)."""
#     total = 0
#     for m in messages:
#         content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
#         total += len(str(content or ""))
#     return total
#
# print(_context_size(scripted_run["messages"]))  # the size of the bloated deep-run context
# -->
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) - deep_probe over the single agent

```markdown
### App build: run a deep question through the single agent and record the struggle

Now the public function. `deep_probe(question, agent=None)` defaults `agent` to the inherited
`build_medassist()` (referenced by exact name) and is injected so we can mock it. It times the
`agent.invoke(...)` call, reads `result["messages"]`, counts the steps, measures the context size, and
adds a note when the step count is high or the context grew large. This is the struggle the v10
scorecard compares the two-agent setup against.

<!-- on camera: I write deep_probe. The key line is `agent = agent or build_medassist()` - the SAME
single agent the running bot uses, so the measure is honest. I time the invoke, count steps, measure
context, and flag the struggle in notes. This dict is the number that earns the two-agent split. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (deep_probe)

```python
# App build: the public deep_probe over the single agent (the struggle number that earns the split).
# In the app this imports `from medassist.agent import medassist as integrated_agent` and defaults the
# agent to integrated_agent.build_medassist(); here we inject the fake_agent so nothing is called live.

# None
# <!-- after-fill reference:
# def deep_probe(question, agent=None):
#     """Run a deep question through the SINGLE integrated agent and measure the struggle."""
#     agent = agent if agent is not None else build_medassist()   # the inherited Module 5 single agent
#     start = time.perf_counter()
#     result = agent.invoke({"messages": [{"role": "user", "content": question}]})
#     latency = time.perf_counter() - start
#     messages = result.get("messages", []) if isinstance(result, dict) else []
#     steps = max(len(messages) - 1, 0)
#     report = StruggleReport(question=question, steps=steps, latency_s=latency,
#                             context_chars=_context_size(messages), messages=len(messages))
#     if steps >= 4:
#         report.notes.append(f"single agent took {steps} steps on a deep question")
#     if report.context_chars >= 1000:
#         report.notes.append(f"context grew to {report.context_chars} chars in one turn")
#     return {"question": report.question, "steps": report.steps, "latency_s": report.latency_s,
#             "context_chars": report.context_chars, "messages": report.messages, "notes": report.notes}
#
# out = deep_probe("What is the latest guidance on managing resistant hypertension?", agent=fake_agent)
# print(out["steps"], "steps,", out["context_chars"], "chars,", out["notes"])
# -->
```

## Cell 17 - Markdown: Verify the struggle probe records the deep run (lead-in)

```markdown
### Verify the struggle probe (mocked, no live call)

The real proof is running a deep question on camera in Gradio and watching the single agent strain.
Here we just confirm the probe holds with the agent mocked: a scripted multi-step deep run reports a
high step count and a context that grew large. This is the V2.1 / V2.2 light test.
```

## Cell 18 - Code: Verify the struggle probe - bare # None teaching cell

```python
# Confirm deep_probe reports a high step count and a growing context, with the agent mocked (no call).
# None
# <!-- after-fill reference:
# agent = MagicMock()
# long = "passage " * 200  # a long retrieved passage that bloats the context
# agent.invoke.return_value = {
#     "messages": [
#         {"role": "user", "content": "What is the latest guidance on managing resistant hypertension?"},
#         {"role": "assistant", "content": "I should search and retrieve."},
#         {"role": "tool", "content": long},
#         {"role": "assistant", "content": "Let me look deeper."},
#         {"role": "tool", "content": long},
#         {"role": "assistant", "content": "Synthesized answer with the findings."},
#     ]
# }
# out = deep_probe("deep hypertension question", agent=agent)
# assert out["steps"] >= 4
# assert out["messages"] == 6
# assert out["context_chars"] >= 1000
# assert any("context grew" in n for n in out["notes"])
# assert out["latency_s"] >= 0.0
# print("struggle recorded ok:", out["steps"], "steps,", out["context_chars"], "chars")
# -->
```

## Cell 19 - Markdown: Wrap-up and bridge to Video 3

```markdown
## Wrap-up: we now have a struggle to fix

We created the new `medassist/agents/` package and its first member, `agents/struggle_probe.py`
`deep_probe()`, which runs a deep question through the single agent (the inherited `build_medassist`)
and records the steps, the latency, and how big the context grew. Nothing the agent does changed; we
only MEASURED it. What we gained is a recorded single-agent STRUGGLE: the slow, bloated number that
earns the two-agent split and that Video 10 scores the chatbot/researcher setup against.

**App capability added this video**: the recorded single-agent struggle (`agents/struggle_probe.py`
`deep_probe`), the felt-pain number that motivates splitting deep research off into a dedicated
researcher.

**Next (Video 3, Design the Two-Agent Split)**: now that the struggle is a number, we design the fix.
We draw the chatbot/researcher boundary and the handoff contract (`agents/contract.py`
`ResearchRequest` in, `ResearchBrief` out) before any wiring, so the second agent has a clean
boundary from the start.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`build_medassist`, `build_agent`, the new `agents/struggle_probe.py` `deep_probe`)
- [ ] Colab setup: install + imports + key load, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (three diagrams, two concepts)
- [ ] Every teaching code cell is a bare `# None` (no leaked solution)
- [ ] Beat 3 is an isolated demo (fake messages / fake agent); Beat 4 advances MedAssist (deep_probe)
- [ ] Beat 4 references the prior app artifact by exact name (`build_medassist`)
- [ ] app_artifact_in (`build_medassist`) / app_artifact_out (`agents/struggle_probe.py` `deep_probe`)
      stated
- [ ] before/app == prior after/app continuity recorded (== Video 1 after/app == finished Module 5 app)
- [ ] Slides outline present (~12 slides)
- [ ] No dataset loaded this video (the deep question is an inline string; corpus only named)
- [ ] All library versions pinned to web-verified current stable (litellm 1.89.3, langgraph 0.3.*)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Video 3 (Design the Two-Agent Split) in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.langchain.com (Benchmarking Single Agent Performance) - "Both more context and more
   tools degrade agent performance; agents that require longer trajectories degrade more quickly."
   Confirms step count and context size are the right struggle metrics for a single agent on a deep
   task.
2. https://docs.langchain.com/oss/python/langchain/multi-agent/subagents (Deep Agents / subagents) -
   "Subagents isolate work by running with their own context window." Confirms the v3+ fix (a researcher
   subagent with isolated context) is the documented answer to the exact bloat v2 measures.
3. https://cs.stanford.edu (Lost in the Middle: How Language Models Use Long Contexts) - model accuracy
   degrades when the relevant fact sits in the middle of a long context. Confirms a bloated single-agent
   context is not just slow and costly but lossy, the deeper reason to split.
4. https://blog.exe.dev (Expensively Quadratic: the LLM Agent Cost Curve) and https://waxell.ai
   (AI Agent Context Window Cost) - every LLM call reprocesses the full running history, so a growing
   context compounds latency and cost per turn. Confirms why inline deep research gets slow and costly.
5. https://forum.langchain.com (Create_react_agent internal loop) and the LangGraph ReAct pattern docs
   - `create_react_agent().invoke()` runs the loop internally and returns the final state whose
   `messages` list persists across iterations. Confirms `len(messages) - 1` is a valid step proxy and
   `result["messages"]` is the running context `deep_probe` measures.
6. https://pypi.org/project/litellm and https://www.langchain.com (LangGraph 0.3 Release: Prebuilt
   Agents) - litellm clean stable line and langgraph 0.3.x prebuilt agents (ReAct/Supervisor/Swarm)
   with `create_react_agent` in `langgraph-prebuilt`, importable as `from langgraph.prebuilt import
   create_react_agent` (the path the inherited app uses). Confirms the pinned, inherited stack.
7. https://openlayer.com (Multi-Agent Architecture Guide) and https://learn.microsoft.com (Single agent
   or multiple agents) - start with a single agent and transition to multi-agent only when performance
   limits are reached; multi-agent adds coordination overhead. Confirms the module thesis: split only
   when one agent visibly struggles.
8. https://www.sciencedirect.com (Deep Research Agents in medical contexts) and the AHA / Nature
   resistant-hypertension guidelines - deep medical questions are genuinely multistep and demand
   citations, which is why a guideline-heavy question (resistant hypertension) is the right on-camera
   struggle probe.
