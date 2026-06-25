# Module 5 Video 2: When the Generalist Is the Wrong Tool - Build Plan

> Title (recording): "When the Generalist Is the Wrong Tool"
> Slug: generalist-wrong-tool
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Module 4, MedAssist is ONE integrated agent. As code, the inherited finished Module 4
app exposes the single entry point `agent/medassist.py` `build_medassist(tools=None, specialists=None)`
and `run_medassist(user_message)` (the composition root the Gradio app drives), with the OPTIONAL
`specialists=` slot deliberately left empty for this module to fill. It also has the tool registry
helper `agent/medassist.py` `default_tools()`, the tool schema helper `tools/schemas.py` `tool_spec()`,
the source routing `agent/routing.py` `route_source()`, the DeepEval harness `rag/eval.py` `run_eval()`
(from Module 3), the cost and latency accounting `agent/budget.py` `budget_guard` / `BudgetConfig`
(from Module 4 video 11, which reads LiteLLM `response_cost`), the model layer `llm/client.py`
`chat(messages)` (LiteLLM since Module 2, default `openai/gpt-4o-mini`), `config.py` `get_settings()`,
and `app.py` `respond(message, history)` driving `run_medassist` behind the Module 1 Gradio window.

Module 5 fine-tunes two small specialists with PEFT and LoRA, a summarizer and a classifier, then
teaches the agent to delegate the right narrow job to the right specialist. But before training
anything, we have to EARN the decision to fine-tune. Video 1 was the slides-only concept opener
(fine-tuning and PEFT, the two shapes). Video 2 is the first build of the module, and it builds the
thing the rest of the module is measured against: the generalist BASELINE. We make the integrated
agent's general model (`llm.client.chat`, the same model the running bot uses) do the two narrow
specialist jobs, summarize a passage and classify a question, and we RECORD what it costs in latency
(and, via the inherited budget accounting, dollars). That recorded baseline is the slow, costly
number the v11 DeepEval comparison scores the fine-tuned specialists against.

The key insight the learner leaves with: a large general model is the WRONG tool for a narrow,
repeated task. It is slow, it is costly, and it is inconsistent on jobs a small fine-tuned model does
better and far cheaper. You do not adopt a specialist on faith; you first MEASURE the generalist so
the later comparison has a real baseline. This is the problem-first move of the whole module: feel
the pain (the generalist struggling on summarize and classify) before any fix arrives.

The learner should FEEL the problem first. The bot can already summarize and classify today, by
prompting the big general model, and on camera that looks fine on one example. The pain is not that
it is wrong; the pain is what it COSTS to do a narrow job with a giant generalist at any scale, and
how inconsistent the output is. Video 2 makes that cost visible by recording it, which is exactly
what motivates fine-tuning small specialists in videos 3 through 8.

**Coordination with Video 1 (finetuning-peft)**: Video 1 is the slides-only concept opener of Module
5 (it frames fine-tuning and PEFT and writes no code). Module 5's app dir began as a byte-for-byte
copy of the finished Module 4 app, and Video 1 added nothing, so `before/app` of THIS video equals
Video 1's `after/app` equals the finished Module 4 app. The continuity gate is satisfied:
`app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1 (the finished Module 4 symbols,
unchanged). Matches DoD V1.0 ("No app delta. before/app == after/app == the finished Module 4 app.").

**Coordination with Video 3 (summarization-data)**: This video hands forward the recorded generalist
baseline (`generalist_baseline()` in the new `specialists/` package) and the empty `specialists=` slot
on `build_medassist`. Video 3 starts the summarizer path by adding `specialists/data_summ.py`
`load_summ_data()` (the dataset the summarizer trains on). Video 3 does not change `baseline.py`; it
extends the SAME `specialists/` package the baseline created. So `app_artifact_out` of Video 2
(`specialists/__init__.py` + `specialists/baseline.py` `generalist_baseline`) is part of
`app_artifact_in` of Video 3.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook runs on Colab (installs +
  imports + a tiny mock). Bedrock appears only in the Module 5 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2; `llm.client.chat`).
  In this video the model is NOT actually called in the notebook teaching cells: the isolated demo
  times a fake slow function and the app-build beat builds `generalist_baseline` with the model call
  MOCKED, so the concept is taught with zero token spend. The real generalist run happens on camera
  in Gradio (DoD V2.3, MANUAL/LIVE).
- **Library choices**: no NEW library this video. It is pure measurement over the inherited Module
  2/4 stack: LiteLLM (via `llm.client.chat`, inherited), the Module 4 `agent.budget` accounting
  (which reads LiteLLM `response_cost`), and Python standard library `time.perf_counter` for latency
  and `dataclasses` for the recorded result. The fine-tuning libraries (PEFT, transformers, datasets)
  arrive in Video 3 and after, NOT here. Notebook installs: `litellm` (web-validated current stable
  1.89.3, June 2026), inherited from Module 2.
- **Dataset / source choices**: none loaded this video. The summarize and classify task inputs are a
  couple of short medical strings written inline (a passage to summarize, a question to classify); the
  real datasets arrive in Videos 3 and 6. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is named only as what the
  generalist would summarize in production, not loaded here.
- **App artifact**: carried IN = the finished Module 4 symbols [`build_medassist`, `run_medassist`,
  `default_tools`, the empty `specialists=` slot, `llm/client.py` `chat`, `agent/budget.py`
  `budget_guard` / `BudgetConfig`, `agent/routing.py` `route_source`, `rag/eval.py` `run_eval`,
  `config.py` `get_settings`, `app.py` `respond`]; produced OUT = NEW `medassist/specialists/__init__.py`
  and `medassist/specialists/baseline.py` `generalist_baseline(tasks, labels)` (with the `TaskResult`
  dataclass), the recorded generalist baseline the rest of the module beats.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `generalist_wrong_tool.mmd`
  - Diagram path: `plans/module5/video_2/diagrams/generalist_wrong_tool.mmd`
  - Description: The felt-pain core of the video, as two side-by-side panels comparing the same narrow
    job done two ways. LEFT panel titled "Today: the generalist does everything" shows a large box
    "general model (gpt-4o-mini via llm.client.chat)" with TWO inbound narrow jobs drawn as small
    arrows labeled "summarize this passage" and "classify this question", and OUTBOUND a tall red cost
    bar labeled "high $ per call" and a tall red clock bar labeled "high latency", with a caption "one
    big model, billed per token, doing a narrow repeated job; slow and costly at scale, and
    inconsistent". RIGHT panel titled "Soon: a small specialist per job" shows the SAME two narrow
    jobs each pointing at its OWN small box ("LoRA summarizer (v4)", "LoRA classifier (v7)") drawn
    faded/dashed and labeled "built in videos 3-8", with SHORT green cost and clock bars and a caption
    "a small fine-tuned model per job; cheaper and faster, the case we will MEASURE". A footnote reads
    "Video 2 records the LEFT side as the baseline; videos 3-11 build and prove the RIGHT side". This
    is the primary teaching device of the video.
  - Diagram slug: `baseline_before_optimize.mmd`
  - Diagram path: `plans/module5/video_2/diagrams/baseline_before_optimize.mmd`
  - Description: The "measure before you optimize" loop, as a left-to-right flow. STEP 1 box "run the
    generalist on the narrow jobs" -> STEP 2 box "RECORD latency (time.perf_counter) and cost (LiteLLM
    response_cost via agent.budget)" -> STEP 3 box "this is the BASELINE number" -> a dashed forward
    arrow to a faded box "v11: DeepEval compares specialist vs THIS baseline on quality + cost". A
    caption under STEP 2 reads "you cannot claim an improvement without a number to improve on". A side
    note points at STEP 1: "the SAME generalist the running agent uses (llm.client.chat), so the
    baseline is honest". This is the second teaching device: it teaches WHY we build a baseline first.
  - Diagram slug: `where_specialists_slot_in.mmd`
  - Diagram path: `plans/module5/video_2/diagrams/where_specialists_slot_in.mmd`
  - Description: The app-level view (Beat 4 motivation), showing where the recorded baseline and the
    coming specialists live relative to the Module 4 agent. CENTER box "build_medassist(tools=...,
    specialists=[])" (the Module 4 one entry point) with its `specialists=[]` slot drawn EMPTY and
    highlighted, captioned "Module 4 left this slot open on purpose". Off to the side, a NEW box
    "specialists/ package (new this video)" containing one filled item "baseline.py ->
    generalist_baseline() (the number to beat)" and several faded items "data_summ (v3)",
    "train_summarizer (v4)", "summarizer (v5)", "data_clf (v6)", "train_classifier (v7)",
    "classifier (v8)", with a dashed arrow from the package to the empty `specialists=[]` slot labeled
    "videos 9-10 fill the slot from this package". A footnote: "Video 2 only creates the package and
    records the baseline; nothing is registered on the agent yet". This is the diagram for the
    app-build beat and shows the package the baseline starts.

## App Delta

This video DOES change `app`. It adds a NEW `specialists/` package whose first member records the
generalist baseline. It does NOT touch `build_medassist`, `run_medassist`, or `app.py` `respond` (the
agent behaves exactly as in Module 4; the `specialists=` slot stays empty until video 9). This matches
DoD Video 2 rows V2.1 (`generalist_baseline(tasks) -> dict` runs the general model on summarize +
classify and records cost/latency) and V2.2 (a model-mocked test runs both task types and returns
recorded metrics). V2.3 is the on-camera Gradio check (MANUAL/LIVE).

What `before/app/` already contains (== Video 1 `after/app/` == finished Module 4 app, byte-for-byte):
- `medassist/agent/medassist.py` `build_medassist(tools=None, specialists=None)` (the one entry point;
  `specialists=` is the EMPTY optional slot this module fills later), `run_medassist(user_message)`,
  and `default_tools()` (the registered tool set).
- `medassist/llm/client.py` `chat(messages) -> str` (the LiteLLM model call layer, default
  `openai/gpt-4o-mini`; the SAME generalist the running agent uses).
- `medassist/agent/budget.py` `budget_guard` / `BudgetConfig` / `BudgetReport` (the Module 4 cost and
  latency accounting; reads LiteLLM `response._hidden_params["response_cost"]` and the usage object).
- `medassist/agent/routing.py` `route_source()`, `tools/schemas.py` `tool_spec()`, `rag/eval.py`
  `run_eval()` (DeepEval, Module 3), `config.py` `get_settings()`.
- `medassist/app.py` `respond(message, history)` driving `run_medassist` behind the Gradio `demo`.

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- NEW file `medassist/specialists/__init__.py`: the package docstring naming the two specialists this
  module will build and noting that importing the package has NO side effects (no model download, no
  training; heavy imports live inside the functions). It is the package the rest of Module 5 grows.
- NEW file `medassist/specialists/baseline.py` exposing:
  - a `TaskResult` dataclass: `task_type` (str), `inp` (str), `output` (str), `latency_s` (float) -
    what the generalist produced for one task plus what it cost to produce it.
  - `generalist_baseline(tasks, labels=None) -> dict`: `tasks` is a list of
    `{"type": "summarize"|"classify", "text": <str>}`. For each task it builds the right prompt (a
    summarize instruction, or a classify instruction listing `labels`) and runs it through the
    inherited `llm.client.chat([...])` while timing the call with `time.perf_counter()`. It returns
    `{"results": [TaskResult, ...], "by_type": {"summarize": {"count", "mean_latency_s"}, "classify":
    {"count", "mean_latency_s"}}, "total_latency_s": <float>}`. `labels` defaults to
    `["general", "emergency"]`. An unknown task type raises `ValueError`. The model call goes through
    `llm.client.chat` so the baseline measures the SAME generalist the running agent uses (mocked in
    the unit layer, no live call).
- Light test (model mocked): `tests/unit/test_specialists_baseline.py` with
  `test_generalist_baseline_runs_both_task_types_and_records_metrics` (V2.1/V2.2: patches
  `baseline.client.chat` with two scripted answers, asserts both task types run, the per-type counts
  and `mean_latency_s` are recorded, `total_latency_s >= 0`, and the recorded outputs are the
  generalist's answers) and `test_generalist_baseline_rejects_unknown_task_type` (an unknown task type
  raises `ValueError`). No live calls.

Beat 4 references the prior artifact by EXACT name: `generalist_baseline` calls `llm.client.chat`
(the inherited Module 2 model layer) and is the baseline the inherited `build_medassist(specialists=)`
slot and the inherited `rag.eval.run_eval` (DeepEval, in v11) are later measured against. The package
exists so videos 3-11 can fill the empty `specialists=` slot on `build_medassist`.

- **app_artifact_in** = the finished Module 4 symbols (listed in Context; the key ones Beat 4 names
  are `llm.client.chat` from `llm/client.py`, the empty `specialists=` slot on `build_medassist`, and
  `rag.eval.run_eval` named as the later judge).
- **app_artifact_out** = NEW `medassist/specialists/__init__.py` and `medassist/specialists/baseline.py`
  `generalist_baseline()` (+ the `TaskResult` dataclass): the recorded generalist baseline the module
  must beat.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 2 is
byte-for-byte equal to `after/app` of Video 1 (which equals the finished Module 4 app, since Video 1
has no app delta). `app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1.

## Slides Outline

BEFORE-side concept deck (`module_5/video_2/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the felt pain (the generalist is the wrong tool for a narrow
job), delivers the three diagrams, and bridges into the build (record the baseline). Two concepts:
(A) why a big general model is slow and costly on a narrow repeated task, and (B) why we MEASURE the
generalist baseline first, before building any specialist. Target ~12 slides.

- Slide 1: Title and hook - "When the Generalist Is the Wrong Tool". MedAssist can summarize and
  classify today by prompting the big model. So why fine-tune anything? Visual: the Gradio window
  answering a summarize request, with a dollar sign and a slow clock floating beside it.
- Slide 2: Where we are on the journey - Module 4 gave us ONE integrated agent with an empty
  `specialists=` slot. Module 5 fills it. Visual: the one-entry-point box with an empty slot
  highlighted.
- Slide 3: The problem, felt - the agent does two narrow jobs with the giant general model: summarize
  a retrieved passage, classify a question. On one example it looks fine. Visual: two small jobs
  feeding one big model.
- Slide 4: The problem, named - a big general model billed per token is the WRONG tool for a narrow,
  repeated job: slow, costly at scale, and inconsistent. Visual: a definition card "narrow repeated
  job + giant generalist = slow, costly, inconsistent".
- Slide 5: Diagram - generalist vs small specialist per job (the primary teaching device).
  `<!-- DIAGRAM: generalist_wrong_tool -->` Visual: the two-panel cost/latency comparison.
- Slide 6: The discipline - you do not adopt a specialist on faith. First MEASURE the generalist so
  the later comparison has a real baseline. Visual: a "measure first" stamp over the generalist.
- Slide 7: Diagram - measure before you optimize (the second teaching device).
  `<!-- DIAGRAM: baseline_before_optimize -->` Visual: run -> record latency + cost -> baseline ->
  faded v11 comparison.
- Slide 8: What we record - for each narrow job we time the generalist call (time.perf_counter) and
  read its dollar cost from the inherited budget accounting (LiteLLM response_cost). Visual: a small
  recorded-row table (task, output, latency, cost).
- Slide 9: What we are about to build - a NEW `specialists/` package whose first member,
  `generalist_baseline()`, runs the general model on summarize + classify and returns the recorded
  metrics. Visual: the new package box with one filled item and faded future items.
- Slide 10: Diagram - where the baseline and the coming specialists slot in (the app view).
  `<!-- DIAGRAM: where_specialists_slot_in -->` Visual: the empty `specialists=[]` slot and the new
  package with the baseline.
- Slide 11: Honest note - the generalist is not bad; it is just the wrong tool for THIS narrow job.
  Prompting solves most problems; fine-tuning is the high-volume, narrow-task case. We are about to
  prove it with numbers, not vibes. Visual: a balance scale, "prompting (most cases) vs fine-tune
  (narrow, high volume)".
- Slide 12: Where we go next - Video 3 starts the summarizer path by preparing its training data,
  because a fine-tune is only as good as its data. Visual: the new package with the next item
  ("data_summ") lighting up, "you are here" marker.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_2/before/notebooks/generalist_wrong_tool.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_5/video_2/after/notebooks/generalist_wrong_tool.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_5/video_2/before/app/`  (== Video 1 after/app == finished
  Module 4 app)
- **After app (full copy)**:      `module_5/video_2/after/app/`   (adds `specialists/__init__.py` and
  `specialists/baseline.py`)
- **Before slides (HTML deck)**:  `module_5/video_2/before/slides/`  (the ~12-slide deck above)
- **Diagram 1**: `plans/module5/video_2/diagrams/generalist_wrong_tool.mmd`
- **Diagram 2**: `plans/module5/video_2/diagrams/baseline_before_optimize.mmd`
- **Diagram 3**: `plans/module5/video_2/diagrams/where_specialists_slot_in.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 4: hook, the narrow-job pain, the wrong-tool naming | 5 min | Slides (presented) |
| Slides 5 to 10: the three diagrams + measure-first + what we build | 7 min | Slides + diagrams |
| Section 0: Colab setup (install + imports) | 2 min | Code (runnable) |
| Concept A: a giant model on a narrow job is slow and costly - problem + diagram + isolated `# None` | 8 min | Problem + Diagram + 1 live-fill cell |
| Concept B: record the generalist baseline (the app build) - diagram + isolated `# None` + app-build `# None` | 12 min | Diagram + 2 live-fill cells |
| Wrap-up + bridge to Video 3 | 2 min | Markdown |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `generalist_wrong_tool`. It teaches two concepts with the 4-beat arc each. Concept A
is the generic idea (a big general-purpose function is slow and costly on a narrow repeated job; you
have to MEASURE it to see the pain) in isolation. Concept B is the app build (the new `specialists/`
package and `generalist_baseline()` over the inherited `llm.client.chat`). Setup cells (0-3) are
fully runnable in both before and after; every teaching code cell is a bare `# None` in the before
notebook and the filled, runnable implementation in the after notebook. The after-fill reference for
each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 5, Video 2: When the Generalist Is the Wrong Tool

MedAssist can already summarize a passage and classify a question, by prompting the big general
model. On one example it looks fine. So why would we fine-tune anything? Because a giant general
model is the WRONG tool for a narrow, repeated job: it is slow, it is costly at scale, and it is
inconsistent. Before we build any specialist, we have to EARN the decision to fine-tune by measuring
what the generalist costs today. That recorded number is the baseline the rest of this module beats.

**Learning objectives**
- Recognize when a large general model is the wrong tool for a narrow, repeated task.
- Learn the discipline of measuring a BASELINE (latency and cost) before optimizing anything.
- Build a new `specialists/` package and `generalist_baseline()` that runs the general model on the
  summarize and classify jobs through the inherited `llm.client.chat` and records the metrics.

Nothing the bot does CHANGES this video. The agent answers exactly as in Module 4 and the
`specialists=` slot stays empty. The win is a recorded number, the baseline that videos 3 through 11
build and prove the specialists against.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the model stack we have used since Module 2 (LiteLLM)
and import what we need. We will NOT spend any tokens in this notebook: the isolated demo times a
fake slow function, and the app-build beat builds `generalist_baseline` with the model call MOCKED,
so the real model is never called here. The live generalist run happens on camera in the Gradio app.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new library this video; this is the inherited
# Module 2 model stack (LiteLLM). web-validated current stable, June 2026.
!pip install -q litellm==1.89.3
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
# Setup cell - fully runnable in before and after.
import getpass
import os
import time
from dataclasses import dataclass

# MedAssist routes every model call through LiteLLM (since Module 2). The generalist is
# openai/gpt-4o-mini. We set the key so a real call WOULD resolve, even though this notebook mocks it.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai/gpt-4o-mini"  # the LiteLLM provider-prefixed form llm.client.chat uses
print("setup ok; generalist model:", MODEL)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - a giant model on a narrow job

```markdown
## Concept A: a big general model is slow and costly on a narrow job

Our agent does two narrow jobs with the big general model: summarize a retrieved passage, and
classify a question. On a single example that looks perfectly fine. The pain is not that it is wrong,
the pain is what it COSTS to do a narrow, repeated job with a giant model billed per token, and how
inconsistent the output is when you run it many times.

<!-- on camera: ask the room - the bot summarizes fine on one passage, so what is the problem? The
problem is scale. A giant model is slow and costly per call, and we run these narrow jobs constantly.
Let me show the shape of the pain with a tiny generic example first, away from the app. -->

To SEE the pain you have to measure it. Below is a stand-in for "a big general-purpose function doing
a narrow job": it is slow on purpose, and we cannot judge it until we time it.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable naive slow generalist (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): a stand-in "generalist" that is slow on a narrow job.
# It "answers" two narrow jobs the same heavy way - that is the point, one big thing does everything.
def slow_generalist(job, text):
    time.sleep(0.2)  # stand-in for a big model's per-call latency
    if job == "summarize":
        return "short summary of: " + text[:20]
    if job == "classify":
        return "general"
    raise ValueError(job)

# Run it once and it looks fine; but we have no idea what it costs until we time it.
print(slow_generalist("summarize", "The patient has elevated blood pressure and headaches."))
print(slow_generalist("classify", "I have chest pain, what should I do?"))
# Looks fine on one call. The pain (latency, and dollars at scale) is invisible until we MEASURE it.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - generalist vs small specialist per job

```markdown
<!-- DIAGRAM: two panels - LEFT one big general model doing both narrow jobs with tall red cost and
latency bars (slow, costly, inconsistent); RIGHT a small faded specialist per job with short green
bars (the case we will measure and prove); footnote: video 2 records the LEFT baseline -->

The picture below is the whole module in one image. On the left, one big general model does both
narrow jobs, with tall cost and latency bars. On the right, a small fine-tuned specialist per job,
with short bars, the case we are going to build and PROVE. Video 2 records the left side as the
baseline.

[View diagram](video_2/diagrams/generalist_wrong_tool.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: time a function so the cost becomes visible

Let us write the measuring discipline in isolation, with no MedAssist code at all. We wrap a call in
`time.perf_counter()` so the latency stops being invisible. This is the exact move
`generalist_baseline` will use on the real model: you cannot claim an improvement without a number to
improve on.

<!-- on camera: I fill the timing live. The whole point: a number. perf_counter before, perf_counter
after, the difference is the latency. Once it is a number, the pain (and later the improvement) is
real, not a vibe. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Time the slow_generalist call so its latency becomes a recorded number.
# None
# <!-- after-fill reference:
# def timed_call(job, text):
#     """Run the job and return (output, latency_seconds). This is the measuring discipline."""
#     start = time.perf_counter()
#     output = slow_generalist(job, text)
#     latency = time.perf_counter() - start
#     return output, latency
#
# out, latency = timed_call("summarize", "The patient has elevated blood pressure and headaches.")
# print("output:", out)
# print("latency_s:", round(latency, 3))   # now the cost is a number we can compare against later
# -->
```

## Cell 9 - Markdown: Concept B, Beat 1 (Problem) - MedAssist has no recorded baseline

```markdown
## Concept B: record the generalist baseline (the app build)

Now we do the same move on the real app. MedAssist's general model is reached through
`llm.client.chat` (LiteLLM, since Module 2), and it is the SAME model the running agent uses. Today we
have NO recorded number for what it costs the generalist to do the narrow summarize and classify jobs.
Without that number, the v11 comparison ("did the specialists help?") has nothing to compare against.

<!-- on camera: this is the exact discipline from Concept A, now on the real model. I call the real
generalist through llm.client.chat, time it, and record the result. I do NOT touch build_medassist or
the agent - the specialists slot stays empty until video 9. We are only creating the number to beat. -->

We add a new `specialists/` package (the home for everything Module 5 builds) and its first member,
`generalist_baseline()`, which runs the general model on the two narrow jobs and records the metrics.
```

## Cell 10 - Markdown: Concept B, Beat 2 (Diagram) - where the baseline and specialists slot in

```markdown
<!-- DIAGRAM: the Module 4 build_medassist(specialists=[]) with the EMPTY slot highlighted, and a NEW
specialists/ package with baseline.py -> generalist_baseline() filled plus faded future items
(data_summ v3, train_summarizer v4, summarizer v5, data_clf v6, train_classifier v7, classifier v8);
dashed arrow from the package to the empty slot labeled "videos 9-10 fill the slot" -->

The picture below shows where this lives in the app. The Module 4 `build_medassist` left a
`specialists=[]` slot empty on purpose. We create the new `specialists/` package and put the baseline
in it. Nothing is registered on the agent yet, videos 9 and 10 fill that slot from this package.

[View diagram](video_2/diagrams/where_specialists_slot_in.mmd)
```

## Cell 11 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a baseline runner over a fake model

Before we touch the app, let us practice the exact shape with a FAKE model, so the idea is clear and
no tokens are spent. We write a small runner that takes a list of jobs, times each call through a
stand-in `chat`, and returns the recorded results. This is exactly the shape `generalist_baseline`
will use, just with the real `llm.client.chat`.

<!-- on camera: I fill the runner live. Note it loops over jobs, builds the right prompt per job,
times each call, and collects the recorded rows. Same shape as the app function, with a fake chat so
we spend nothing. -->
```

## Cell 12 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A fake chat, then a baseline runner in the real shape (timed rows).
def fake_chat(messages):
    # stands in for llm.client.chat; returns a canned answer for the last user message.
    time.sleep(0.05)
    return "canned generalist answer"

# None
# <!-- after-fill reference:
# def run_baseline(jobs):
#     """Loop the jobs through fake_chat, timing each, and return recorded (job, output, latency) rows."""
#     rows = []
#     for job in jobs:
#         prompt = job["instruction"] + job["text"]
#         start = time.perf_counter()
#         output = fake_chat([{"role": "user", "content": prompt}])
#         latency = time.perf_counter() - start
#         rows.append({"type": job["type"], "output": output, "latency_s": latency})
#     return rows
#
# rows = run_baseline([
#     {"type": "summarize", "instruction": "Summarize: ", "text": "elevated blood pressure"},
#     {"type": "classify",  "instruction": "Classify: ",  "text": "I have chest pain"},
# ])
# for r in rows:
#     print(r["type"], "->", r["output"], "in", round(r["latency_s"], 3), "s")
# -->
```

## Cell 13 - Markdown: Concept B, Beat 4 (App build) lead-in - the specialists package and TaskResult

```markdown
### App build: create the specialists package and record one task

Now we add it to MedAssist for real. We create `medassist/specialists/` (the package for everything
Module 5 builds) and start `specialists/baseline.py`. First the `TaskResult` dataclass (what the
generalist produced for one task plus what it cost), then a helper that runs ONE task through the
inherited `llm.client.chat` by exact name and times it.

<!-- on camera: I write the TaskResult dataclass and the per-task runner. The key line is the call
through llm.client.chat - the SAME generalist the running agent uses, so the baseline is honest. I
time it with perf_counter. I reference llm.client.chat by name to show we measure the real model, not
a toy. -->
```

## Cell 14 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (TaskResult + per-task runner)

```python
# App build: the start of medassist/specialists/baseline.py, built on the inherited llm.client.chat.
# In the app this imports `from medassist.llm import client`; here we reuse the fake_chat as `client`.
class _client:  # stands in for medassist.llm.client in the notebook (the real module is the import)
    chat = staticmethod(fake_chat)
client = _client

@dataclass
class TaskResult:
    task_type: str
    inp: str
    output: str
    latency_s: float

# None
# <!-- after-fill reference:
# def _run_one(task_type, prompt, inp):
#     """Run one generalist task through the inherited chat() layer, timing the call."""
#     start = time.perf_counter()
#     output = client.chat([{"role": "user", "content": prompt + inp}])
#     latency = time.perf_counter() - start
#     return TaskResult(task_type=task_type, inp=inp, output=output, latency_s=latency)
#
# r = _run_one("summarize", "Summarize this medical passage: ", "elevated blood pressure and headaches")
# print(r)   # TaskResult(task_type='summarize', ..., latency_s=...)
# -->
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) - generalist_baseline over both jobs

```markdown
### App build: run both narrow jobs and return the recorded baseline

Now the public function. `generalist_baseline(tasks)` takes a list of
`{"type": "summarize"|"classify", "text": ...}`, builds the right prompt per task (the classify prompt
lists the `labels`), runs each through `_run_one`, and returns the recorded results plus per-type and
total latency. This is the baseline number the v11 DeepEval comparison scores the specialists against.

<!-- on camera: I write generalist_baseline. It dispatches on task type, builds the summarize or
classify prompt, collects the TaskResults, and aggregates per-type counts and mean latency. An unknown
task type is a clear ValueError. This dict is the baseline the rest of the module has to beat. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (generalist_baseline)

```python
# App build: the public generalist_baseline over both narrow jobs (the number the module must beat).
_SUMMARIZE_INSTRUCTION = "Summarize the following medical passage in one or two concise, faithful sentences:\n\n"
_CLASSIFY_INSTRUCTION = "Classify the following medical question into exactly one label from this set: {labels}. Reply with only the label.\n\nQuestion: "

# None
# <!-- after-fill reference:
# def generalist_baseline(tasks, labels=None):
#     """Run the general model on summarize + classify tasks and record cost / latency / output."""
#     labels = labels or ["general", "emergency"]
#     results = []
#     for task in tasks:
#         ttype, text = task["type"], task["text"]
#         if ttype == "summarize":
#             results.append(_run_one("summarize", _SUMMARIZE_INSTRUCTION, text))
#         elif ttype == "classify":
#             prompt = _CLASSIFY_INSTRUCTION.format(labels=", ".join(labels))
#             results.append(_run_one("classify", prompt, text))
#         else:
#             raise ValueError(f"unknown task type: {ttype!r}")
#     by_type = {}
#     for ttype in ("summarize", "classify"):
#         rows = [r for r in results if r.task_type == ttype]
#         if rows:
#             by_type[ttype] = {"count": len(rows),
#                               "mean_latency_s": sum(r.latency_s for r in rows) / len(rows)}
#     return {"results": results, "by_type": by_type,
#             "total_latency_s": sum(r.latency_s for r in results)}
#
# report = generalist_baseline([
#     {"type": "summarize", "text": "The patient has elevated blood pressure and headaches."},
#     {"type": "classify",  "text": "I have chest pain, what should I do?"},
# ], labels=["general", "emergency"])
# print(report["by_type"], "total:", round(report["total_latency_s"], 3), "s")
# -->
```

## Cell 17 - Markdown: Verify the baseline records both jobs (lead-in)

```markdown
### Verify the baseline (mocked, no live call)

The real proof is running the generalist on camera in Gradio and watching the cost. Here we just
confirm the baseline holds with the model mocked: both task types run and the recorded metrics come
back. This is the V2.1 / V2.2 light test.
```

## Cell 18 - Code: Verify the baseline - bare # None teaching cell

```python
# Confirm generalist_baseline runs both jobs and records metrics, with the model mocked (no live call).
from unittest.mock import patch

# None
# <!-- after-fill reference:
# tasks = [
#     {"type": "summarize", "text": "The patient has elevated blood pressure and headaches."},
#     {"type": "classify",  "text": "I have chest pain, what should I do?"},
# ]
# # In the app the patch target is `baseline.client.chat`; here client.chat is fake_chat.
# with patch.object(client, "chat", side_effect=["hypertension with headache", "emergency"]):
#     report = generalist_baseline(tasks, labels=["general", "emergency"])
#
# assert len(report["results"]) == 2
# assert report["by_type"]["summarize"]["count"] == 1
# assert report["by_type"]["classify"]["count"] == 1
# assert report["total_latency_s"] >= 0.0
# outputs = {r.task_type: r.output for r in report["results"]}
# assert outputs["summarize"] == "hypertension with headache"
# assert outputs["classify"] == "emergency"
# print("baseline recorded ok")
# -->
```

## Cell 19 - Markdown: Wrap-up and bridge to Video 3

```markdown
## Wrap-up: we now have a number to beat

We created the new `medassist/specialists/` package and its first member, `specialists/baseline.py`
`generalist_baseline()`, which runs the general model (the inherited `llm.client.chat`) on the
summarize and classify jobs and records latency (and, via the Module 4 budget accounting, dollar
cost). Nothing the agent does changed, the `specialists=` slot is still empty. What we gained is the
recorded generalist BASELINE the rest of the module is measured against.

**App capability added this video**: the recorded generalist baseline (`specialists/baseline.py`
`generalist_baseline`), the slow and costly number the fine-tuned specialists must beat.

**Next (Video 3, Prepare the Summarization Data)**: a fine-tune is only as good as its data, so we
start the summarizer path by loading and formatting a medical summarization dataset into input and
target pairs (`specialists/data_summ.py` `load_summ_data`), the data the LoRA summarizer trains on in
Video 4.
```
