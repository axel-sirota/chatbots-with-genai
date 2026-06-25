# Module 5 Video 2: When the Generalist Is the Wrong Tool - Build Plan

sub_folders: [app, notebooks, slides]
slug: generalist-wrong-tool

## Context

By the end of Module 4, MedAssist is ONE integrated agent. As code, the inherited finished Module 4
app exposes the composition root `agent/medassist.py` `build_medassist(tools=None, specialists=None)`
and `run_medassist(user_message)` (driven by the Gradio app's `app.py` `respond()`), with the
OPTIONAL `specialists=` slot deliberately left empty for this module to fill. Every model call goes
through the inherited Module 2 model layer `medassist/llm/client.py` `chat(messages) -> str` (LiteLLM
under the hood, provider as a string), and Module 4 added `agent/budget.py` (cost / latency
accounting) and `agent/routing.py` `route_source(question)`. The agent answers every question, narrow
or broad, with the SAME big general model.

This is the second video of Module 5 and the FELT-PAIN opener of the module. Video 1 was a slide-only
concept video that introduced fine-tuning and PEFT/LoRA and the two shapes we will build (a seq2seq
summarizer and an encoder classifier). It added no app code. Now, before we train anything, we make
the problem concrete: we run MedAssist's general model on the two NARROW jobs the specialists will
later own (summarize a passage, classify a question) and we MEASURE what it costs in latency and what
the output looks like. The generalist works, but it is slow, it is costly for a narrow job, and it is
inconsistent (verbose, format-drifting) on these repeated tasks. Seeing the generalist struggle is
what motivates building dedicated specialists for the rest of the module.

This video adds `medassist/specialists/__init__.py` (a new package) and
`medassist/specialists/baseline.py` `generalist_baseline(tasks, labels=None) -> dict`, which runs the
inherited general model on summarize + classify tasks through `medassist.llm.client.chat` (by exact
name) and records per-task latency and output plus per-type aggregates. This recorded baseline is the
thing the Video 11 DeepEval comparison scores the fine-tuned specialists against.

The key insight the learner leaves with: the general model is not always the right tool. For a narrow,
repeated, stable job, a big generalist is slow, costly, and inconsistent; you measure that baseline
first so the decision to fine-tune a small specialist is made with numbers, not intuition.

**Coordination with Video 1**: Video 1 was slide-only (fine-tuning + PEFT/LoRA concept), no app
delta. So `before/app` of this video equals Video 1 `after/app`, which equals the finished Module 4
app, byte-for-byte. `app_artifact_in` of this video is the inherited Module 4 spine:
`medassist.agent.medassist.build_medassist` (with its empty `specialists=` slot),
`medassist.llm.client.chat`, `medassist.agent.budget`, `medassist.agent.routing.route_source`,
`medassist.app.respond`, and `config`. Nothing from Video 1's slides carries into code.

**Coordination with Video 3**: This video hands forward the new `medassist/specialists/` package and
`medassist/specialists/baseline.py` `generalist_baseline(...)` (plus its `TaskResult` dataclass), the
generalist baseline we measured. Video 3 (summarization-data) adds a SIBLING module
`medassist/specialists/data_summ.py` `load_summ_data(...)` inside the SAME package this video creates,
preparing the data for the summarizer whose generalist alternative `generalist_baseline` measured. So
this video's `app_artifact_out` is Video 3's `app_artifact_in`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). This video DOES make a
  live model call in the isolated demo (Beat 3) and in the app-build demo (Beat 4), so the notebook
  needs the OpenAI key via `getpass`. No training and no Hugging Face download this video; that starts
  in Video 3.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (inherited from Module 2 on), routed through the inherited
  `medassist.llm.client.chat`. The model string lives in `config` (default `openai/gpt-4o-mini`); we
  do not hardcode a different provider.
- **Library choices** (web-verified, June 2026): `litellm` (the inherited model layer the notebook
  imports through `medassist.llm.client`), Python stdlib `time.perf_counter` for latency. No
  `transformers`, no `peft`, no `datasets`, no `torch` this video; the fine-tuning stack arrives in
  Video 3 and Video 4. Latency is hand-rolled with `time.perf_counter()` around the call; LiteLLM also
  returns per-call usage / `response_cost` (used by the inherited `agent/budget.py`), so the dollar
  comparison is available, but the precise cost verdict is the Video 11 DeepEval job.
- **Dataset / source choices**: no dataset this video. The summarize and classify probes are a few
  inline medical examples (a passage to summarize, a question to classify into a small label set such
  as `["general", "emergency"]`). The MedQA corpus and the fine-tuning datasets arrive later; nothing
  is copied into the app.
- **App artifact**: carried IN = `medassist.agent.medassist.build_medassist` (empty `specialists=`
  slot), `medassist.llm.client.chat`, `medassist.agent.budget`, `medassist.agent.routing.route_source`,
  `medassist.app.respond`, `config`. Produced OUT = the `medassist.specialists` package,
  `medassist.specialists.baseline.generalist_baseline`, and the
  `medassist.specialists.baseline.TaskResult` dataclass.
- **Diagram index**:
  - Diagram slug: `generalist-wrong-tool.mmd`
  - Diagram path: `plans/module5/video_2/diagrams/generalist-wrong-tool.mmd`
  - Description: a two-panel before/after comparison of how narrow jobs get done. LEFT panel
    "Today (Module 4): one generalist does everything" - a single user question flows into one large
    box "general model (gpt-4o-mini via llm.client.chat)" which handles BOTH a "summarize a passage"
    job and a "classify a question" job; annotate that single box with three red cost tags: "slow
    (seconds per call)", "costly (large model billed per token, for a narrow job)", and "inconsistent
    (verbose, format drift on a repeated narrow task)". RIGHT panel "Where specialists slot in
    (Module 5 preview)" - the same user question flows into a small "orchestrator (build_medassist)"
    box that DELEGATES the narrow jobs to two small boxes: "summarizer specialist (FLAN-T5 + LoRA,
    coming v3-v5)" for the summarize job and "classifier specialist (encoder + LoRA, coming v6-v8)" for
    the classify job, each tagged green "small, fast, cheap, consistent"; show the orchestrator still
    has the empty "specialists= slot (filled in v9)". BETWEEN the panels draw a labeled arrow "measure
    the baseline first (this video: generalist_baseline records latency + output)". Caption the
    punchline: the generalist is the wrong tool for a narrow repeated job; this video measures HOW
    wrong, and the rest of the module fills the specialist slot.

## App Delta

What `before/app/` already contains (== Video 1 after/app == finished Module 4 app, byte-for-byte):
- `medassist/agent/medassist.py` `build_medassist(tools=None, specialists=None)` and
  `run_medassist(user_message)`: the ONE integrated agent and its composition root, with the OPTIONAL
  `specialists=` slot left empty for Module 5 to fill.
- `medassist/llm/client.py` `chat(messages) -> str` and `chat_with_tools(messages, tools) -> dict`:
  the LiteLLM model layer (provider as a string, default `openai/gpt-4o-mini` from `config`).
- `medassist/agent/budget.py` (BudgetConfig / budget_guard: per-request cost and latency accounting
  reading LiteLLM `response_cost` + usage), `medassist/agent/routing.py` `route_source(question)`.
- `medassist/app.py` `respond(message, history) -> str` driving the Gradio UI via `run_medassist`,
  plus the inherited Module 2-4 spine (RAG, memory, guardrails, tracing) and `config`.

What `after/app/` must add this video (a new package, one new module):
- NEW package marker `medassist/specialists/__init__.py`: a docstring-only package that has NO import
  side effects (no model download, no training); the heavy imports live INSIDE the functions that need
  them so `import medassist` stays clean.
- NEW module `medassist/specialists/baseline.py`:
  - module-level instruction templates: `_SUMMARIZE_INSTRUCTION` ("Summarize the following medical
    passage in one or two concise, faithful sentences:") and `_CLASSIFY_INSTRUCTION` ("Classify the
    following medical question into exactly one label from this set: {labels}. Reply with only the
    label.").
  - a `@dataclass TaskResult` with fields `task_type: str`, `inp: str`, `output: str`,
    `latency_s: float`: what the generalist produced for one task plus what it cost to produce it.
  - a private `_run_one(task_type, prompt, inp) -> TaskResult` that times one generalist call:
    `start = time.perf_counter()`, `output = client.chat([{"role": "user", "content": prompt + inp}])`,
    `latency = time.perf_counter() - start` (reusing `medassist.llm.client.chat` by exact name).
  - the public `generalist_baseline(tasks, labels=None) -> dict`: `tasks` is a list of
    `{"type": "summarize"|"classify", "text": <str>}`; it runs each task through `_run_one` (building
    the classify prompt from `labels`, default `["general", "emergency"]`), raises `ValueError` on an
    unknown task type, and returns `{"results": [TaskResult, ...], "by_type": {"summarize": {"count",
    "mean_latency_s"}, "classify": {"count", "mean_latency_s"}}, "total_latency_s": <float>}`.
- No change to the agent, the UI, RAG, routing, memory, guardrails, budget, config, or the LiteLLM
  client. The Gradio UI keeps running unchanged; this video only ADDS the specialists package and the
  baseline module that measures the felt pain.

Beat 4 builds on the inherited Module 4 spine by exact name: `generalist_baseline` reuses
`medassist.llm.client.chat` (the same model layer the running agent uses), so the baseline measures the
SAME generalist the agent uses today. It is the first module under the new `medassist/specialists/`
package, which Video 3 (`data_summ.py`) extends as a sibling and Video 9 wires into the empty
`build_medassist(specialists=)` slot.

app_artifact_in: `medassist.agent.medassist.build_medassist` (empty `specialists=` slot),
`medassist.llm.client.chat`, `medassist.agent.budget`, `medassist.agent.routing.route_source`,
`medassist.app.respond`, `config`
app_artifact_out: the `medassist.specialists` package,
`medassist.specialists.baseline.generalist_baseline`, `medassist.specialists.baseline.TaskResult`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(the generalist is the wrong tool for a narrow repeated job; measure the baseline first):
- Slide 1: Title hook - "When the Generalist Is the Wrong Tool." Subtitle: a big general model can be
  slow, costly, and inconsistent on a narrow, repeated job.
- Slide 2: The problem felt - MedAssist answers every question with the same large general model, even
  the two narrow jobs we keep doing: summarizing a retrieved passage and classifying a question. On
  these narrow jobs the generalist is slow (seconds per call), costly (a large model billed per token
  for a small job), and inconsistent (verbose, format drift). Show a screenshot-style example: a one
  line classify request answered with a paragraph.
- Slide 3: The concept and the diagram - the general model is a generalist; for a narrow, repeated,
  stable task a small fine-tuned specialist can be cheaper and faster at comparable quality. Present
  `generalist-wrong-tool.mmd` (left: one generalist does everything; right: an orchestrator delegates
  the narrow jobs to small specialists, with the empty `specialists=` slot Module 5 fills).
- Slide 4: Decide with numbers, not intuition - a small "specialist vs generalist" trade-off table:
  rows latency, cost-per-call, consistency, upfront effort, when-to-use; columns generalist (prompted)
  vs specialist (fine-tuned). Punchline: fine-tune only for narrow, stable, repeated tasks with clear
  success criteria, and only after you have measured the generalist baseline. Note the public evidence
  (LoRA Land; small fine-tuned models rivaling GPT-4 on narrow tasks).
- Slide 5: The bridge into the build - this video adds `medassist/specialists/baseline.py`
  `generalist_baseline(...)`, which records the generalist's latency and output on both narrow jobs.
  That recorded baseline is what Video 11 scores the fine-tuned specialists against. Next videos prepare
  the data and train the first specialist.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_2/before/notebooks/generalist_wrong_tool.ipynb`
- **After notebook (solved)**:    `module_5/video_2/after/notebooks/generalist_wrong_tool.ipynb`
- **Before app (full copy)**:     `module_5/video_2/before/app/`  (== Video 1 after/app == Module 4 app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_2/after/app/`   (adds specialists/__init__.py + specialists/baseline.py: generalist_baseline + TaskResult)
- **Before slides (HTML deck)**:  `module_5/video_2/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable: install + imports + getpass) |
| Section 1: The problem - the generalist does every narrow job | 5 min | Problem markdown + naive single-call demo (runnable) |
| Section 2: The generalist-vs-specialist diagram | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - time one generalist call | 7 min | Beat 3, live-fill # None |
| Section 4: App build - generalist_baseline in specialists/baseline.py | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 3 | 3 min | Markdown |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (the generalist is the wrong tool for a narrow repeated job; measure the
baseline first), taught with the full 4-beat arc. Setup cells are fully runnable in both before and
after. Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# When the Generalist Is the Wrong Tool 🩺

In Module 4 we finished ONE integrated MedAssist agent. It answers every question with the same big
general model, gpt-4o-mini, even the two NARROW jobs it keeps repeating: summarizing a retrieved
medical passage, and classifying a question into a small set of labels. The general model can do these
jobs, but for a narrow, repeated task it is the wrong tool: slow, costly per call, and inconsistent
(verbose, format drift).

In this video you will:
- Feel the pain: run the general model on the two narrow jobs and watch it answer a one line classify
  request with a paragraph, and take real wall-clock time per call.
- Learn to MEASURE a generalist baseline before deciding to fine-tune anything: latency per call and
  the raw output, recorded per task and per task type.
- Build `generalist_baseline(...)` in `medassist/specialists/baseline.py`, a NEW package, that runs the
  inherited `llm.client.chat` on summarize + classify tasks and records what each costs.

The big idea: the general model is not always the right tool. For a narrow, repeated, stable job a
small fine-tuned specialist can be cheaper and faster at comparable quality, but you decide that with
numbers. This video records the baseline the rest of Module 5 has to beat.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This video DOES call the model, so we install the inherited model layer (`litellm`) and load the
OpenAI key with `getpass`. We make NO Hugging Face download and run NO training this video; the
fine-tuning stack (transformers, peft, datasets) arrives in the next videos. These setup cells are
fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q litellm
```

## Cell 3 - Code: Imports + model client + getpass (runnable setup)

```python
import os
import time
import getpass
from dataclasses import dataclass

from litellm import completion

# The OpenAI key for the generalist call. The inherited MedAssist model layer (llm.client.chat) reads
# OPENAI_API_KEY from the environment via LiteLLM, exactly as the running agent does.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL_ID = "openai/gpt-4o-mini"   # the inherited generalist (config default); same model the agent uses


def chat(messages):
    """Stand-in for the inherited medassist.llm.client.chat: one LiteLLM call, returns the reply text."""
    response = completion(model=MODEL_ID, messages=messages)
    return response.choices[0].message.content


print("model layer ready:", MODEL_ID)
```

## Cell 4 - Code: The two narrow-job probes (runnable setup)

```python
# A passage to summarize and a question to classify: the two narrow jobs the generalist keeps doing,
# and the two jobs the Module 5 specialists will later own. Small label set for the classify job.
PASSAGE = ("The patient is a 54 year old man presenting with crushing substernal chest pain radiating "
           "to the left arm, shortness of breath, and diaphoresis for the past hour.")
QUESTION = "I have sudden crushing chest pain spreading to my arm, what should I do?"
LABELS = ["general", "emergency"]
print("passage chars:", len(PASSAGE), "| labels:", LABELS)
```

## Cell 5 - Markdown: Beat 1 - the problem (the generalist does every narrow job)

```markdown
## Section 1: The problem - one big model for every narrow job

MedAssist answers everything with the same large general model. That is fine for an open ended
question, but watch what happens on a NARROW job. Ask it to classify a question into one of two labels:
a job whose ideal answer is a single word. The generalist tends to answer with a sentence or a
paragraph, sometimes hedging, sometimes reformatting, and it bills a large model and takes real time to
do it. Multiply that across every passage we summarize and every question we route, and the narrow jobs
quietly dominate cost and latency.

<!-- on camera: run the classify probe through the generalist and read the answer out loud - point out
it did not just say "emergency", it wrote a paragraph (verbose, format drift). Stress this is the same
model the agent uses for every turn, doing a job whose right answer is one word. The pain is felt
before we measure it. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# Ask the generalist to do the narrow classify job: the right answer is one label, watch what we get.
naive_prompt = f"Classify this medical question into one of {LABELS}: {QUESTION}"
print(chat([{"role": "user", "content": naive_prompt}]))
# Likely a sentence or paragraph, not a bare label. The general model is verbose and inconsistent on a
# narrow, repeated job - and it is a large model billed per token doing a one-word task.
```

## Cell 7 - Markdown: Beat 2 - the generalist-vs-specialist diagram

```markdown
## Section 2: The generalist is the wrong tool (diagram first)

Before any measurement code, here is the shape of the problem and the fix. Today one generalist does
every narrow job (slow, costly, inconsistent). The Module 5 plan is to delegate the narrow jobs to
small specialists: a summarizer for condensing passages and a classifier for tagging questions, each
small, fast, cheap, and consistent. The orchestrator (`build_medassist`) already has an empty
`specialists=` slot waiting for them.

<!-- DIAGRAM: generalist-wrong-tool -->

The diagram puts the two worlds side by side: left, one large model handling both narrow jobs with red
cost tags; right, an orchestrator delegating each narrow job to a small specialist with green tags. The
arrow between them is this video: measure the generalist baseline first, so the decision to fine-tune is
made with numbers. The rest of the module fills the specialist slot.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (time one generalist call)

```markdown
## Section 3: Isolated demo - time one generalist call

Let's measure ONE narrow job in isolation: time the generalist summarizing the passage. We wrap a single
call in `time.perf_counter()` to get the wall-clock latency and capture the output to read by eye.
Nothing here knows about MedAssist yet; this is just the measure-a-call mechanic, the unit the full
baseline repeats for every task.

<!-- on camera: show perf_counter before and after the call, subtract for latency, print the latency and
the summary. Note the first call is often slower (warm-up); say we will record this per task in the
baseline. This is the measurement primitive. -->
```

## Cell 9 - Code: Beat 3 - time a single generalist call (bare # None)

```python
# Measure one narrow job in isolation: time the generalist summarizing the passage.
# 1. prompt = "Summarize the following medical passage in one or two concise sentences:\n\n" + PASSAGE
# 2. start = time.perf_counter()
# 3. output = chat([{"role": "user", "content": prompt}])
# 4. latency_s = time.perf_counter() - start
# 5. print(f"latency: {latency_s:.2f}s"); print("summary:", output)
# None
```

## Cell 10 - Markdown: Beat 3 - record it as a small result object

```markdown
A single (latency, output) pair is the unit we want to collect for every task. Let's hold it in a tiny
`TaskResult` record: the task type, the input, the output, and the latency. The full baseline just
builds one of these per task and aggregates them. This is exactly the dataclass we will put in the app
module next.

<!-- on camera: build a TaskResult for the call we just timed; show it carries task_type, inp, output,
latency_s; this is the row the baseline collects. Keep it a plain dataclass, no app dependency yet. -->
```

## Cell 11 - Code: Beat 3 - assemble one TaskResult (bare # None)

```python
# Hold the one measured call in a small record (isolated; no MedAssist app yet).
# 1. @dataclass
#    class TaskResult:
#        task_type: str
#        inp: str
#        output: str
#        latency_s: float
# 2. result = TaskResult(task_type="summarize", inp=PASSAGE, output=output, latency_s=latency_s)
# 3. print(result.task_type, f"{result.latency_s:.2f}s"); print(result.output)
# None
```

## Cell 12 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build generalist_baseline in MedAssist

Now we add this to MedAssist for real, in a NEW package `medassist/specialists/` (this is the package
the rest of Module 5 grows: the data loaders, the trained specialists, the comparison). The first file
is `medassist/specialists/baseline.py`, and it packages the measure-a-call mechanic into one function,
`generalist_baseline(tasks, labels=None) -> dict`:
- it reuses the inherited `medassist.llm.client.chat` BY EXACT NAME, so the baseline measures the SAME
  generalist the running agent uses (no second model path),
- it runs each task (summarize or classify) through a private `_run_one` that times the call and returns
  a `TaskResult`,
- it raises `ValueError` on an unknown task type,
- it returns the per-task results plus per-type aggregates (count, mean latency) and the total latency.

<!-- on camera: emphasize this is a NEW package medassist/specialists/ and that generalist_baseline
reuses llm.client.chat by exact name (the same model the agent uses). The dict it returns - results,
by_type, total_latency_s - is the baseline Video 11 will score the fine-tuned specialists against.
Note the unit test mocks client.chat so there is no live call in CI. -->
```

## Cell 13 - Code: Beat 4 - templates + TaskResult + _run_one (bare # None)

```python
# In medassist/specialists/baseline.py - the instruction templates, the result record, and one timed call.
# from medassist.llm import client      # reuse the inherited model layer by exact name
#
# _SUMMARIZE_INSTRUCTION = ("Summarize the following medical passage in one or two concise, faithful "
#                           "sentences:\n\n")
# _CLASSIFY_INSTRUCTION = ("Classify the following medical question into exactly one label from this "
#                          "set: {labels}. Reply with only the label.\n\nQuestion: ")
#
# @dataclass
# class TaskResult:
#     task_type: str
#     inp: str
#     output: str
#     latency_s: float
#
# def _run_one(task_type, prompt, inp):
#     start = time.perf_counter()
#     output = client.chat([{"role": "user", "content": prompt + inp}])   # SAME generalist as the agent
#     latency = time.perf_counter() - start
#     return TaskResult(task_type=task_type, inp=inp, output=output, latency_s=latency)
# None
```

## Cell 14 - Code: Beat 4 - generalist_baseline over the task list (bare # None)

```python
# The public function: run the generalist on every task and aggregate latency per type.
# def generalist_baseline(tasks, labels=None):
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
#             raise ValueError(f"unknown task type: {ttype!r}")     # baseline only does summarize/classify
#     by_type = {}
#     for ttype in ("summarize", "classify"):
#         rows = [r for r in results if r.task_type == ttype]
#         if rows:
#             by_type[ttype] = {"count": len(rows),
#                               "mean_latency_s": sum(r.latency_s for r in rows) / len(rows)}
#     return {"results": results, "by_type": by_type,
#             "total_latency_s": sum(r.latency_s for r in results)}
# None
```

## Cell 15 - Markdown: Beat 4 - run the baseline on both jobs

```markdown
Run `generalist_baseline` on both narrow jobs at once and read the report. It runs the same generalist
on the summarize passage and the classify question, records the latency and output of each, and reports
the per-type mean latency and the total. This is the felt-pain baseline in one object: slow, and (read
the outputs) inconsistent on the narrow classify job. This exact dict is what the Video 11 DeepEval
comparison scores the fine-tuned specialists against.

<!-- on camera: build the tasks list (one summarize, one classify), call generalist_baseline, print the
total latency and the per-type means, then read the classify output to show the verbosity. This is the
baseline number the specialists have to beat. -->
```

## Cell 16 - Code: Beat 4 - run and read the baseline (bare # None)

```python
# Run the baseline over both narrow jobs and read the recorded metrics + outputs.
# 1. tasks = [{"type": "summarize", "text": PASSAGE}, {"type": "classify", "text": QUESTION}]
# 2. report = generalist_baseline(tasks, labels=LABELS)
# 3. print(f"total latency: {report['total_latency_s']:.2f}s")
# 4. for ttype, agg in report["by_type"].items():
#        print(ttype, "count", agg["count"], f"mean {agg['mean_latency_s']:.2f}s")
# 5. for r in report["results"]:
#        print("--", r.task_type, "->", r.output)   # read the classify output: verbose / inconsistent
# None
```

## Cell 17 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the baseline the specialists must beat

You measured the felt pain. The same big general model that answers every MedAssist turn is slow,
costly, and inconsistent on the two narrow jobs it keeps repeating (summarize a passage, classify a
question). You packaged the measurement as `generalist_baseline(...)` in a NEW package
`medassist/specialists/baseline.py`, reusing the inherited `llm.client.chat` so it measures the SAME
generalist the agent uses. The recorded latency and output are the baseline the rest of Module 5 has to
beat with small fine-tuned specialists.

Production take-homes:
- Decide with numbers, not intuition. Fine-tune a specialist only for a narrow, stable, repeated task
  with clear success criteria, and only after measuring the generalist baseline. Public evidence (LoRA
  Land; small fine-tuned models rivaling GPT-4 on narrow tasks) shows small specialists can be far
  cheaper and faster at comparable quality, but YOUR baseline is what justifies YOUR fine-tune.
- Mind warm-up and variance. The first call to a model is often slower (cold start / connection
  warm-up). For a real baseline, run each task several times and report a percentile (e.g. p95) or a
  mean over warm runs, not a single cold call. This video records one timed call per task to keep the
  lesson clear; a production baseline repeats it.
- Compare fairly, apples to apples. When you later compare the generalist to a specialist, use the SAME
  test set and the same metric, and measure cost the same way for both (per-call dollars and latency).
  A hosted general model and a small local model are billed very differently; the fair number is
  cost-and-latency on the identical jobs.
- Keep the baseline on the SAME model path as the agent. `generalist_baseline` calls `llm.client.chat`
  by exact name, so it measures the model the running agent actually uses, not a separate code path that
  could drift from production.

Next video: a fine-tune is only as good as its data. We add `medassist/specialists/data_summ.py`
`load_summ_data(...)`, a sibling of this video's `baseline.py`, that loads and formats a medical
summarization dataset into the tokenized input/target pairs a FLAN-T5 seq2seq trainer expects. Then we
train the first specialist.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (measure the generalist baseline on the two narrow jobs)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 1 after/app == Module 4 app recorded (byte-for-byte); app_artifact_in == inherited M4 spine
- [ ] Colab setup: install (litellm) + imports + model client + getpass, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (generalist-wrong-tool), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (time one generalist call), no MedAssist app dependency
- [ ] Beat 4 advances MedAssist: adds specialists/__init__.py + specialists/baseline.py (generalist_baseline + TaskResult)
- [ ] Beat 4 references the prior app artifact by exact name (medassist.llm.client.chat; empty build_medassist specialists slot)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: litellm via the inherited model layer; no training, no HF download this video
- [ ] Felt-pain taught: generalist slow/costly/inconsistent on narrow jobs; baseline recorded with perf_counter
- [ ] Library paths web-verified current stable (litellm completion; time.perf_counter for latency)
- [ ] Recording timing reasonable for one video (~33 min)
- [ ] Bridges to Video 3 (prepare summarization data, sibling of baseline.py) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://arxiv.org/abs/2405.00732 - LoRA Land: 310 LoRA fine-tuned models rival GPT-4 quality on
   narrow tasks at a fraction of the size and serving cost; confirms small fine-tuned specialists can
   beat a prompted generalist on narrow jobs, the central claim that motivates measuring the baseline.
2. https://python.plainenglish.io/when-finetuning-actually-beats-gpt-4-and-when-it-doesnt - a finetuned
   2.5B model on a narrow task: about 10x cheaper per query and 3x faster latency than the GPT-4
   generalist at comparable accuracy; confirms the cost/latency framing of the felt pain.
3. https://docs.litellm.ai/docs/completion/token_usage - LiteLLM completion returns per-call token
   usage and a response cost; confirms cost is available from the inherited model layer (used by
   agent/budget.py) while latency is measured with time.perf_counter around the call.
4. https://www.newline.co/@LouisSanna/best-practices-for-llm-latency-benchmarking - the first call to a
   model is slower (warm-up / cold start) and latency must be measured over multiple runs with
   percentiles (p95), not a single call; confirms the warm-up and variance take-homes.
5. https://www.cbtw.tech/insights/when-fine-tuning-llms-is-and-isnt-worth-it - fine-tune only for stable,
   narrow goals with clear, measurable success criteria; lighter methods (prompting) are often cheaper
   for broad or changing tasks; confirms the decide-with-numbers, when-to-fine-tune take-home.
6. https://arxiv.org/abs/2506.02153 - NVIDIA, Small Language Models are the Future of Agentic AI: agents
   should delegate narrow, repetitive sub-tasks to small specialist models for lower cost and latency;
   confirms the diagram's right panel (an orchestrator delegating narrow jobs to small specialists).
7. https://huggingface.co/blog/optimum/sentence-transformers-vs-generalist - generalist models are
   verbose and inconsistent (format drift) on narrow classification jobs, while a small specialist gives
   a consistent single label; supports the Beat 1 pain demo (a one-word job answered with a paragraph).
