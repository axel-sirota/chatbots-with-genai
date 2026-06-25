# Module 3 Video 9: Tune RAG Hyperparameters with DeepEval - Build Plan

sub_folders: [app, notebooks, slides]
slug: deepeval-tune

## Context

At the start of this video MedAssist is a full RAG agent that is now MEASURED. Across Module 3 the
keyword file search became real semantic retrieval: embeddings (`rag/embeddings.py` `embed`,
`cosine_sim`), a local FAISS index (`rag/faiss_store.py` `build_index`, `search`, `CHUNK_CHARS`), the
semantic retrieve tool wired into the agent (`rag/retrieve.py` `retrieve`, `set_index`,
`public_retrieve`; `agent/graph.py` swapped keyword `file_search` for `retrieve`), a remote Pinecone +
Haystack store for the public corpus (`rag/remote.py`), local file upload kept private
(`rag/local_upload.py`), and a local-vs-remote comparison (`rag/compare.py`). Video 8 (deepeval-eval)
is the carried-in spine: `medassist/rag/eval.py` exposing `run_eval(cases, model, threshold)
-> EvalReport`, `EvalCase`, `EvalReport` (with `.rows` and `.mean(metric_name)`), and `build_metrics`
over the four DeepEval RAG metrics (FaithfulnessMetric, AnswerRelevancyMetric,
ContextualPrecisionMetric, ContextualRecallMetric). The Gradio chat window from Module 1 is still the
live front end.

The felt problem: video 8 gave us a number for ONE configuration, the defaults we happened to pick
(`CHUNK_CHARS = 800`, `top_k = 5`, `all-MiniLM-L6-v2`). But are those the right knobs? Without a way
to compare, every choice is a guess. As the practitioner literature puts it, if you skip evals every
architecture debate is just vibes; switching the embedding model or changing the chunk size becomes
guesswork because you cannot tell whether a change helped or hurt. We can MEASURE now (video 8), so we
have no excuse to keep guessing.

The key insight the learner leaves with: once you can measure, tuning becomes a loop, not a hunch.
You define a small grid of settings (chunk size, overlap, top_k, embedding model), rebuild the eval
cases under each setting, score every setting with the SAME DeepEval metrics from video 8, and keep
the configuration the metrics favor. The chosen config is then RECORDED so the agent reads it; it is
config-driven, not hardcoded. Tune, measure, repeat, then pin the winner.

**Coordination with Video 8**: `before/app/` of this video is byte-for-byte equal to video 8's
`after/app/` (the RAG agent with `rag/eval.py` `run_eval` and the DeepEval test layer, no tuning
module). This video does not re-implement scoring; it CALLS `run_eval` once per setting. So
`app_artifact_in` of video 9 equals `app_artifact_out` of video 8.

**Coordination with the epilogue**: this video hands forward a tuned, config-driven RAG:
`CHOSEN_CONFIG` recorded by `tune.sweep`, read via `get_chosen_config`. The Module 3 epilogue
(bedrock-knowledge-base) swaps the retrieval backend to a Bedrock Knowledge Base over S3 with no
change to the graph, tools, memory, or guardrails; the same config-driven shape carries over (the KB
owns chunking/embedding inside the account, the HIPAA path).

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM in the agent. Here it appears
  ONLY as the DeepEval judge model passed via `model=`; the sweep itself is plain Python. On camera
  the judge is the real `gpt-4o-mini`; in the unit layer it is a deterministic stub so there are no
  live calls.
- **Library choices**: `deepeval` 4.0.7 (RAG metrics + LLMTestCase + evaluate), `sentence-transformers`
  5.5.1 (the shared `all-MiniLM-L6-v2` embedder), `faiss-cpu` (the local index). The tuning module
  itself is plain Python stdlib (`itertools.product`, `dataclasses`). No new heavy dependency over
  video 8.
- **Dataset / source choices**: the same tiny fixture medical question set used in video 8
  (`tests/eval/cases.py` `EVAL_CASES`); the full MedQA corpus is referenced from repo-root
  `assets/medical_textbooks/` (gitignored), never copied. The sweep is demonstrated on the small
  fixture set so it runs fast.
- **App artifact**: carried IN = `rag/eval.py` `run_eval(cases, model, threshold)` + `EvalReport`
  (`.rows`, `.mean`), plus `faiss_store.build_index` / `retrieve.set_index` it can re-point; produced
  OUT = `medassist/rag/tune.py` exposing `sweep(grid, cases_for, model, objective, threshold, record)
  -> SweepResult` (`.rows`, `.best`, `.objective`), `DEFAULT_GRID`, `DEFAULT_OBJECTIVE`,
  `set_chosen_config` / `get_chosen_config` / `CHOSEN_CONFIG`, plus `tests/unit/test_rag_tune.py`.
- **Diagram index**:
  - Concept A (the metric-guided sweep loop): `tune-measure-repeat-loop.mmd`
    - Diagram slug: `tune-measure-repeat-loop.mmd`
    - Diagram path: `plans/module3/video_9/diagrams/tune-measure-repeat-loop.mmd`
    - Description: a loop flowchart. A `DEFAULT_GRID` box (chunk_chars, overlap, top_k, embed_model)
      feeds an iterator `for each setting in grid` (the Cartesian product). Each setting flows through
      `cases_for(setting): rebuild eval cases` -> `run_eval(cases, model): the 4 DeepEval metrics` ->
      `record mean scores` into a results table, then loops back to the next setting. After the loop,
      an arrow goes to `pick best by objective metric (FaithfulnessMetric)`. Note: the same metrics
      from video 8 are reused; only the knobs change. Teaching point: tuning is measure, change one
      thing, measure again, keep the winner.
  - Concept B (recording the chosen config so the app uses it): `chosen-config-feedback.mmd`
    - Diagram slug: `chosen-config-feedback.mmd`
    - Diagram path: `plans/module3/video_9/diagrams/chosen-config-feedback.mmd`
    - Description: a feedback flowchart. `sweep(...) -> SweepResult.best` flows into
      `set_chosen_config(best)` which writes the module-level `CHOSEN_CONFIG`. A dashed read arrow
      goes from `CHOSEN_CONFIG` (via `get_chosen_config()`) to the RAG layer (`faiss_store.build_index`
      chunking + `retrieve` top_k), showing the agent now uses the tuned settings. A side note frames
      it as config-driven, not hardcoded: re-running the sweep updates the config without touching the
      agent, graph, tools, or guardrails. Teaching point: a tuning result is only useful if the app
      actually adopts it.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/rag/eval.py` with `EvalCase`, `EvalReport` (`.rows`, `.mean(metric_name)`),
  `build_metrics(model, threshold)`, and `run_eval(cases, model, threshold) -> EvalReport` over the
  four DeepEval RAG metrics (FaithfulnessMetric, AnswerRelevancyMetric, ContextualPrecisionMetric,
  ContextualRecallMetric).
- `medassist/rag/faiss_store.py` with `build_index(corpus_dir)`, `search(index, query, k)`, and the
  `CHUNK_CHARS = 800` chunking constant; `medassist/rag/embeddings.py` with `embed` and
  `EMBED_MODEL_ID`; `medassist/rag/retrieve.py` with `retrieve`, `set_index`, `public_retrieve`.
- `tests/eval/cases.py` `EVAL_CASES` and `tests/eval/test_rag_deepeval.py` (the video 8 DeepEval
  suite, judge stubbed in the unit layer).
- No `medassist/rag/tune.py` yet; no `tests/unit/test_rag_tune.py` yet.

What `after/app/` must add this video (the delta over `before/app/`):
- Add `medassist/rag/tune.py` exposing:
  - `DEFAULT_GRID` (dict): `{"chunk_chars": [400, 800], "overlap": [0, 100], "top_k": [3, 5],
    "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"]}` (small by design so it runs fast).
  - `DEFAULT_OBJECTIVE = "FaithfulnessMetric"` (the metric the sweep optimizes by default).
  - `CHOSEN_CONFIG` (dict | None): the recorded winning config, None until a sweep runs.
  - `SweepResult` (dataclass): `rows: list[dict]`, `best: dict | None`, `objective: str`.
  - `_grid_settings(grid) -> list[dict]`: expand the grid into concrete settings via
    `itertools.product` (the Cartesian product).
  - `sweep(grid=None, cases_for=None, model=None, objective=DEFAULT_OBJECTIVE, threshold=0.5,
    record=True) -> SweepResult`: for each setting, call `cases_for(setting)` (rebuild the eval cases
    under that setting; chunking/top_k change the retrieval context), call `rag_eval.run_eval(cases,
    model=model, threshold=threshold)`, record the per-metric means, then pick `best` as the setting
    with the highest `objective` score and, when `record`, call `set_chosen_config(best)`.
  - `set_chosen_config(config)` / `get_chosen_config()`: write and read the module-level
    `CHOSEN_CONFIG` so the retriever/agent can use the chosen settings (config-driven, not hardcoded).
- Add `tests/unit/test_rag_tune.py`: `run_eval` mocked to deterministic scores so the sweep is offline
  and predictable; assert the sweep scores every grid setting and picks the highest-scoring config by
  the objective (V9.1, V9.2, V9.3), and that after a sweep `get_chosen_config()` returns the winner
  (V9.4). `after/app/` remains a FULL runnable copy of the whole package.

This delta exactly realizes Beat 4 of both concepts: Concept A wires `sweep` over the carried-in
`run_eval`; Concept B wires `set_chosen_config` / `CHOSEN_CONFIG` so the chosen settings feed back into
the RAG. Both reference the prior `rag/eval.py` `run_eval` and `EvalReport` by exact name.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - The metric-guided sweep (stop guessing, start measuring):
- Slide 1: "Are 800-char chunks and top_k=5 actually good?" - the hook. Video 8 gave us a score for
  ONE config: the defaults we happened to pick. We never checked the alternatives.
- Slide 2: The problem felt - tuning RAG by gut is guesswork. Change the chunk size or the embedding
  model and you cannot tell if it helped or hurt. If you skip measurement, every choice is vibes.
- Slide 3: The concept + diagram - a sweep is a loop: define a small grid (chunk size, overlap,
  top_k, embedding model), rebuild the eval cases under each setting, score each with the SAME
  DeepEval metrics from video 8, keep the winner. Presents `tune-measure-repeat-loop.mmd`.
- Slide 4: Bridge into the build - we add `rag/tune.py` with `sweep(grid)` that runs `run_eval` per
  setting and returns the best config by faithfulness.

Group 2 - Recording the chosen config (close the loop):
- Slide 5: "A winning number nobody uses" - the hook. A sweep that finds the best config is useless
  if the app keeps running the old defaults.
- Slide 6: The problem felt - a tuning result that lives in a notebook output, not in the app, is a
  one-time experiment, not an improvement. The agent must actually adopt the winner.
- Slide 7: The concept + diagram - record the winning config so the RAG reads it: config-driven, not
  hardcoded. Re-running the sweep updates the config without touching the agent, graph, tools, or
  guardrails. Presents `chosen-config-feedback.mmd`.
- Slide 8: Bridge into the build - we add `set_chosen_config` / `CHOSEN_CONFIG` and have `sweep`
  record its winner, so the chosen chunk size / top_k feed back into retrieval. Then we name the
  limit: the winner is only as good as the eval set, and a tuned config is not forever, you re-tune
  when the corpus changes.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_9/before/notebooks/deepeval_tune.ipynb`
- **After notebook (solved)**:    `module_3/video_9/after/notebooks/deepeval_tune.ipynb`
- **Before app (full copy)**:     `module_3/video_9/before/app/`  (== video 8 after/app)
- **After app (full copy)**:      `module_3/video_9/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_9/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, judge model, fixture cases + run_eval recap) | 5 min | Code (runnable) |
| Section 1: Concept A - The metric-guided sweep (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - Recording the chosen config (problem + diagram + 2 live-fill cells) | 10 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta) + wrap-up | 6 min | Live app code + bridge |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `deepeval_tune.ipynb`. Setup cells (0 to 5) are fully runnable in BOTH the before and
after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills each
`# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is preceded
by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Tune RAG Hyperparameters with DeepEval 🎛️

In the last notebook we learned to MEASURE our RAG with DeepEval: faithfulness, answer relevancy, and
context precision and recall. But we only ever scored ONE configuration: the chunk size, top_k, and
embedding model we happened to pick. Are those the right knobs? Without comparing, every choice is a
guess. Now that we can measure, we turn tuning from guesswork into a loop.

What we cover:
1. The metric-guided sweep: define a small grid of settings, score each one with the same DeepEval
   metrics, and keep the configuration the metrics favor.
2. Recording the chosen config: write the winning settings back so the agent actually uses them,
   config-driven and not hardcoded.

Learning objective: tune chunk size, overlap, top_k, and the embedding model using DeepEval scores to
guide the decision, then pin the winner so MedAssist's RAG runs on the configuration the metrics chose.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install DeepEval and the embedding/index stack, import what we need, and load the OpenAI key with
getpass so it never shows up in the notebook. The OpenAI model is only the DeepEval judge here, the one
that scores each setting; the sweep itself is plain Python. We also recreate a tiny fixture question
set and the `run_eval` from the last notebook so the sweep has something to score.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q deepeval sentence-transformers faiss-cpu
```

## Cell 3 - Code: Imports + key + judge model (RUNNABLE in before and after)

```python
import os
import itertools
from getpass import getpass
from dataclasses import dataclass, field

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.test_case import LLMTestCase

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

# DeepEval's metrics judge with an LLM. We pass gpt-4o-mini as the judge via model= on each metric.
JUDGE_MODEL = "gpt-4o-mini"
```

## Cell 4 - Code: Fixture cases + run_eval recap (RUNNABLE in before and after)

```markdown
This is the video 8 layer in miniature so the notebook stands alone: a tiny EvalCase / EvalReport and
a run_eval that scores a list of cases on the four RAG metrics. In the real app this lives in
`medassist/rag/eval.py`; here we recreate just enough to tune against it.
```

```python
@dataclass
class EvalCase:
    question: str
    actual_output: str
    retrieval_context: list
    expected_output: str = ""

@dataclass
class EvalReport:
    rows: list = field(default_factory=list)
    def mean(self, metric_name):
        vals = [r["scores"][metric_name] for r in self.rows if metric_name in r["scores"]]
        return sum(vals) / len(vals) if vals else 0.0

def run_eval(cases, model, threshold=0.5):
    report = EvalReport()
    for case in cases:
        tc = LLMTestCase(
            input=case.question,
            actual_output=case.actual_output,
            retrieval_context=case.retrieval_context,
            expected_output=case.expected_output or None,
        )
        metrics = [
            FaithfulnessMetric(threshold=threshold, model=model),
            AnswerRelevancyMetric(threshold=threshold, model=model),
            ContextualPrecisionMetric(threshold=threshold, model=model),
            ContextualRecallMetric(threshold=threshold, model=model),
        ]
        scores = {}
        for m in metrics:
            m.measure(tc)
            scores[type(m).__name__] = float(m.score)
        report.rows.append({"question": case.question, "scores": scores})
    return report

BASE_CASES = [
    EvalCase(
        question="What is a normal resting heart rate for a healthy adult?",
        actual_output="A normal resting heart rate for a healthy adult is 60 to 100 beats per minute.",
        retrieval_context=["The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute."],
        expected_output="60 to 100 beats per minute.",
    ),
]
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (we only scored one config)

```markdown
## Section 1 - The metric-guided sweep: stop guessing

Last time we scored MedAssist's RAG and got a number. But that number was for ONE setup: 800-character
chunks, top_k 5, the all-MiniLM embedder, the defaults we happened to choose. Maybe smaller chunks
retrieve cleaner context. Maybe top_k 3 is enough. We have no idea, because we never compared. Tuning
RAG by gut is guesswork: if you skip measurement, every architecture debate is just vibes.

<!-- on camera: this is the felt pain. We can measure now (video 8), so there is no excuse to keep guessing which knobs matter. The fix is to compare, not to assert. -->
```

## Cell 6 - Code: Concept A Beat 1 - the one-config baseline (RUNNABLE, not # None)

This is the felt-pain demo, so it is fully runnable in BOTH before and after (it is not a teaching
`# None`). It scores the single default config so the learner SEES one isolated number with nothing to
compare it to. (Needs a real key on camera; it makes a few judge calls on one tiny case.)

```python
baseline = run_eval(BASE_CASES, model=JUDGE_MODEL)
print("One config, one number. Better or worse than what? We cannot say yet.")
print("FaithfulnessMetric mean:", baseline.mean("FaithfulnessMetric"))
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (the tune/measure/repeat loop)

```markdown
The fix is a loop. We define a small GRID of settings (chunk size, overlap, top_k, embedding model),
and for each setting we rebuild the eval cases under it, score them with the SAME four DeepEval metrics
from video 8, and record the means. After the loop we pick the setting with the best objective score.
The metrics never change; only the knobs do. That is what makes the comparison fair.

<!-- DIAGRAM: a tune/measure/repeat loop over a grid of RAG settings, ending in pick-the-best. -->

[View diagram](video_9/diagrams/tune-measure-repeat-loop.mmd)
```

- Diagram slug: `tune-measure-repeat-loop.mmd`
- Diagram path: `plans/module3/video_9/diagrams/tune-measure-repeat-loop.mmd`
- Description: a loop flowchart. A `DEFAULT_GRID` box (chunk_chars, overlap, top_k, embed_model) feeds
  `for each setting in grid` (the Cartesian product). Each setting flows
  `cases_for(setting): rebuild eval cases` -> `run_eval(cases, model): 4 DeepEval metrics` ->
  `record mean scores` into a results table, then loops back to the next setting. After the loop an
  arrow goes to `pick best by objective (FaithfulnessMetric)`. A note states the same metrics from
  video 8 are reused; only the knobs change.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us build the sweep in isolation, with no app attached. We write a tiny grid of two chunk sizes and
two top_k values, expand it into concrete settings with the Cartesian product, and for each setting we
build a small case list, score it with `run_eval`, and store the mean faithfulness. Then we eyeball
the table. To keep the demo fast and deterministic on camera we vary the cases per setting so a clear
winner appears, rather than rebuilding the real FAISS index four times.

<!-- on camera: fill this live. Stress the loop shape: expand grid, score each setting with the same metrics, collect a row per setting. itertools.product is the grid expansion. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
grid = {"chunk_chars": [400, 800], "top_k": [3, 5]}
keys = list(grid.keys())
settings = [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]

def cases_for(setting):
    # In the app, chunk size / top_k change the retrieved context; here we fake that influence so the
    # winner is obvious and the demo stays offline-fast (bigger chunks + top_k 5 retrieve cleaner ctx).
    ctx = "The normal resting heart rate for healthy adults is 60 to 100 beats per minute."
    return [EvalCase(
        question="What is a normal resting heart rate?",
        actual_output="A normal resting heart rate is 60 to 100 beats per minute.",
        retrieval_context=[ctx] * (1 if setting["top_k"] == 3 else 2),
        expected_output="60 to 100 beats per minute.",
    )]

rows = []
for setting in settings:
    report = run_eval(cases_for(setting), model=JUDGE_MODEL)
    rows.append({"setting": setting, "faithfulness": report.mean("FaithfulnessMetric")})

for r in rows:
    print(r["setting"], "->", round(r["faithfulness"], 3))
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (uses rag/eval.run_eval)

```markdown
Now we put the sweep into MedAssist as `rag/tune.py`. It uses the carried-in `rag/eval.py`
`run_eval`, the exact scorer from video 8. `sweep(grid, cases_for, model)` expands the grid, calls
`run_eval` for each setting, records the four metric means per setting in `SweepResult.rows`, and
picks `SweepResult.best` as the setting with the highest objective score (default `FaithfulnessMetric`).
A `cases_for(setting)` callback lets the caller rebuild the eval cases under each setting, because
chunking and top_k change the retrieval context.

<!-- on camera: this is the after/app rag/tune.py sweep. It calls rag_eval.run_eval (the video 8 scorer) per setting; SweepResult.best is the winner by the objective metric. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the sweep half of the after/app rag/tune.py):

```python
from medassist.rag import eval as rag_eval

DEFAULT_GRID = {
    "chunk_chars": [400, 800],
    "overlap": [0, 100],
    "top_k": [3, 5],
    "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"],
}
DEFAULT_OBJECTIVE = "FaithfulnessMetric"

@dataclass
class SweepResult:
    rows: list = field(default_factory=list)
    best: dict = None
    objective: str = DEFAULT_OBJECTIVE

def _grid_settings(grid):
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]

def sweep(grid=None, cases_for=None, model=None, objective=DEFAULT_OBJECTIVE, threshold=0.5, record=True):
    grid = grid or DEFAULT_GRID
    result = SweepResult(objective=objective)
    for setting in _grid_settings(grid):
        cases = cases_for(setting) if cases_for is not None else []
        report = rag_eval.run_eval(cases, model=model, threshold=threshold)
        result.rows.append({"setting": setting, "scores": {
            m: report.mean(m) for m in (
                "FaithfulnessMetric", "AnswerRelevancyMetric",
                "ContextualPrecisionMetric", "ContextualRecallMetric",
            )
        }})
    if result.rows:
        result.best = max(result.rows, key=lambda r: r["scores"].get(objective, 0.0))["setting"]
        if record:
            set_chosen_config(result.best)
    return result
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (a winner nobody uses)

```markdown
## Section 2 - Recording the chosen config: close the loop

The sweep found a winning configuration. But right now that winner only lives in a notebook output.
MedAssist's RAG is still running the old defaults. A tuning result the app never adopts is a one-time
experiment, not an improvement: the bot does not get any better. We need the winner to feed back into
retrieval.

<!-- on camera: show that result.best exists but nothing in the app reads it yet. The improvement is wasted until the app uses it. -->
```

## Cell 13 - Code: Concept B Beat 1 - the unused-winner demo (RUNNABLE, not # None)

This is the felt-pain demo for the feedback loop, fully runnable in BOTH before and after (not a
teaching `# None`). It shows a winner sitting in a variable while a stand-in retriever still uses the
default settings.

```python
winner = max(rows, key=lambda r: r["faithfulness"])["setting"]
print("Sweep winner:", winner)

current_rag_settings = {"chunk_chars": 800, "top_k": 5}  # what the app actually runs today
print("But the app is still using:", current_rag_settings, "-> the winner is going unused.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the chosen-config feedback loop)

```markdown
So we record the winner and have the RAG read it. `set_chosen_config(best)` writes the winning settings
into a module-level `CHOSEN_CONFIG`; `get_chosen_config()` reads it back. The retrieval layer (chunking
and top_k) reads the chosen config instead of hardcoded defaults. Re-running the sweep updates the
config without touching the agent, the graph, the tools, or the guardrails: config-driven, not
hardcoded.

<!-- DIAGRAM: sweep best -> set_chosen_config -> CHOSEN_CONFIG read back by the RAG layer. -->

[View diagram](video_9/diagrams/chosen-config-feedback.mmd)
```

- Diagram slug: `chosen-config-feedback.mmd`
- Diagram path: `plans/module3/video_9/diagrams/chosen-config-feedback.mmd`
- Description: a feedback flowchart. `sweep(...) -> SweepResult.best` flows into
  `set_chosen_config(best)` which writes `CHOSEN_CONFIG`. A dashed read arrow goes from `CHOSEN_CONFIG`
  (via `get_chosen_config()`) to the RAG layer (`faiss_store.build_index` chunking + `retrieve` top_k),
  showing the agent now uses the tuned settings. A note frames it as config-driven, not hardcoded:
  re-running the sweep updates the config without touching the agent, graph, tools, or guardrails.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us build the record-and-read pair in isolation: a tiny module-level slot, a setter, and a getter.
We write the sweep winner into it and read it back. This is the whole mechanism behind config-driven
RAG: one place that holds the chosen settings, written by tuning, read by retrieval.

<!-- on camera: fill this live. It is small on purpose. The teaching point is the single source of truth: tuning writes it, retrieval reads it. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
CHOSEN_CONFIG = None

def set_chosen_config(config):
    global CHOSEN_CONFIG
    CHOSEN_CONFIG = config

def get_chosen_config():
    return CHOSEN_CONFIG

set_chosen_config(winner)
print("Recorded chosen config:", get_chosen_config())
print("Retrieval would now use chunk_chars =", get_chosen_config()["chunk_chars"],
      "and top_k =", get_chosen_config()["top_k"])
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (uses sweep + CHOSEN_CONFIG)

```markdown
Now we complete `rag/tune.py`. We add `set_chosen_config` / `get_chosen_config` / `CHOSEN_CONFIG` to
the module, and we have `sweep` record its winner automatically (the `record=True` branch we wrote
calls `set_chosen_config(result.best)`). After a sweep, `get_chosen_config()` returns the winning
settings, and the RAG layer reads them instead of hardcoded defaults. This is the finished after/app
tuning module: it scores with the video 8 `run_eval` and pins the winner the agent will use.

<!-- on camera: this is the finished after/app rag/tune.py: sweep -> set_chosen_config(best) -> CHOSEN_CONFIG, read by get_chosen_config. The agent and graph are untouched; only the config moves. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this completes the after/app rag/tune.py and runs a real sweep):

```python
CHOSEN_CONFIG = None

def set_chosen_config(config):
    global CHOSEN_CONFIG
    CHOSEN_CONFIG = config

def get_chosen_config():
    return CHOSEN_CONFIG

# sweep (from Cell 11) records its winner via set_chosen_config when record=True.
result = sweep(grid={"chunk_chars": [400, 800], "top_k": [3, 5], "overlap": [0], "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"]},
               cases_for=cases_for, model=JUDGE_MODEL)
print("Sweep best:", result.best)
print("Recorded CHOSEN_CONFIG:", get_chosen_config())
```

## Cell 19 - Markdown: Wrap-up and bridge to the epilogue

```markdown
## Wrap-up

MedAssist's RAG is now tuned by evidence, not by gut. `rag/tune.py` `sweep(grid, cases_for, model)`
runs the video 8 `run_eval` over a small grid of settings (chunk size, overlap, top_k, embedding
model), records the four DeepEval metric means per setting in `SweepResult.rows`, and picks
`SweepResult.best` by the objective metric. `set_chosen_config` pins that winner in `CHOSEN_CONFIG`, and
the RAG layer reads it, so the agent runs on the configuration the metrics chose. Tune, measure,
repeat, pin the winner.

A few things worth keeping in mind:
- A sweep is a Cartesian product, so cost grows fast: settings x cases x metrics x judge calls. With a
  cheap judge (gpt-4o-mini) a tiny grid is a few cents, but a 4-knob full grid over a 200-question
  golden set is thousands of judge calls per run. Keep the grid small, start coarse then narrow, and
  consider random search instead of an exhaustive grid.
- The winner is only as good as your eval set. Optimize against a tiny set and you overfit to it;
  metrics should track quality, not become the only target. Curate a representative golden set and
  treat it as a frozen regression gate in CI.
- Different metrics favor different knobs. Contextual precision/recall move with chunk size, top_k, and
  the embedding model; faithfulness moves more with the generator. Pick the objective that matches the
  weakness you are fixing (we default to faithfulness for a medical assistant: no hallucination first).
- A tuned config is not forever. When the corpus changes (new textbooks, re-embedding part of the
  index), the vector space shifts and the best settings can drift. Re-run the sweep on a refresh
  cadence; do not set it and forget it.

Next up is the Module 3 epilogue: we do retrieval the managed, secure way with a Bedrock Knowledge Base
over S3, so chunking, embedding, indexing, and retrieval all happen inside the AWS account, the
HIPAA-aligned path. The same config-driven retrieve shape carries over.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (tune chunk size/overlap/top_k/embedding model with DeepEval scores, then pin the winner)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`rag/eval.py` `run_eval`, `EvalReport`; new `rag/tune.py` with `sweep`, `SweepResult`, `DEFAULT_GRID`, `DEFAULT_OBJECTIVE`, `set_chosen_config`, `get_chosen_config`, `CHOSEN_CONFIG`)
- [ ] Colab setup: install + imports + key + judge model + fixture cases/run_eval recap, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`tune-measure-repeat-loop.mmd`, `chosen-config-feedback.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain demos (cells 6, 13) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (plain loop/dict, no app import); Beat 4 advances MedAssist (`rag/tune.py` over `rag/eval.run_eval`, records `CHOSEN_CONFIG`)
- [ ] Beat 4 references the prior app artifact by exact name (`rag_eval.run_eval`, `EvalReport.mean`)
- [ ] app_artifact_in / app_artifact_out stated (in = `rag/eval.py` `run_eval` + `EvalReport`; out = `rag/tune.py` `sweep` + `SweepResult` + `set_chosen_config`/`get_chosen_config`/`CHOSEN_CONFIG`)
- [ ] Slides outline present (two groups: the metric-guided sweep, recording the chosen config)
- [ ] Dataset: the tiny fixture question set from video 8 (`EVAL_CASES`); full corpus referenced from `assets/medical_textbooks/`, never copied
- [ ] All library versions pinned to web-verified current stable (deepeval 4.0.7, sentence-transformers 5.5.1, faiss-cpu; install line unpinned by design)
- [ ] Recording timing reasonable for one video (~34 min, within 20-40)
- [ ] Bridges to next video in wrap-up (the Module 3 epilogue: Bedrock Knowledge Base)
- [ ] before/app == video 8 after/app, byte-for-byte (the RAG agent with `rag/eval.py`, no tuning module)
- [ ] after/app is a FULL runnable copy adding `rag/tune.py` + `tests/unit/test_rag_tune.py`
- [ ] AUTOMATED TEST VIDEO: done-criteria are MEASURED (the sweep picks the metric-favored config); no manual Gradio check this video (V9.1-V9.4 are unit-tested, eval mocked deterministic)
- [ ] Stack alignment: OpenAI gpt-4o-mini as the DeepEval judge via `model=`; no Bedrock/SageMaker on the main path
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://deepeval.com/guides/guides-rag-evaluation - Each RAG metric maps to specific hyperparameters: contextual relevancy/precision/recall to chunk size, top-K, and embedding model; faithfulness to the LLM choice; answer relevancy to the prompt template. The tuning workflow is build LLMTestCase test cases, run metric.measure / evaluate, compare scores across configurations, pick the best; `@deepeval.log_hyperparameters` records the config (embedding model, chunk size, k) with each run so you can see how knob changes move the scores.
2. https://pypi.org/project/deepeval/ - deepeval current stable is 4.0.7 (released June 22 2026); requires Python <4.0,>=3.9 (3.9 through 3.14); imports from deepeval.metrics (FaithfulnessMetric, AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric), deepeval.test_case (LLMTestCase), and deepeval (evaluate, assert_test) are the documented API.
3. https://deepeval.com/docs/metrics-introduction - After metric.measure(test_case), every DeepEval metric exposes metric.score and metric.reason; metrics accept include_reason and async_mode; the model judge is set per metric (or globally via deepeval set-openai).
4. https://deepeval.com/integrations/models/openai - DeepEval defaults to gpt-4.1 for its metrics but supports any OpenAI model; pass a custom judge via the model parameter each time you instantiate a metric (gpt-4o-mini is a valid cheap judge).
5. https://pypi.org/project/sentence-transformers/ - sentence-transformers current stable is 5.5.1 (May 20 2026); all-MiniLM-L6-v2 (384-dim, 22.7M params, ~46MB) is the lightweight shared embedder; larger models score higher on MTEB but cost more RAM/latency, so the embedding model is a real tunable knob.
6. https://towardsdatascience.com/chunk-size-as-an-experimental-variable-in-rag-systems/ - Chunk size and top_k jointly balance noise vs evidence; the noticeable performance dip is chunk size 1000 with top_k=3 (insufficient evidence), and raising k to 5 with large chunks recovers performance; medium chunks (700) do best with a smaller k=3. This is the felt-pain rationale for sweeping chunk size against top_k.
7. https://langcopilot.com/posts/2025-10-11-document-chunking-for-rag-practical-guide - Practical defaults: 256-512 token chunks with 10-20% overlap; a January 2026 systematic analysis (SPLADE + Mistral-8B on Natural Questions) found overlap gave no measurable benefit and only raised indexing cost, justifying overlap as a knob worth measuring rather than assuming.
8. https://qaskills.sh/blog/rag-evaluation-metrics-complete-2026 - With gpt-4o-mini as judge expect roughly $0.001-0.003 per case across five metrics; a 500-question, 5-metric run is 2,500+ LLM calls, so grids get expensive fast; using metrics to optimize directly risks overfitting (metrics should track quality, not be the only target); judging with the same model that generated inflates scores.
9. https://blog.premai.io/rag-evaluation-metrics-frameworks-testing-2026/ - If you skip evals every architecture debate is just vibes; RAG improvements without systematic evaluation are guesswork. Before production, test 2-3 strategies on 50-100 docs with 20-30 realistic queries and measure recall/precision/answer quality to pick the winner.
10. https://en.wikipedia.org/wiki/Hyperparameter_optimization - Grid search is the Cartesian product of the per-knob value sets and suffers the curse of dimensionality (combinations grow exponentially), but is embarrassingly parallel; random search and coarse-then-narrow refinement keep the search tractable. (Matches the itertools.product grid expansion and the small DEFAULT_GRID.)
11. https://www.digitalapplied.com/blog/rag-system-production-30-60-90-day-plan-2026 - A refresh cadence is the operational pattern that stops quality drift; teams that ship without one watch answer quality degrade over four to six months. A tuned config is not forever; re-tune when the corpus changes.
12. https://qaskills.sh/blog/rag-regression-testing-guide - RAG regression testing borrows a frozen golden suite from software regression testing and adapts it for non-deterministic LLM output; freeze the eval set as a CI gate with threshold alerts so a tuning win does not silently regress later.
13. https://www.meritshot.com/blog/rag-pipeline-embedding-drift - Re-embedding only part of a corpus (e.g. 20%) while the rest stays on the prior embedding generation is the most common, hardest-to-detect cause of drift; changing the embedding model is a knob with corpus-wide consequences.
14. https://arxiv.org/pdf/2407.01219 - Searching for Best Practices in RAG: the optimization strategy is to tune one module at a time while holding the others constant and iterate, establishing an optimal configuration; experiments span open-domain and medical-domain tasks (the medical-RAG tuning precedent).

