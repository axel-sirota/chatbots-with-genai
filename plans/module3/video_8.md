# Module 3 Video 8: Evaluate RAG with DeepEval - Build Plan

sub_folders: [app, notebooks, slides]
slug: deepeval-eval

## Context

By the start of this video MedAssist is a full RAG agent. From video 4 it grounds answers in a local
FAISS index over the public corpus through `medassist/rag/retrieve.py` `retrieve(query, k)`, and the
agent in `medassist/agent/graph.py` calls that semantic `retrieve` tool (the Module 2 keyword
`file_search` is superseded). From video 5 the same public corpus can live remote (Pinecone +
Haystack) via `medassist/rag/remote.py` `remote_retrieve`, with `config` (`MEDASSIST_RETRIEVAL`)
routing through `retrieve.public_retrieve`. From video 6 a private path exists,
`medassist/rag/local_upload.py` `retrieve_local`, and from video 7 a comparison harness,
`medassist/rag/compare.py` `compare_sources`. So MedAssist retrieves from two homes, cites its
sources, and we can compare them by latency. But the only check that the ANSWERS are actually good has
been the human eye: we ask a question in Gradio and decide "that looks right". That does not hold up.

This video makes answer quality MEASURED. The key insight the learner leaves with: a RAG answer can
fail in two distinct places, and a single eyeball pass hides which one. The RETRIEVER can surface the
wrong or poorly ranked passages, and the GENERATOR can drift from even good passages (hallucinate).
DeepEval scores both halves separately with LLM-as-a-judge metrics: Faithfulness (does the answer
stay true to the retrieved context, no hallucination) and Answer Relevancy (does the answer address
the question) judge the GENERATOR; Contextual Precision (are the relevant chunks ranked above the
irrelevant ones) and Contextual Recall (did retrieval cover what the gold answer needs) judge the
RETRIEVER. Run them over a fixed medical question set and "looks good" becomes four numbers per
question with a pass/fail against a threshold. This is also the foundation for video 9: each metric
maps to a hyperparameter you can tune, so you cannot tune what you have not first learned to measure.

This is one of two AUTOMATED-TEST videos in Module 3 (the RAG-quality exception). Every other Module 3
video is verified by hand in Gradio; this one is verified by a measured test suite. To keep the test
layer offline and deterministic the judge model is STUBBED in CI (a deterministic stand-in, no live
provider call); on camera the same `run_eval` runs with a real OpenAI judge passed via `model=`.

**Coordination with Video 7**: `before/app/` of this video is byte-for-byte equal to video 7's
`after/app/`. That state includes: `medassist/rag/retrieve.py` `retrieve`/`public_retrieve`/`set_index`;
`medassist/rag/remote.py` `remote_retrieve`; `medassist/rag/local_upload.py`
`index_upload`/`retrieve_local`; `medassist/rag/faiss_store.py` `build_index`/`search`;
`medassist/rag/embeddings.py` `embed`/`cosine_sim`/`EMBED_MODEL_ID`; `medassist/rag/compare.py`
`compare_sources`/`COMPARISON_AXES`/`RULE_OF_THUMB`; the agent in `medassist/agent/graph.py` carrying
both retrieve tools; `app.py` with the upload widget. This video ADDS a new scoring module that READS
the existing `retrieve` output (question, answer, retrieved passages) and scores it; it changes none of
the retrievers. `app_artifact_in` of this video equals `app_artifact_out` of video 7.

**Coordination with Video 9**: this video hands forward `medassist/rag/eval.py` with `EvalCase`,
`EvalReport`, `build_metrics(model, threshold)`, and `run_eval(cases, model, threshold)`, plus the
fixture question set `tests/eval/cases.py` `EVAL_CASES` and the suite `tests/eval/test_rag_deepeval.py`.
Video 9 (deepeval-tune) does not change `eval.py`; it adds `medassist/rag/tune.py` `sweep(grid)`, which
calls `run_eval` once per hyperparameter setting (chunk size, overlap, top_k, embedding model) and
picks the config the metrics favor. The metric-to-hyperparameter map taught here (relevancy -> prompt,
faithfulness -> generator LLM, precision/recall -> chunk size / top_k / embedding model) is exactly the
set of knobs video 9 sweeps.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM is the app's chat model (inherited). DeepEval's metrics use
  a SEPARATE judge model, an LLM-as-a-judge, passed via `model=`. On camera that judge is a real OpenAI
  model; in the test layer it is a deterministic stub so the suite makes no live call.
- **Library choices**: this video adds DeepEval. Validated against deepeval 4.0.7 (Module 3 DoD, web
  re-validated June 2026). Imports: `from deepeval.metrics import FaithfulnessMetric,
  AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric`;
  `from deepeval.test_case import LLMTestCase`; `from deepeval import evaluate` (and `assert_test` for
  pytest). The custom judge interface is `from deepeval.models import DeepEvalBaseLLM`. Inherited RAG
  stack (sentence-transformers `all-MiniLM-L6-v2` 384-dim + FAISS) is unchanged.
- **Dataset / source choices**: the eval fixture is a tiny offline medical question set in
  `tests/eval/cases.py` `EVAL_CASES` (heart-rate, tachycardia, blood-pressure cases), each carrying
  question, the produced answer, the retrieved context, and the gold `expected_output`. It is small and
  deterministic so the suite runs in CI without the full MedRAG corpus or any live call. The real
  corpus stays referenced from `assets/medical_textbooks/`, never copied.
- **App artifact**: carried IN = `medassist/rag/retrieve.py` `retrieve` (the function whose output gets
  scored), plus `compare.py` `compare_sources`, `remote.py` `remote_retrieve`, `local_upload.py`
  `retrieve_local` (the prior video-7 state). Produced OUT = `medassist/rag/eval.py` (`EvalCase`,
  `EvalReport`, `build_metrics`, `run_eval`) plus the test layer `tests/eval/cases.py` `EVAL_CASES` and
  `tests/eval/test_rag_deepeval.py`.
- **Diagram index**:
  - Concept A (two places RAG fails; the four metrics split retriever vs generator):
    - Diagram slug: `rag-failure-and-metrics.mmd`
    - Diagram path: `plans/module3/video_8/diagrams/rag-failure-and-metrics.mmd`
    - Description: A RAG pipeline split into its two failure surfaces with the metric that catches each.
      LEFT: a question flows into the RETRIEVER (`rag/retrieve.py` `retrieve`) which returns ranked
      `retrieval_context` passages; two failure arrows leave it - "missed the right passage" and
      "ranked junk on top" - caught by Contextual RECALL (did the context cover the gold answer) and
      Contextual PRECISION (are relevant chunks ranked above irrelevant ones), both needing the gold
      `expected_output`. RIGHT: the passages plus the question flow into the GENERATOR (the LLM) which
      produces the `actual_output`; two failure arrows leave it - "made up facts not in the context"
      and "answered a different question" - caught by FAITHFULNESS (answer aligns with retrieval
      context) and ANSWER RELEVANCY (answer addresses the input). CENTER callout: an LLM-as-a-judge
      reads each piece and returns a 0..1 score with a reason; threshold (default 0.5) turns it into
      pass/fail. The point: one eyeball pass cannot tell a retriever failure from a generator failure;
      four metrics can.
  - Concept B (the eval loop over a fixture question set, scored and thresholded):
    - Diagram slug: `deepeval-eval-loop.mmd`
    - Diagram path: `plans/module3/video_8/diagrams/deepeval-eval-loop.mmd`
    - Description: The `run_eval(cases, model)` loop. TOP: the fixture set `EVAL_CASES`, each an
      `EvalCase(question, actual_output, retrieval_context, expected_output)`. For each case:
      `_to_test_case` builds an `LLMTestCase(input, actual_output, retrieval_context, expected_output)`;
      `build_metrics(model, threshold)` constructs the four metrics sharing one judge model; each
      `metric.measure(tc)` yields `metric.score` and `metric.is_successful()`. These collect into an
      `EvalReport` (rows of per-question per-metric scores + pass flags); `report.mean(metric_name)`
      gives the per-metric average across questions. BOTTOM: a callout that in the unit layer the judge
      is a deterministic stub (no live call), and on camera the same loop runs with a real OpenAI judge
      passed via `model=`. A side note bridges to video 9: each metric points at a hyperparameter to
      tune next.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/rag/retrieve.py`: `retrieve(query, k)` over the cached local FAISS index, plus
  `public_retrieve` (config-routed) and `set_index`/`get_index`. (This is the function whose answers
  this video scores.)
- `medassist/rag/remote.py` `remote_retrieve`; `medassist/rag/local_upload.py`
  `index_upload`/`retrieve_local`; `medassist/rag/compare.py`
  `compare_sources`/`COMPARISON_AXES`/`RULE_OF_THUMB`.
- `medassist/rag/faiss_store.py` (`build_index`/`search`), `medassist/rag/embeddings.py`
  (`embed`/`cosine_sim`/`EMBED_MODEL_ID`).
- `medassist/agent/graph.py` carrying the public `retrieve` tool and the private `retrieve_local` tool;
  `app.py` with the Gradio upload widget; `medassist/config.py` selecting the retrieval source.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/rag/eval.py` exposing:
  - `@dataclass EvalCase`: one evaluation case with fields `question: str`, `actual_output: str`,
    `retrieval_context: list[str]`, `expected_output: str = ""` (the gold answer Contextual
    Precision/Recall require).
  - `@dataclass EvalReport`: `rows: list[dict]` of per-question, per-metric `scores` and `passed`
    flags, with `mean(metric_name) -> float` (average score for a metric across all questions).
  - `build_metrics(model, threshold=0.5) -> list`: constructs the four RAG metrics
    (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`,
    `ContextualRecallMetric`) sharing the one judge `model` and `threshold`.
  - `_to_test_case(case) -> LLMTestCase`: maps an `EvalCase` to
    `LLMTestCase(input=question, actual_output=..., retrieval_context=..., expected_output=... or None)`.
  - `run_eval(cases, model, threshold=0.5) -> EvalReport`: for each case builds the test case, then for
    each metric from `build_metrics` calls `metric.measure(tc)` and records `float(metric.score)` and
    `bool(metric.is_successful())` keyed by `type(metric).__name__`; appends one row per question.
- A new test layer:
  - `tests/eval/cases.py` `EVAL_CASES: list[EvalCase]` - the tiny offline medical fixture set (each with
    a gold `expected_output`).
  - `tests/eval/test_rag_deepeval.py` - the MEASURED suite. It patches `build_metrics` with a
    deterministic stub (subclass per metric name, scoring by token overlap between answer and context),
    runs `run_eval`, asserts every metric appears per question in `0..1`, and asserts the grounded
    fixtures clear their threshold. This keeps the DeepEval API surface (`LLMTestCase`,
    `metric.measure`, `.score`, `.is_successful`) exercised, fully offline.
- `eval.py` imports DeepEval and reads the SHAPE that `retrieve` already returns (question, answer,
  retrieved passages); it does not reimplement or change retrieval. None of the prior modules change.
  `after/app/` stays a FULL runnable copy.

These map to the DoD V-rows for video 8:
- V8.1: `rag/eval.py` `run_eval(cases) -> report` using the four DeepEval metrics over
  `LLMTestCase(input, actual_output, retrieval_context)` (Contextual Precision/Recall also need
  `expected_output`), each metric constructed with a `threshold` and a judge `model`.
- V8.2: a fixture medical question set in `tests/eval/cases.py` with expected contexts and gold
  `expected_output` (`EVAL_CASES`).
- V8.3: `tests/eval/test_rag_deepeval.py` runs the metrics and asserts each meets its threshold; the
  judge is stubbed (deterministic stand-in) so the unit layer makes no live calls.
- V8.4: the report records per-metric scores per question (faithfulness, relevancy, precision, recall)
  via `EvalReport.rows` + `.mean()`.

before/app == video 7 after/app byte-for-byte; `app_artifact_in` (this video) == `app_artifact_out`
(video 7). The new `eval.py` builds strictly on top of the existing `retrieve` output and the inherited
RAG stack.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Where RAG fails, and the metric that catches each:
- Slide 1: "Looks right is not a test." - the hook. We have been judging MedAssist's answers by eye in
  Gradio. That is an impression, not a measurement, and it does not scale or survive a regression.
- Slide 2: The problem felt - a RAG answer can fail in two different places: the RETRIEVER hands back
  the wrong or badly ranked passages, or the GENERATOR drifts from good passages and makes things up. A
  single eyeball pass cannot tell which one broke, so you cannot fix the right thing.
- Slide 3: The concept + diagram - four metrics split the pipeline. Faithfulness + Answer Relevancy
  judge the GENERATOR; Contextual Precision + Contextual Recall judge the RETRIEVER. Each is an
  LLM-as-a-judge returning a 0..1 score with a reason, thresholded to pass/fail. Presents
  `rag-failure-and-metrics.mmd`.
- Slide 4: Bridge into the build - we add `rag/eval.py` `run_eval`, which scores a question set on all
  four metrics. Note Contextual Precision/Recall need a gold `expected_output`.

Group 2 - Scoring a question set into numbers you can trust:
- Slide 5: "From one answer to a scoreboard." - the hook. One graded answer is anecdote; a fixed
  question set scored every run is a benchmark.
- Slide 6: The problem felt - if the judge itself is a live LLM, the test is slow, costs money per run,
  and is nondeterministic, which is poison for CI. We want a measured score in development AND a suite
  that runs offline and green every time.
- Slide 7: The concept + diagram - the `run_eval(cases, model)` loop: build an `LLMTestCase` per case,
  share one judge model across the four metrics, measure each, and collect a per-question, per-metric
  `EvalReport` with a `.mean()` per metric. On camera the judge is a real OpenAI model; in CI it is a
  deterministic stub, no live call. Presents `deepeval-eval-loop.mmd`.
- Slide 8: Bridge into the build - the suite asserts each grounded fixture clears its threshold, so a
  regression turns a green run red. Each metric also points at a hyperparameter, which is exactly what
  video 9 tunes.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_8/before/notebooks/deepeval-eval.ipynb`
- **After notebook (solved)**:    `module_3/video_8/after/notebooks/deepeval-eval.ipynb`
- **Before app (full copy)**:     `module_3/video_8/before/app/`  (== video 7 after/app)
- **After app (full copy)**:      `module_3/video_8/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_8/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install deepeval, imports, judge note) | 4 min | Code (runnable) |
| Section 1: Concept A - where RAG fails + the four metrics (problem + diagram + 2 live-fill cells) | 14 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - the eval loop over a question set (problem + diagram + 2 live-fill cells) | 14 min | Problem + Diagram + 2 `# None` |
| Section 3: Wrap-up, thresholds, take-homes, bridge to v9 | 4 min | Bridge |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `deepeval-eval.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before and
after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills each
`# None` with the runnable code shown under "AFTER fill" for that cell. So the suite stays offline and
deterministic, the DeepEval JUDGE is stubbed in the notebook with a deterministic stand-in that scores
by token overlap between the answer and its retrieval context (a grounded answer scores high, an
ungrounded one low). On camera the same `run_eval` runs with a real OpenAI judge passed via `model=`.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Evaluate RAG with DeepEval 🩺

Until now we judged MedAssist's answers by eye in Gradio: ask a question, decide "that looks right".
That is an impression, not a measurement. In this video we MEASURE answer quality with DeepEval, which
scores a RAG pipeline on four LLM-as-a-judge metrics and turns "looks good" into numbers with a
pass/fail threshold.

What we cover:
1. The two places a RAG answer can fail (retriever vs generator) and the four metrics that catch each:
   Faithfulness and Answer Relevancy judge the generator; Contextual Precision and Contextual Recall
   judge the retriever.
2. Build `rag/eval.py` `run_eval`, which scores a fixture medical question set on all four metrics and
   returns a per-question report. We keep the judge deterministic here so the suite runs offline; on
   camera the same code runs with a real OpenAI judge.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

DeepEval is the LLM evaluation framework ("pytest for LLMs"). Its RAG metrics are LLM-as-a-judge:
each one asks a judge model to score one aspect of an answer and explain why. We install DeepEval and
import the four RAG metrics plus the `LLMTestCase` that carries one question, its answer, its retrieved
context, and (for the retriever metrics) the gold expected answer. We will pass the judge model
explicitly via `model=`; in this notebook the judge is a deterministic stub so nothing calls a live
provider, and on camera it becomes a real OpenAI model.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
# DeepEval is the only new library this video. Validated against deepeval 4.0.7.
# The inherited RAG stack (sentence-transformers + faiss-cpu) is already installed from earlier videos.
!pip install -q deepeval==4.0.7
print("DeepEval installed.")
```

## Cell 3 - Code: Imports + DeepEval surface + judge note (RUNNABLE in before and after)

```python
import getpass
import os
from dataclasses import dataclass, field

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

# DeepEval metrics use a JUDGE model (LLM-as-a-judge), separate from MedAssist's chat model.
# On camera we pass a real OpenAI judge; set the key here so model="gpt-4o-mini" works live.
# In this notebook we stub the judge (next cell) so nothing calls a live provider.
if not os.environ.get("OPENAI_API_KEY"):
    try:
        os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key (Enter to skip; judge is stubbed): ")
    except Exception:
        pass
print("DeepEval RAG metrics ready: Faithfulness, AnswerRelevancy, ContextualPrecision, ContextualRecall.")
```

## Cell 4 - Code: A deterministic judge stub so the notebook runs offline (RUNNABLE in before and after)

```python
# A tiny deterministic stand-in for a DeepEval metric so the notebook needs no live judge.
# It mirrors the metric API the code uses: measure(tc), .score, .reason, .is_successful().
# Score = token overlap between the answer and its retrieval context, so grounded answers score high.
class FakeMetric:
    def __init__(self, name, threshold=0.5):
        self._name = name
        self.threshold = threshold
        self.score = 0.0
        self.reason = ""

    def measure(self, tc):
        context = " ".join(tc.retrieval_context or []).lower()
        tokens = [t for t in tc.actual_output.lower().split() if len(t) > 3]
        self.score = (sum(1 for t in tokens if t in context) / len(tokens)) if tokens else 0.0
        self.reason = f"{self._name}: {self.score:.2f} overlap with context"
        return self.score

    def is_successful(self):
        return self.score >= self.threshold

METRIC_NAMES = ["FaithfulnessMetric", "AnswerRelevancyMetric", "ContextualPrecisionMetric", "ContextualRecallMetric"]
print("Deterministic judge stub ready. Swap for a real model with model='gpt-4o-mini' on camera.")
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (looks-right is not a test)

```markdown
## Section 1 - Where RAG fails, and the metric that catches each

We have been checking MedAssist by eye: ask in Gradio, glance at the answer, move on. The trouble is a
RAG answer can fail in two completely different places. The RETRIEVER might hand back the wrong
passages, or rank a junk passage above the good one. Or the retriever did fine and the GENERATOR drifted
from the passages and stated something they never said. Eyeballing one answer cannot tell those apart,
so you do not know whether to fix retrieval or generation. Watch a plausible-looking answer that is
actually NOT supported by its retrieved context, and notice the eye would let it pass.

<!-- on camera: show an answer that sounds confident but adds a fact the retrieved passage never stated; point out the eye would wave it through, which is exactly the failure we want a metric to catch. -->
```

## Cell 6 - Code: Concept A Beat 1 - a confident answer that drifts from its context (RUNNABLE, not # None)

```python
# A "looks fine" answer that quietly drifts from its retrieved context (a faithfulness failure).
question = "What is a normal resting heart rate for a healthy adult?"
retrieval_context = ["The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute."]
drifted_answer = "A normal resting heart rate is 60 to 100 bpm, and anything above 90 means heart disease."
print("Q:", question)
print("Context:", retrieval_context[0])
print("Answer:", drifted_answer)
print("\nReads fine, but 'above 90 means heart disease' is NOT in the context. The eye misses this.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (two failure surfaces, four metrics)

```markdown
So we need a check per failure surface. Split the pipeline: the RETRIEVER produces ranked context, the
GENERATOR produces the answer from it. Two retriever metrics, Contextual Precision (are relevant chunks
ranked above irrelevant ones) and Contextual Recall (did the context cover what the gold answer needs),
judge retrieval and need a gold `expected_output`. Two generator metrics, Faithfulness (answer stays
true to the context) and Answer Relevancy (answer addresses the question), judge generation. Each is an
LLM-as-a-judge returning a 0..1 score with a reason, and a threshold turns the score into pass/fail.

<!-- DIAGRAM: see rag-failure-and-metrics.mmd. Walk the retriever side (recall/precision, need gold answer) then the generator side (faithfulness/relevancy), and land on the judge -> score -> threshold. -->

[View diagram](video_8/diagrams/rag-failure-and-metrics.mmd)
```

- Diagram slug: `rag-failure-and-metrics.mmd`
- Diagram path: `plans/module3/video_8/diagrams/rag-failure-and-metrics.mmd`
- Description: A RAG pipeline split into its two failure surfaces with the metric that catches each.
  LEFT: a question flows into the RETRIEVER (`rag/retrieve.py` `retrieve`) returning ranked
  `retrieval_context`; failure arrows "missed the right passage" and "ranked junk on top" caught by
  Contextual RECALL and Contextual PRECISION (both need the gold `expected_output`). RIGHT: passages +
  question flow into the GENERATOR (LLM) producing `actual_output`; failure arrows "made up facts" and
  "answered a different question" caught by FAITHFULNESS and ANSWER RELEVANCY. CENTER: an LLM-as-a-judge
  reads each piece, returns a 0..1 score + reason, and a threshold (default 0.5) turns it into
  pass/fail.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in (score one answer on one metric)

```markdown
Let us score that single drifted answer on Faithfulness in isolation, no MedAssist app yet. Build one
`LLMTestCase` with the question, the answer, and the retrieved context, construct a `FaithfulnessMetric`
with our judge (the stub here), call `metric.measure(test_case)`, and read `metric.score`,
`metric.is_successful()`, and `metric.reason`. A faithful answer scores high; the drifted one scores
lower because it added an unsupported claim.

<!-- on camera: fill this live. Build an LLMTestCase, construct the metric with the judge, measure, then print score / is_successful / reason for the drifted answer vs a grounded one. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; judge stubbed via FakeMetric so it runs offline):

```python
grounded_answer = "A normal resting heart rate for a healthy adult is 60 to 100 beats per minute."

def score_faithfulness(answer):
    tc = LLMTestCase(input=question, actual_output=answer, retrieval_context=retrieval_context)
    metric = FakeMetric("FaithfulnessMetric", threshold=0.5)   # on camera: FaithfulnessMetric(threshold=0.5, model="gpt-4o-mini")
    metric.measure(tc)
    return metric.score, metric.is_successful(), metric.reason

for label, ans in [("grounded", grounded_answer), ("drifted", drifted_answer)]:
    score, ok, reason = score_faithfulness(ans)
    print(f"{label:8} score={score:.2f} pass={ok}  ({reason})")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (rag/eval.py building blocks)

```markdown
Now the real thing in MedAssist. We add `medassist/rag/eval.py`. First the data shapes and the metric
factory: an `EvalCase` carries one question, the answer MedAssist produced (from `rag/retrieve.py`
`retrieve` plus the generator), the retrieval context, and the gold `expected_output`;
`build_metrics(model, threshold)` constructs all four RAG metrics sharing one judge model; and
`_to_test_case` maps an `EvalCase` to a DeepEval `LLMTestCase`. This is the after/app `eval.py` core
that `run_eval` will use next.

<!-- on camera: this is the after/app eval.py building blocks. EvalCase + EvalReport dataclasses, build_metrics with the four real metric classes sharing the judge, and _to_test_case. Note expected_output is required by ContextualPrecision/Recall. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app rag/eval.py building blocks):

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

def build_metrics(model, threshold=0.5):
    return [
        FaithfulnessMetric(threshold=threshold, model=model),
        AnswerRelevancyMetric(threshold=threshold, model=model),
        ContextualPrecisionMetric(threshold=threshold, model=model),
        ContextualRecallMetric(threshold=threshold, model=model),
    ]

def _to_test_case(case):
    return LLMTestCase(
        input=case.question,
        actual_output=case.actual_output,
        retrieval_context=case.retrieval_context,
        expected_output=case.expected_output or None,
    )
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (one answer is anecdote)

```markdown
## Section 2 - From one answer to a scoreboard

Scoring a single answer is a start, but one graded answer is anecdote. A real check runs a fixed set of
questions every time, so a change that quietly breaks retrieval shows up as a dropped score, not a bug a
user finds later. There is a second trap: if the judge is a live LLM, the suite is slow, costs money on
every run, and is nondeterministic, which is poison for CI. We want a measured score during development
AND a suite that runs offline and green every time. Watch why a one-question check is not enough.

<!-- on camera: point out that grading one answer tells you nothing about the next ten; a fixed question set scored every run is what makes it a benchmark, and the judge must be stubbed for the offline suite. -->
```

## Cell 13 - Code: Concept B Beat 1 - a small fixture question set (RUNNABLE, not # None)

```python
# A tiny fixture question set so the eval is a scoreboard, not a single anecdote.
# Each item mirrors what MedAssist's retrieve + generate produced: question, answer, context, gold answer.
fixtures = [
    {"question": "What is a normal resting heart rate for a healthy adult?",
     "actual_output": "A normal resting heart rate for a healthy adult is 60 to 100 beats per minute.",
     "retrieval_context": ["The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute."],
     "expected_output": "60 to 100 beats per minute."},
    {"question": "What is tachycardia?",
     "actual_output": "Tachycardia is a resting heart rate above 100 beats per minute.",
     "retrieval_context": ["Tachycardia is a resting heart rate above 100 beats per minute and can have many causes."],
     "expected_output": "A resting heart rate above 100 beats per minute."},
]
print(f"{len(fixtures)} fixture cases. One graded answer is anecdote; a fixed set scored every run is a benchmark.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the run_eval loop)

```markdown
The loop ties it together. For each case build an `LLMTestCase`, construct the four metrics sharing one
judge model, measure each, and collect a per-question, per-metric report. `report.mean(metric_name)`
gives each metric's average across the set. In CI the judge is a deterministic stub so the run is fast,
free, and repeatable; on camera the same loop runs with a real OpenAI judge passed via `model=`.

<!-- DIAGRAM: see deepeval-eval-loop.mmd. Trace EVAL_CASES -> per case _to_test_case + build_metrics -> measure each -> EvalReport rows -> .mean per metric, with the stub-vs-real-judge callout. -->

[View diagram](video_8/diagrams/deepeval-eval-loop.mmd)
```

- Diagram slug: `deepeval-eval-loop.mmd`
- Diagram path: `plans/module3/video_8/diagrams/deepeval-eval-loop.mmd`
- Description: The `run_eval(cases, model)` loop. TOP: `EVAL_CASES`, each an
  `EvalCase(question, actual_output, retrieval_context, expected_output)`. Per case: `_to_test_case`
  builds an `LLMTestCase`; `build_metrics(model, threshold)` makes the four metrics sharing one judge;
  each `metric.measure(tc)` yields `metric.score` + `metric.is_successful()`. These collect into an
  `EvalReport` (rows of per-question per-metric scores + pass flags); `report.mean(metric_name)` is the
  per-metric average. BOTTOM: callout that the unit layer stubs the judge (no live call) and on camera
  it runs with a real OpenAI judge via `model=`; side note bridges to video 9 (each metric -> a knob).

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in (loop the question set)

```markdown
Let us write the scoring loop in isolation over the fixture set: for each case build the test case,
score it on all four metrics with the stub judge, and collect the scores into a per-question report.
Then average each metric across the set. This is the mechanic; next we make it the app function.

<!-- on camera: fill this live. Loop the fixtures, build an LLMTestCase per case, score on the four stub metrics, collect rows of {question, scores}, then print the per-metric mean. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; stub judge so it runs offline):

```python
rows = []
for f in fixtures:
    tc = LLMTestCase(input=f["question"], actual_output=f["actual_output"],
                     retrieval_context=f["retrieval_context"], expected_output=f["expected_output"])
    scores = {}
    for name in METRIC_NAMES:
        m = FakeMetric(name, threshold=0.5)   # on camera: build_metrics(model="gpt-4o-mini")
        m.measure(tc)
        scores[name] = m.score
    rows.append({"question": f["question"], "scores": scores})

for name in METRIC_NAMES:
    vals = [r["scores"][name] for r in rows]
    print(f"{name:26} mean={sum(vals)/len(vals):.2f}")
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (rag/eval.py run_eval)

```markdown
Now the after/app function. We finish `medassist/rag/eval.py` with `run_eval(cases, model, threshold)`:
it reuses `build_metrics` and `_to_test_case` from Beat 4 of Section 1, scores every `EvalCase` on the
four metrics, and records per-question `scores` and `passed` flags into an `EvalReport` (keyed by
`type(metric).__name__` so the report keys match the real metric names). This is what the measured suite
`tests/eval/test_rag_deepeval.py` calls, patching `build_metrics` with the deterministic stub so the run
makes no live provider call.

<!-- on camera: this is the after/app run_eval. Reuses build_metrics + _to_test_case, loops cases x metrics, records float(score) and bool(is_successful) per metric, appends one row per question. The test patches build_metrics so it stays offline. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app rag/eval.py run_eval):

```python
def run_eval(cases, model, threshold=0.5):
    report = EvalReport()
    for case in cases:
        tc = _to_test_case(case)
        scores, passed = {}, {}
        for metric in build_metrics(model, threshold=threshold):
            metric.measure(tc)
            name = type(metric).__name__
            scores[name] = float(metric.score)
            passed[name] = bool(metric.is_successful())
        report.rows.append({"question": case.question, "scores": scores, "passed": passed})
    return report

# Demo against the stub: patch build_metrics to the FakeMetric set so this cell runs offline.
def _stub_build_metrics(model, threshold=0.5):
    return [FakeMetric(name, threshold) for name in METRIC_NAMES]

import medassist.rag.eval as rag_eval  # the after/app module this cell mirrors
cases = [EvalCase(**f) for f in fixtures]
from unittest.mock import patch
with patch.object(rag_eval, "build_metrics", _stub_build_metrics):
    report = rag_eval.run_eval(cases, model="stub-judge", threshold=0.5)
for name in METRIC_NAMES:
    print(f"{name:26} mean={report.mean(name):.2f}")
print("Each grounded case clears the threshold; this is the measured suite, run offline.")
```

## Cell 19 - Markdown: Wrap-up and bridge to Video 9

```markdown
## Wrap-up

MedAssist's RAG is now MEASURED, not eyeballed. We added `medassist/rag/eval.py` with `EvalCase`,
`EvalReport`, `build_metrics(model, threshold)`, and `run_eval(cases, model, threshold)`, plus a fixture
medical question set (`tests/eval/cases.py` `EVAL_CASES`) and a measured suite
(`tests/eval/test_rag_deepeval.py`). Faithfulness and Answer Relevancy judge the generator; Contextual
Precision and Contextual Recall judge the retriever (and need a gold `expected_output`). The suite stubs
the judge so it runs offline and green; on camera the same `run_eval` runs with a real OpenAI judge.

A few things worth keeping in mind:
- An LLM judge is not ground truth, but it is close. Research finds an LLM-as-a-judge agrees with human
  graders on over 80 percent of judgments for document-QA chatbots, which is about how often two humans
  agree with each other. Treat the scores as a strong signal, not gospel, and spot-check the reasons.
- RAG needs its OWN benchmark. A model that scores well on a general benchmark can still be weak at
  answering from your context. Score the RAG with RAG cases drawn from your own corpus, as we do here.
- Prefer a low-precision, interpretable scale and a clear threshold. Coarse scores (and a single
  pass/fail cutoff, default 0.5) are easier to reason about, more stable across judge models, and easier
  to write a rubric for than a fine 0-to-100 scale.
- Judge cost and determinism matter. A live judge costs money and varies run to run, which is why the
  suite stubs it; on camera a smaller judge with a couple of grading examples is a cheap, fast choice.
- For medical answers, faithfulness is the metric you defend hardest: a fluent answer that adds a claim
  the context never made is exactly the failure a clinician cannot tolerate, and it is the one the eye
  most often waves through.

Next video: now that we can measure, we turn the knobs. In video 9 we sweep chunk size, overlap, top_k,
and the embedding model with `rag/tune.py` `sweep`, scoring each setting with the very `run_eval` we
built here, and let the DeepEval numbers pick the RAG config instead of guesswork.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (measure RAG with DeepEval: faithfulness, answer relevancy, contextual precision/recall; turn "looks good" into thresholded numbers)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`rag/eval.py`: `EvalCase`, `EvalReport`, `build_metrics`, `_to_test_case`, `run_eval`; `tests/eval/cases.py` `EVAL_CASES`; `tests/eval/test_rag_deepeval.py`; scores the output of `rag/retrieve.py` `retrieve`)
- [ ] Colab setup: install deepeval==4.0.7 + imports (4 metrics + LLMTestCase + evaluate) + judge note + deterministic stub, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`rag-failure-and-metrics.mmd`, `deepeval-eval-loop.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and fixture demos (cells 6, 13) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (one LLMTestCase + one metric; then a loop over a fixture list, no MedAssist app); Beat 4 advances MedAssist (rag/eval.py building blocks; then run_eval, the after/app function the suite calls)
- [ ] Beat 4 references the prior app artifact by exact name (`rag/retrieve.py` `retrieve` is the function whose answers are scored; `medassist.rag.eval` is the new module)
- [ ] app_artifact_in / app_artifact_out stated (in = retrieve + compare_sources + remote_retrieve + retrieve_local; out = rag/eval.py EvalCase/EvalReport/build_metrics/run_eval + tests/eval cases + suite)
- [ ] Slides outline present (two groups: where RAG fails + four metrics; scoring a question set into trusted numbers)
- [ ] New library DeepEval pinned to web-verified current stable (deepeval 4.0.7); imports validated (`deepeval.metrics`, `deepeval.test_case` `LLMTestCase`, `deepeval` `evaluate`/`assert_test`, `deepeval.models` `DeepEvalBaseLLM`)
- [ ] Fixture question set is offline and deterministic; the judge is stubbed so the suite makes no live provider call (matches the Module 3 DoD testing model)
- [ ] Recording timing reasonable for one video (~36 min, within 20-40)
- [ ] Bridges to next video in wrap-up (deepeval-tune: sweep knobs scored by this run_eval)
- [ ] before/app == video 7 after/app, byte-for-byte (both retrievers + compare + upload widget present)
- [ ] after/app is a FULL runnable copy with rag/eval.py + tests/eval/ added and the prior modules unchanged

# RESEARCH VALIDATED (June 2026)

1. https://deepeval.com/guides/guides-rag-triad - The RAG triad is answer relevancy, faithfulness, and contextual relevancy; each maps to a hyperparameter (answer relevancy -> prompt template; faithfulness -> the generator LLM; contextual relevancy -> chunk size / top-K / embedding model). Contextual precision and recall are reference-based (need a gold expected answer). Basis for the two-failure-surface framing, the metric-to-knob map, and the bridge to video 9 tuning.
2. https://deepeval.com/docs/metrics-faithfulness - FaithfulnessMetric uses LLM-as-a-judge over `LLMTestCase(input, actual_output, retrieval_context)`; standalone use is `metric.measure(test_case)` then `metric.score` / `metric.reason`; `threshold` defaults to 0.5 and `model` accepts an OpenAI model string OR a custom `DeepEvalBaseLLM`; `include_reason` defaults True. Basis for the build_metrics signature, the measure/score/is_successful surface, and the stub-vs-real judge design.
3. https://deepeval.com/docs/metrics-contextual-precision - ContextualPrecisionMetric requires `input`, `actual_output`, `expected_output`, and `retrieval_context`, and judges whether relevant nodes are ranked above irrelevant ones (it evaluates the re-ranker). Basis for "Contextual Precision/Recall need the gold expected_output" and the retriever-side metric framing.
4. https://deepeval.com/guides/guides-using-custom-llms - A custom judge subclasses `DeepEvalBaseLLM` and implements `load_model`, `generate`, `a_generate`, `get_model_name`; it is passed to a metric via `model=`. Basis for the on-camera real-judge note and the deterministic-stub design that mirrors the metric API offline.
5. https://www.databricks.com/blog/LLM-auto-eval-best-practices-RAG - An LLM-as-a-judge matches human grading on over 80 percent of judgments (within one score on a 0-3 scale over 95 percent) for document-QA chatbots; low-precision grading scales (0-3 or binary) retain precision while being easier to reason about and consistent across judge models; RAG applications require their own RAG benchmark, not a general one. Basis for the wrap-up take-homes on judge reliability, scale choice, and RAG-specific benchmarking.
6. https://www.confident-ai.com/blog/rag-evaluation-metrics-answer-relevancy-faithfulness-and-more - Retrieval metrics (contextual precision/recall/relevancy) judge the retriever while generation metrics (answer relevancy, faithfulness) judge the generator; splitting the two is what isolates a retrieval failure from a generation failure. Basis for the diagram that splits the pipeline into retriever vs generator failure surfaces.
