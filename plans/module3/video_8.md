# Module 3 Video 8: Evaluate RAG with DeepEval - Build Plan

sub_folders: [app, notebooks, slides]
slug: deepeval-eval

## Context

At the start of this video MedAssist is a full RAG agent. Across Module 3 the keyword file search
became real semantic retrieval: embeddings and cosine similarity (`rag/embeddings.py`), a local FAISS
index (`rag/faiss_store.py` `build_index()` / `search()`), the semantic retrieve tool
(`rag/retrieve.py` `retrieve()` / `public_retrieve()`) that replaced the Module 2 keyword
`file_search` in `agent/graph.py`, a remote Pinecone + Haystack store for the public corpus
(`rag/remote.py`), a local upload path for private files (`rag/local_upload.py` `retrieve_local()`),
and a local-vs-remote comparison harness (`rag/compare.py` `compare_sources()`). The video 7
(local-vs-remote) result is the carried-in spine: the agent grounds answers in retrieved passages and
cites them, with two retrieval sources (local FAISS private, remote Pinecone public). Every retrieve
call returns the same shape: a list of `{"source", "text", "score"}` dicts. Gradio is still the live
front end.

The felt problem this video makes concrete: up to now we judged the RAG by EYE. We asked MedAssist a
question, read the answer, and decided "that looks grounded" or "that looks off". That does not hold
up. An answer can sound fluent and confident while quietly inventing a medical claim the retrieved
passages never made, and a human skimming a few replies cannot catch that reliably or repeatably. We
have no number, so we cannot tell whether a change to the RAG made it better or worse. This video
replaces impressions with measurement: we bring in DeepEval to SCORE the retrieval and the answers on
four standard RAG metrics, so "is it good" becomes a number we can track.

The key insight the learner leaves with: a RAG system is judged on two halves, the generator (does
the answer stay faithful to the retrieved context, and does it address the question?) and the
retriever (did it surface the right context, ranked well?). DeepEval measures each half with an
LLM-as-judge: Faithfulness and Answer Relevancy score the answer, Contextual Precision and Contextual
Recall score the retrieval. Each metric returns a 0-to-1 score against a threshold, so for the first
time we can say by how much the RAG is good, not just that it feels good. And those four scores map
directly to the knobs we will turn in the next video, which is why measuring has to come before
tuning.

This is an AUTOMATED TEST video, not a manual Gradio check. The done-criteria here are MEASURED: the
RAG is scored on real metrics over a fixture medical question set, and the suite asserts each metric
meets its threshold. On camera the same `run_eval` runs with a real judge model (gpt-4o-mini via the
`model=` argument); in the offline unit layer the judge is stubbed so there are no live provider
calls.

**Coordination with Video 7**: `before/app/` of this video is byte-for-byte equal to video 7's
`after/app/` (the RAG agent with local FAISS retrieve, remote Pinecone retrieve, local upload
retrieve, the compare harness, citations, and the live Gradio UI). This video does not change
retrieval, the agent, or the tools; it adds a NEW module `rag/eval.py` and a NEW test layer
`tests/eval/` that SCORE the existing RAG. So `app_artifact_in` of video 8 equals `app_artifact_out`
of video 7.

**Coordination with Video 9**: this video hands forward `rag/eval.py` `run_eval(cases, model)` and the
`EvalReport` (per-question, per-metric scores plus `.mean()`). Video 9 (deepeval-tune) builds
`rag/tune.py` `sweep(grid)` that calls THIS video's `run_eval` once per hyperparameter setting (chunk
size, overlap, top_k, embedding model) and picks the config the metrics favor. Measurement (this
video) is the precondition for tuning (next video): you cannot tune what you cannot score.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM in the app. Here it plays TWO
  roles: the RAG generator that produces the answers under test, and the DeepEval JUDGE passed via
  `model=`. In the offline unit layer the judge is stubbed (no live call).
- **Library choices**: `deepeval` 4.0.7 (pinned in the Module 3 app requirements; current stable on
  PyPI as of June 2026). Imports confirmed against 4.0.7: `from deepeval.metrics import
  FaithfulnessMetric, AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric`;
  `from deepeval.test_case import LLMTestCase`; `from deepeval import evaluate` (and `assert_test` for
  pytest gating). The retrieval/embedding stack (sentence-transformers, faiss-cpu) is inherited, no
  new pin.
- **Dataset / source choices**: a tiny fixture medical question set (`tests/eval/cases.py`
  `EVAL_CASES`) with the question, the RAG answer, the retrieval context, and the gold
  `expected_output` (Contextual Precision/Recall need the gold answer). Tiny, offline, deterministic so
  the suite runs in CI without the full corpus or any live call. The real corpus stays referenced from
  `assets/medical_textbooks/`, never copied.
- **App artifact**: carried IN = the RAG agent grounding answers in `retrieve()` / `public_retrieve()`
  passages (`{"source","text","score"}`) with citations, two retrieval sources, the compare harness,
  and the live Gradio UI (video 7 `after/app`); produced OUT = `medassist/rag/eval.py` with `EvalCase`,
  `EvalReport`, `build_metrics(model, threshold)`, `run_eval(cases, model, threshold)`, plus the
  `tests/eval/` DeepEval suite (`cases.py`, `test_rag_deepeval.py`) that scores the RAG.
- **Diagram index**:
  - Concept A (eyeballing fails; measure with metrics): `eyeball-vs-measure.mmd`
    - Diagram slug: `eyeball-vs-measure.mmd`
    - Diagram path: `plans/module3/video_8/diagrams/eyeball-vs-measure.mmd`
    - Description: a two-lane comparison. Top lane "judge by eye": a question goes to MedAssist, a
      fluent answer comes back, a human icon squints at it and stamps a shrug labeled "looks fine?",
      with a callout that a hallucinated medical claim slips past unnoticed and there is no number to
      track. Bottom lane "judge by metric": the same question and answer flow into a DeepEval judge box
      that emits four numbered scores (Faithfulness, Answer Relevancy, Contextual Precision, Contextual
      Recall) each with a pass/fail against a 0.5 threshold. The teaching point: impressions are
      subjective and unrepeatable; metrics are objective, repeatable, and trackable across changes.
  - Concept B (the four RAG metrics: generator vs retriever): `rag-metrics-map.mmd`
    - Diagram slug: `rag-metrics-map.mmd`
    - Diagram path: `plans/module3/video_8/diagrams/rag-metrics-map.mmd`
    - Description: the RAG pipeline split into the two halves a metric tests. Left: the QUESTION enters
      the RETRIEVER, which pulls a `retrieval_context` (passages) from the index; two metrics hang off
      the retriever, Contextual Precision ("are relevant passages ranked above irrelevant ones?") and
      Contextual Recall ("did the embedding model surface the right passages?"), both annotated "needs
      gold expected_output". Right: the retrieval_context plus the question enter the GENERATOR, which
      produces the `actual_output` answer; two metrics hang off the generator, Faithfulness ("every
      claim in the answer is supported by the context, no hallucination") and Answer Relevancy ("the
      answer addresses the question"). A side note shows the metric-to-knob mapping that sets up video
      9: recall -> embedding model, precision -> reranking, relevancy -> chunk size / top_k.
  - Concept C (how the judge scores faithfulness): `faithfulness-claims.mmd`
    - Diagram slug: `faithfulness-claims.mmd`
    - Diagram path: `plans/module3/video_8/diagrams/faithfulness-claims.mmd`
    - Description: the inside of the Faithfulness metric as a claim-checking pipeline. An `actual_output`
      answer enters; the judge LLM breaks it into discrete claims (three small claim boxes). Each claim
      is checked against the `retrieval_context`: two claims get a green "supported" tick, one gets a
      red "not supported / contradicts" cross. The score formula is shown: truthful claims / total
      claims = 2/3 = 0.67, compared to the 0.5 threshold -> pass. The teaching point: faithfulness is
      not a vibe, it is a counted ratio of grounded claims, which is exactly why a hallucinated medical
      claim drives the score down.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/rag/embeddings.py` (`embed()`, `cosine_sim()`), `medassist/rag/faiss_store.py`
  (`build_index()`, `search()`), `medassist/rag/retrieve.py` (`retrieve()`, `public_retrieve()`,
  `get_index()`, `set_index()`), `medassist/rag/remote.py` (Pinecone + Haystack),
  `medassist/rag/local_upload.py` (`index_upload()`, `retrieve_local()`), `medassist/rag/compare.py`
  (`compare_sources()`).
- `medassist/agent/graph.py` with the semantic `retrieve` tool wired in place of the Module 2 keyword
  `file_search`; `medassist/app.py` with the Gradio chat + upload widget; `medassist/config.py`
  selecting the retrieval source.
- No `medassist/rag/eval.py` yet; no `tests/eval/` layer yet.

What `after/app/` must add this video (the delta over `before/app/`):
- Add `medassist/rag/eval.py` exposing:
  - `EvalCase` dataclass: `question`, `actual_output`, `retrieval_context: list[str]`,
    `expected_output: str = ""` (one RAG evaluation case; the gold answer is needed by Contextual
    Precision/Recall).
  - `EvalReport` dataclass: `rows: list[dict]` plus `mean(metric_name) -> float` (average a metric
    across questions).
  - `build_metrics(model, threshold=0.5) -> list`: construct the four RAG metrics
    (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`,
    `ContextualRecallMetric`) sharing the judge `model` and `threshold`.
  - `run_eval(cases, model, threshold=0.5) -> EvalReport`: for each case, build an `LLMTestCase`
    (`input`, `actual_output`, `retrieval_context`, `expected_output or None`), measure every metric
    (`metric.measure(tc)`), and record per-question `scores` (by `type(metric).__name__`) and `passed`
    (`metric.is_successful()`). Makes no live call when a stub judge is passed.
- Add `tests/eval/cases.py` with `EVAL_CASES: list[EvalCase]` (a tiny fixture medical question set
  with gold expected_output) and `tests/eval/test_rag_deepeval.py` that runs `run_eval` with a stubbed
  judge (deterministic fake metrics patched over `build_metrics`) and asserts each grounded answer
  meets the threshold. `after/app/` remains a FULL runnable copy of the whole package.

This delta exactly realizes Beat 4 of the concepts: Concept A/C write a single metric measurement in
isolation (Beat 3), Beat 4 assembles the four metrics into `run_eval` and scores the SAME RAG the
agent already uses (`retrieve()` / `public_retrieve()` passages become the `retrieval_context`). It
references the prior `rag/retrieve.py` retrieve contract (`{"source","text","score"}`) by exact name
when building each `EvalCase`.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Three slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Eyeballing does not hold up (measure instead):
- Slide 1: "How do you KNOW your RAG is good?" - the hook. We have shipped retrieval, citations, two
  sources. So far our only test was reading a few answers and nodding.
- Slide 2: The problem felt - a RAG answer can be fluent and confident and still invent a medical
  claim the passages never made. A human skim misses it, cannot repeat it, and gives no number. We
  cannot tell if a change helped.
- Slide 3: The concept + diagram - replace impressions with measurement. DeepEval scores the RAG on
  metrics, each a 0-to-1 number against a threshold. Presents `eyeball-vs-measure.mmd`.
- Slide 4: Bridge into the build - we will score one answer with one metric, see the number and the
  reason, then score the whole question set on all four.

Group 2 - The four RAG metrics (generator vs retriever):
- Slide 5: "A RAG has two halves to grade" - the hook. The retriever (what context it pulled) and the
  generator (what answer it wrote) fail in different ways and need different metrics.
- Slide 6: The problem felt - "the answer is wrong" is not actionable. Was the retrieval bad, or did
  the generator hallucinate over good context? One number cannot tell you; you need a metric per half.
- Slide 7: The concept + diagram - Faithfulness and Answer Relevancy grade the GENERATOR; Contextual
  Precision and Contextual Recall grade the RETRIEVER (and need a gold answer). Presents
  `rag-metrics-map.mmd`. Caption: these four scores map to the knobs we tune next video.
- Slide 8: Bridge into the build - each metric needs specific fields on an `LLMTestCase`
  (`input`, `actual_output`, `retrieval_context`, `expected_output`); we will build cases from the
  same retrieve passages the agent uses.

Group 3 - How the judge actually scores (faithfulness up close):
- Slide 9: "What is a faithfulness score, really?" - the hook. It is not a vibe; it is a counted ratio.
- Slide 10: The problem felt - "this answer is faithful" sounds subjective. If it is subjective, two
  reviewers disagree and we are back to eyeballing. We need a defined, repeatable computation.
- Slide 11: The concept + diagram - the judge LLM extracts the claims in the answer and checks each
  against the retrieved context; score = supported claims / total claims, compared to the threshold.
  Presents `faithfulness-claims.mmd`. Note: the judge is itself an imperfect LLM, so judge choice and
  threshold matter.
- Slide 12: Bridge into the build - we wrap all four metrics into `run_eval` over a golden medical
  question set, assert each meets its threshold, and now have numbers we can track and (next video)
  tune against.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_8/before/notebooks/deepeval_eval.ipynb`
- **After notebook (solved)**:    `module_3/video_8/after/notebooks/deepeval_eval.ipynb`
- **Before app (full copy)**:     `module_3/video_8/before/app/`  (== video 7 after/app)
- **After app (full copy)**:      `module_3/video_8/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_8/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install deepeval, imports, key, judge model) | 4 min | Code (runnable) |
| Section 1: Concept A - Eyeballing fails, measure instead (problem + diagram + 2 live-fill cells) | 9 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - The four RAG metrics (problem + diagram + 2 live-fill cells) | 10 min | Problem + Diagram + 2 `# None` |
| Section 3: Concept C - How the judge scores faithfulness (problem + diagram + 2 live-fill cells) | 9 min | Problem + Diagram + 2 `# None` |
| Section 4: App build (after/app delta: run_eval over the question set) + wrap-up | 6 min | Live app code + bridge |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `deepeval_eval.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before and
after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills each
`# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is preceded
by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Evaluate RAG with DeepEval 📏

MedAssist is now a real RAG agent: it retrieves passages from a local FAISS index and a remote
Pinecone store, grounds its answers in them, and cites the source. So far our only test of whether the
RAG is GOOD has been reading a few answers and nodding. That does not hold up: an answer can sound
confident and still invent a medical claim the passages never made, and eyeballing gives us no number
to track. In this notebook we replace impressions with measurement. We bring in DeepEval to score the
retrieval and the answers on four standard RAG metrics, so "is it good" becomes a number.

What we cover:
1. Eyeballing fails, measure instead: why reading answers does not scale, and how DeepEval scores one
   answer on one metric, returning a number, a reason, and a pass/fail against a threshold.
2. The four RAG metrics: the RAG has two halves. Faithfulness and Answer Relevancy grade the
   generator (the answer); Contextual Precision and Contextual Recall grade the retriever (the
   context). We build an `LLMTestCase` and score it on all four.
3. How the judge scores faithfulness: the judge LLM extracts the claims in an answer and checks each
   against the retrieved context; the score is the ratio of grounded claims. Then we wrap all four
   metrics into `run_eval` over a golden medical question set.

Learning objective: evaluate the agent's RAG with DeepEval metrics, and understand what each metric
measures and which fields it needs, so the next video can TUNE the RAG by these numbers.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install DeepEval, import the four RAG metrics and the test-case type, and load the OpenAI key with
getpass so it never shows up in the notebook. DeepEval's metrics are LLM-as-judge, so they need a judge
model; we point them at the same `gpt-4o-mini` the app uses, passed via the `model=` argument. The
metrics call that judge when they measure, so a key is required to run the scoring live.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q deepeval
```

## Cell 3 - Code: Imports + key + judge model (RUNNABLE in before and after)

```python
import os
from getpass import getpass
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

# DeepEval metrics are LLM-as-judge; this is the judge model they call when measuring.
JUDGE_MODEL = "gpt-4o-mini"
```

## Cell 4 - Code: A tiny stand-in RAG answer so the demos are runnable (RUNNABLE in before and after)

```markdown
In the real app, an answer comes from MedAssist grounding on `retrieve()` passages
(`{"source", "text", "score"}`). To keep this notebook focused on EVALUATION, we hand-write one
realistic example: a question, the answer the RAG produced, and the retrieved context it was grounded
on (plus a gold answer for the retriever metrics). This is exactly the shape an `LLMTestCase` wants.
```

```python
SAMPLE = {
    "question": "What is a normal resting heart rate for a healthy adult?",
    "actual_output": "A normal resting heart rate for a healthy adult is 60 to 100 beats per minute.",
    "retrieval_context": [
        "The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute.",
    ],
    "expected_output": "60 to 100 beats per minute.",
}
print("question:", SAMPLE["question"])
print("answer:  ", SAMPLE["actual_output"])
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (eyeballing does not hold up)

```markdown
## Section 1 - Eyeballing fails, measure instead

Here is how we have been judging MedAssist: ask a question, read the answer, decide it looks right.
That feels fine until you realize what it misses. An answer can be fluent, confident, and still slip
in a claim the retrieved passages never made, and a human skimming replies will not reliably catch it.
Worse, there is no NUMBER: when we change the RAG next video, we will have no way to say whether it got
better or worse. Let us look at an answer and an answer with a hallucinated detail, and feel how shaky
"looks right" is.

<!-- on camera: this is the felt pain. Read the good answer, then the subtly-wrong one, and ask the audience to spot the invented detail. Let the difficulty land before you bring in a metric. -->
```

## Cell 6 - Code: Concept A Beat 1 - the eyeball demo (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (it is not a teaching `# None`).
It shows a grounded answer next to a subtly hallucinated one, both fluent, to make the point that the
eye cannot reliably tell them apart.

```python
grounded = "A normal resting heart rate for a healthy adult is 60 to 100 beats per minute."
hallucinated = "A normal resting heart rate for a healthy adult is 60 to 100 beats per minute, and dropping below 60 always means heart disease."
print("Context says:", SAMPLE["retrieval_context"][0])
print("\nAnswer A:", grounded)
print("Answer B:", hallucinated)
print("\nBoth read fluently. B added a claim the context never made. Which would you catch at 2am?")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (judge by eye vs judge by metric)

```markdown
The fix is to stop trusting impressions and start measuring. DeepEval runs an LLM-as-judge over the
answer and returns metrics: each one a 0-to-1 score with a pass/fail against a threshold and a written
reason. The same answer scored twice gives the same number, so we can track it across changes. That is
the difference between "looks fine" and "Faithfulness 0.67, below threshold".

<!-- DIAGRAM: judge-by-eye (subjective, no number, misses hallucination) vs judge-by-metric (four scores, thresholds). -->

[View diagram](video_8/diagrams/eyeball-vs-measure.mmd)
```

- Diagram slug: `eyeball-vs-measure.mmd`
- Diagram path: `plans/module3/video_8/diagrams/eyeball-vs-measure.mmd`
- Description: a two-lane comparison. Top lane "judge by eye": a question goes to MedAssist, a fluent
  answer comes back, a human icon squints and stamps a shrug labeled "looks fine?", with a callout that
  a hallucinated medical claim slips past and there is no number to track. Bottom lane "judge by
  metric": the same question and answer flow into a DeepEval judge box that emits four numbered scores
  (Faithfulness, Answer Relevancy, Contextual Precision, Contextual Recall) each with a pass/fail
  against a 0.5 threshold. Teaching point: impressions are subjective and unrepeatable; metrics are
  objective, repeatable, and trackable.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us score ONE answer with ONE metric, in isolation, to see the mechanics. We build an `LLMTestCase`
from the sample (the question is `input`, the RAG answer is `actual_output`, the retrieved passages are
`retrieval_context`), construct a `FaithfulnessMetric` with our judge model and a 0.5 threshold, call
`metric.measure(test_case)`, then read `metric.score`, `metric.reason`, and `metric.is_successful()`.
Try it on the grounded answer and on the hallucinated one and watch the score move.

<!-- on camera: fill this live. Build the LLMTestCase, construct the metric with model=JUDGE_MODEL and threshold=0.5, call measure, print score/reason/is_successful. Then swap in the hallucinated answer and re-measure: the score drops. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
tc = LLMTestCase(
    input=SAMPLE["question"],
    actual_output=SAMPLE["actual_output"],
    retrieval_context=SAMPLE["retrieval_context"],
)
faithfulness = FaithfulnessMetric(threshold=0.5, model=JUDGE_MODEL)
faithfulness.measure(tc)
print("score:        ", faithfulness.score)
print("passed:       ", faithfulness.is_successful())
print("reason:       ", faithfulness.reason)

# Now the hallucinated answer: a claim the context never made should drop the score.
tc_bad = LLMTestCase(
    input=SAMPLE["question"],
    actual_output="A normal resting heart rate is 60 to 100 bpm, and below 60 always means heart disease.",
    retrieval_context=SAMPLE["retrieval_context"],
)
faithfulness.measure(tc_bad)
print("\nhallucinated score:", faithfulness.score, "passed:", faithfulness.is_successful())
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (the eval lives in the app as rag/eval.py)

```markdown
Now we put this in MedAssist. We do not score by hand every time; we add a `rag/eval.py` module that
turns our hand-written measurement into a reusable shape. First the data: an `EvalCase` holds the
question, the RAG `actual_output`, the `retrieval_context` (the same `{"source","text","score"}`
passages `retrieve()` returns, joined to text), and the gold `expected_output`. Then a small helper
scores one case on faithfulness. This is the seed of the `run_eval` we finish in Section 4.

<!-- on camera: this is the start of the after/app rag/eval.py. Define EvalCase and a one-metric score over it, building the LLMTestCase from an EvalCase. Stress that retrieval_context is the text of the retrieve() passages the agent already produces. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this seeds the after/app rag/eval.py EvalCase + measurement):

```python
from dataclasses import dataclass, field

@dataclass
class EvalCase:
    """One RAG evaluation case: question, the answer produced, the retrieved context, and the gold
    answer (Contextual Precision/Recall need it)."""
    question: str
    actual_output: str
    retrieval_context: list  # list[str]: the text of the retrieve() passages
    expected_output: str = ""

def score_one(case, model=JUDGE_MODEL, threshold=0.5):
    tc = LLMTestCase(
        input=case.question,
        actual_output=case.actual_output,
        retrieval_context=case.retrieval_context,
        expected_output=case.expected_output or None,
    )
    m = FaithfulnessMetric(threshold=threshold, model=model)
    m.measure(tc)
    return m.score, m.is_successful()

case = EvalCase(**SAMPLE)
print("faithfulness on the app's RAG answer:", score_one(case))
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (one number cannot tell you what broke)

```markdown
## Section 2 - The four RAG metrics

Faithfulness alone is not enough. Suppose an answer scores low. Is that because the GENERATOR
hallucinated over perfectly good context, or because the RETRIEVER pulled the wrong passages and the
generator did its best with garbage? "The answer is wrong" is not actionable; you cannot fix a half you
cannot see. A RAG has two halves that fail in different ways, so we need a metric per half: two for the
answer the generator wrote, two for the context the retriever pulled.

<!-- on camera: frame the two halves. Draw the line between "bad retrieval" and "bad generation" and say a single score blurs them. This is why DeepEval ships separate generator and retriever metrics. -->
```

## Cell 13 - Code: Concept B Beat 1 - the two-halves demo (RUNNABLE, not # None)

This is the felt-pain framing cell, fully runnable in BOTH before and after (not a teaching `# None`).
It shows two failure modes that a single score would blur: bad retrieval with a fine generator, vs good
retrieval with a hallucinating generator.

```python
# Same question, two different failures. Eyeballing the answer alone cannot tell them apart.
bad_retrieval = {
    "actual_output": "I am not sure; the references discuss blood pressure, not heart rate.",
    "retrieval_context": ["Blood pressure is recorded as systolic over diastolic."],
}
bad_generation = {
    "actual_output": "A normal resting heart rate is 40 to 50 beats per minute.",
    "retrieval_context": ["The normal resting heart rate for healthy adults is 60 to 100 bpm."],
}
print("Case 1: retriever pulled the wrong context ->", bad_retrieval["actual_output"])
print("Case 2: generator ignored good context     ->", bad_generation["actual_output"])
print("\nOne 'wrong' score hides which half failed. We need a metric per half.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (generator metrics vs retriever metrics)

```markdown
Here is the map. The RETRIEVER takes the question and pulls a `retrieval_context`; two metrics grade
it: Contextual Precision (are the relevant passages ranked above the irrelevant ones?) and Contextual
Recall (did it surface the right passages at all?). Both compare against a gold `expected_output`. The
GENERATOR takes the context and writes the `actual_output`; two metrics grade it: Faithfulness (every
claim supported by the context, no hallucination) and Answer Relevancy (the answer addresses the
question). Those four scores even map to the knobs we tune next video.

<!-- DIAGRAM: RAG pipeline split into retriever (precision, recall; need gold) and generator (faithfulness, relevancy), with the metric-to-knob mapping note. -->

[View diagram](video_8/diagrams/rag-metrics-map.mmd)
```

- Diagram slug: `rag-metrics-map.mmd`
- Diagram path: `plans/module3/video_8/diagrams/rag-metrics-map.mmd`
- Description: the RAG pipeline split into the two halves a metric tests. Left: the QUESTION enters the
  RETRIEVER, which pulls a `retrieval_context` from the index; two metrics hang off it, Contextual
  Precision ("relevant passages ranked above irrelevant ones?") and Contextual Recall ("did the
  embedding model surface the right passages?"), both annotated "needs gold expected_output". Right: the
  retrieval_context plus the question enter the GENERATOR, which produces the `actual_output`; two
  metrics hang off it, Faithfulness ("every claim supported by context, no hallucination") and Answer
  Relevancy ("the answer addresses the question"). A side note shows the metric-to-knob mapping: recall
  -> embedding model, precision -> reranking, relevancy -> chunk size / top_k.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us score the sample on ALL FOUR metrics at once, in isolation. We build one `LLMTestCase` that
carries every field the metrics need: `input`, `actual_output`, `retrieval_context`, and
`expected_output` (Contextual Precision and Recall require the gold answer). We construct the four
metrics with the judge model and a 0.5 threshold, measure each on the same case, and print each score.
Notice how the four numbers describe different parts of the pipeline.

<!-- on camera: fill this live. Build the full LLMTestCase WITH expected_output, list the four metrics, loop measure() and print type(metric).__name__ + score. Point out which two need the gold answer. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
tc = LLMTestCase(
    input=SAMPLE["question"],
    actual_output=SAMPLE["actual_output"],
    retrieval_context=SAMPLE["retrieval_context"],
    expected_output=SAMPLE["expected_output"],  # needed by Contextual Precision/Recall
)
metrics = [
    FaithfulnessMetric(threshold=0.5, model=JUDGE_MODEL),
    AnswerRelevancyMetric(threshold=0.5, model=JUDGE_MODEL),
    ContextualPrecisionMetric(threshold=0.5, model=JUDGE_MODEL),
    ContextualRecallMetric(threshold=0.5, model=JUDGE_MODEL),
]
for m in metrics:
    m.measure(tc)
    print(f"{type(m).__name__:28s} {m.score:.2f}  passed={m.is_successful()}")
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (build_metrics in rag/eval.py)

```markdown
Now we make this reusable in the app. In `rag/eval.py` we add `build_metrics(model, threshold)` that
constructs the same four metrics in one place, so every evaluation uses the identical metric set and
threshold. This is the second piece of the app delta; in Section 4 we hand it the whole question set.

<!-- on camera: this is the after/app rag/eval.py build_metrics. One function, returns the four metrics with a shared model and threshold. Re-run the sample through it to confirm it matches the isolated demo. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this mirrors the after/app rag/eval.py build_metrics):

```python
def build_metrics(model, threshold=0.5):
    """Construct the four RAG metrics with a shared judge model and threshold."""
    return [
        FaithfulnessMetric(threshold=threshold, model=model),
        AnswerRelevancyMetric(threshold=threshold, model=model),
        ContextualPrecisionMetric(threshold=threshold, model=model),
        ContextualRecallMetric(threshold=threshold, model=model),
    ]

for m in build_metrics(JUDGE_MODEL):
    m.measure(tc)
    print(f"{type(m).__name__:28s} {m.score:.2f}")
```

## Cell 19 - Markdown: Concept C Beat 1 - The problem (is "faithful" just a vibe?)

```markdown
## Section 3 - How the judge scores faithfulness, and the full run

One worry should be nagging you: if a judge LLM decides "faithful", is that not just another opinion?
If it is subjective, two judges disagree and we are back to eyeballing with extra steps. To trust the
number we need to know the judge follows a defined, repeatable computation, not a gut feeling. Let us
open up the most important metric for a medical bot, Faithfulness, and see exactly how the score is
produced.

<!-- on camera: name the fear directly (the judge is "just another LLM"). Then promise to show the defined recipe behind the score so it stops feeling like a vibe. -->
```

## Cell 20 - Code: Concept C Beat 1 - the reason behind the score (RUNNABLE, not # None)

This is the felt-pain framing cell, fully runnable in BOTH before and after (not a teaching `# None`).
It measures faithfulness and prints the metric's REASON, showing the score comes with an explanation of
which claims were or were not supported, not a bare verdict.

```python
m = FaithfulnessMetric(threshold=0.5, model=JUDGE_MODEL)
m.measure(LLMTestCase(
    input=SAMPLE["question"],
    actual_output="A normal resting heart rate is 60 to 100 bpm, and below 60 always means heart disease.",
    retrieval_context=SAMPLE["retrieval_context"],
))
print("score: ", m.score)
print("reason:", m.reason)  # the judge explains which claim was unsupported
```

## Cell 21 - Markdown: Concept C Beat 2 - Diagram (faithfulness = supported claims / total claims)

```markdown
Here is the recipe. The judge LLM breaks the answer into discrete claims, then checks each claim
against the retrieved context: supported or not. The score is simply the count of supported claims over
the total number of claims, compared to the threshold. So the hallucinated "below 60 always means heart
disease" is one unsupported claim out of three, dragging the ratio down. It is a counted ratio, which
is why it is repeatable. The judge is still an imperfect LLM, so judge choice and threshold matter, but
the computation is defined.

<!-- DIAGRAM: faithfulness internals: answer -> claims -> check each vs context -> supported/total ratio vs threshold. -->

[View diagram](video_8/diagrams/faithfulness-claims.mmd)
```

- Diagram slug: `faithfulness-claims.mmd`
- Diagram path: `plans/module3/video_8/diagrams/faithfulness-claims.mmd`
- Description: the inside of the Faithfulness metric as a claim-checking pipeline. An `actual_output`
  answer enters; the judge LLM breaks it into discrete claims (three small claim boxes). Each claim is
  checked against the `retrieval_context`: two get a green "supported" tick, one gets a red "not
  supported / contradicts" cross. The score formula is shown: truthful claims / total claims = 2/3 =
  0.67, compared to the 0.5 threshold -> pass. Teaching point: faithfulness is a counted ratio of
  grounded claims, not a vibe, which is why a hallucinated medical claim drives the score down.

## Cell 22 - Markdown: Concept C Beat 3 - isolated demo lead-in

```markdown
Let us assemble the final report shape in isolation: a small function that takes a list of cases and a
judge, scores every case on all four metrics, and records a per-question, per-metric row plus a
pass/fail. We use `type(metric).__name__` as the key so each row names its metrics. This is the
`run_eval` we are about to drop into the app, written here over our one sample so we can see the row it
produces.

<!-- on camera: fill this live. Loop cases, build the test case, loop build_metrics, measure, store scores[name] and passed[name]. Print the one row. This IS run_eval, just shown standalone first. -->
```

## Cell 23 - Code: Concept C Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def run_eval_demo(cases, model, threshold=0.5):
    rows = []
    for c in cases:
        tc = LLMTestCase(
            input=c.question, actual_output=c.actual_output,
            retrieval_context=c.retrieval_context, expected_output=c.expected_output or None,
        )
        scores, passed = {}, {}
        for m in build_metrics(model, threshold=threshold):
            m.measure(tc)
            name = type(m).__name__
            scores[name] = float(m.score)
            passed[name] = bool(m.is_successful())
        rows.append({"question": c.question, "scores": scores, "passed": passed})
    return rows

for row in run_eval_demo([EvalCase(**SAMPLE)], JUDGE_MODEL):
    print(row["question"])
    for name, s in row["scores"].items():
        print(f"  {name:28s} {s:.2f}  passed={row['passed'][name]}")
```

## Cell 24 - Markdown: Concept C Beat 4 - app build lead-in (run_eval + EvalReport over the golden set)

```markdown
Now the finished app delta. In `rag/eval.py` we wrap that loop as `run_eval(cases, model, threshold)`
returning an `EvalReport` whose `.rows` hold every per-question result and whose `.mean(metric_name)`
averages a metric across the set. The golden medical question set lives in `tests/eval/cases.py`
(`EVAL_CASES`), built from the same retrieve passages the agent produces. We run the whole set and read
the means. The matching `tests/eval/test_rag_deepeval.py` asserts each metric clears its threshold; in
the unit layer the judge is stubbed so CI makes no live call, while on camera here it runs with the
real `gpt-4o-mini` judge.

<!-- on camera: this is the finished after/app run_eval + EvalReport over EVAL_CASES. Run it, read the per-question rows and the means. Mention tests/eval/test_rag_deepeval.py gates this offline with a stub judge. -->
```

## Cell 25 - Code: Concept C Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this mirrors the finished after/app rag/eval.py run_eval + report):

```python
@dataclass
class EvalReport:
    rows: list = field(default_factory=list)
    def mean(self, metric_name):
        vals = [r["scores"][metric_name] for r in self.rows if metric_name in r["scores"]]
        return sum(vals) / len(vals) if vals else 0.0

def run_eval(cases, model, threshold=0.5):
    report = EvalReport()
    for c in cases:
        tc = LLMTestCase(
            input=c.question, actual_output=c.actual_output,
            retrieval_context=c.retrieval_context, expected_output=c.expected_output or None,
        )
        scores, passed = {}, {}
        for m in build_metrics(model, threshold=threshold):
            m.measure(tc)
            name = type(m).__name__
            scores[name] = float(m.score)
            passed[name] = bool(m.is_successful())
        report.rows.append({"question": c.question, "scores": scores, "passed": passed})
    return report

# The golden set; in the app this is tests/eval/cases.py EVAL_CASES.
EVAL_CASES = [
    EvalCase(**SAMPLE),
    EvalCase(
        question="What is tachycardia?",
        actual_output="Tachycardia is a resting heart rate above 100 beats per minute.",
        retrieval_context=["Tachycardia is a resting heart rate above 100 beats per minute."],
        expected_output="A resting heart rate above 100 beats per minute.",
    ),
]
report = run_eval(EVAL_CASES, JUDGE_MODEL)
for name in ["FaithfulnessMetric", "AnswerRelevancyMetric", "ContextualPrecisionMetric", "ContextualRecallMetric"]:
    print(f"{name:28s} mean={report.mean(name):.2f}")
```

## Cell 26 - Markdown: Wrap-up and bridge to Video 9

```markdown
## Wrap-up

MedAssist's RAG is now MEASURED, not eyeballed. We added `rag/eval.py` with `EvalCase`, `EvalReport`,
`build_metrics`, and `run_eval`, plus a `tests/eval/` DeepEval suite over a golden medical question
set. We can now say by how much the RAG is good: four numbers per question, each with a threshold and a
reason.

A few things worth keeping in mind:
- A RAG has two halves and four metrics. Faithfulness and Answer Relevancy grade the generator's
  answer; Contextual Precision and Contextual Recall grade the retriever's context. Precision and
  Recall need a gold `expected_output`; faithfulness and relevancy do not.
- Faithfulness matters most for a medical bot. It is the ratio of answer claims supported by the
  retrieved context, so it catches a fluent, confident, invented medical claim that a human skim
  misses. For an informational-not-diagnostic assistant, a hallucinated claim is the worst failure.
- The judge is itself an imperfect LLM. The score is a defined, repeatable computation, but judge
  model choice and threshold calibration affect it. Pick a capable judge and a threshold you can
  defend, and remember a metric is a signal, not gospel.
- Build a representative golden question set with gold answers. A handful of well-chosen medical
  questions tracked over time beats a huge unlabeled set, and the LLM-judge calls cost money and add
  latency, so keep the eval set focused.
- Measure before you tune. These four scores are exactly the dials we will turn next: Contextual
  Recall responds to the embedding model, Contextual Precision to reranking, and relevancy to chunk
  size and top_k.

Next video: now that we can score the RAG, we change the knobs, chunk size, overlap, top_k, and the
embedding model, run `run_eval` on each setting, and let the DeepEval numbers, not guesswork, choose
the configuration MedAssist ships with.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (replace eyeballing with DeepEval RAG metrics; understand the four metrics)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`rag/eval.py` with `EvalCase`, `EvalReport`, `build_metrics`, `run_eval`; `tests/eval/cases.py` `EVAL_CASES`; `tests/eval/test_rag_deepeval.py`; built on the prior `rag/retrieve.py` `{"source","text","score"}` contract)
- [ ] Colab setup: install deepeval + imports + key/getpass + judge model + sample, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18, Concept C cells 19-25
- [ ] Every concept has a diagram placeholder (`eyeball-vs-measure.mmd`, `rag-metrics-map.mmd`, `faithfulness-claims.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18, 23, 25); felt-pain demos (cells 6, 13, 20) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (one LLMTestCase / standalone loop, no app import); Beat 4 advances MedAssist (builds out `rag/eval.py`)
- [ ] Beat 4 references the prior app artifact by exact name (`rag/retrieve.py` `retrieve()` passages `{"source","text","score"}` become the `retrieval_context`; agent answers are the `actual_output`)
- [ ] app_artifact_in / app_artifact_out stated (in = video 7 RAG agent with retrieve/public_retrieve, citations, two sources, live Gradio; out = `rag/eval.py` + `tests/eval/` DeepEval suite scoring the RAG)
- [ ] Slides outline present (three groups: eyeballing fails, the four RAG metrics, how the judge scores faithfulness)
- [ ] Dataset: tiny fixture medical question set with gold expected_output (tests/eval/cases.py); real corpus referenced from assets/medical_textbooks/, never copied
- [ ] All library versions pinned to web-verified current stable (deepeval 4.0.7, current on PyPI June 2026; imports validated against 4.0.7)
- [ ] Recording timing reasonable for one video (~38 min, within 20-40)
- [ ] Bridges to next video in wrap-up (deepeval-tune: sweep knobs scored by run_eval)
- [ ] before/app == video 7 after/app, byte-for-byte (the RAG agent with retrieve, remote, local upload, compare, citations, Gradio)
- [ ] after/app is a FULL runnable copy adding `rag/eval.py` + `tests/eval/` (no change to retrieval, agent, or tools)
- [ ] AUTOMATED TEST video: done-criteria are MEASURED (run_eval over the question set, thresholds asserted), not a manual Gradio check; judge stubbed offline, real gpt-4o-mini judge on camera
- [ ] Stack alignment: OpenAI gpt-4o-mini as judge via DeepEval model=; no Bedrock/SageMaker on the main path
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://deepeval.com/guides/guides-rag-evaluation - RAG metrics split into generator (FaithfulnessMetric: actual_output + retrieval_context; AnswerRelevancyMetric: input + actual_output + retrieval_context) and retriever (ContextualPrecisionMetric and ContextualRecallMetric: retrieval_context + expected_output). Confirms which LLMTestCase fields each metric requires and that precision/recall need a gold answer.
2. https://deepeval.com/guides/guides-rag-evaluation - Retriever metrics map to RAG knobs: Contextual Recall reflects the embedding model, Contextual Precision the reranker, Contextual Relevancy the chunk size and top-K. This is the exact bridge to video 9's tuning sweep.
3. https://deepeval.com/docs/metrics-faithfulness - FaithfulnessMetric is a two-step LLM-as-judge pipeline: extract claims from actual_output, verify each against retrieval_context; score = truthful claims / total claims, 0-1, default threshold 0.5. Grounds the faithfulness-claims diagram and the medical-hallucination framing.
4. https://pypi.org/project/deepeval/ - deepeval 4.0.7 is a current published release (deepeval-4.0.7-py3-none-any.whl on PyPI), installable via `pip install deepeval`; works on Python >=3.9. Confirms the version pinned in the Module 3 app requirements.
5. https://deepeval.com/docs/metrics-introduction - To score a case: initialize a metric, call metric.measure(test_case), then read metric.score, metric.reason, and metric.is_successful() (true iff score crosses the threshold, default 0.5). Confirms the isolated-demo (Beat 3) API surface.
6. https://deepeval.com/docs/evaluation-introduction - Use `deepeval test run` with pytest (assert_test) for CI-gated evals, and evaluate() for scripts/notebooks with parallel execution and no CLI. Confirms both run paths; the course gates offline by stubbing the judge.
7. https://deepeval.com/guides/guides-using-custom-llms - The judge model is passed via the metric `model=` argument (OpenAI gpt-4o-mini supported by default); a fully custom or stub judge is a `DeepEvalBaseLLM` subclass. Confirms the on-camera real judge vs offline stub-judge split.
8. https://www.patronus.ai/llm-testing/rag-evaluation-metrics - In regulated domains (healthcare, finance) granular claim verification and a gold standard are needed so no single false claim reaches the user; faithfulness measures whether the answer is grounded in retrieved context. Grounds the medical take-home: faithfulness matters most for an informational-not-diagnostic bot.
9. https://www.confident-ai.com/blog/rag-evaluation-metrics-answer-relevancy-faithfulness-and-more - RAG answers can sound fluent while hallucinating, so subjective manual evaluation does not scale; LLM-as-judge metrics measure faithfulness, answer relevancy, and contextual precision/recall objectively and repeatably. Grounds the eyeball-vs-measure felt-pain framing.
10. https://deepeval.com/blog/llm-as-a-judge - LLM-as-judge is the standard for semantic, subjective, context-dependent quality (where RAG answers live); the judge is itself an LLM, so judge choice and calibration matter. Grounds the take-home caution that the judge is imperfect.

