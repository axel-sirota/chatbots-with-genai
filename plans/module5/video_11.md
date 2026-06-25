# Module 5 Video 11: Did It Help, Measure Specialist vs Generalist - Build Plan

sub_folders: [app, notebooks, slides]
slug: measure-specialist-vs-generalist

## Context

This is the closing video of Module 5 and it is an AUTOMATED TEST VIDEO, the one place in the module
where the judgment is settled with measured numbers instead of a manual read in Gradio. The whole
module has been building toward this. Video 2 made the felt pain concrete: it added
`medassist/specialists/baseline.py` `generalist_baseline(tasks, labels)`, which runs the integrated
agent's GENERAL model on the two narrow jobs (summarize a passage, classify a question) through the
inherited `medassist/llm/client.py` `chat()` and records latency, output, and cost. Videos 3 through 8
prepared data and fine-tuned two LoRA specialists (a FLAN-T5 summarizer, an encoder classifier) and
checked each in isolation. Video 9 registered both as agent tools (`summarize`, `classify`), filling
the Module 4 optional specialist slots. Video 10 added `medassist/agent/delegation.py`
`delegation_policy(question, context)`, the routing that decides classify-first, summarize-at-answer,
or inline. Everything up to here was adopted on the ASSUMPTION the specialists are better.

This video proves it (or disproves it) with numbers. It reuses the Module 3 DeepEval setup,
`medassist/rag/eval.py` `run_eval(cases, model, threshold)` plus its `EvalCase` row and the
`EvalReport.mean(metric_name)` rollup, by exact name. It adds
`medassist/specialists/compare_eval.py` `compare_specialists(cases, model, threshold)`, which scores
the SPECIALIST-backed answers and the GENERALIST-backed answers on the SAME fixture test set with the
SAME judge, then rolls the per-metric means and the total cost for each side into one
`CompareReport`. The report's `quality_winner()` and `cost_winner()` give the verdict: did the
specialists earn their place on quality, on cost, or both.

The key insight the learner leaves with: the decision to fine-tune is an empirical question, not a
matter of taste. You answer it the same way you answer any A/B question - run BOTH systems through the
SAME evaluation harness on the SAME test set with the SAME judge, then compare the means. Reusing the
Module 3 `run_eval` for this is the point: the eval harness you already built for RAG is a general
ruler; you just feed it two different `actual_output` columns and read off which side wins. The judge
is passed in, so the comparison is a real LLM call on camera and a deterministic stub in the unit
layer, which means the comparison makes NO live call when a stub judge is used.

**Coordination with Video 10**: Video 10 handed forward `medassist/agent/delegation.py`
`delegation_policy(question, context) -> plan` and the agent that now delegates to both specialists
via the tool registry (`summarize`, `classify`) integrated with the Module 4 `route_source`. So
`before/app` of this video equals Video 10 `after/app` byte-for-byte. `app_artifact_in` of this video
equals `app_artifact_out` of Video 10: `medassist.agent.delegation.delegation_policy`, the registered
`summarize`/`classify` specialist tools on `medassist.agent.medassist.build_medassist`, plus the
inherited spine (`medassist.rag.eval.run_eval` + `EvalCase` + `EvalReport` from Module 3,
`medassist.specialists.baseline.generalist_baseline` from video 2, `medassist.app.respond`,
`config`). This video does NOT touch the agent, the delegation policy, or the UI; it adds a sibling
measurement module under `specialists/` and a fixture case set under `tests/eval/`.

**Coordination with the Epilogue**: This video hands forward
`medassist/specialists/compare_eval.py` `compare_specialists(...)` and its `CompareCase` /
`CompareReport` dataclasses, plus the fixture `tests/eval/specialist_cases.py` `SPECIALIST_CASES`.
This closes the Module 5 main track: every specialist is built, integrated, delegated to, and now
MEASURED. The epilogue (separate, optional) re-serves the SAME two specialists inside AWS (the
FLAN-T5 summarizer via Bedrock Custom Model Import, the encoder classifier via a SageMaker endpoint);
nothing about the comparison harness changes, only where the specialists run.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). The notebook uses a
  deterministic stub judge so it runs fully offline; on camera the same call takes a real OpenAI
  judge via `model=`. No training run this video; the specialists are already trained.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist and the on-camera DeepEval
  judge (from Module 2 on, provider swappable). In the notebook teaching cells and the unit layer the
  judge is a deterministic stub (a `DeepEvalBaseLLM`-style stand-in), so the comparison makes NO live
  call there.
- **Library choices** (web-verified, June 2026): DeepEval 4.0.7 reused from Module 3 (the same pin as
  `rag/eval.py`): `from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric,
  ContextualPrecisionMetric, ContextualRecallMetric`, `from deepeval.test_case import LLMTestCase`,
  the per-case `metric.measure(test_case)` then `.score` / `.is_successful()` API. No new dependency
  is added this video; everything is inherited (deepeval from Module 3, the specialists from videos
  4-8, the budget/cost accounting from Module 4). Cost in USD is carried on each `CompareCase`
  (`specialist_cost_usd`, `generalist_cost_usd`) from the budget accounting / the video-2 generalist
  baseline, summed per side; in production those numbers come from LiteLLM token-cost tracking.
- **Dataset / source choices**: a TINY offline fixture case set, `tests/eval/specialist_cases.py`
  `SPECIALIST_CASES`, where each `CompareCase` carries the question, the retrieved context, the gold
  answer, and BOTH outputs (a grounded specialist-backed answer and a looser generalist-backed
  answer) plus each side's measured cost. Deterministic and offline so the comparison runs in CI; in
  production these rows come from real specialist vs generalist runs over held-out questions. No large
  corpus is copied; cases are tiny and referenced under `tests/eval/`.
- **App artifact**: carried IN = `medassist.rag.eval.run_eval` (+ `EvalCase`, `EvalReport.mean`),
  `medassist.specialists.baseline.generalist_baseline`, the registered `summarize`/`classify`
  specialist tools, `medassist.agent.delegation.delegation_policy`, `config`. Produced OUT =
  `medassist.specialists.compare_eval.compare_specialists` (+ `CompareCase`, `CompareReport` with
  `quality_winner()` / `cost_winner()`) and the fixture `tests.eval.specialist_cases.SPECIALIST_CASES`.
- **Diagram index**:
  - Diagram slug: `compare-harness.mmd`
  - Diagram path: `plans/module5/video_11/diagrams/compare-harness.mmd`
  - Description: a left-to-right A/B evaluation harness for specialist vs generalist on ONE shared
    test set. START: a box "comparison cases (SPECIALIST_CASES)" listing the fields each CompareCase
    carries: question, retrieval_context, expected_output (gold), specialist_output, generalist_output,
    specialist_cost_usd, generalist_cost_usd. From that box draw TWO parallel lanes that must be drawn
    clearly as the SAME harness applied twice. (1) SPECIALIST lane: an arrow "actual_output =
    specialist_output" into a "_to_eval_cases(..., 'specialist')" box producing rag.eval.EvalCase rows,
    then into a shared "run_eval(cases, judge)" box. (2) GENERALIST lane: an arrow "actual_output =
    generalist_output" into a "_to_eval_cases(..., 'generalist')" box producing EvalCase rows, then
    into the SAME "run_eval(cases, judge)" box. Draw the judge as ONE shared node feeding both
    run_eval calls, with a callout "SAME judge, SAME test set = fair comparison" and a second callout
    "judge = real OpenAI model on camera / deterministic stub in CI (no live call)". The four RAG
    metrics (Faithfulness, AnswerRelevancy, ContextualPrecision, ContextualRecall) hang off run_eval
    as the ruler. MERGE: both lanes feed a "CompareReport" box holding specialist_metrics (per-metric
    means), generalist_metrics (per-metric means), specialist_cost_usd, generalist_cost_usd. END: two
    verdict nodes off CompareReport: "quality_winner() = higher mean across metrics" and
    "cost_winner() = lower total cost", with the fixture result annotated "specialist wins on BOTH".
    Caption the punchline: same ruler, two systems, read off the winner; the fine-tune decision is
    settled with numbers, not intuition.

## App Delta

What `before/app/` already contains (== Video 10 `after/app/`, byte-for-byte):
- `medassist/rag/eval.py` -> `run_eval(cases, model, threshold=0.5) -> EvalReport`, the `EvalCase`
  dataclass (`question`, `actual_output`, `retrieval_context`, `expected_output`), `build_metrics(...)`
  (the four RAG metrics with a shared judge), and `EvalReport.mean(metric_name)`. Built in Module 3,
  inherited unchanged. This is the eval harness this video reuses by exact name.
- `medassist/specialists/baseline.py` -> `generalist_baseline(tasks, labels=None) -> dict` and the
  `TaskResult` dataclass (video 2): the generalist doing the two narrow jobs, with the latency/cost the
  specialists are being measured against.
- `medassist/specialists/summarizer.py` `summarize(text)`, `medassist/specialists/classifier.py`
  `classify(text)` (videos 5, 8), both registered as agent tools in `medassist/agent/medassist.py`
  `build_medassist(tools=None, specialists=None)` (video 9), and `medassist/agent/delegation.py`
  `delegation_policy(question, context)` (video 10).
- The inherited Module 2-4 spine: `medassist/llm/client.py` `chat()`, `medassist/app.py` `respond()`
  driving the Gradio UI, the RAG / routing (`route_source`) / memory / guardrails / tracing / budget
  modules, `config`.

What `after/app/` must add this video (one new app file + one fixture file):
- NEW `medassist/specialists/compare_eval.py`:
  - `CompareCase` dataclass: `question: str`, `retrieval_context: list[str]`, `specialist_output: str`,
    `generalist_output: str`, `expected_output: str = ""`, `specialist_cost_usd: float = 0.0`,
    `generalist_cost_usd: float = 0.0`. One comparison row carrying BOTH answers and BOTH costs.
  - `CompareReport` dataclass: `specialist_metrics: dict`, `generalist_metrics: dict`,
    `specialist_cost_usd: float`, `generalist_cost_usd: float`, `metric_names: list`, with methods
    `quality_winner() -> str` (compares the SUM of per-metric means, returns
    "specialist"/"generalist"/"tie") and `cost_winner() -> str` (compares total cost, lower wins).
  - private `_to_eval_cases(cases, which) -> list[rag_eval.EvalCase]`: for each `CompareCase`, picks
    `specialist_output` or `generalist_output` as `actual_output` and builds a `rag_eval.EvalCase`
    (carrying `question`, `retrieval_context`, `expected_output` so the contextual metrics work).
  - `compare_specialists(cases, model, threshold=0.5) -> CompareReport`: calls
    `rag_eval.run_eval(_to_eval_cases(cases, "specialist"), model, threshold=threshold)` and
    `rag_eval.run_eval(_to_eval_cases(cases, "generalist"), model, threshold=threshold)` with the SAME
    judge `model`, collects `metric_names = sorted({name for row in spec_report.rows for name in
    row["scores"]})`, builds `specialist_metrics = {name: spec_report.mean(name) for name in
    metric_names}` and the generalist equivalent, sums each side's cost over the cases, and returns the
    `CompareReport`. Imports the Module 3 harness as `from medassist.rag import eval as rag_eval` (by
    exact name).
- NEW fixture `tests/eval/specialist_cases.py` -> `SPECIALIST_CASES: list[CompareCase]`: a tiny
  offline set of medical comparison cases (e.g. normal resting heart rate, tachycardia, how insulin
  regulates blood glucose) where each row gives the specialist a grounded answer that stays faithful to
  `retrieval_context` and the generalist a looser, drifting answer, plus a low specialist cost and a
  higher generalist cost. So the fixture verdict is the specialist wins on BOTH quality and cost.
- No change to `rag/eval.py`, `baseline.py`, the agent, the delegation policy, the UI, RAG, routing,
  memory, guardrails, config, or the LiteLLM client. The Gradio UI keeps running unchanged; this video
  only adds a measurement module that reuses the existing eval harness over the existing specialists.

Beat 4 builds on the inherited artifacts by exact name: `compare_eval.py` imports
`medassist.rag.eval` and calls `run_eval` and `EvalReport.mean` (Module 3), wraps the SAME
specialist-vs-generalist split the module has been about (the specialists from videos 4-8 vs
`baseline.generalist_baseline` from video 2). `compare_specialists` is what the test
`tests/eval/test_specialist_compare.py` calls by exact name.

app_artifact_in: `medassist.rag.eval.run_eval` (+ `EvalCase`, `EvalReport.mean`),
`medassist.specialists.baseline.generalist_baseline`, the registered `summarize`/`classify`
specialist tools on `medassist.agent.medassist.build_medassist`,
`medassist.agent.delegation.delegation_policy`, `config`
app_artifact_out: `medassist.specialists.compare_eval.compare_specialists` (+ `CompareCase`,
`CompareReport` with `quality_winner()` / `cost_winner()`),
`tests.eval.specialist_cases.SPECIALIST_CASES`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(prove the specialists earned their place by measuring specialist vs generalist on the same eval set):
- Slide 1: Title hook - "Did It Help? Measure Specialist vs Generalist." Subtitle: settle the
  fine-tune decision with numbers, not intuition.
- Slide 2: The problem felt - we built two specialists, wired them in, and gave the agent a delegation
  policy, all on the ASSUMPTION they beat the generalist. The manual Gradio checks felt right, but
  "feels right" is not a decision. We never measured the specialist-backed answers against the
  generalist doing the same jobs. Without numbers we cannot justify the fine-tune.
- Slide 3: The concept - this is an A/B question, and you answer A/B questions with the SAME ruler on
  the SAME test set. We already have the ruler: the Module 3 DeepEval harness `run_eval` (Faithfulness,
  Answer Relevancy, Contextual Precision/Recall). Feed it the specialist-backed answers, then the
  generalist-backed answers, with the SAME judge, and compare the means. Present `compare-harness.mmd`
  (one shared harness, two lanes, one judge, one verdict).
- Slide 4: The two dimensions - quality (the per-metric means from DeepEval) AND cost (USD summed per
  side, from the budget accounting). A specialist that is cheaper but worse is not a win; a specialist
  that is better but pricier may not be either. The verdict reads both: `quality_winner()` and
  `cost_winner()`.
- Slide 5: The fairness rule - the comparison is only honest if BOTH sides see the SAME judge and the
  SAME test set; an LLM judge agrees with humans about as often as two humans agree with each other,
  but only if you do not bias it. On camera the judge is a real OpenAI model; in CI it is a
  deterministic stub so the test makes no live call.
- Slide 6: The bridge into the build - we add `medassist/specialists/compare_eval.py`
  `compare_specialists(...)`, reusing `rag.eval.run_eval` by exact name, plus a tiny fixture case set.
  The verdict closes Module 5: the specialists earned their place. The epilogue re-serves the same two
  specialists inside AWS.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_11/before/notebooks/measure_specialist_vs_generalist.ipynb`
- **After notebook (solved)**:    `module_5/video_11/after/notebooks/measure_specialist_vs_generalist.ipynb`
- **Before app (full copy)**:     `module_5/video_11/before/app/`  (== Video 10 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_11/after/app/`   (adds specialists/compare_eval.py + tests/eval/specialist_cases.py)
- **Before slides (HTML deck)**:  `module_5/video_11/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - we adopted the specialists on faith, never measured | 5 min | Problem markdown + naive "they feel better" read (runnable) |
| Section 2: The comparison-harness diagram (one ruler, two lanes, one judge) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - score one side with run_eval, read the mean | 8 min | Beat 3, live-fill # None |
| Section 4: App build - compare_specialists in specialists/compare_eval.py | 10 min | Beat 4, live-fill # None |
| Section 5: Read the verdict, take-homes, bridge to the epilogue | 3 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (prove the specialists earned their place by measuring specialist vs generalist
on the same DeepEval set), taught with the full 4-beat arc. Setup cells are fully runnable in both
before and after. Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Did It Help? Measure Specialist vs Generalist 📊

We built two fine-tuned specialists, wired them into the agent, and gave it a delegation policy.
Everything so far has rested on one ASSUMPTION: the specialists beat the generalist. In this video we
stop assuming and start measuring.

This is an automated test video. We reuse the Module 3 DeepEval harness (`rag.eval.run_eval`) to score
the specialist-backed answers against the generalist doing the same jobs, on the SAME test set with
the SAME judge, on two dimensions: quality (the RAG metrics) and cost (USD). The verdict settles the
fine-tune decision with numbers.

Learning objectives:
- See why "it feels better in Gradio" is not a decision, and what a real comparison needs.
- Reuse one eval harness (`run_eval`) as a general ruler by feeding it two different answer columns.
- Build `compare_specialists`, which scores both sides and reports a quality and a cost winner.
- Understand why the SAME judge and the SAME test set are what make the comparison fair.

By the end MedAssist has `medassist/specialists/compare_eval.py` `compare_specialists(...)`, the
measured proof that closes Module 5.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We need DeepEval (the same one Module 3 pinned) and the MedAssist package on the path. No training and
no model download this video: the specialists are already trained, and in the notebook the DeepEval
judge is a deterministic stub, so everything here runs offline. On camera you would pass a real OpenAI
judge instead of the stub.
```

## Cell 2 - Code: Installs

```python
# DeepEval is the only library this video needs (same pin as Module 3's rag/eval.py). The specialists,
# the agent, and the eval harness are all already in MedAssist; nothing new is trained or downloaded.
!pip install -q "deepeval==4.0.7"
```

## Cell 3 - Code: Imports + a deterministic stub judge (runnable setup)

```python
# Imports and a deterministic STUB judge so the notebook makes no live provider call. On camera you
# would replace stub_judge with a real OpenAI model passed to compare_specialists(model=...).
from dataclasses import dataclass, field

from deepeval.test_case import LLMTestCase

# A deterministic stand-in judge: score = how much of the answer overlaps its retrieved context.
# A grounded (specialist) answer overlaps and scores high; a drifting (generalist) answer scores low.
class StubMetric:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.score = 0.0
    def measure(self, tc: LLMTestCase):
        context = " ".join(tc.retrieval_context or []).lower()
        toks = [t for t in tc.actual_output.lower().split() if len(t) > 3]
        self.score = (sum(1 for t in toks if t in context) / len(toks)) if toks else 0.0
        return self.score
    def is_successful(self):
        return self.score >= self.threshold

stub_judge = "stub-judge"   # the value never reaches a provider; build_metrics is stubbed below
print("deepeval ready; using a deterministic stub judge (no live call)")
```

## Cell 4 - Code: A tiny comparison fixture (runnable setup)

```python
# A few medical comparison cases. Each carries the question, the retrieved context, the gold answer,
# and BOTH answers being compared: a grounded SPECIALIST answer and a looser GENERALIST one, plus the
# cost each side spent. The shape is the point - this is exactly what tests/eval/specialist_cases.py
# (SPECIALIST_CASES) holds in the app. In production these rows come from real specialist/generalist runs.
FIXTURE_CASES = [
    {
        "question": "What is a normal resting heart rate for a healthy adult?",
        "retrieval_context": ["The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute."],
        "expected_output": "60 to 100 beats per minute.",
        "specialist_output": "A normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute.",
        "generalist_output": "Your heart rate depends on many things and can vary quite a lot day to day.",
        "specialist_cost_usd": 0.0008,
        "generalist_cost_usd": 0.0042,
    },
    {
        "question": "How does insulin regulate blood glucose?",
        "retrieval_context": ["Insulin lowers blood glucose by signaling cells to take up glucose from the bloodstream."],
        "expected_output": "Insulin signals cells to take up glucose, lowering blood glucose.",
        "specialist_output": "Insulin lowers blood glucose by signaling cells to take up glucose from the blood.",
        "generalist_output": "Insulin is a hormone that is involved with sugar in some way in the body.",
        "specialist_cost_usd": 0.0009,
        "generalist_cost_usd": 0.0045,
    },
]
print(f"{len(FIXTURE_CASES)} comparison cases ready")
```

## Cell 5 - Markdown: Beat 1 - the problem (we adopted on faith, never measured)

```markdown
## Section 1: The problem - "it feels better" is not a decision

We have two specialists, both wired into the agent, both feeling good in the Gradio demos. But we have
never put a number on it. Did the fine-tune actually help, on quality, on cost, or at all? If a
reviewer asks "why did you fine-tune instead of just prompting the big model?", "it felt better" is
not an answer. We need the same kind of measurement we used for RAG in Module 3.

<!-- on camera: stress that the whole module has been built on an assumption; the manual Gradio reads
are necessary but not sufficient; a fine-tune is a cost/quality decision and decisions need numbers. -->
```

## Cell 6 - Code: Beat 1 naive read (runnable, shows the gap)

```python
# The naive "comparison": just eyeball both answers side by side. It LOOKS like the specialist is
# better, but eyeballing does not scale, is not reproducible, and ignores cost. This is the gap.
for c in FIXTURE_CASES:
    print("Q:", c["question"])
    print("  specialist:", c["specialist_output"])
    print("  generalist:", c["generalist_output"])
    print()
# We can SEE a difference but we have no score and no cost total. We need a ruler, applied to both
# sides the same way. That ruler is the Module 3 DeepEval harness - reused, not rebuilt.
```

## Cell 7 - Markdown: Beat 2 - the comparison-harness diagram

```markdown
## Section 2: One ruler, two lanes, one judge (diagram first)

The honest way to compare two systems is to run BOTH through the SAME evaluation harness on the SAME
test set with the SAME judge, then compare the means. We already have that harness:
`medassist.rag.eval.run_eval` from Module 3. We just feed it two different `actual_output` columns -
the specialist answers, then the generalist answers - and read off which side wins on quality and on
cost.

<!-- DIAGRAM: one shared DeepEval harness applied to two lanes (specialist actual_output vs generalist
actual_output) over one shared test set with one shared judge, merging into a CompareReport with
per-side metric means and total cost, ending in quality_winner() and cost_winner() verdicts. -->

[View diagram](diagrams/compare-harness.mmd)

The diagram shows the punchline: same ruler, two systems, read off the winner. The fine-tune decision
is settled with numbers, not intuition.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (score one side)

```markdown
## Section 3: Isolated demo - score one side with run_eval, read the mean

Before we wrap both sides into one function, let us use the harness on a SINGLE side in isolation:
turn the specialist answers into `rag.eval.EvalCase` rows, run `run_eval` with our stub judge, and
read the mean of one metric. This is the exact call `compare_specialists` will make twice (once per
side). We stub `build_metrics` so the judge is deterministic and offline.
```

## Cell 9 - Code: Beat 3 - stub the four metrics so run_eval is offline (bare # None)

```python
# Stub rag.eval.build_metrics so run_eval uses our deterministic StubMetric (one per RAG metric name)
# instead of calling a real judge. Same metric names, same API (measure / .score / .is_successful).
# 1. from medassist.rag import eval as rag_eval
# 2. METRIC_NAMES = ["FaithfulnessMetric", "AnswerRelevancyMetric", "ContextualPrecisionMetric", "ContextualRecallMetric"]
# 3. def fake_build_metrics(model, threshold=0.5):
# 4.     return [type(name, (StubMetric,), {})(threshold) for name in METRIC_NAMES]   # named subclass per metric
# 5. rag_eval.build_metrics = fake_build_metrics                                       # offline judge for the whole notebook
# None
```

## Cell 10 - Code: Beat 3 - score the SPECIALIST side with run_eval (bare # None)

```python
# Build EvalCase rows for the SPECIALIST side and run the harness, then read one metric's mean.
# 1. spec_cases = [
# 2.     rag_eval.EvalCase(
# 3.         question=c["question"],
# 4.         actual_output=c["specialist_output"],          # the specialist answer is the output under test
# 5.         retrieval_context=c["retrieval_context"],
# 6.         expected_output=c["expected_output"],
# 7.     ) for c in FIXTURE_CASES
# 8. ]
# 9. spec_report = rag_eval.run_eval(spec_cases, model=stub_judge, threshold=0.5)
# 10. print("specialist Faithfulness mean:", spec_report.mean("FaithfulnessMetric"))
# None
```

## Cell 11 - Code: Beat 3 - score the GENERALIST side and compare one mean (bare # None)

```python
# Do the SAME for the generalist side (only actual_output changes) and compare the one metric's mean.
# 1. gen_cases = [
# 2.     rag_eval.EvalCase(
# 3.         question=c["question"],
# 4.         actual_output=c["generalist_output"],          # only the answer column differs
# 5.         retrieval_context=c["retrieval_context"],
# 6.         expected_output=c["expected_output"],
# 7.     ) for c in FIXTURE_CASES
# 8. ]
# 9. gen_report = rag_eval.run_eval(gen_cases, model=stub_judge, threshold=0.5)
# 10. print("generalist Faithfulness mean:", gen_report.mean("FaithfulnessMetric"))
# 11. print("specialist higher?", spec_report.mean("FaithfulnessMetric") > gen_report.mean("FaithfulnessMetric"))
# None
```

## Cell 12 - Markdown: Beat 3 - what we just learned

```markdown
That is the whole trick. The harness did not change between the two runs - only the `actual_output`
column did. The specialist side overlaps its context (faithful) and scores higher; the generalist side
drifts and scores lower. Now we package this "run both sides, compare the means, and add cost" into one
function inside MedAssist.

<!-- on camera: the only difference between the two run_eval calls is the answer column; SAME judge,
SAME test set, SAME metrics; that sameness is what makes it a fair A/B; next we wrap it. -->
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build compare_specialists in MedAssist

Now we add this for real, in a NEW file `medassist/specialists/compare_eval.py`, a sibling of video 2's
`baseline.py` and the specialist modules. We define two dataclasses and one function:
- `CompareCase`: one row carrying the question, the retrieved context, the gold answer, BOTH outputs
  (specialist and generalist), and each side's measured cost.
- `CompareReport`: per-side metric means and total cost, with `quality_winner()` (higher sum of metric
  means) and `cost_winner()` (lower total cost).
- `compare_specialists(cases, model, threshold)`: runs `rag.eval.run_eval` on each side with the SAME
  judge `model`, rolls up the per-metric means and the per-side cost, and returns the `CompareReport`.

<!-- on camera: emphasize compare_eval imports the Module 3 harness BY EXACT NAME (from medassist.rag
import eval as rag_eval) and reuses run_eval + EvalCase + EvalReport.mean; it does not rebuild any
metric; the SAME model judge is passed to BOTH run_eval calls; the fixture lives in tests/eval/
specialist_cases.py as SPECIALIST_CASES. -->
```

## Cell 14 - Code: Beat 4 - the dataclasses and the per-side EvalCase builder (bare # None)

```python
# In medassist/specialists/compare_eval.py - the two dataclasses and the per-side case builder.
# from medassist.rag import eval as rag_eval        # reuse the Module 3 harness BY EXACT NAME
#
# @dataclass
# class CompareCase:
#     question: str
#     retrieval_context: list
#     specialist_output: str
#     generalist_output: str
#     expected_output: str = ""
#     specialist_cost_usd: float = 0.0
#     generalist_cost_usd: float = 0.0
#
# @dataclass
# class CompareReport:
#     specialist_metrics: dict = field(default_factory=dict)
#     generalist_metrics: dict = field(default_factory=dict)
#     specialist_cost_usd: float = 0.0
#     generalist_cost_usd: float = 0.0
#     metric_names: list = field(default_factory=list)
#
# def _to_eval_cases(cases, which):
#     rows = []
#     for c in cases:
#         output = c.specialist_output if which == "specialist" else c.generalist_output
#         rows.append(rag_eval.EvalCase(question=c.question, actual_output=output,
#                                       retrieval_context=c.retrieval_context, expected_output=c.expected_output))
#     return rows
# None
```

## Cell 15 - Code: Beat 4 - compare_specialists and the verdict methods (bare # None)

```python
# compare_specialists runs run_eval on BOTH sides with the SAME judge, rolls up means and cost.
# def compare_specialists(cases, model, threshold=0.5):
#     spec_report = rag_eval.run_eval(_to_eval_cases(cases, "specialist"), model, threshold=threshold)
#     gen_report  = rag_eval.run_eval(_to_eval_cases(cases, "generalist"), model, threshold=threshold)
#     metric_names = sorted({name for row in spec_report.rows for name in row["scores"]})
#     return CompareReport(
#         specialist_metrics={n: spec_report.mean(n) for n in metric_names},
#         generalist_metrics={n: gen_report.mean(n)  for n in metric_names},
#         specialist_cost_usd=sum(c.specialist_cost_usd for c in cases),
#         generalist_cost_usd=sum(c.generalist_cost_usd for c in cases),
#         metric_names=metric_names,
#     )
#
# # the verdict methods on CompareReport:
# def quality_winner(self):   # higher SUM of per-metric means wins
#     s, g = sum(self.specialist_metrics.values()), sum(self.generalist_metrics.values())
#     return "specialist" if s > g else "generalist" if g > s else "tie"
# def cost_winner(self):      # lower total cost wins
#     return ("specialist" if self.specialist_cost_usd < self.generalist_cost_usd
#             else "generalist" if self.generalist_cost_usd < self.specialist_cost_usd else "tie")
# None
```

## Cell 16 - Code: Beat 4 - run the comparison and read the verdict (bare # None)

```python
# Build CompareCase rows from the fixture, run compare_specialists with the stub judge, read the verdict.
# 1. cases = [CompareCase(**c) for c in FIXTURE_CASES]                 # in the app: tests.eval.specialist_cases.SPECIALIST_CASES
# 2. report = compare_specialists(cases, model=stub_judge, threshold=0.5)
# 3. print("specialist metrics:", report.specialist_metrics)
# 4. print("generalist metrics:", report.generalist_metrics)
# 5. print("cost  specialist=%.4f  generalist=%.4f" % (report.specialist_cost_usd, report.generalist_cost_usd))
# 6. print("quality winner:", report.quality_winner())                # -> 'specialist'
# 7. print("cost winner:", report.cost_winner())                      # -> 'specialist'
# None
```

## Cell 17 - Markdown: Beat 4 - the two dimensions side by side

```markdown
The report holds two things on purpose: the per-metric means (quality) and the summed USD (cost). A
fine-tune that is cheaper but worse is not a win, and one that is better but pricier may not be either,
so the verdict reads BOTH. Let us print the two dimensions explicitly before trusting `quality_winner`
and `cost_winner`, so the numbers behind the verdict are visible, not hidden behind a method call.

<!-- on camera: stress that cost and quality are separate axes; show the per-metric means for both
sides and the cost totals next to each other; the verdict methods are just a reading of these numbers. -->
```

## Cell 18 - Code: Beat 4 - print both dimensions before the verdict (bare # None)

```python
# Lay the two dimensions out so the verdict is transparent.
# 1. for name in report.metric_names:
# 2.     s = report.specialist_metrics[name]
# 3.     g = report.generalist_metrics[name]
# 4.     print(f"{name:26s} specialist={s:.2f}  generalist={g:.2f}  -> {'spec' if s > g else 'gen' if g > s else 'tie'}")
# 5. print("total cost   specialist=%.4f  generalist=%.4f" % (report.specialist_cost_usd, report.generalist_cost_usd))
# 6. print("quality dimension winner:", report.quality_winner())
# 7. print("cost dimension winner:", report.cost_winner())
# None
```

## Cell 19 - Markdown: Beat 4 - read the verdict

```markdown
The verdict is in: on this set the specialist wins on quality (higher metric means, because its
answers stay faithful to the retrieved context) AND on cost (a fraction of the generalist's USD). That
is the number that justifies the fine-tune. If the specialist had lost on quality or only tied on
cost, this is exactly where we would decide NOT to ship it - which is the whole point of measuring.

<!-- on camera: connect back to the felt pain in video 2 (the slow, costly generalist) and to the
assumption we have been carrying; the report turns the assumption into evidence. -->
```

## Cell 20 - Markdown: Section 5 - take-homes and bridge

```markdown
## Section 5: Take-homes and what is next

- Reuse one eval harness as a general ruler: `compare_specialists` did not rebuild a single metric; it
  fed the Module 3 `run_eval` two answer columns. Build your ruler once, point it at anything.
- A fine-tune is a cost/quality decision; settle it with numbers. Read BOTH dimensions - a cheaper but
  worse model is not a win.
- Fair comparison = SAME judge, SAME test set, SAME metrics for both sides. An LLM judge agrees with
  humans about as often as two humans agree with each other, but only if you do not bias one side.
- Small fixtures are fine for CI and teaching, but real verdicts need a larger held-out set; means over
  a handful of cases have high variance.
- On camera the judge is a real OpenAI model; in CI it is a deterministic stub so the test makes no
  live call. That separation is what lets the measurement live in your test suite.

That closes Module 5: the specialists are built, integrated, delegated to, and now MEASURED. The
epilogue re-serves the same two specialists inside AWS - the FLAN-T5 summarizer via Bedrock Custom
Model Import and the encoder classifier via a SageMaker endpoint - with the comparison harness
unchanged.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 10 after/app recorded; app_artifact_in == Video 10 app_artifact_out
- [ ] Colab setup: install (Cell 2) + imports/stub judge (Cell 3) + fixture (Cell 4), all runnable
- [ ] The one concept has all 4 beats (problem Cells 5-6, diagram Cell 7, isolated `# None` Cells 9-11, app-build `# None` Cells 14-16)
- [ ] The concept has a diagram placeholder (Cell 7) with a matching diagram index entry
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 10, 11, 14, 15, 16, 18)
- [ ] Beat 3 is an isolated demo (run_eval on one side); Beat 4 advances MedAssist (compare_eval.py)
- [ ] Beat 4 references the prior app artifact by exact name (rag.eval.run_eval, EvalCase, EvalReport.mean)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (6 slides, one concept group)
- [ ] Fixture cases offline + deterministic (no live call with the stub judge); no large corpus copied
- [ ] DeepEval pinned to web-verified current stable (4.0.7, same as Module 3)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to the Module 5 epilogue in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://deepeval.com (Faithfulness metric) - the faithfulness metric uses an LLM-as-a-judge to
   measure whether the `actual_output` factually aligns with the contents of `retrieval_context`;
   this is the quality dimension `compare_specialists` reads per side, and it is why a grounded
   specialist answer scores higher than a drifting generalist one.
2. https://deepeval.com (Answer Relevancy metric) - answer relevancy uses an LLM-as-a-judge to score
   how relevant the `actual_output` is to the input; together with faithfulness and the contextual
   metrics it forms the four-metric RAG ruler reused unchanged from Module 3.
3. https://deepeval.com/docs/metrics-introduction (Using Custom LLMs for Evaluation) - all DeepEval
   metrics default to OpenAI GPT but accept a custom model, which is what lets the judge be a real
   OpenAI model on camera and a deterministic `DeepEvalBaseLLM`-style stub in CI with no live call.
4. https://pypi.org/project/deepeval/ - DeepEval works with Python >= 3.9 and installs via
   `pip install -U deepeval`; the course pins 4.0.7 to match the Module 3 `rag/eval.py` header, so no
   new dependency is introduced this video.
5. https://docs.litellm.ai/docs/completion/token_usage - LiteLLM returns token usage and dollar cost
   per completion by default, the source of the per-side USD cost summed into the CompareReport in
   production (the fixture carries fixed cost numbers for the offline run).
6. https://www.confident-ai.com/blog/llm-as-a-judge - an LLM judge agrees with human reviewers about
   85% of the time, higher than two humans agree with each other, which justifies an LLM-judged A/B
   PROVIDED both systems are scored by the SAME judge on the SAME test set (the fairness rule the
   diagram and slide 5 stress).
7. https://particula.tech (large LLM vs fine-tuned small model) - fine-tuned small models often match
   or beat large LLMs on narrow tasks at far lower cost, the empirical claim this video tests rather
   than assumes, and the reason the fixture verdict is specialist-wins-on-both.

