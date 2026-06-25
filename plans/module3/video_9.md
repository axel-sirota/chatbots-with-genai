# Module 3 Video 9: Tune RAG Hyperparameters with DeepEval - Build Plan

sub_folders: [app, notebooks, slides]
slug: deepeval-tune

## Context

At the start of this video MedAssist is a fully MEASURED RAG agent. Across Module 3 the keyword file
search became real semantic retrieval, and in video 8 we learned to SCORE it: embeddings and cosine
similarity (`rag/embeddings.py`), a local FAISS index (`rag/faiss_store.py` `build_index()` /
`search()` with a `chunk_chars` / `overlap` chunker), the semantic retrieve tool (`rag/retrieve.py`
`retrieve()` / `public_retrieve()` returning `{"source","text","score"}` passages with a `k` top-k
argument), a remote Pinecone + Haystack store (`rag/remote.py`), a local upload path
(`rag/local_upload.py`), a compare harness (`rag/compare.py`), and the DeepEval scoring layer from
video 8 (`rag/eval.py` `EvalCase`, `EvalReport`, `build_metrics(model, threshold)`,
`run_eval(cases, model, threshold)` returning per-question, per-metric scores plus `EvalReport.mean()`).
The video 8 result is the carried-in spine: we can now turn the RAG into FOUR numbers per question
(Faithfulness, Answer Relevancy, Contextual Precision, Contextual Recall). Gradio is still the live
front end.

The felt problem this video makes concrete: we can now MEASURE the RAG, but we still SET it by guess.
The chunk size (`chunk_chars`), the chunk overlap (`overlap`), how many passages we pull (`top_k`),
and which embedding model we use are all just numbers someone typed once. Bigger chunks carry more
context but blur precision; smaller chunks are sharp but the key sentence may fall outside the top-k;
a larger top_k raises recall but drags in noise the generator can hallucinate over. There is a real
best setting for the medical corpus, and right now we are leaving quality on the table because we
never let the numbers choose. Video 8 gave us a scoreboard; this video uses it to actually pick the
winning lineup.

The key insight the learner leaves with: once you can SCORE a RAG, you can TUNE it the disciplined
way. You define a small grid of the knobs that move retrieval quality, you rebuild the eval cases
under each setting (the retrieval context changes when chunking and top_k change), you score every
setting with the SAME DeepEval metrics from video 8, and you keep the configuration the metrics favor
on your chosen objective. This is just a nested loop over hyperparameter combinations, scored, then
the max taken: the exact pattern DeepEval documents for picking the best hyperparameters. The chosen
config is then RECORDED (config-driven, not hardcoded) so the agent ships it. Measurement (video 8)
is the precondition for tuning (this video): you cannot tune what you cannot score.

This is an AUTOMATED TEST video, not a manual Gradio check. The done-criteria here are MEASURED: the
sweep scores every grid setting and selects the best by the objective metric, and the offline test
mocks `run_eval` to deterministic scores so the choice is predictable in CI. On camera the same
`sweep` runs with a real judge model (gpt-4o-mini via the `model=` argument); in the unit layer the
eval is stubbed so there are no live provider calls.

**Coordination with Video 8**: `before/app/` of this video is byte-for-byte equal to video 8's
`after/app/` (the RAG agent plus the `rag/eval.py` DeepEval scoring layer and the `tests/eval/`
suite). This video does not change retrieval, the agent, or the metrics; it adds a NEW module
`rag/tune.py` that CALLS video 8's `run_eval` once per hyperparameter setting and chooses the winner.
So `app_artifact_in` of video 9 equals `app_artifact_out` of video 8.

**Coordination with Video epilogue (bedrock-kb)**: this video hands forward `rag/tune.py` `sweep(grid)`
and the recorded `CHOSEN_CONFIG` (the tuned RAG settings). The epilogue migrates retrieval to a
Bedrock Knowledge Base; the same tuning discipline (score, sweep, choose) carries over conceptually,
and the chosen-config plumbing (`set_chosen_config` / `get_chosen_config`) is how any retriever, local
or managed, reads the tuned settings.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM in the app. Here it is the
  DeepEval JUDGE that scores each setting, passed via `model=`. In the offline unit layer `run_eval`
  is mocked to deterministic scores (no live call).
- **Library choices**: `deepeval` 4.0.7 (pinned in the Module 3 app requirements; current stable on
  PyPI as of June 2026), reused from video 8 (no new install beyond what video 8 added). The sweep
  itself is plain Python: `itertools.product` expands the grid; the rest is the inherited RAG +
  eval stack (sentence-transformers, faiss-cpu, deepeval), no new pin.
- **Dataset / source choices**: the same tiny fixture medical question set from video 8
  (`tests/eval/cases.py`), rebuilt per setting via a `cases_for(setting)` callback so the retrieval
  context reflects the current chunking / top_k. Tiny, offline, deterministic so the sweep runs in CI
  without the full corpus or any live call. The real corpus stays referenced from
  `assets/medical_textbooks/`, never copied.
- **App artifact**: carried IN = the measured RAG agent with `rag/eval.py` `run_eval(cases, model,
  threshold)` + `EvalReport` (video 8 `after/app`); produced OUT = `medassist/rag/tune.py` with
  `DEFAULT_GRID`, `DEFAULT_OBJECTIVE` (`"FaithfulnessMetric"`), `SweepResult` (`.rows`, `.best`,
  `.objective`), `_grid_settings(grid)`, `sweep(grid, cases_for, model, objective, threshold, record)`,
  `set_chosen_config` / `get_chosen_config` / `CHOSEN_CONFIG`, plus `tests/unit/test_rag_tune.py`.
- **Diagram index**:
  - Concept A (guessing the knobs leaves quality on the table): `guess-vs-tune.mmd`
    - Diagram slug: `guess-vs-tune.mmd`
    - Diagram path: `plans/module3/video_9/diagrams/guess-vs-tune.mmd`
    - Description: a two-lane comparison. Top lane "set by guess": a single RAG config box
      (chunk_chars=800, overlap=100, top_k=5, embed_model) with a question-mark stamp labeled "someone
      typed this once", flowing to the agent and a shrug "maybe fine?" with a callout "no evidence it
      is the best". Bottom lane "set by metric": a small grid of candidate configs fans out, each runs
      through `run_eval` (the video 8 box) and emits a Faithfulness score, an arrow picks the max and
      writes it into a CHOSEN_CONFIG box that feeds the agent. Teaching point: tuning is choosing the
      config the scoreboard favors, not the one you happened to type.
  - Concept B (the knobs and what each trades off): `knob-tradeoffs.mmd`
    - Diagram slug: `knob-tradeoffs.mmd`
    - Diagram path: `plans/module3/video_9/diagrams/knob-tradeoffs.mmd`
    - Description: four knob dials, each with a tradeoff arrow and the metric it most moves. chunk_chars:
      small gives sharp granular chunks but the key sentence may miss the top-k (precision up, recall
      risk); large gives full context but blurry and slower (recall up, precision down). overlap: more
      overlap keeps facts that straddle a boundary, at the cost of duplicate near-identical chunks.
      top_k: more passages raise recall but add noise the generator can hallucinate over (recall up,
      faithfulness risk). embed_model: a stronger embedder surfaces the right passage (contextual
      recall). A caption maps knob to metric: chunk_chars / top_k drive precision and relevancy,
      embed_model drives recall, and all of them feed faithfulness through the context they hand the
      generator.
  - Concept C (the sweep: nested loop, score, pick the max): `sweep-loop.mmd`
    - Diagram slug: `sweep-loop.mmd`
    - Diagram path: `plans/module3/video_9/diagrams/sweep-loop.mmd`
    - Description: the sweep as a pipeline. A grid dict (chunk_chars, overlap, top_k, embed_model) enters
      `_grid_settings`, which expands it into the cartesian product of concrete settings (a stack of
      setting cards). A loop iterates the cards: each setting goes to `cases_for(setting)` to rebuild
      the eval cases under that config, then into `run_eval` (the video 8 metrics) which returns a
      SweepResult row of mean scores. After the loop, `max(rows, key=objective)` picks the winning
      setting, which `set_chosen_config` records into CHOSEN_CONFIG. Teaching point: a sweep is just a
      scored cartesian product with an argmax at the end.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- The full RAG layer: `medassist/rag/embeddings.py`, `medassist/rag/faiss_store.py` (`build_index()`
  with a `chunk_chars` / `overlap` chunker, `search()`), `medassist/rag/retrieve.py` (`retrieve()`,
  `public_retrieve()`, `get_index()`, `set_index()`), `medassist/rag/remote.py`,
  `medassist/rag/local_upload.py`, `medassist/rag/compare.py`.
- The DeepEval scoring layer from video 8: `medassist/rag/eval.py` (`EvalCase`, `EvalReport` with
  `mean()`, `build_metrics(model, threshold)`, `run_eval(cases, model, threshold)`) and the
  `tests/eval/` suite (`cases.py` `EVAL_CASES`, `test_rag_deepeval.py`).
- `medassist/agent/graph.py` with the semantic `retrieve` tool; `medassist/app.py` (Gradio chat +
  upload widget); `medassist/config.py` selecting the retrieval source.
- No `medassist/rag/tune.py` yet; no `tests/unit/test_rag_tune.py` yet.

What `after/app/` must add this video (the delta over `before/app/`):
- Add `medassist/rag/tune.py` exposing (exact symbols, taken from the built reference app):
  - `DEFAULT_GRID: dict[str, list]` = the small default sweep grid:
    `{"chunk_chars": [400, 800], "overlap": [0, 100], "top_k": [3, 5],
    "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"]}` (small by design so it runs fast).
  - `DEFAULT_OBJECTIVE = "FaithfulnessMetric"` (the DeepEval class name the sweep optimizes by default).
  - `CHOSEN_CONFIG: dict | None = None` (module-level, recorded after a sweep so the retriever reads it).
  - `SweepResult` dataclass: `rows: list[dict]`, `best: dict | None`, `objective: str`.
  - `_grid_settings(grid) -> list[dict]`: expand the grid into the cartesian product of settings using
    `itertools.product`.
  - `sweep(grid=None, cases_for=None, model=None, objective=DEFAULT_OBJECTIVE, threshold=0.5,
    record=True) -> SweepResult`: for each setting, build cases via `cases_for(setting)` (or `[]`),
    call video 8 `rag.eval.run_eval(cases, model=model, threshold=threshold)`, record a row of the four
    mean metric scores; after the loop, `best = max(rows, key=lambda r: r["scores"].get(objective, 0.0))`
    and, when `record`, call `set_chosen_config(best)`.
  - `set_chosen_config(config)` / `get_chosen_config()`: write / read the module-level `CHOSEN_CONFIG`
    so the agent/retriever uses the tuned settings (config-driven, not hardcoded).
- Add `tests/unit/test_rag_tune.py` that mocks `medassist.rag.eval.run_eval` to deterministic scores
  (`patch("medassist.rag.eval.run_eval", ...)`) and asserts the sweep scores every grid setting and
  picks the highest-scoring config by the objective, and that the chosen config is recorded.
  `after/app/` remains a FULL runnable copy of the whole package.

This delta exactly realizes Beat 4 of the concepts: Beat 3 of each concept writes a piece of the sweep
in isolation (a grid expansion, a single scored setting, a max-by-objective), and Beat 4 assembles
them into `rag/tune.py` `sweep` that calls the prior `rag/eval.py` `run_eval` by exact name and records
the result with `set_chosen_config`. It references video 8 `run_eval` / `EvalReport.mean` and the
`retrieve` knobs (`chunk_chars`, `overlap`, `top_k`) by exact name.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Three slide groups, one per
concept, problem-first and diagram-first.

Group 1 - We can measure it, but we still guess it:
- Slide 1: "Your RAG settings are a guess" - the hook. We added a scoreboard last video; this video
  asks who picked the chunk size, the overlap, the top_k, the embedder. The honest answer is: someone
  typed them once.
- Slide 2: The problem felt - there is a real best setting for the medical corpus, and a guessed config
  almost certainly is not it. We are leaving retrieval quality on the table and we have a scoreboard
  sitting unused. We can score, but we never let the numbers choose.
- Slide 3: The concept + diagram - tuning is letting the metrics pick. Define a small grid of configs,
  score each with the video 8 metrics, keep the winner, record it so the agent ships it. Presents
  `guess-vs-tune.mmd`.
- Slide 4: Bridge into the build - we will expand a grid, score one setting, then loop the grid and
  take the max.

Group 2 - The knobs and what each one trades off:
- Slide 5: "Four dials that move quality" - the hook. chunk_chars, overlap, top_k, embed_model are the
  knobs that actually change what passages reach the generator.
- Slide 6: The problem felt - turning a knob blindly can make things worse. Bigger chunks blur
  precision; tiny chunks drop the key sentence below top-k; a big top_k floods the generator with noise
  it can hallucinate over. Each knob has a real tradeoff and they interact.
- Slide 7: The concept + diagram - map each knob to the metric it most moves: chunk_chars and top_k to
  precision and relevancy, embed_model to recall, all of them feeding faithfulness through the context
  handed to the generator. Presents `knob-tradeoffs.mmd`.
- Slide 8: Bridge into the build - because the knobs interact, we do not tune one at a time; we score
  whole combinations and let the metric rank them.

Group 3 - The sweep: a scored cartesian product with an argmax:
- Slide 9: "A sweep is simpler than it sounds" - the hook. It is a nested loop, a score per setting,
  and the maximum at the end. DeepEval documents exactly this for picking hyperparameters.
- Slide 10: The problem felt - doing this by hand is error-prone and unrepeatable: you forget a
  combination, you compare apples to oranges, you cannot rerun it later. We want one function that
  takes a grid and returns the winner.
- Slide 11: The concept + diagram - `_grid_settings` expands the grid; the loop rebuilds cases per
  setting with `cases_for`, scores them with `run_eval`, collects rows; `max(rows, key=objective)`
  picks the best and `set_chosen_config` records it. Presents `sweep-loop.mmd`.
- Slide 12: Bridge into the build - we wrap all of that into `rag/tune.py` `sweep(grid)`, gate it with
  a deterministic offline test, and record `CHOSEN_CONFIG` so the agent uses the tuned RAG. Mention the
  caution: a small golden set can be overfit, so keep tuning honest with diverse questions.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_9/before/notebooks/deepeval_tune.ipynb`
- **After notebook (solved)**:    `module_3/video_9/after/notebooks/deepeval_tune.ipynb`
- **Before app (full copy)**:     `module_3/video_9/before/app/`  (== video 8 after/app)
- **After app (full copy)**:      `module_3/video_9/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_9/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (deepeval + eval helpers, key, judge, sample setting) | 4 min | Code (runnable) |
| Section 1: Concept A - We measure but we guess (problem + diagram + 2 live-fill cells) | 9 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - The knobs and their tradeoffs (problem + diagram + 2 live-fill cells) | 10 min | Problem + Diagram + 2 `# None` |
| Section 3: Concept C - The sweep loop + the full run (problem + diagram + 2 live-fill cells) | 9 min | Problem + Diagram + 2 `# None` |
| Section 4: App build (after/app delta: rag/tune.py sweep + CHOSEN_CONFIG) + wrap-up | 6 min | Live app code + bridge |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `deepeval_tune.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before and
after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills each
`# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is preceded
by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Tune RAG Hyperparameters with DeepEval 🎛️

Last video we gave MedAssist a scoreboard: DeepEval turns the RAG into four numbers per question
(Faithfulness, Answer Relevancy, Contextual Precision, Contextual Recall) via `run_eval`. But the RAG
itself is still SET by guess. The chunk size, the overlap, how many passages we pull, and the embedding
model are numbers someone typed once. There is a real best setting for the medical corpus, and we are
leaving quality on the table by never letting the metrics choose. In this notebook we TUNE: we define a
small grid of the knobs that move quality, score every setting with the video 8 metrics, keep the
configuration the metrics favor, and record it so the agent ships the tuned RAG.

What we cover:
1. We measure but we guess: why a guessed config is almost certainly not the best one, and how scoring
   one candidate setting turns "I think this is fine" into a number we can compare.
2. The knobs and their tradeoffs: chunk_chars, overlap, top_k, and embed_model each move a different
   metric, and they interact, so we tune whole combinations, not one knob at a time.
3. The sweep: expand a grid into the cartesian product of settings, score each with `run_eval`, take
   the max by the objective metric, and record the winner in CHOSEN_CONFIG.

Learning objective: turn the video 8 scoreboard into a metric-guided tuning sweep, understand what each
knob trades off, and record the chosen RAG config so the agent uses it (config-driven, not hardcoded).
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We reuse the DeepEval scoring layer from last video. We install DeepEval, import the test-case type and
the eval helpers, and load the OpenAI key with getpass so it never shows in the notebook. The metrics
are LLM-as-judge, so they need a judge model; we point them at the same `gpt-4o-mini` the app uses,
passed via `model=`. We also expand a tiny grid by hand so the sweep idea has something concrete to
sit on before we automate it.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q deepeval==4.0.7
```

## Cell 3 - Code: Imports + key + judge + sample (RUNNABLE in before and after)

```python
import os
import itertools
from getpass import getpass
from dataclasses import dataclass, field
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

# DeepEval metrics are LLM-as-judge; this is the judge model passed via model=.
JUDGE_MODEL = "gpt-4o-mini"

# The grid of knobs we will sweep: the settings that change what passages reach the generator.
GRID = {
    "chunk_chars": [400, 800],
    "overlap": [0, 100],
    "top_k": [3, 5],
    "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"],
}
print("knobs:", list(GRID.keys()))
```

## Cell 4 - Code: A tiny scored stand-in so the demos are runnable (RUNNABLE in before and after)

```markdown
To keep this notebook on TUNING (not on rebuilding the corpus), we hand-write a tiny `score_setting`
that stands in for the real `run_eval`: it returns a faithfulness mean that depends on the setting, so
one config clearly wins. In the app this is the real video 8 `run_eval` over cases rebuilt under each
setting; here it lets the sweep loop run instantly and deterministically.
```

```python
def score_setting(setting):
    """Stand-in for run_eval: a deterministic faithfulness mean that rises with chunk size and top_k=5."""
    return 0.5 + 0.0001 * setting["chunk_chars"] + (0.1 if setting["top_k"] == 5 else 0.0)

example = {"chunk_chars": 800, "overlap": 0, "top_k": 5, "embed_model": GRID["embed_model"][0]}
print("example setting:", example, "-> faithfulness", round(score_setting(example), 3))
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (we measure but we still guess)

```markdown
## Section 1 - We measure it, but we still guess it

Last video we earned the right to say "this RAG scores 0.7 on faithfulness". Good. So here is the
uncomfortable question: who chose the chunk size of 800, the overlap of 100, the top_k of 5? Nobody
ran an experiment. Someone typed sensible-looking numbers and moved on. With a scoreboard sitting right
there, we are still picking the configuration by gut, which means we almost certainly are not running
the best RAG we could. Let us look at two candidate settings and notice that, by eye, we have no idea
which is better.

<!-- on camera: this is the felt pain. Show two plausible configs and ask the audience which is better. They cannot tell, and neither can we, until we score them. Let that gap land before scoring. -->
```

## Cell 6 - Code: Concept A Beat 1 - two configs, no way to choose (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (it is not a teaching `# None`). It
prints two plausible configs side by side to make the point that the eye cannot rank them.

```python
config_a = {"chunk_chars": 400, "overlap": 0, "top_k": 3, "embed_model": GRID["embed_model"][0]}
config_b = {"chunk_chars": 800, "overlap": 100, "top_k": 5, "embed_model": GRID["embed_model"][0]}
print("Config A:", config_a)
print("Config B:", config_b)
print("\nWhich one retrieves better for the medical corpus? By eye, you cannot tell. We need a score.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (set by guess vs set by metric)

```markdown
The fix is the same move we made for quality: stop trusting the typed-in number and let the metric
choose. We score each candidate config with the video 8 `run_eval`, compare the numbers, keep the
winner, and record it so the agent uses it. That is the whole idea of tuning: the scoreboard, not the
author, picks the configuration.

<!-- DIAGRAM: set-by-guess (one typed config, shrug) vs set-by-metric (grid of configs scored by run_eval, max picked into CHOSEN_CONFIG). -->

[View diagram](video_9/diagrams/guess-vs-tune.mmd)
```

- Diagram slug: `guess-vs-tune.mmd`
- Diagram path: `plans/module3/video_9/diagrams/guess-vs-tune.mmd`
- Description: a two-lane comparison. Top lane "set by guess": a single RAG config box (chunk_chars=800,
  overlap=100, top_k=5, embed_model) with a question-mark stamp labeled "someone typed this once",
  flowing to the agent and a shrug "maybe fine?" with a callout "no evidence it is the best". Bottom
  lane "set by metric": a small grid of candidate configs fans out, each runs through `run_eval` (the
  video 8 box) and emits a Faithfulness score, an arrow picks the max and writes it into a CHOSEN_CONFIG
  box that feeds the agent. Teaching point: tuning is choosing the config the scoreboard favors, not the
  one you happened to type.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us score ONE setting, in isolation, to see the mechanics. Take a single config dict, hand it to our
`score_setting` stand-in (the app uses the real `run_eval`), and read the faithfulness number back.
Then score the other config and compare. That single number is what makes one config rankable against
another, which is the atom the whole sweep is built from.

<!-- on camera: fill this live. Score config_a, then config_b, print both faithfulness numbers, and say out loud which wins. This is one rung of the loop we automate next. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
score_a = score_setting(config_a)
score_b = score_setting(config_b)
print(f"Config A faithfulness: {score_a:.3f}")
print(f"Config B faithfulness: {score_b:.3f}")
print("winner by faithfulness:", "B" if score_b > score_a else "A")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (the scored row lives in rag/tune.py)

```markdown
Now we put this in MedAssist. We do not score by hand; we add `rag/tune.py` that, for one setting,
calls the prior `rag/eval.py` `run_eval` and records a ROW of the four mean metric scores. The row is
`{"setting": setting, "scores": {metric_name: mean, ...}}`. This is the unit the sweep will produce one
of per setting. Here we seed it with a single setting so the shape is concrete.

<!-- on camera: this is the start of the after/app rag/tune.py. For one setting, call run_eval (stubbed here), read EvalReport.mean for each metric, build the row dict. Stress that run_eval is the video 8 function, unchanged. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this seeds the after/app rag/tune.py scored row):

```python
# In the app these come from rag.eval; here run_eval is stubbed so the cell runs offline.
def run_eval(cases, model, threshold=0.5):
    @dataclass
    class _Report:
        rows: list = field(default_factory=list)
        def mean(self, name):
            return score_setting(cases[0]) if name == "FaithfulnessMetric" else 0.7
    return _Report()

def score_row(setting, model=JUDGE_MODEL, threshold=0.5):
    report = run_eval([setting], model=model, threshold=threshold)
    metrics = ("FaithfulnessMetric", "AnswerRelevancyMetric",
               "ContextualPrecisionMetric", "ContextualRecallMetric")
    return {"setting": setting, "scores": {m: report.mean(m) for m in metrics}}

print(score_row(config_b))
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (turning a knob blindly can hurt)

```markdown
## Section 2 - The knobs and what each one trades off

Before we sweep everything, understand WHY each knob matters, because turning one blindly can make the
RAG worse. Make chunks bigger and each one carries more context, but it also blurs precision and slows
the answer. Make them smaller and they are sharp, but the one sentence you needed can fall outside the
top-k. Raise top_k and recall goes up, but you also feed the generator more noise it can hallucinate
over. The knobs trade off against each other, so we cannot just crank them all up.

<!-- on camera: frame the tradeoffs concretely. Bigger-is-not-always-better. Walk one knob each way and name what improves and what degrades. This is why we score combinations, not single knobs. -->
```

## Cell 13 - Code: Concept B Beat 1 - the same passage chunked two ways (RUNNABLE, not # None)

This is the felt-pain framing cell, fully runnable in BOTH before and after (not a teaching `# None`).
It chunks the same text at two sizes to show small-vs-large concretely.

```python
passage = ("The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute. "
           "Tachycardia is a resting heart rate above 100 bpm. Bradycardia is below 60 bpm.")
def chunk(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]
print("small chunks (size 60):", len(chunk(passage, 60)), "->", chunk(passage, 60)[:2])
print("large chunks (size 200):", len(chunk(passage, 200)), "->", chunk(passage, 200))
print("\nSmall = sharp but more pieces to rank; large = fewer pieces but blurrier. Each has a cost.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (knob -> metric tradeoffs)

```markdown
Here is the map. chunk_chars: small is granular but the key sentence may miss the top-k; large carries
full context but blurs precision and slows the answer. overlap: more overlap keeps a fact that straddles
a chunk boundary, at the cost of near-duplicate chunks. top_k: more passages raise recall but add noise
that hurts faithfulness. embed_model: a stronger embedder surfaces the right passage, which is exactly
contextual recall. So each knob most moves a particular metric, and all of them feed faithfulness
through the context the generator sees.

<!-- DIAGRAM: four knob dials (chunk_chars, overlap, top_k, embed_model) each with a tradeoff arrow and the metric it most moves. -->

[View diagram](video_9/diagrams/knob-tradeoffs.mmd)
```

- Diagram slug: `knob-tradeoffs.mmd`
- Diagram path: `plans/module3/video_9/diagrams/knob-tradeoffs.mmd`
- Description: four knob dials, each with a tradeoff arrow and the metric it most moves. chunk_chars:
  small gives sharp granular chunks but the key sentence may miss the top-k (precision up, recall risk);
  large gives full context but blurry and slower (recall up, precision down). overlap: more overlap
  keeps facts that straddle a boundary, at the cost of duplicate near-identical chunks. top_k: more
  passages raise recall but add noise the generator can hallucinate over (recall up, faithfulness risk).
  embed_model: a stronger embedder surfaces the right passage (contextual recall). A caption maps knob
  to metric: chunk_chars / top_k drive precision and relevancy, embed_model drives recall, and all of
  them feed faithfulness through the context they hand the generator.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
The knobs interact, so we cannot enumerate combinations in our heads. Let us expand the grid into the
full list of concrete settings, in isolation, with `itertools.product`. Each setting is one dict with a
value chosen for every knob. Count them and look at a couple: this is the exact set of candidates the
sweep will score.

<!-- on camera: fill this live. Take GRID, build the cartesian product with itertools.product over the values, zip back to the keys into dicts. Print the count and the first two settings. This is _grid_settings. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the standalone form of _grid_settings):

```python
def grid_settings(grid):
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]

settings = grid_settings(GRID)
print("total settings:", len(settings))  # 2 * 2 * 2 * 1 = 8
for s in settings[:2]:
    print(s)
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (_grid_settings in rag/tune.py)

```markdown
Now we make this an app function. In `rag/tune.py` we add `_grid_settings(grid)` that expands any grid
dict into its cartesian product of settings, plus `DEFAULT_GRID`, the small default grid MedAssist
sweeps. Small by design: every extra value multiplies the number of judge calls, and judge calls cost
money and time. This is the second piece of the app delta.

<!-- on camera: this is the after/app rag/tune.py _grid_settings + DEFAULT_GRID. Same expansion as the isolated demo, just named and given a default grid. Re-run it on DEFAULT_GRID and confirm the count. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this mirrors the after/app rag/tune.py _grid_settings + DEFAULT_GRID):

```python
DEFAULT_GRID = {
    "chunk_chars": [400, 800],
    "overlap": [0, 100],
    "top_k": [3, 5],
    "embed_model": ["sentence-transformers/all-MiniLM-L6-v2"],
}

def _grid_settings(grid):
    """Expand a grid dict into the list of concrete settings (cartesian product)."""
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]

print("DEFAULT_GRID expands to", len(_grid_settings(DEFAULT_GRID)), "settings")
```

## Cell 19 - Markdown: Concept C Beat 1 - The problem (by-hand sweeping is error-prone)

```markdown
## Section 3 - The sweep: score every setting, pick the winner

We have the pieces: a list of settings, and a score per setting. Doing the sweep by hand is where it
goes wrong, though. You forget a combination, you score two settings with different cases and compare
apples to oranges, or you cannot rerun it later to prove the choice. We want ONE function: hand it a
grid, it scores every setting consistently and returns the winner plus the full table, so the choice is
repeatable and auditable.

<!-- on camera: name the failure mode of manual tuning (forgotten combos, inconsistent comparison, not repeatable). Promise one function that does it all and records the winner. -->
```

## Cell 20 - Code: Concept C Beat 1 - the by-hand attempt that does not scale (RUNNABLE, not # None)

This is the felt-pain framing cell, fully runnable in BOTH before and after (not a teaching `# None`).
It scores a couple of settings by hand to show that doing this manually for eight-plus settings is
tedious and easy to get wrong.

```python
# Doing it by hand: works for two, painful and error-prone for the whole grid.
manual = {}
for s in [config_a, config_b]:
    manual[str(s)] = round(score_setting(s), 3)
print(manual)
print("\nNow imagine typing this for all 8 settings, keeping the cases identical, every time. We want a function.")
```

## Cell 21 - Markdown: Concept C Beat 2 - Diagram (the sweep loop)

```markdown
Here is the whole sweep as a pipeline. The grid enters `_grid_settings` and becomes the list of
settings. A loop walks them: each setting rebuilds its eval cases via `cases_for(setting)` (chunking and
top_k change the retrieved context, so the cases must reflect the setting), scores them with the video 8
`run_eval`, and appends a row of mean scores. After the loop, `max(rows, key=objective)` picks the best
setting, and `set_chosen_config` records it. A sweep is just a scored cartesian product with an argmax
at the end.

<!-- DIAGRAM: grid -> _grid_settings -> loop(cases_for -> run_eval -> row) -> max by objective -> set_chosen_config(CHOSEN_CONFIG). -->

[View diagram](video_9/diagrams/sweep-loop.mmd)
```

- Diagram slug: `sweep-loop.mmd`
- Diagram path: `plans/module3/video_9/diagrams/sweep-loop.mmd`
- Description: the sweep as a pipeline. A grid dict (chunk_chars, overlap, top_k, embed_model) enters
  `_grid_settings`, which expands it into the cartesian product of concrete settings (a stack of setting
  cards). A loop iterates the cards: each setting goes to `cases_for(setting)` to rebuild the eval cases
  under that config, then into `run_eval` (the video 8 metrics) which returns a SweepResult row of mean
  scores. After the loop, `max(rows, key=objective)` picks the winning setting, which `set_chosen_config`
  records into CHOSEN_CONFIG. Teaching point: a sweep is just a scored cartesian product with an argmax
  at the end.

## Cell 22 - Markdown: Concept C Beat 3 - isolated demo lead-in

```markdown
Let us write the sweep core in isolation: loop the settings, score each into a row, then take the max
by the objective metric. We use the `score_row` shape from Section 1 and pick the winner with
`max(rows, key=lambda r: r["scores"][objective])`. Run it over the full grid and watch it surface the
biggest-chunk, top_k=5 setting our stand-in favors. This IS the sweep, shown standalone before it goes
in the app.

<!-- on camera: fill this live. Loop grid_settings, build a row per setting with score_row, append, then max by the objective score. Print every row and the winner. -->
```

## Cell 23 - Code: Concept C Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def sweep_demo(grid, objective="FaithfulnessMetric"):
    rows = [score_row(s) for s in grid_settings(grid)]
    best = max(rows, key=lambda r: r["scores"].get(objective, 0.0))["setting"]
    return rows, best

rows, best = sweep_demo(GRID)
for r in rows:
    print(f"{r['setting']['chunk_chars']:>4} chars, top_k={r['setting']['top_k']}  "
          f"faithfulness={r['scores']['FaithfulnessMetric']:.3f}")
print("\nbest:", best)
```

## Cell 24 - Markdown: Concept C Beat 4 - app build lead-in (sweep + SweepResult + CHOSEN_CONFIG)

```markdown
Now the finished app delta. In `rag/tune.py` we wrap that loop as `sweep(grid, cases_for, model,
objective, threshold, record)` returning a `SweepResult` whose `.rows` hold every scored setting and
whose `.best` is the winner by the objective. Inside, it calls the prior `rag/eval.py` `run_eval` per
setting and reads `EvalReport.mean` for each metric. When `record` is true it calls
`set_chosen_config(best)`, writing `CHOSEN_CONFIG` so the agent/retriever uses the tuned settings,
config-driven, not hardcoded. On camera the sweep runs with the real `gpt-4o-mini` judge; the offline
`tests/unit/test_rag_tune.py` mocks `run_eval` to deterministic scores so CI makes no live call and the
chosen config is predictable.

<!-- on camera: this is the finished after/app rag/tune.py sweep + SweepResult + set_chosen_config. Run it on DEFAULT_GRID, read the rows and .best, then show get_chosen_config returns the recorded winner. Mention the test mocks run_eval. -->
```

## Cell 25 - Code: Concept C Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this mirrors the finished after/app rag/tune.py sweep + record):

```python
DEFAULT_OBJECTIVE = "FaithfulnessMetric"
CHOSEN_CONFIG = None

@dataclass
class SweepResult:
    rows: list = field(default_factory=list)
    best: dict = None
    objective: str = DEFAULT_OBJECTIVE

def set_chosen_config(config):
    global CHOSEN_CONFIG
    CHOSEN_CONFIG = config

def get_chosen_config():
    return CHOSEN_CONFIG

def sweep(grid=None, cases_for=None, model=None, objective=DEFAULT_OBJECTIVE,
          threshold=0.5, record=True):
    grid = grid or DEFAULT_GRID
    result = SweepResult(objective=objective)
    for setting in _grid_settings(grid):
        cases = cases_for(setting) if cases_for is not None else [setting]
        report = run_eval(cases, model=model, threshold=threshold)
        result.rows.append({"setting": setting, "scores": {
            m: report.mean(m) for m in ("FaithfulnessMetric", "AnswerRelevancyMetric",
                                        "ContextualPrecisionMetric", "ContextualRecallMetric")
        }})
    if result.rows:
        result.best = max(result.rows, key=lambda r: r["scores"].get(objective, 0.0))["setting"]
        if record:
            set_chosen_config(result.best)
    return result

result = sweep(DEFAULT_GRID, cases_for=lambda s: [s], model=JUDGE_MODEL)
print("best config:", result.best)
print("recorded   :", get_chosen_config())
```

## Cell 26 - Markdown: Wrap-up and bridge to the Bedrock epilogue

```markdown
## Wrap-up

MedAssist's RAG is now TUNED, not guessed. We added `rag/tune.py` with `DEFAULT_GRID`, `_grid_settings`,
`SweepResult`, `sweep`, and `set_chosen_config` / `get_chosen_config` / `CHOSEN_CONFIG`, plus a
deterministic `tests/unit/test_rag_tune.py`. The sweep scores every setting with the video 8 `run_eval`
and the metrics, not us, choose the configuration the agent ships.

A few things worth keeping in mind:
- A sweep is a scored cartesian product with an argmax. The only real work is rebuilding the eval cases
  per setting (chunking and top_k change the retrieved context) and scoring them consistently. Keep the
  grid small: every extra value multiplies judge calls, which cost money and time.
- The knobs trade off and interact. Bigger chunks add context but blur precision and slow answers; tiny
  chunks drop the key sentence below top-k; a big top_k raises recall but feeds noise that hurts
  faithfulness; a stronger embedder lifts recall. That is why we score whole combinations.
- Choose an objective you can defend. We optimize FaithfulnessMetric by default because for an
  informational-not-diagnostic medical bot a hallucinated claim is the worst failure, but you can
  optimize any metric or a weighted blend.
- Beware overfitting the golden set. A handful of questions can be gamed by a config that happens to
  suit them. Tune on a diverse, representative set and re-check after you ship, because the question
  you did not write is the one that exposes a bad config in production.
- Record the chosen config, do not hardcode it. CHOSEN_CONFIG is read by the retriever so the tuned
  settings flow through without editing code, which is exactly what lets the next setup swap the
  retriever underneath.

Next video (the Module 3 Bedrock epilogue): we move retrieval into a managed Bedrock Knowledge Base over
S3, the HIPAA-aligned path. The same discipline carries over: score, sweep, choose, and let
CHOSEN_CONFIG feed whichever retriever, local FAISS or a managed KB, MedAssist runs behind the same
Gradio window.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (turn the video 8 scoreboard into a metric-guided tuning sweep; understand the knob tradeoffs; record the chosen config)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`rag/tune.py` with `DEFAULT_GRID`, `DEFAULT_OBJECTIVE`, `CHOSEN_CONFIG`, `SweepResult`, `_grid_settings`, `sweep`, `set_chosen_config`, `get_chosen_config`; `tests/unit/test_rag_tune.py`; built on the prior `rag/eval.py` `run_eval` / `EvalReport.mean`)
- [ ] Colab setup: install deepeval==4.0.7 + imports + key/getpass + judge model + grid + scored stand-in, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18, Concept C cells 19-25
- [ ] Every concept has a diagram placeholder (`guess-vs-tune.mmd`, `knob-tradeoffs.mmd`, `sweep-loop.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18, 23, 25); felt-pain demos (cells 6, 13, 20) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (score one setting / expand a grid / sweep core, standalone); Beat 4 advances MedAssist (builds out `rag/tune.py`)
- [ ] Beat 4 references the prior app artifact by exact name (`rag/eval.py` `run_eval` / `EvalReport.mean` are called per setting; the `retrieve` knobs `chunk_chars` / `overlap` / `top_k` are the swept grid)
- [ ] app_artifact_in / app_artifact_out stated (in = video 8 measured RAG with `run_eval` + `EvalReport`; out = `rag/tune.py` sweep + `CHOSEN_CONFIG` + `tests/unit/test_rag_tune.py`)
- [ ] Slides outline present (three groups: we measure but we guess, the knobs and their tradeoffs, the sweep loop)
- [ ] Dataset: the same tiny fixture medical question set from video 8, rebuilt per setting via `cases_for`; real corpus referenced from assets/medical_textbooks/, never copied
- [ ] All library versions pinned to web-verified current stable (deepeval 4.0.7, current on PyPI June 2026; sweep is plain Python via itertools.product)
- [ ] Recording timing reasonable for one video (~38 min, within 20-40)
- [ ] Bridges to next video in wrap-up (Module 3 Bedrock epilogue: managed Knowledge Base; same score-sweep-choose discipline; CHOSEN_CONFIG feeds any retriever)
- [ ] before/app == video 8 after/app, byte-for-byte (the RAG agent plus the `rag/eval.py` DeepEval scoring layer and `tests/eval/`)
- [ ] after/app is a FULL runnable copy adding `rag/tune.py` + `tests/unit/test_rag_tune.py` (no change to retrieval, agent, or metrics)
- [ ] AUTOMATED TEST video: done-criteria are MEASURED (sweep scores every setting, picks the best by objective), not a manual Gradio check; `run_eval` mocked to deterministic scores offline, real gpt-4o-mini judge on camera
- [ ] Stack alignment: OpenAI gpt-4o-mini as judge via DeepEval model=; no Bedrock/SageMaker on the main path
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://deepeval.com/guides/guides-optimizing-hyperparameters - DeepEval defines hyperparameters as independent variables affecting actual_output, listing top-K (number of retrieved nodes in retrieval_context), chunk size (size of retrieved nodes), and reranking model among the RAG knobs to iterate on. Grounds the four-knob grid (chunk_chars, overlap, top_k, embed_model) this video sweeps.
2. https://deepeval.com/guides/guides-optimizing-hyperparameters - The documented method to find the best hyperparameter combination is: choose one or more eval metrics, then execute evaluations in a nested for-loop, generating actual_outputs at evaluation time based on the current hyperparameter combination. This is exactly the sweep pattern: expand combinations, rebuild cases per setting (cases_for), score with run_eval, take the best. Confirms the algorithm in rag/tune.py sweep.
3. https://www.llamaindex.ai/blog/evaluating-the-ideal-chunk-size-for-a-rag-system-using-llamaindex-6207e5d3fec5 - A small chunk_size (128) yields granular chunks but risks vital information missing the top retrieved chunks when similarity_top_k is restrictive; a larger chunk size (512) is likelier to encompass needed information in the top chunks; bigger chunks also increase response generation time. Grounds the chunk_chars and top_k tradeoffs in the knob-tradeoffs diagram and Concept B.
4. https://pypi.org/project/deepeval/ - deepeval is the open-source LLM evaluation framework; version 4.0.7 is a current published release installable via pip. Confirms the deepeval==4.0.7 pin in the Module 3 app requirements reused this video.
5. https://www.elastic.co/search-labs/blog/rag-retrieval-evaluation-deepeval - DeepEval's RAG retrieval metrics (contextual precision, recall, relevancy) are used to optimize a RAG retriever; tuning retrieval is metric-guided, scoring candidate retrievers and keeping the best. Grounds the metric-guided framing that the sweep optimizes a chosen objective metric.
6. https://vadim.blog/deepeval-synthetic-evaluation-rag-testing - A RAG can pass all hand-written test questions and still fail on the unseen production question; a small fixed test set is not enough on its own. Grounds the take-home caution against overfitting the golden set when tuning, and the advice to keep a diverse, representative eval set.


