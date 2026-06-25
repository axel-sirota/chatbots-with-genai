# Module 5 Video 3: Prepare the Summarization Data - Build Plan

> Title (recording): "Prepare the Summarization Data"
> Slug: summarization-data
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Module 4, MedAssist is ONE integrated agent with an OPTIONAL `specialists=` slot left
empty on purpose. Module 5 fills that slot with two small fine-tuned helpers, a summarizer and a
classifier, and then teaches the agent to delegate the right narrow job to the right one. Video 1 was
the slides-only concept opener (fine-tuning, PEFT/LoRA, the two shapes). Video 2 made the pain
concrete: it added `medassist/specialists/__init__.py` and `medassist/specialists/baseline.py`
`generalist_baseline(tasks, labels)`, which runs the integrated agent's GENERAL model on the two
narrow jobs (summarize a passage, classify a question) through the inherited
`medassist/llm/client.py` `chat()` and records latency and output. The generalist works, but it is
slow and inconsistent on these narrow, repeated jobs. That is the felt problem the whole module closes.

This video is the first BUILD step toward the first specialist, a FLAN-T5 summarizer. Before we can
train anything (video 4), we need DATA in the exact shape the trainer expects. A FLAN-T5 summarizer is
a sequence-to-sequence model, so its training data is input/target pairs: a medical passage (the
input) and its short summary (the target). This video adds `medassist/specialists/data_summ.py`
`load_summ_data(...)`, which loads such pairs and tokenizes them into `input_ids`, `attention_mask`,
and `labels`, exactly what the Seq2SeqTrainer reads. The teaching beat is the seq2seq-specific
tokenization asymmetry: the source side gets the T5 task prefix `"summarize: "`, and the target side
is tokenized through the tokenizer's `text_target=` path so the decoder labels are produced correctly,
NOT through the normal input call.

The key insight the learner leaves with: a fine-tune is only as good as its data, and for a seq2seq
model the "format" is not just clean text, it is the tokenized input/target shape the trainer reads.
Inputs and targets are tokenized DIFFERENTLY (the target goes through `text_target=`), and the loss
later ignores padded label positions via the -100 sentinel. Get the shape right here and training in
the next video is straightforward; get it wrong and the trainer fails or learns nothing.

**Coordination with Video 2 (generalist-wrong-tool)**: Video 2 hands forward
`medassist/specialists/__init__.py` and `medassist/specialists/baseline.py` `generalist_baseline(...)`
(plus its `TaskResult` dataclass), the generalist baseline we measured. Module 5's app dir began as a
byte-for-byte copy of the finished Module 4 app and has only grown the `specialists/` package, so
`before/app` of THIS video equals Video 2 `after/app` byte-for-byte. `app_artifact_in` of this video
equals `app_artifact_out` of Video 2: `medassist.specialists.baseline.generalist_baseline` (and the
`medassist.specialists` package), plus the inherited Module 2-4 spine
(`medassist.llm.client.chat`, `agent/medassist.py` `build_medassist` with its optional specialist
slots, `config`). This video does NOT touch the agent or the UI; it adds a SIBLING data module under
`specialists/`.

**Coordination with Video 4 (finetune-summarizer)**: This video hands forward
`medassist/specialists/data_summ.py` `load_summ_data(tokenizer=None, pairs=None,
max_input_length=256, max_target_length=64)` and the module constant `SUMM_PREFIX = "summarize: "`.
Video 4 consumes `load_summ_data(tokenizer=tok)` directly: it loads the FLAN-T5 tokenizer, calls
`load_summ_data` to get the tokenized dataset, wraps the base model with a SEQ_2_SEQ_LM LoRA config,
and passes the dataset plus `DataCollatorForSeq2Seq(tokenizer, model, label_pad_token_id=-100)` to a
`Seq2SeqTrainer`. The `labels` column this video produces is exactly what that collator pads with
-100. So this video's `app_artifact_out` is video 4's `app_artifact_in`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). No model call and no
  training run this video; we only load and tokenize data, so the notebook runs offline once the
  FLAN-T5 tokenizer is cached.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist (from Module 2 on), but this
  video makes NO LLM call. The work here is HF `datasets` + a FLAN-T5 tokenizer, not a chat call.
- **Library choices** (web-verified, June 2026): Hugging Face `datasets` (`Dataset.from_list`,
  `.map(preprocess, batched=True, remove_columns=...)`), `transformers` (`AutoTokenizer`, the
  `text_target=` tokenization path), and `sentencepiece` (the FLAN-T5 / T5 tokenizer requires it).
  No `peft` or `torch` training code this video (that is video 4). The `text_target=` keyword is the
  current replacement for the deprecated `tokenizer.as_target_tokenizer()` context manager.
- **Dataset / source choices**: in production, a medical summarization set, MeQSum (1000
  consumer-health-question -> summary pairs, on the Hugging Face Hub as `sumedh/MeQSum` or
  `albertvillanova/meqsum`) or a PubMed subset, loaded via `datasets.load_dataset(...)`. In the unit
  layer and the notebook we use a TINY offline fixture of medical passage -> short summary pairs (the
  built `_FIXTURE_PAIRS`), so the lesson is fast and offline; the tokenized shape is identical either
  way, which is all the trainer cares about. Large corpora are never copied into the app; they are
  referenced from repo-root `assets/` or loaded from the HF Hub.
- **App artifact**: carried IN = `medassist.specialists.baseline.generalist_baseline` (and the
  `medassist.specialists` package). Produced OUT = `medassist.specialists.data_summ.load_summ_data`
  and the module constant `medassist.specialists.data_summ.SUMM_PREFIX`.
- **Diagram index** (one concept, one diagram):
  - Diagram slug: `summ-data-pipeline.mmd`
  - Diagram path: `plans/module5/video_3/diagrams/summ-data-pipeline.mmd`
  - Description: a left-to-right data pipeline for seq2seq summarization data. START: a box "raw
    medical pairs" holding two example rows, each a {text: long medical passage, summary: short
    summary} (e.g. "54yo man, crushing substernal chest pain radiating to left arm, dyspnea,
    diaphoresis ..." -> "Man with chest pain radiating to the left arm, dyspnea, and sweating.").
    Show two source options feeding this box: a SOLID arrow from "MeQSum / PubMed via
    datasets.load_dataset(...)" (production) and a DASHED arrow from "tiny offline fixture"
    (notebook / unit layer), both producing the SAME {text, summary} shape. NEXT: a "preprocess(batch)"
    box that SPLITS into two parallel tokenization lanes drawn DIFFERENTLY: (1) INPUT lane ->
    "tokenizer(SUMM_PREFIX + text)" -> produces input_ids + attention_mask (note the prefix
    "summarize: " prepended); (2) TARGET lane -> "tokenizer(text_target=summary)" -> produces label
    ids, with a callout "targets go through text_target=, NOT the normal call". MERGE: a "tokenized
    row" box with three fields input_ids, attention_mask, labels, and a note "raw text/summary columns
    dropped (remove_columns)". END: an arrow into a faded box "Seq2SeqTrainer (video 4)" with a small
    note "collator pads labels with -100 so the loss ignores padding". Caption the punchline: same
    {text, summary} in, trainer-ready {input_ids, attention_mask, labels} out; the target side is
    tokenized differently from the input side. This is the primary teaching device of the video.

## App Delta

This video DOES change `app`. It adds ONE new file, `medassist/specialists/data_summ.py`, a SIBLING
of video 2's `baseline.py` inside the same `specialists/` package. It does NOT touch `baseline.py`,
`build_medassist`, `run_medassist`, `app.py` `respond`, RAG, routing, memory, guardrails, tracing,
budget, config, or the LiteLLM client. The Gradio UI keeps running unchanged. This matches DoD Video 3
rows V3.1 (`load_summ_data() -> Dataset` of input/target pairs via HF `datasets`, `load_dataset(...)`
then `.map(preprocess, batched=True)` producing tokenized `input_ids` + `text_target` labels for the
seq2seq trainer), V3.2 (a few formatted pairs are inspectable; the format matches what the trainer
expects), and V3.3 (a tiny-fixture test: the loader returns correctly-shaped input/target pairs).

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/specialists/__init__.py` (the specialists package, added in video 2; importing it has no
  side effects, heavy imports live inside functions).
- `medassist/specialists/baseline.py` -> `generalist_baseline(tasks, labels=None) -> dict` and the
  `TaskResult` dataclass: runs the general model on summarize + classify and records latency / output,
  reusing `medassist.llm.client.chat` by exact name. The felt-pain baseline the specialists must beat.
- The inherited Module 2-4 spine: `medassist/llm/client.py` `chat()`, `medassist/agent/medassist.py`
  `build_medassist(tools=None, specialists=None)` (with the OPTIONAL specialist slots this module
  fills later), `medassist/app.py` `respond()` driving the Gradio UI, the RAG / routing / memory /
  guardrails / tracing / budget modules, `config`.

What `after/app/` must add this video (one new file, `medassist/specialists/data_summ.py`, taken from
the built reference app):
- Module constant `SUMM_PREFIX = "summarize: "` (the T5 task prefix; FLAN-T5 is instruction-tuned, so
  the summarization task is cued in the input text).
- A tiny offline fixture `_FIXTURE_PAIRS`: a short list of {text, summary} medical passage -> summary
  pairs (chest pain, type 2 diabetes, pneumonia, hypertension), standing in for MeQSum / a PubMed set
  in the notebook and unit layer; real training swaps this for `datasets.load_dataset(...)` rows.
- NEW function `load_summ_data(tokenizer=None, pairs=None, max_input_length=256,
  max_target_length=64) -> datasets.Dataset`:
  - builds `Dataset.from_list([{"text": r["text"], "summary": r["summary"]} for r in rows])` where
    `rows = pairs if pairs is not None else _FIXTURE_PAIRS` (so production can pass rows mapped from
    `datasets.load_dataset(...)`, while the fixture keeps the unit layer offline).
  - if `tokenizer is None`, returns the raw {text, summary} dataset (so the pairs are INSPECTABLE,
    V3.2).
  - otherwise defines `preprocess(batch)` that tokenizes `[SUMM_PREFIX + t for t in batch["text"]]`
    (truncation, `max_input_length`) into `input_ids` + `attention_mask`, tokenizes the targets via
    `tokenizer(text_target=batch["summary"], max_length=max_target_length, truncation=True)` and sets
    `model_inputs["labels"] = labels["input_ids"]`, then returns `model_inputs`; and returns
    `dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)` (the raw text/summary
    columns are dropped so only the trainer shape remains, V3.1 / V3.3).
- Light test (no live call, no training): `tests/unit/test_specialists_data_summ.py` with
  `test_raw_pairs_are_inspectable` (V3.2: with no tokenizer the loader returns inspectable
  text/summary pairs, >= 4 rows, keys exactly {"text", "summary"}) and
  `test_tokenized_pairs_have_trainer_shape` (V3.1/V3.3: with the cached offline `google/flan-t5-small`
  tokenizer the rows carry `input_ids`, `attention_mask`, `labels`, the raw text/summary columns are
  dropped, and the id lists are non-empty). The test sets `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`
  so the tokenizer load is fully offline.

Beat 4 builds on the Video 2 artifact by EXACT name: `data_summ.py` is a SIBLING of `baseline.py`
inside the SAME `medassist/specialists/` package video 2 created, and it prepares the data for the
summarizer whose generalist alternative `baseline.generalist_baseline` measured. The new
`load_summ_data` is exactly what video 4's `train_summarizer` will call by name. Nothing is registered
on the agent yet; the empty `specialists=` slot on `build_medassist` stays empty until video 9.

- **app_artifact_in** = `medassist.specialists.baseline.generalist_baseline`, the
  `medassist.specialists` package, plus inherited `medassist.llm.client.chat`,
  `medassist.agent.medassist.build_medassist` (optional specialist slots), `config`.
- **app_artifact_out** = `medassist.specialists.data_summ.load_summ_data` and
  `medassist.specialists.data_summ.SUMM_PREFIX`.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 3 is
byte-for-byte equal to `after/app` of Video 2. `app_artifact_in` of Video 3 equals `app_artifact_out`
of Video 2 (`generalist_baseline` + the `specialists` package).

## Slides Outline

BEFORE-side concept deck (`module_5/video_3/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept (prepare and format the summarization data into trainer-ready
input/target pairs). Target ~6 slides.

- Slide 1: Title and hook - "Prepare the Summarization Data". Subtitle: a fine-tune is only as good
  as its data. Visual: a stack of (passage, summary) cards turning into a tokenized grid.
- Slide 2: Where we are on the journey - video 2 measured the generalist baseline and felt the pain.
  Now we start building the first specialist, a FLAN-T5 summarizer. Step zero is its data. Visual: the
  specialists package with `baseline.py` filled and `data_summ.py` lighting up next.
- Slide 3: The problem, felt - video 2 showed the generalist is slow and inconsistent summarizing
  passages. The fix is a fine-tuned summarizer, but a seq2seq model cannot learn from raw text. It
  needs input/target pairs tokenized in a specific shape, and the TARGET is tokenized DIFFERENTLY from
  the input. Get the data shape wrong and training in the next video fails or learns nothing. Visual:
  two clean strings with a red X over a "Seq2SeqTrainer" inbox.
- Slide 4: The concept and the data - input = a medical passage with the T5 task prefix "summarize: ";
  target = a short faithful summary. Source is a medical summarization set (MeQSum or a PubMed subset)
  via `datasets.load_dataset`; in the notebook we use a tiny offline fixture with the same shape.
  Present the pipeline diagram. `<!-- DIAGRAM: summ-data-pipeline -->` Visual: the two tokenization
  lanes (input vs text_target).
- Slide 5: The seq2seq gotcha - inputs go through `tokenizer(...)`, targets go through
  `tokenizer(text_target=...)`; the result is `input_ids` + `attention_mask` + `labels`. Later the
  collator pads labels with -100 so the loss ignores padding. That is what makes the dataset
  "trainer-ready" rather than just "clean text". Visual: a definition card naming the three columns.
- Slide 6: The bridge into the build - we add `medassist/specialists/data_summ.py` `load_summ_data(...)`
  (a sibling of video 2's `baseline.py`). Next video feeds this exact dataset to a FLAN-T5 + LoRA
  Seq2SeqTrainer. Visual: the new file as a sibling of `baseline.py`, with an arrow to "video 4: train".

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_3/before/notebooks/summarization_data.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_5/video_3/after/notebooks/summarization_data.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_5/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_3/after/app/`   (adds specialists/data_summ.py:
  SUMM_PREFIX + _FIXTURE_PAIRS + load_summ_data)
- **Before slides (HTML deck)**:  `module_5/video_3/before/slides/`  (the ~6-slide deck above)
- **Diagram 1**: `plans/module5/video_3/diagrams/summ-data-pipeline.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 6: hook, the data-shape pain, the pipeline diagram | 6 min | Slides + diagram |
| Section 0: Colab setup (install + imports + tokenizer + fixture) | 3 min | Code (runnable) |
| Section 1: The problem - clean strings are not trainer-ready data | 4 min | Problem markdown + naive demo (runnable) |
| Section 2: The data-pipeline diagram (input vs text_target lanes) | 4 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - tokenize one pair, input lane vs text_target lane | 8 min | Beat 3, live-fill `# None` |
| Section 4: App build - load_summ_data in specialists/data_summ.py | 9 min | Beat 4, live-fill `# None` |
| Section 5: Wrap-up, take-homes, bridge to Video 4 | 2 min | Markdown |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `summarization_data`. ONE concept this video (prepare and format the summarization data
into trainer-ready input/target pairs), taught with the full 4-beat arc. Setup cells (0-4) are fully
runnable in both before and after. Every teaching code cell is a bare `# None` in the before notebook
and the filled, runnable implementation in the after notebook; the after-fill reference for each
`# None` is given in an HTML comment so the builder fills it correctly and runnably.

## Cell 0 - Markdown: Title and Overview

```markdown
# 📋 MedAssist Module 5, Video 3: Prepare the Summarization Data

In the last video we measured the pain: MedAssist's general model is slow and inconsistent when it
summarizes long medical passages. The fix is a small fine-tuned summarizer, and our summarizer will be
a FLAN-T5 model. FLAN-T5 is sequence-to-sequence, so before we can train it (next video) we need DATA
in exactly the shape its trainer expects: input/target pairs, tokenized.

**Learning objectives**
- Feel why a clean list of (passage, summary) strings is NOT yet trainable data for a seq2seq model.
- Learn the seq2seq tokenization shape: the INPUT gets the T5 task prefix `"summarize: "`, and the
  TARGET is tokenized through the tokenizer's `text_target=` path, producing `input_ids`,
  `attention_mask`, and `labels`.
- Build `load_summ_data(...)` in `medassist/specialists/data_summ.py`, a sibling of the `baseline.py`
  we wrote in video 2, that loads medical (passage -> summary) pairs and returns a tokenized Hugging
  Face `Dataset` ready for the Seq2SeqTrainer.

The big idea: a fine-tune is only as good as its data, and for a seq2seq model "good data" means the
right tokenized shape, where the target side is tokenized DIFFERENTLY from the input side. Nothing the
bot does changes this video; we only build the data module the trainer will consume next video.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the Hugging Face data stack for this video: `datasets`
(to build and map the dataset), `transformers` (for the FLAN-T5 tokenizer), and `sentencepiece` (the
FLAN-T5 / T5 tokenizer requires it). We make NO model call and run NO training this video, so we do
not need the OpenAI key here; we only load and tokenize data, so the notebook runs offline once the
tokenizer is cached. These setup cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. The HF data stack for this video.
# sentencepiece is required by the FLAN-T5 / T5 tokenizer. web-validated current stable, June 2026.
!pip install -q datasets transformers sentencepiece
```

## Cell 3 - Code: Imports + tokenizer load (runnable setup)

```python
# Setup cell - fully runnable in before and after.
import os

# Quiet the tokenizers fork warning; keep the tokenizer load fast.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datasets import Dataset
from transformers import AutoTokenizer

# The summarizer base is a small FLAN-T5. We load ITS tokenizer so the data is tokenized exactly the
# way the model (next video) will read it. flan-t5-small keeps the download tiny for the notebook.
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
print("tokenizer ready:", tokenizer.__class__.__name__)
```

## Cell 4 - Code: A tiny medical summarization fixture (runnable setup)

```python
# Setup cell - fully runnable in before and after.
# A few medical (passage -> short summary) pairs standing in for MeQSum / a PubMed set. In production
# these rows come from datasets.load_dataset(...); the tiny fixture keeps the notebook fast and offline.
# The SHAPE is the point: each row is {"text": <passage>, "summary": <short summary>}.
FIXTURE_PAIRS = [
    {"text": ("The patient is a 54 year old man presenting with crushing substernal chest pain "
              "radiating to the left arm, shortness of breath, and diaphoresis for the past hour."),
     "summary": "Man with chest pain radiating to the left arm, dyspnea, and sweating."},
    {"text": ("Type 2 diabetes mellitus is a chronic condition in which the body becomes resistant "
              "to insulin, leading to elevated blood glucose managed with diet, exercise, and metformin."),
     "summary": "Type 2 diabetes is insulin resistance managed with lifestyle and metformin."},
]
print(len(FIXTURE_PAIRS), "pairs; first summary:", FIXTURE_PAIRS[0]["summary"])
```

## Cell 5 - Markdown: Beat 1 (Problem) - clean strings are not trainable data

```markdown
## Section 1: The problem - clean strings are not trainable data

We have nice (passage, summary) pairs. It is tempting to think the data is done. But a seq2seq trainer
does not read strings, it reads tokenized columns: `input_ids`, `attention_mask`, and `labels`. And
the target side is not tokenized the same way as the input side, so if we tokenize the summary like a
normal input the decoder labels come out wrong and the model learns nothing useful. Clean text is the
start, not the finish.

<!-- on camera: stress that "I have my passages and summaries" is NOT trainable data yet. The trainer
needs input_ids/attention_mask/labels, and the target must go through the text_target path. Show that
just having strings is not enough by trying to read a model-ready field off a raw pair and failing. -->
```

## Cell 6 - Code: Beat 1 naive demo (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): a raw pair is just two strings. The trainer wants
# tokenized columns. Show the gap concretely.
raw = FIXTURE_PAIRS[0]
print("raw keys:", list(raw.keys()))                 # ['text', 'summary'] - just strings
print("has input_ids?", "input_ids" in raw)          # False
print("has labels?", "labels" in raw)                # False
# So we cannot hand this to a Seq2SeqTrainer yet. We have to tokenize - and tokenize the target side
# DIFFERENTLY from the input side. That is what the rest of this notebook builds.
```

## Cell 7 - Markdown: Beat 2 (Diagram) - the seq2seq data pipeline

```markdown
## Section 2: The seq2seq data pipeline (diagram first)

Before any code: here is the whole pipeline. Raw {text, summary} pairs (from MeQSum / PubMed, or our
fixture) flow into a `preprocess` step that SPLITS into two tokenization lanes. The INPUT lane prepends
the T5 task prefix `"summarize: "` and tokenizes the passage into `input_ids` + `attention_mask`. The
TARGET lane tokenizes the summary through `text_target=`, producing the `labels`. The two lanes merge
into a trainer-ready row, and the raw text/summary columns are dropped.

<!-- DIAGRAM: summ-data-pipeline -->

The diagram shows the two lanes side by side so the asymmetry is unmistakable: inputs go through the
normal tokenizer call with the "summarize: " prefix, targets go through the text_target path. The
output row carries input_ids, attention_mask, and labels, ready for the Seq2SeqTrainer in the next
video (whose collator pads labels with -100 so the loss ignores padding).

[View diagram](video_3/diagrams/summ-data-pipeline.mmd)
```

## Cell 8 - Markdown: Beat 3 (Isolated demo) lead-in - tokenize one pair

```markdown
## Section 3: Isolated demo - tokenize one pair, two lanes

Let us tokenize a SINGLE (passage, summary) pair by hand to see the two lanes. We will tokenize the
input with the `"summarize: "` prefix through the normal tokenizer call, then tokenize the summary
through the `text_target=` path, and look at the three fields we get. Nothing here knows about
MedAssist yet; this is just the tokenizer mechanic in isolation.

<!-- on camera: I fill the tokenization live. Show the input call producing input_ids + attention_mask;
show that calling the tokenizer with text_target= produces the label ids; point out the asymmetry - the
target does NOT go through the same call as the input. Decode a couple of ids back to text so it is
concrete. -->
```

## Cell 9 - Code: Beat 3 (Isolated demo) - tokenize the input lane (bare # None)

```python
# Isolated demo (NOT the app). Tokenize the INPUT side of one pair: prepend the T5 task prefix, then
# tokenize the passage.
# None
# <!-- after-fill reference:
# prefix = "summarize: "                                       # FLAN-T5 is instruction-tuned; cue the task
# enc_inputs = tokenizer(prefix + FIXTURE_PAIRS[0]["text"], max_length=256, truncation=True)
# print(list(enc_inputs.keys()))                               # ['input_ids', 'attention_mask']
# print("first 8 input ids:", enc_inputs["input_ids"][:8])
# -->
```

## Cell 10 - Code: Beat 3 (Isolated demo) - tokenize the target lane via text_target (bare # None)

```python
# Isolated demo (NOT the app). Tokenize the TARGET side through the text_target path - the seq2seq gotcha.
# None
# <!-- after-fill reference:
# enc_target = tokenizer(text_target=FIXTURE_PAIRS[0]["summary"], max_length=64, truncation=True)
# labels = enc_target["input_ids"]                             # these become the "labels" column
# print("label ids:", labels[:8])
# print("decoded labels:", tokenizer.decode(labels, skip_special_tokens=True))   # back to the summary
# -->
```

## Cell 11 - Markdown: Beat 3 (Isolated demo) - assemble one trainer-ready row

```markdown
Now assemble the trainer-ready row from the two lanes: take `input_ids` and `attention_mask` from the
input encoding, and set `labels` to the target encoding's `input_ids`. That single dict is exactly one
row the Seq2SeqTrainer can read. The full loader just does this for every pair in a batch.

<!-- on camera: I build the row dict with input_ids, attention_mask, labels; note that labels comes
from the TARGET encoding, not the input encoding; this row is the unit the trainer consumes. -->
```

## Cell 12 - Code: Beat 3 (Isolated demo) - assemble the row (bare # None)

```python
# Isolated demo (NOT the app). Combine the two lanes into one trainer-ready row.
# None
# <!-- after-fill reference:
# row = {
#     "input_ids": enc_inputs["input_ids"],
#     "attention_mask": enc_inputs["attention_mask"],
#     "labels": enc_target["input_ids"],                       # labels = the TARGET ids
# }
# print(sorted(row.keys()))                                    # ['attention_mask', 'input_ids', 'labels']
# print("input len:", len(row["input_ids"]), "label len:", len(row["labels"]))
# -->
```

## Cell 13 - Markdown: Beat 4 (App build) lead-in - load_summ_data in MedAssist

```markdown
## Section 4: Build load_summ_data in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/specialists/data_summ.py`, a SIBLING
of the `baseline.py` we wrote in video 2 inside the same `specialists/` package. We package the whole
pipeline into one function, `load_summ_data(tokenizer=None, pairs=None, max_input_length=256,
max_target_length=64)`:
- it builds a `Dataset.from_list(...)` of {text, summary} rows (from `pairs` if given, else the tiny
  built-in fixture, so production can pass `datasets.load_dataset(...)` rows while the unit layer stays
  offline),
- if no tokenizer is given it returns the RAW dataset (so the pairs stay inspectable),
- otherwise it runs `dataset.map(preprocess, batched=True, remove_columns=...)` where `preprocess`
  applies the two lanes (prefix + input tokenization, and `text_target=` for labels) to a whole batch.

<!-- on camera: I emphasize this is a SIBLING of video 2's specialists/baseline.py; the module constant
SUMM_PREFIX = "summarize: " is the T5 task prefix; the tokenizer-is-None branch keeps the pairs
inspectable; remove_columns drops the raw text/summary so only the trainer shape remains. This exact
dataset is what video 4's train_summarizer will consume by name. -->
```

## Cell 14 - Code: Beat 4 (App build) - module constant + raw dataset branch (bare # None)

```python
# App build: medassist/specialists/data_summ.py - the prefix constant and the raw (inspectable) branch.
# In the app this fixture is the module-level _FIXTURE_PAIRS; here we reuse the notebook FIXTURE_PAIRS.
# None
# <!-- after-fill reference:
# SUMM_PREFIX = "summarize: "   # FLAN-T5 task prefix; the summarization task is cued in the input
#
# def load_summ_data(tokenizer=None, pairs=None, max_input_length=256, max_target_length=64):
#     from datasets import Dataset
#     rows = pairs if pairs is not None else FIXTURE_PAIRS          # production passes load_dataset rows
#     dataset = Dataset.from_list([{"text": r["text"], "summary": r["summary"]} for r in rows])
#     if tokenizer is None:
#         return dataset                                           # raw pairs stay inspectable (V3.2)
#     ...                                                          # tokenized branch in the next cell
# -->
```

## Cell 15 - Code: Beat 4 (App build) - the preprocess two-lane tokenization (bare # None)

```python
# App build: the preprocess function (the two lanes over a whole BATCH), then map it across the dataset.
# None
# <!-- after-fill reference:
#     def preprocess(batch):
#         model_inputs = tokenizer(
#             [SUMM_PREFIX + t for t in batch["text"]],            # INPUT lane: prefix + passage
#             max_length=max_input_length, truncation=True,
#         )
#         labels = tokenizer(
#             text_target=batch["summary"],                        # TARGET lane: text_target path
#             max_length=max_target_length, truncation=True,
#         )
#         model_inputs["labels"] = labels["input_ids"]             # attach the target ids as labels
#         return model_inputs
#
#     return dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)  # drop raw cols
# -->
```

## Cell 16 - Markdown: Beat 4 (App build) - run the loader both ways

```markdown
Run `load_summ_data` both ways to confirm the contract, with no training and no model call. With no
tokenizer it returns inspectable {text, summary} rows. With the FLAN-T5 tokenizer it returns rows
carrying `input_ids`, `attention_mask`, and `labels`, and the raw text/summary columns are gone. This
is exactly what the unit test for this video checks and what the trainer in the next video reads.

<!-- on camera: I call load_summ_data() with no tokenizer and print a row (text/summary present); call
it with the tokenizer and print the column names (input_ids, attention_mask, labels) and show
text/summary are dropped. This is the trainer-ready shape. -->
```

## Cell 17 - Code: Beat 4 (App build) - verify the loader contract (bare # None)

```python
# App build: verify both branches of load_summ_data (no training, no model call).
# None
# <!-- after-fill reference:
# raw_ds = load_summ_data()                              # no tokenizer -> inspectable pairs
# print("raw columns:", raw_ds.column_names)             # ['text', 'summary']
# print("row 0:", raw_ds[0])                             # text + summary present
# tok_ds = load_summ_data(tokenizer=tokenizer)           # with tokenizer -> trainer-ready shape
# cols = set(tok_ds.column_names)
# print("tokenized columns:", sorted(cols))              # attention_mask, input_ids, labels
# assert {"input_ids", "attention_mask", "labels"} <= cols and "text" not in cols   # trainer shape
# print("trainer-ready ok")
# -->
```

## Cell 18 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: trainer-ready summarization data

You turned clean (passage, summary) pairs into a tokenized Hugging Face `Dataset` a seq2seq trainer
can read. The shape is the lesson: the INPUT is tokenized with the T5 task prefix `"summarize: "`, the
TARGET is tokenized through the `text_target=` path, and the result carries `input_ids`,
`attention_mask`, and `labels`. We packaged it as `load_summ_data(...)` in
`medassist/specialists/data_summ.py`, a sibling of video 2's `baseline.py`, with a tokenizer-is-None
branch that keeps the pairs inspectable and a fixture that keeps the unit layer offline.

**App capability added this video**: `medassist/specialists/data_summ.py` `load_summ_data` (and the
`SUMM_PREFIX` constant), the trainer-ready summarization dataset the LoRA summarizer trains on.

Production take-homes:
- A fine-tune is only as good as its data. For abstractive medical summarization, faithfulness is the
  whole game: filter low-quality pairs (e.g. by entity overlap or entailment) so the model does not
  learn to hallucinate. A summary that adds a fact the passage never stated is a training-data bug.
- Set input and target max_length SEPARATELY (here 256 for the passage, 64 for the summary). Targets
  are short, so a small target length is fine; but watch the input length: excessive truncation drops
  information the summary needs and is a known cause of hallucination.
- Tokenize the target through `text_target=`, not the normal call. The older
  `tokenizer.as_target_tokenizer()` context manager is deprecated; `text_target=` is the current,
  clearer path and produces the decoder labels correctly.
- Keep the data module provider-agnostic and offline-testable. `load_summ_data` takes an optional
  `pairs` argument so production can pass `datasets.load_dataset("sumedh/MeQSum")` rows while tests and
  the notebook use a tiny fixture; the tokenized shape is identical either way.

Next video (Fine-Tune the Summarizer with LoRA): we feed this exact dataset to a FLAN-T5 base wrapped
with LoRA adapters and a `Seq2SeqTrainer` (with a `DataCollatorForSeq2Seq(label_pad_token_id=-100)`
that pads the `labels` we produced here). We train only the adapters, save them, and reload them - the
first specialist.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (prepare trainer-ready summarization input/target pairs)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 2 after/app recorded (byte-for-byte); app_artifact_in == Video 2 app_artifact_out
- [ ] Colab setup: install (datasets + transformers + sentencepiece) + imports + tokenizer + fixture, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (summ-data-pipeline), indexed in Context with slug/path/description
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (tokenize one pair, input lane vs text_target lane), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds specialists/data_summ.py (SUMM_PREFIX + load_summ_data)
- [ ] Beat 4 references the prior app artifact by exact name (specialists package + baseline.py sibling)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (~6-slide concept deck, before side only)
- [ ] Stack: HF datasets + transformers + sentencepiece; no LLM call, no training run this video
- [ ] Seq2seq gotcha taught: input tokenized with prefix, target via text_target=, labels from target ids
- [ ] Library paths web-verified current stable (datasets .map batched/remove_columns, AutoTokenizer text_target=)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Video 4 (FLAN-T5 + LoRA Seq2SeqTrainer over this dataset) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.philschmid.de/fine-tune-flan-t5 - FLAN-T5 summarization fine-tuning preprocesses by
   prepending a task prefix to the input, tokenizing the target via the tokenizer's text_target path,
   and mapping with batched=True while removing the raw columns; confirms the SUMM_PREFIX + text_target
   + map(batched=True, remove_columns) pattern in load_summ_data.
2. https://huggingface.co/docs/transformers/main_classes/tokenizer - AutoTokenizer.from_pretrained
   loads a tokenizer matching the pretrained model and produces input_ids + attention_mask; the
   text_target keyword tokenizes targets for seq2seq. Confirms the tokenizer load and the two-lane
   tokenization (input call vs text_target call).
3. https://huggingface.co/docs/datasets/process - the datasets .map(function, batched=True) pattern
   applies a preprocess function across batches efficiently and supports remove_columns to drop the raw
   text/summary fields so only the trainer shape remains. Confirms the dataset build/map mechanic.
4. https://huggingface.co/datasets/sumedh/MeQSum - MeQSum is a medical (consumer health question ->
   summary) dataset of 1000 input/target pairs, loadable via datasets.load_dataset; the production
   source the fixture stands in for, with the identical {text, summary} shape (also mirrored at
   albertvillanova/meqsum).
5. https://huggingface.co/docs/transformers/tasks/summarization - seq2seq labels are the tokenized
   targets and are padded with the -100 sentinel so the loss ignores padding (handled by
   DataCollatorForSeq2Seq(label_pad_token_id=-100) in the next video); confirms why labels come from
   the target lane and how they are consumed downstream.
6. https://arxiv.org/abs/2310.00754 - abstractive summarization can produce unfaithful (hallucinated)
   spans, and filtering / annotating low-quality pairs improves faithfulness; supports the medical
   data-quality and faithfulness take-homes (filter low-quality pairs, watch input truncation).
7. https://stackoverflow.com/questions/65880722 - the FLAN-T5 / T5 tokenizer requires the
   sentencepiece library (T5Tokenizer cannot instantiate without it); confirms the install line needs
   sentencepiece alongside transformers + datasets on Colab.
