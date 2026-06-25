# Module 5 Video 3: Prepare the Summarization Data - Build Plan

sub_folders: [app, notebooks, slides]
slug: summarization-data

## Context

Module 5 fills the optional specialist slots Module 4 left open: a fine-tuned summarizer and a
fine-tuned classifier. Video 1 (a slide-only concept video) introduced fine-tuning and PEFT/LoRA and
the two shapes we will build. Video 2 made the pain concrete: it added
`medassist/specialists/baseline.py` `generalist_baseline(tasks, labels)`, which runs the integrated
agent's GENERAL model on the two narrow jobs (summarize a passage, classify a question) through the
inherited `medassist/llm/client.py` `chat()` and records latency and output. The generalist works,
but it is slow and inconsistent on these narrow, repeated jobs. That is the felt problem this whole
module is closing.

This video is the first build step toward the first specialist, a FLAN-T5 summarizer. Before we can
train anything (video 4), we need DATA in the exact shape the trainer expects. A FLAN-T5 summarizer is
a sequence-to-sequence model, so its training data is input/target pairs: a medical passage (the
input) and its short summary (the target). This video adds `medassist/specialists/data_summ.py`
`load_summ_data(...)`, which loads such pairs and tokenizes them into `input_ids`,
`attention_mask`, and `labels` ready for the Seq2SeqTrainer. The key teaching beat is the
seq2seq-specific tokenization: the source side gets the T5 task prefix `"summarize: "`, and the
target side is tokenized through the tokenizer's `text_target=` path so the decoder labels are
produced correctly (not through the normal input tokenization).

The key insight the learner leaves with: a fine-tune is only as good as its data, and for a seq2seq
model the "format" is not just text, it is the tokenized input/target shape the trainer reads.
Inputs and targets are tokenized differently (the target goes through `text_target=`), and the loss
later ignores padded label positions via the -100 sentinel. Get the shape right here and training in
the next video is straightforward; get it wrong and the trainer fails or learns nothing.

**Coordination with Video 2**: Video 2 hands forward `medassist/specialists/__init__.py` and
`medassist/specialists/baseline.py` `generalist_baseline(...)` (plus its `TaskResult` dataclass), the
generalist baseline we measured. So `before/app` of this video equals Video 2 `after/app`
byte-for-byte. `app_artifact_in` of this video equals `app_artifact_out` of Video 2:
`medassist.specialists.baseline.generalist_baseline`, plus the inherited Module 2-4 symbols
(`medassist.llm.client.chat`, `agent/medassist.py` `build_medassist` with its optional specialist
slots, `config`). This video does NOT touch the agent or the UI; it adds a sibling data module under
`specialists/`.

**Coordination with Video 4**: This video hands forward `medassist/specialists/data_summ.py`
`load_summ_data(tokenizer=None, pairs=None, max_input_length=256, max_target_length=64)` and the
module constant `SUMM_PREFIX = "summarize: "`. Video 4 (finetune-summarizer) consumes
`load_summ_data(tokenizer=tok)` directly: it loads the FLAN-T5 tokenizer, calls `load_summ_data` to
get the tokenized dataset, wraps the base model with LoRA, and passes the dataset plus
`DataCollatorForSeq2Seq(tokenizer, model, label_pad_token_id=-100)` to a `Seq2SeqTrainer`. The
`labels` column this video produces is exactly what that trainer/collator pads with -100. So this
video's `app_artifact_out` is video 4's `app_artifact_in`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). No model call and no
  training run this video; we only load and tokenize data, so the notebook runs offline once the
  tokenizer is cached.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist (from Module 2 on), but this
  video makes NO LLM call. The work here is HF `datasets` + a FLAN-T5 tokenizer, not a chat call.
- **Library choices** (web-verified, June 2026): Hugging Face `datasets` (`Dataset.from_list`,
  `.map(preprocess, batched=True, remove_columns=...)`), `transformers` (`AutoTokenizer`,
  `text_target=` tokenization path), `sentencepiece` (required for the FLAN-T5 / T5 tokenizer). No
  `peft` or `torch` training code this video (that is video 4). The `text_target=` keyword is the
  current replacement for the deprecated `tokenizer.as_target_tokenizer()` context manager.
- **Dataset / source choices**: in production, a medical summarization set, MeQSum
  (`bigbio/meqsum` or `sumedh/MeQSum` on Hugging Face, 1000 consumer-health-question -> summary
  pairs) or a PubMed subset, loaded via `datasets.load_dataset(...)`. In the unit layer and the
  notebook we use a TINY offline fixture of medical passage -> short summary pairs (the built
  `_FIXTURE_PAIRS`), so the lesson is fast and offline; the tokenized shape is identical either way,
  which is all the trainer cares about. Large corpora are never copied into the app; they are
  referenced from repo-root `assets/` or loaded from the HF Hub.
- **App artifact**: carried IN = `medassist.specialists.baseline.generalist_baseline` (and the
  `specialists` package). Produced OUT = `medassist.specialists.data_summ.load_summ_data` and the
  module constant `medassist.specialists.data_summ.SUMM_PREFIX`.
- **Diagram index**:
  - Diagram slug: `summ-data-pipeline.mmd`
  - Diagram path: `plans/module5/video_3/diagrams/summ-data-pipeline.mmd`
  - Description: a left-to-right data pipeline for seq2seq summarization data. START: a box "raw
    medical pairs" holding two example rows, each a {text: long medical passage, summary: short
    summary} (e.g. "54yo man, crushing substernal chest pain radiating to left arm, dyspnea,
    diaphoresis ..." -> "Man with chest pain radiating to the left arm, dyspnea, and sweating.").
    Show two source options feeding this box: a solid arrow from "MeQSum / PubMed via
    datasets.load_dataset(...)" (production) and a dashed arrow from "tiny offline fixture"
    (notebook / unit layer), both producing the SAME {text, summary} shape. NEXT: a "preprocess(batch)"
    box that SPLITS into two parallel tokenization lanes that must be drawn DIFFERENTLY: (1) INPUT lane
    -> "tokenizer(SUMM_PREFIX + text)" -> produces input_ids + attention_mask (note the prefix
    "summarize: " prepended); (2) TARGET lane -> "tokenizer(text_target=summary)" -> produces label
    ids, with a callout "targets go through text_target=, NOT the normal call". MERGE: a "tokenized
    row" box with three fields input_ids, attention_mask, labels, and a note "raw text/summary columns
    dropped (remove_columns)". END: an arrow into a faded box "Seq2SeqTrainer (video 4)" with a small
    note "collator pads labels with -100 so loss ignores padding". Caption the punchline: same
    {text, summary} in, trainer-ready {input_ids, attention_mask, labels} out; the target side is
    tokenized differently from the input side.

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/specialists/__init__.py` (the specialists package, added in video 2).
- `medassist/specialists/baseline.py` -> `generalist_baseline(tasks, labels=None) -> dict` and the
  `TaskResult` dataclass: runs the general model on summarize + classify and records latency / output,
  reusing `medassist.llm.client.chat` by exact name. This is the felt-pain baseline the specialists
  must beat.
- The inherited Module 2-4 spine: `medassist/llm/client.py` `chat()`, `medassist/agent/medassist.py`
  `build_medassist(tools=None, specialists=None)` (with the OPTIONAL specialist slots this module
  fills later), `medassist/app.py` `respond()` driving the Gradio UI, the RAG / routing / memory /
  guardrails / tracing / budget modules, `config`.

What `after/app/` must add this video (one new file, `medassist/specialists/data_summ.py`):
- Module constant `SUMM_PREFIX = "summarize: "` (the T5 task prefix; FLAN-T5 is instruction-tuned, so
  the summarization task is cued in the input text).
- A tiny offline fixture `_FIXTURE_PAIRS`: a short list of {text, summary} medical passage -> summary
  pairs (chest pain, type 2 diabetes, pneumonia, hypertension), standing in for MeQSum / PubMed in the
  notebook and unit layer.
- NEW function `load_summ_data(tokenizer=None, pairs=None, max_input_length=256, max_target_length=64)
  -> datasets.Dataset`:
  - builds `Dataset.from_list([{ "text": r["text"], "summary": r["summary"] } for r in rows])` where
    `rows = pairs if pairs is not None else _FIXTURE_PAIRS` (so production can pass rows mapped from
    `datasets.load_dataset(...)`, while the fixture keeps the unit layer offline).
  - if `tokenizer is None`, returns the raw {text, summary} dataset (so the pairs are INSPECTABLE,
    V3.2).
  - otherwise defines `preprocess(batch)` that tokenizes `[SUMM_PREFIX + t for t in batch["text"]]`
    (truncation, max_input_length) into `input_ids` + `attention_mask`, tokenizes the targets via
    `tokenizer(text_target=batch["summary"], ...)` and assigns `model_inputs["labels"] =
    labels["input_ids"]`, then returns `model_inputs`; and returns
    `dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)` (the raw text/summary
    columns are dropped so only the trainer shape remains, V3.1 / V3.3).
- No change to `baseline.py`, the agent, the UI, RAG, routing, memory, guardrails, config, or the
  LiteLLM client. The Gradio UI keeps running unchanged; this video only adds a data module the
  trainer (video 4) will consume.

Beat 4 builds on the Video 2 artifact by exact name: `data_summ.py` is a SIBLING of `baseline.py`
inside the SAME `medassist/specialists/` package video 2 created, and it prepares the data for the
summarizer whose generalist alternative `baseline.generalist_baseline` measured. The new
`load_summ_data` is what video 4's `train_summarizer` calls by exact name.

app_artifact_in: `medassist.specialists.baseline.generalist_baseline`, the
`medassist.specialists` package, `medassist.llm.client.chat`,
`medassist.agent.medassist.build_medassist` (optional specialist slots), `config`
app_artifact_out: `medassist.specialists.data_summ.load_summ_data`,
`medassist.specialists.data_summ.SUMM_PREFIX`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(prepare and format the summarization data into trainer-ready input/target pairs):
- Slide 1: Title hook - "Prepare the Summarization Data." Subtitle: a fine-tune is only as good as its
  data.
- Slide 2: The problem felt - video 2 showed the generalist is slow and inconsistent summarizing
  passages. The fix is a fine-tuned summarizer, but a seq2seq model cannot learn from raw text. It
  needs input/target pairs tokenized in a specific shape, and the target is tokenized DIFFERENTLY from
  the input. Get the data shape wrong and training in the next video fails or learns nothing.
- Slide 3: The concept and the data - input = a medical passage with the T5 task prefix "summarize: ";
  target = a short faithful summary. The source is a medical summarization set (MeQSum or a PubMed
  subset) via `datasets.load_dataset`; in the notebook we use a tiny offline fixture with the same
  shape. Present `summ-data-pipeline.mmd` (the two tokenization lanes: input vs text_target).
- Slide 4: The seq2seq gotcha - inputs go through `tokenizer(...)`, targets go through
  `tokenizer(text_target=...)`; the result is `input_ids` + `attention_mask` + `labels`. Later the
  collator pads labels with -100 so the loss ignores padding. This is what makes the dataset
  "trainer-ready" rather than just "clean text".
- Slide 5: The bridge into the build - we add `medassist/specialists/data_summ.py`
  `load_summ_data(...)` (a sibling of video 2's `baseline.py`). Next video feeds this exact dataset to
  a FLAN-T5 + LoRA Seq2SeqTrainer.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_3/before/notebooks/summarization_data.ipynb`
- **After notebook (solved)**:    `module_5/video_3/after/notebooks/summarization_data.ipynb`
- **Before app (full copy)**:     `module_5/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_3/after/app/`   (adds specialists/data_summ.py: SUMM_PREFIX + load_summ_data)
- **Before slides (HTML deck)**:  `module_5/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - raw text is not trainer-ready data | 5 min | Problem markdown + naive "feed raw text" demo (runnable) |
| Section 2: The data-pipeline diagram (input vs text_target lanes) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - tokenize one pair, input lane vs text_target lane | 8 min | Beat 3, live-fill # None |
| Section 4: App build - load_summ_data in specialists/data_summ.py | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 4 | 3 min | Markdown |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (prepare and format the summarization data into trainer-ready input/target
pairs), taught with the full 4-beat arc. Setup cells are fully runnable in both before and after.
Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Prepare the Summarization Data 📋

In the last video we measured the pain: MedAssist's general model is slow and inconsistent when it
summarizes long medical passages. The fix is a small fine-tuned summarizer, and our summarizer will be
a FLAN-T5 model. FLAN-T5 is sequence-to-sequence, so before we can train it (next video) we need DATA
in exactly the shape its trainer expects: input/target pairs, tokenized.

In this video you will:
- Feel why a clean list of (passage, summary) strings is NOT yet trainable data for a seq2seq model.
- Learn the seq2seq tokenization shape: the INPUT gets the T5 task prefix `"summarize: "`, and the
  TARGET is tokenized through the tokenizer's `text_target=` path, producing `input_ids`,
  `attention_mask`, and `labels`.
- Build `load_summ_data(...)` in `medassist/specialists/data_summ.py`, a sibling of the
  `baseline.py` we wrote in video 2, that loads medical (passage -> summary) pairs and returns a
  tokenized Hugging Face `Dataset` ready for the Seq2SeqTrainer.

The big idea: a fine-tune is only as good as its data, and for a seq2seq model "good data" means the
right tokenized shape, where the target side is tokenized DIFFERENTLY from the input side.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the Hugging Face data stack for this video: `datasets` (to build and map the dataset),
`transformers` (for the FLAN-T5 tokenizer), and `sentencepiece` (the T5 tokenizer needs it). We make
NO model call and run NO training this video, so we do not need the OpenAI key here; we only load and
tokenize data. These setup cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q datasets transformers sentencepiece
```

## Cell 3 - Code: Imports + tokenizer load (runnable setup)

```python
import os

# Keep the tokenizer load fast and offline-friendly; quiet the tokenizers fork warning.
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

## Cell 5 - Markdown: Beat 1 - the problem (raw text is not trainer-ready)

```markdown
## Section 1: The problem - clean strings are not trainable data

We have nice (passage, summary) pairs. It is tempting to think we are done with the data. But a
seq2seq trainer does not read strings, it reads tokenized columns: `input_ids`, `attention_mask`, and
`labels`. And the target side is not tokenized the same way as the input side, so if we tokenize the
summary like a normal input the decoder labels come out wrong and the model learns nothing useful.
Clean text is the start, not the finish.

<!-- on camera: stress that "I have my passages and summaries" is NOT trainable data yet. The trainer
needs input_ids/attention_mask/labels, and the target must go through the text_target path. Show that
just having strings is not enough by trying to read a model-ready field off a raw pair and failing. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# A raw pair is just two strings. The trainer wants tokenized columns. Show the gap concretely.
raw = FIXTURE_PAIRS[0]
print("raw keys:", list(raw.keys()))                 # ['text', 'summary'] - just strings
print("has input_ids?", "input_ids" in raw)          # False
print("has labels?", "labels" in raw)                # False
# So we cannot hand this to a Seq2SeqTrainer yet. We have to tokenize - and tokenize the target side
# DIFFERENTLY from the input side. That is what the rest of this notebook builds.
```

## Cell 7 - Markdown: Beat 2 - the data-pipeline diagram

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
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (tokenize one pair)

```markdown
## Section 3: Isolated demo - tokenize one pair, two lanes

Let's tokenize a SINGLE (passage, summary) pair by hand to see the two lanes. We will tokenize the
input with the `"summarize: "` prefix through the normal tokenizer call, then tokenize the summary
through the `text_target=` path, and look at the three fields we get. Nothing here knows about
MedAssist yet; this is just the tokenizer mechanic in isolation.

<!-- on camera: show the input call producing input_ids + attention_mask; show that calling the
tokenizer with text_target= produces the label ids; point out the asymmetry - the target does NOT go
through the same call as the input. Decode a couple of ids back to text so it is concrete. -->
```

## Cell 9 - Code: Beat 3 - tokenize the input lane (bare # None)

```python
# Tokenize the INPUT side of one pair: prepend the T5 task prefix, then tokenize the passage.
# 1. prefix = "summarize: "                                  # FLAN-T5 is instruction-tuned; cue the task
# 2. enc_inputs = tokenizer(prefix + FIXTURE_PAIRS[0]["text"], max_length=256, truncation=True)
# 3. print(list(enc_inputs.keys()))                          # input_ids, attention_mask
# 4. print("first 8 input ids:", enc_inputs["input_ids"][:8])
# None
```

## Cell 10 - Code: Beat 3 - tokenize the target lane via text_target (bare # None)

```python
# Tokenize the TARGET side through the text_target path - this is the seq2seq gotcha.
# 1. enc_target = tokenizer(text_target=FIXTURE_PAIRS[0]["summary"], max_length=64, truncation=True)
# 2. labels = enc_target["input_ids"]                        # these become the "labels" column
# 3. print("label ids:", labels[:8])
# 4. print("decoded labels:", tokenizer.decode(labels, skip_special_tokens=True))  # back to the summary
# None
```

## Cell 11 - Markdown: Beat 3 - assemble one trainer-ready row

```markdown
Now assemble the trainer-ready row from the two lanes: take `input_ids` and `attention_mask` from the
input encoding, and set `labels` to the target's `input_ids`. That single dict is exactly one row the
Seq2SeqTrainer can read. The full loader just does this for every pair in a batch.

<!-- on camera: build the row dict with input_ids, attention_mask, labels; note that labels comes from
the TARGET encoding, not the input encoding; this row is the unit the trainer consumes. -->
```

## Cell 12 - Code: Beat 3 - assemble the row (bare # None)

```python
# Combine the two lanes into one trainer-ready row.
# 1. row = {
#        "input_ids": enc_inputs["input_ids"],
#        "attention_mask": enc_inputs["attention_mask"],
#        "labels": enc_target["input_ids"],            # labels = the TARGET ids
#    }
# 2. print(sorted(row.keys()))                         # ['attention_mask', 'input_ids', 'labels']
# 3. print("input len:", len(row["input_ids"]), "label len:", len(row["labels"]))
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build load_summ_data in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/specialists/data_summ.py`, a sibling
of the `baseline.py` we wrote in video 2 inside the same `specialists/` package. We package the whole
pipeline into one function, `load_summ_data(tokenizer=None, pairs=None, max_input_length=256,
max_target_length=64)`:
- it builds a `Dataset.from_list(...)` of {text, summary} rows (from `pairs` if given, else the tiny
  built-in fixture, so production can pass `datasets.load_dataset(...)` rows while the unit layer stays
  offline),
- if no tokenizer is given it returns the RAW dataset (so the pairs stay inspectable),
- otherwise it runs `dataset.map(preprocess, batched=True, remove_columns=...)` where `preprocess`
  applies the two lanes (prefix + input tokenization, and `text_target=` for labels) to a whole batch.

<!-- on camera: emphasize this is a SIBLING of video 2's specialists/baseline.py; the module constant
SUMM_PREFIX = "summarize: " is the T5 task prefix; the tokenizer-is-None branch keeps the pairs
inspectable; remove_columns drops the raw text/summary so only the trainer shape remains. This exact
dataset is what video 4's train_summarizer will consume. -->
```

## Cell 14 - Code: Beat 4 - module constant + raw dataset branch (bare # None)

```python
# In medassist/specialists/data_summ.py - the prefix constant and the raw (inspectable) branch.
# SUMM_PREFIX = "summarize: "   # FLAN-T5 task prefix; the summarization task is cued in the input
#
# def load_summ_data(tokenizer=None, pairs=None, max_input_length=256, max_target_length=64):
#     from datasets import Dataset
#     rows = pairs if pairs is not None else FIXTURE_PAIRS          # production passes load_dataset rows
#     dataset = Dataset.from_list([{"text": r["text"], "summary": r["summary"]} for r in rows])
#     if tokenizer is None:
#         return dataset                                           # raw pairs stay inspectable (V3.2)
#     ...                                                          # tokenized branch in the next cell
# None
```

## Cell 15 - Code: Beat 4 - the preprocess two-lane tokenization (bare # None)

```python
# The preprocess function: the two lanes over a whole BATCH, then map it across the dataset.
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
# None
```

## Cell 16 - Markdown: Beat 4 - run the loader both ways

```markdown
Run `load_summ_data` both ways to confirm the contract, with no training and no model call. With no
tokenizer it returns inspectable {text, summary} rows. With the FLAN-T5 tokenizer it returns rows
carrying `input_ids`, `attention_mask`, and `labels`, and the raw text/summary columns are gone. This
is exactly what the unit test for this video checks and what the trainer in the next video reads.

<!-- on camera: call load_summ_data() with no tokenizer and print a row (text/summary present); call it
with the tokenizer and print the column names (input_ids, attention_mask, labels) and show text/summary
are dropped. This is the trainer-ready shape. -->
```

## Cell 17 - Code: Beat 4 - verify the loader contract (bare # None)

```python
# Verify both branches of load_summ_data (no training, no model call).
# 1. raw_ds = load_summ_data()                          # no tokenizer -> inspectable pairs
# 2. print("raw columns:", raw_ds.column_names); print("row 0:", raw_ds[0])   # text + summary present
# 3. tok_ds = load_summ_data(tokenizer=tokenizer)       # with tokenizer -> trainer-ready shape
# 4. cols = set(tok_ds.column_names)
# 5. print("tokenized columns:", sorted(cols))
# 6. assert {"input_ids", "attention_mask", "labels"} <= cols and "text" not in cols   # trainer shape
# None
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

Production take-homes:
- A fine-tune is only as good as its data. For abstractive medical summarization, faithfulness is the
  whole game: filter low-quality pairs (e.g. by entity overlap or entailment) so the model does not
  learn to hallucinate. A summary that adds a fact the passage never stated is a training-data bug.
- Set input and target max_length SEPARATELY (here 256 for the passage, 64 for the summary). Targets
  are short, so a small target length is fine; but be careful with the input length: excessive
  truncation drops information the summary needs and is a known cause of hallucination.
- Tokenize the target through `text_target=`, not the normal call. The older
  `tokenizer.as_target_tokenizer()` context manager is deprecated; `text_target=` is the current,
  clearer path and produces the decoder labels correctly.
- Keep the data module provider-agnostic and offline-testable. `load_summ_data` takes an optional
  `pairs` argument so production can pass `datasets.load_dataset("bigbio/meqsum")` rows while tests and
  the notebook use a tiny fixture; the tokenized shape is identical either way.

Next video: we feed this exact dataset to a FLAN-T5 base wrapped with LoRA adapters and a
`Seq2SeqTrainer` (with a `DataCollatorForSeq2Seq(label_pad_token_id=-100)` that pads the `labels` we
produced here). We train only the adapters, save them, and reload them - the first specialist.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (prepare trainer-ready summarization input/target pairs)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 2 after/app recorded (byte-for-byte); app_artifact_in == Video 2 app_artifact_out
- [ ] Colab setup: install (datasets + transformers + sentencepiece) + imports + tokenizer load, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (summ-data-pipeline), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (tokenize one pair, input lane vs text_target lane), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds specialists/data_summ.py (SUMM_PREFIX + load_summ_data)
- [ ] Beat 4 references the prior app artifact by exact name (specialists package + baseline.py sibling)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: HF datasets + transformers + sentencepiece; no LLM call, no training run this video
- [ ] Seq2seq gotcha taught: input tokenized with prefix, target via text_target=, labels from target ids
- [ ] Library paths web-verified current stable (datasets .map batched/remove_columns, AutoTokenizer text_target=)
- [ ] Recording timing reasonable for one video (~34 min)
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
4. https://huggingface.co/datasets/bigbio/meqsum - MeQSum is a medical (consumer health question ->
   summary) dataset of 1000 input/target pairs, loadable via datasets.load_dataset; the production
   source the fixture stands in for, with the identical {text, summary} shape.
5. https://huggingface.co/docs/transformers/v4.17.0/en/tasks/summarization - seq2seq labels are the
   tokenized targets and are padded with the -100 sentinel so the loss ignores padding (handled by
   DataCollatorForSeq2Seq(label_pad_token_id=-100) in the next video); confirms why labels come from
   the target lane and how they are consumed downstream.
6. https://arxiv.org/html/2510.09915 - abstractive summarization can produce unfaithful (hallucinated)
   spans, and filtering / annotating low-quality pairs improves faithfulness; supports the medical
   data-quality and faithfulness take-homes (filter low-quality pairs, watch input truncation).
7. https://medium.com/@prashanthkgajula/how-i-fine-tuned-flan-t5-small-on-the-usmle-dataset-b21d620fa3b3 -
   a medical FLAN-T5-small fine-tune uses the "summarize:" prefix, -100 label markers, and batched
   mapping; confirms the prefix + label handling is standard for medical seq2seq data prep.
