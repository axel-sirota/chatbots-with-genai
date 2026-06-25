# Module 5 Video 6: Prepare the Classification Data - Build Plan

sub_folders: [app, notebooks, slides]
slug: classification-data

## Context

Module 5 fills the optional specialist slots Module 4 left open: a fine-tuned summarizer and a
fine-tuned classifier. Videos 3 to 5 built and checked the first specialist, the FLAN-T5 summarizer:
video 3 added `medassist/specialists/data_summ.py` `load_summ_data(...)` (trainer-ready input/target
pairs), video 4 added `train_summarizer(...)` (FLAN-T5 + LoRA, SEQ_2_SEQ_LM), and video 5 added
`summarize(...)` (isolated inference, read by eye). That is one whole specialist, end to end. Now we
start the SECOND specialist, the classifier, and it is the OTHER main fine-tuning shape.

This video is the first build step toward that classifier. Before we can train anything (video 7), we
need DATA in the exact shape an encoder classifier expects, and that shape is DIFFERENT from the
summarizer's. A classifier is not sequence-to-sequence: it is an encoder (DistilBERT) with a small
classification head, so its training data is text/label pairs, where the label is a single INTEGER
class index, not a target string. There is no target sequence and no `text_target=` lane here. Only
the `text` is tokenized; the `label` is an integer the head learns to predict. This video adds
`medassist/specialists/data_clf.py` `load_clf_data(...)`, which loads such pairs, defines the explicit
label set, and tokenizes the text into `input_ids` + `attention_mask` alongside an integer `label`
column, returning the dataset plus the `labels` list and the `id2label` / `label2id` maps the head
will need.

The label set is deliberately the three retrieval sources from Module 4 routing, `["local", "remote",
"web"]`, so this classifier can later assist `agent/routing.py` `route_source` (the classifier tags a
question with where its answer should come from). That is why the labels are concrete and ordered: the
ORDER is the contract the head learns.

The key insight the learner leaves with: a fine-tune is only as good as its data, and the data SHAPE
follows the model shape. A seq2seq summarizer needs input/target token pairs (two tokenization lanes);
an encoder classifier needs tokenized text plus an integer label and a fixed label mapping (one
tokenization lane plus a label-encoding lane). Get the label mapping wrong, or let its order drift
between training and inference, and the head learns the right index but you decode it to the wrong
class. The mapping is not cosmetic; it is a contract that must be defined once and reused everywhere.

**Coordination with Video 5**: Video 5 hands forward `medassist/specialists/summarizer.py`
`summarize(text)` (isolated LoRA-summarizer inference) on top of video 3's `data_summ.py` and video 4's
`train_summarizer.py`. So `before/app` of this video equals Video 5 `after/app` byte-for-byte.
`app_artifact_in` of this video equals `app_artifact_out` of Video 5: the summarizer specialist trio
(`specialists/data_summ.py` `load_summ_data`, `specialists/train_summarizer.py` `train_summarizer`,
`specialists/summarizer.py` `summarize`), plus the inherited Module 2 to 4 spine (`agent/medassist.py`
`build_medassist` with its OPTIONAL specialist slots, `agent/routing.py` `route_source`,
`medassist/llm/client.py` `chat`, `config`). This video does NOT touch the agent, routing, or the UI;
it adds a sibling data module under `specialists/`.

**Coordination with Video 7**: This video hands forward `medassist/specialists/data_clf.py`
`load_clf_data(tokenizer=None, rows=None, max_length=64) -> (Dataset, labels)` and the module
constants `LABELS = ["local", "remote", "web"]`, `ID2LABEL`, and `LABEL2ID`. Video 7
(finetune-classifier) consumes `load_clf_data(tokenizer=tok)` directly: it loads the DistilBERT
tokenizer, calls `load_clf_data` to get the tokenized dataset and the `labels` list, builds
`AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=len(labels), id2label=...,
label2id=...)`, wraps it with a `SEQ_CLS` LoRA config, and passes the dataset plus
`DataCollatorWithPadding(tokenizer)` to a `Trainer`. The integer `label` column this video produces is
exactly what that Trainer reads as the supervision signal, and the `labels` order is what builds the
head's `num_labels` and `id2label`. So this video's `app_artifact_out` is video 7's
`app_artifact_in`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). No model call and no
  training run this video; we only load and tokenize data plus encode labels, so the notebook runs
  offline once the tokenizer is cached.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist (from Module 2 on), but this
  video makes NO LLM call. The work here is HF `datasets` plus a DistilBERT tokenizer, not a chat call.
- **Library choices** (web-verified, June 2026): Hugging Face `datasets` (`Dataset.from_list`,
  `.map(tokenize, batched=True)`), `transformers` (`AutoTokenizer` for DistilBERT). No `sentencepiece`
  this video: DistilBERT uses a WordPiece tokenizer, not the SentencePiece one FLAN-T5 needed in video
  3. No `peft` or `torch` training code this video (that is video 7). The classification preprocess is
  the standard HF text-classification recipe: `tokenizer(batch["text"], truncation=True)` mapped
  batched, with the label kept as an integer column.
- **Dataset / source choices**: in production, a medical text-classification set loaded via
  `datasets.load_dataset(...)` (for example subject-tagged questions from `openlifescienceai/medmcqa`
  or items from `lavita/medical-qa-datasets`, mapped to {text, label}). In the unit layer and the
  notebook we use a TINY offline fixture of medical question -> routing-label pairs (the built
  `_FIXTURE_ROWS`), so the lesson is fast and offline; the tokenized shape and the label maps are
  identical either way. Large corpora are never copied into the app; they are referenced from
  repo-root `assets/` or loaded from the HF Hub.
- **App artifact**: carried IN = the summarizer specialist trio (`specialists.data_summ.load_summ_data`,
  `specialists.train_summarizer.train_summarizer`, `specialists.summarizer.summarize`) and the
  `specialists` package, plus `agent.routing.route_source`, `agent.medassist.build_medassist`, `config`.
  Produced OUT = `medassist.specialists.data_clf.load_clf_data` and the module constants
  `medassist.specialists.data_clf.LABELS`, `ID2LABEL`, `LABEL2ID`.
- **Diagram index**:
  - Diagram slug: `clf-data-pipeline.mmd`
  - Diagram path: `plans/module5/video_6/diagrams/clf-data-pipeline.mmd`
  - Description: a left-to-right data pipeline for encoder-classifier data, drawn to CONTRAST with
    video 3's two-lane seq2seq pipeline. START: a box "raw medical rows" holding two example rows, each
    a {text: a medical question, label: a routing class as a STRING} (for example "What does my
    uploaded lab report say about my cholesterol?" -> "local"; "What are the symptoms of pneumonia?" ->
    "remote"). Show two source options feeding this box: a solid arrow from "MedMCQA / lavita medical
    QA via datasets.load_dataset(...)" (production) and a dashed arrow from "tiny offline fixture"
    (notebook / unit layer), both producing the SAME {text, label-string} shape. Off to the side, draw
    a small fixed box "LABELS = [local, remote, web]" with the mapping "label2id: local->0, remote->1,
    web->2" and "id2label: 0->local, 1->remote, 2->web", captioned "defined ONCE, reused by training
    and inference". NEXT: a "preprocess(batch)" box that SPLITS into exactly two lanes (NOT the
    seq2seq two-text lanes): (1) TEXT lane -> "tokenizer(text, truncation=True)" -> produces input_ids
    + attention_mask (note: NO task prefix, NO text_target, just the question); (2) LABEL lane ->
    "label2id[label_string]" -> produces a single INTEGER label. MERGE: a "tokenized row" box with
    three fields input_ids, attention_mask, and label (an int, e.g. 0), and a note "label stays a
    single integer; the head predicts this index". END: an arrow into a faded box "Trainer +
    AutoModelForSequenceClassification (video 7)" with a small note "head built with num_labels=3 and
    id2label/label2id; DataCollatorWithPadding pads input_ids per batch". Add a contrast callout
    comparing to video 3: "summarizer = two TEXT lanes (input vs text_target); classifier = one text
    lane + one integer label". Caption the punchline: same {text, label} in, trainer-ready
    {input_ids, attention_mask, label-int} out; the label is encoded by a fixed mapping, not a target
    sequence.

## App Delta

What `before/app/` already contains (== Video 5 `after/app/`, byte-for-byte):
- `medassist/specialists/__init__.py` (the specialists package, added in video 2).
- `medassist/specialists/baseline.py` -> `generalist_baseline(...)` and `TaskResult` (the felt-pain
  generalist baseline from video 2).
- `medassist/specialists/data_summ.py` -> `load_summ_data(...)` and `SUMM_PREFIX` (video 3).
- `medassist/specialists/train_summarizer.py` -> `train_summarizer(...)` (video 4, FLAN-T5 + LoRA).
- `medassist/specialists/summarizer.py` -> `summarize(text)` (video 5, isolated inference).
- The inherited Module 2 to 4 spine: `medassist/llm/client.py` `chat()`, `medassist/agent/medassist.py`
  `build_medassist(...)` (with the OPTIONAL specialist slots this module fills in video 9),
  `medassist/agent/routing.py` `route_source(...)` (the routing the classifier will later assist),
  `medassist/app.py` `respond()` driving the Gradio UI, the RAG / memory / guardrails / tracing /
  budget modules, `config`.

What `after/app/` must add this video (one new file, `medassist/specialists/data_clf.py`):
- Module constants `LABELS = ["local", "remote", "web"]` (the three Module 4 routing sources, the
  explicit label set), `ID2LABEL = {i: label for i, label in enumerate(LABELS)}`, and
  `LABEL2ID = {label: i for i, label in enumerate(LABELS)}` (the label-encoding contract the head and
  inference both reuse).
- A tiny offline fixture `_FIXTURE_ROWS`: a short list of {text, label} medical question -> routing
  label rows (local-document questions, general-knowledge questions, current-events questions),
  standing in for MedMCQA / lavita medical QA in the notebook and unit layer.
- NEW function `load_clf_data(tokenizer=None, rows=None, max_length=64) -> (datasets.Dataset, list)`:
  - builds `int_rows = [{"text": r["text"], "label": LABEL2ID[r["label"]]} for r in source_rows]`
    where `source_rows = rows if rows is not None else _FIXTURE_ROWS` (so production can pass rows
    mapped from `datasets.load_dataset(...)`, while the fixture keeps the unit layer offline), then
    `dataset = Dataset.from_list(int_rows)` (the label is already an integer here).
  - if `tokenizer is None`, returns `(dataset, list(LABELS))` so the {text, label-int} pairs and the
    label set are INSPECTABLE (V6.2).
  - otherwise defines `tokenize(batch)` that returns `tokenizer(batch["text"], truncation=True,
    max_length=max_length)` (the single TEXT lane, no prefix, no text_target), returns
    `(dataset.map(tokenize, batched=True), list(LABELS))` (the integer `label` column rides along,
    untouched, ready for the Trainer in video 7) (V6.1 / V6.3).
- No change to `baseline.py`, `data_summ.py`, `train_summarizer.py`, `summarizer.py`, the agent,
  routing, the UI, RAG, memory, guardrails, config, or the LiteLLM client. The Gradio UI keeps running
  unchanged; this video only adds a data module the classifier trainer (video 7) will consume.

Beat 4 builds on the Video 5 artifacts by exact name: `data_clf.py` is a SIBLING of `data_summ.py`
(and of `baseline.py`, `train_summarizer.py`, `summarizer.py`) inside the SAME
`medassist/specialists/` package, and its `LABELS` are the three sources `agent/routing.py`
`route_source` already uses. The new `load_clf_data` is what video 7's `train_classifier` calls by
exact name.

app_artifact_in: `medassist.specialists.summarizer.summarize`,
`medassist.specialists.train_summarizer.train_summarizer`,
`medassist.specialists.data_summ.load_summ_data`, the `medassist.specialists` package,
`medassist.agent.routing.route_source`, `medassist.agent.medassist.build_medassist` (optional
specialist slots), `config`
app_artifact_out: `medassist.specialists.data_clf.load_clf_data`,
`medassist.specialists.data_clf.LABELS`, `medassist.specialists.data_clf.ID2LABEL`,
`medassist.specialists.data_clf.LABEL2ID`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(prepare and format the classification data into trainer-ready text/label pairs):
- Slide 1: Title hook - "Prepare the Classification Data." Subtitle: the second specialist needs a
  different data shape.
- Slide 2: The problem felt - we just built the summarizer end to end. Now we want a classifier to tag
  each question with where its answer should come from (local doc, remote corpus, live web). But an
  encoder classifier cannot learn from raw text plus a string label. It needs tokenized text plus an
  INTEGER label and a fixed label mapping. Get the data shape wrong and training in the next video
  fails or learns the wrong class.
- Slide 3: The concept and the data - text = a medical question; label = one of three routing classes,
  encoded to an integer 0/1/2 by a fixed `label2id`. The source is a medical text-classification set
  (MedMCQA or a medical QA set) via `datasets.load_dataset`; in the notebook we use a tiny offline
  fixture with the same shape. Present `clf-data-pipeline.mmd` (one text lane plus one label-encoding
  lane, contrasted with the summarizer's two text lanes).
- Slide 4: The shape gotcha - the classifier data is NOT seq2seq: there is no target sequence and no
  `text_target=`. You tokenize only the text into `input_ids` + `attention_mask`, and the `label` stays
  a single integer the head will predict. The `id2label` / `label2id` mapping is a CONTRACT defined
  once and reused by both training (video 7) and inference (video 8); if its order drifts you decode
  the right index to the wrong class.
- Slide 5: The bridge into the build - we add `medassist/specialists/data_clf.py` `load_clf_data(...)`
  (a sibling of video 3's `data_summ.py`), with `LABELS` = the three Module 4 routing sources. Next
  video feeds this exact dataset and label set to a DistilBERT encoder plus a classification head with
  LoRA (SEQ_CLS), the other main fine-tuning shape.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_6/before/notebooks/classification_data.ipynb`
- **After notebook (solved)**:    `module_5/video_6/after/notebooks/classification_data.ipynb`
- **Before app (full copy)**:     `module_5/video_6/before/app/`  (== Video 5 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_6/after/app/`   (adds specialists/data_clf.py: LABELS + ID2LABEL + LABEL2ID + load_clf_data)
- **Before slides (HTML deck)**:  `module_5/video_6/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - text + string label is not trainer-ready | 5 min | Problem markdown + naive "feed raw row" demo (runnable) |
| Section 2: The data-pipeline diagram (text lane + label-encoding lane) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - tokenize one question, encode one label | 8 min | Beat 3, live-fill # None |
| Section 4: App build - load_clf_data in specialists/data_clf.py | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 7 | 3 min | Markdown |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (prepare and format the classification data into trainer-ready text/label
pairs), taught with the full 4-beat arc. Setup cells are fully runnable in both before and after.
Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Prepare the Classification Data 🏷️

We just built our first specialist end to end: a fine-tuned FLAN-T5 summarizer that condenses medical
passages. Now we start the SECOND specialist, a classifier that tags each question with where its
answer should come from (a local document, the remote corpus, or the live web). This is the OTHER main
fine-tuning shape, and it needs a different kind of data.

A classifier is not sequence-to-sequence. It is an encoder (DistilBERT) with a small classification
head, so before we can train it (next video) we need DATA in the shape that head expects: text/label
pairs, where the label is a single INTEGER class index, not a target string.

In this video you will:
- Feel why a clean list of (question, label-string) rows is NOT yet trainable data for an encoder
  classifier.
- Learn the classification tokenization shape: tokenize ONLY the text into `input_ids` +
  `attention_mask`, keep the `label` as a single integer, and define a fixed `id2label` / `label2id`
  mapping the head and inference both reuse.
- Build `load_clf_data(...)` in `medassist/specialists/data_clf.py`, a sibling of the `data_summ.py`
  we wrote in video 3, that loads medical (question -> routing label) pairs and returns a tokenized
  Hugging Face `Dataset` plus the explicit label set, ready for the classifier Trainer.

The big idea: the data shape follows the model shape. The summarizer needed two TEXT lanes (input and
text_target); the classifier needs one text lane plus an integer label and a fixed label mapping. That
mapping is a contract, not a cosmetic detail.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the Hugging Face data stack for this video: `datasets` (to build and map the dataset) and
`transformers` (for the DistilBERT tokenizer). Note we do NOT need `sentencepiece` this time: DistilBERT
uses a WordPiece tokenizer, not the SentencePiece tokenizer FLAN-T5 needed in video 3. We make NO model
call and run NO training this video, so we do not need the OpenAI key here; we only load and tokenize
data and encode labels. These setup cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q datasets transformers
```

## Cell 3 - Code: Imports + tokenizer load (runnable setup)

```python
import os

# Keep the tokenizer load fast and offline-friendly; quiet the tokenizers fork warning.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datasets import Dataset
from transformers import AutoTokenizer

# The classifier base is a compact encoder, DistilBERT. We load ITS tokenizer so the text is tokenized
# exactly the way the model (next video) will read it. distilbert-base-uncased is small and fast.
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
print("tokenizer ready:", tokenizer.__class__.__name__)
```

## Cell 4 - Code: The label set and a tiny medical classification fixture (runnable setup)

```python
# The label set IS the three Module 4 routing sources, so this classifier can later assist routing.
# The ORDER is the contract: it fixes which integer each class maps to, for both training and inference.
LABELS = ["local", "remote", "web"]
ID2LABEL = {i: label for i, label in enumerate(LABELS)}     # 0->local, 1->remote, 2->web
LABEL2ID = {label: i for i, label in enumerate(LABELS)}     # local->0, remote->1, web->2

# A few medical (question -> routing label) rows standing in for a real medical classification set
# (e.g. MedMCQA or a medical QA set via datasets.load_dataset(...)). The tiny fixture keeps the notebook
# fast and offline. The SHAPE is the point: each row is {"text": <question>, "label": <class string>}.
FIXTURE_ROWS = [
    {"text": "What does my uploaded lab report say about my cholesterol?", "label": "local"},
    {"text": "What are the symptoms of pneumonia?", "label": "remote"},
    {"text": "What is the latest CDC guidance on flu vaccines this season?", "label": "web"},
]
print(len(FIXTURE_ROWS), "rows; labels:", LABELS)
```

## Cell 5 - Markdown: Beat 1 - the problem (text + string label is not trainer-ready)

```markdown
## Section 1: The problem - a question and a word are not trainable data

We have nice (question, label) rows. It is tempting to think we are done. But an encoder classifier
does not read strings, and its head does not read the word "local": it reads tokenized `input_ids` and
predicts an INTEGER class index. So a row like {"text": ..., "label": "local"} is not trainable yet on
two counts: the text is not tokenized, and the label is a string the head cannot use. We have to
tokenize the text and ENCODE the label to an integer through a fixed mapping. And that mapping must be
the SAME one we use later at inference, or the head learns index 0 and we decode 0 to the wrong class.

<!-- on camera: stress that "I have my questions and my labels" is NOT trainable data yet. The trainer
needs input_ids/attention_mask and an integer label. Show the gap by reading a model-ready field off a
raw row and failing, and by pointing out the label is still a string. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# A raw row is a question string and a label string. The trainer wants tokenized text and an int label.
raw = FIXTURE_ROWS[0]
print("raw keys:", list(raw.keys()))                 # ['text', 'label']
print("has input_ids?", "input_ids" in raw)          # False - text not tokenized
print("label value:", repr(raw["label"]))            # 'local' - a STRING, not an int the head can use
# So we cannot hand this to the classifier Trainer yet. We must tokenize the text AND encode the label
# to an integer via a fixed mapping. That is what the rest of this notebook builds.
```

## Cell 7 - Markdown: Beat 2 - the data-pipeline diagram

```markdown
## Section 2: The classification data pipeline (diagram first)

Before any code: here is the whole pipeline, and notice how it differs from the summarizer's. Raw
{text, label} rows (from MedMCQA / a medical QA set, or our fixture) flow into a `preprocess` step that
splits into just two simple lanes. The TEXT lane tokenizes the question into `input_ids` +
`attention_mask` (no task prefix, no text_target, just the question). The LABEL lane encodes the class
string to an integer through `label2id`. The two lanes merge into a trainer-ready row: tokenized text
plus a single integer `label`. Off to the side sits the fixed `LABELS` list and its `id2label` /
`label2id` maps, defined once and reused by both training and inference.

<!-- DIAGRAM: clf-data-pipeline -->

The diagram contrasts directly with video 3's summarizer pipeline: the summarizer had two TEXT lanes
(input tokenized with a prefix, target tokenized through text_target=); the classifier has one text
lane plus one label-encoding lane. The output row carries input_ids, attention_mask, and a single
integer label, ready for the Trainer in the next video (whose model is built with num_labels=3 and the
same id2label/label2id, and whose DataCollatorWithPadding pads input_ids per batch).
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (tokenize one question, encode one label)

```markdown
## Section 3: Isolated demo - one question, one label

Let's process a SINGLE (question, label) row by hand to see the two lanes. We will tokenize the question
text through the normal tokenizer call, then encode the label string to an integer through `label2id`,
and look at the fields we get. Nothing here knows about MedAssist yet; this is just the tokenizer and
the mapping in isolation, so the asymmetry with the summarizer is obvious: there is NO target sequence,
only an integer label.

<!-- on camera: show the tokenizer call producing input_ids + attention_mask from the question; show
label2id turning the string "local" into the integer 0; point out there is no text_target lane here.
Decode a couple of input ids back to text so it is concrete, and round-trip the label back through
id2label to show the mapping is reversible. -->
```

## Cell 9 - Code: Beat 3 - tokenize the question text (bare # None)

```python
# Tokenize the TEXT side of one row: just the question, no prefix, no text_target.
# 1. enc = tokenizer(FIXTURE_ROWS[0]["text"], max_length=64, truncation=True)
# 2. print(list(enc.keys()))                          # input_ids, attention_mask (NO labels lane)
# 3. print("first 8 input ids:", enc["input_ids"][:8])
# 4. print("decoded:", tokenizer.decode(enc["input_ids"], skip_special_tokens=True))  # back to the question
# None
```

## Cell 10 - Code: Beat 3 - encode the label to an integer (bare # None)

```python
# Encode the LABEL side: turn the class string into the integer the head will predict.
# 1. label_str = FIXTURE_ROWS[0]["label"]             # 'local'
# 2. label_int = LABEL2ID[label_str]                  # 0 - a single integer, not a sequence
# 3. print(label_str, "->", label_int)
# 4. print("round-trip via id2label:", ID2LABEL[label_int])   # 0 -> 'local' (the mapping is reversible)
# None
```

## Cell 11 - Markdown: Beat 3 - assemble one trainer-ready row

```markdown
Now assemble the trainer-ready row from the two lanes: take `input_ids` and `attention_mask` from the
text encoding, and set `label` to the encoded integer. That single dict is exactly one row the
classifier Trainer can read. The full loader just does this for every row in a batch, keeping the label
as an integer column the head learns to predict.

<!-- on camera: build the row dict with input_ids, attention_mask, and an integer label; note that the
label is one int, not a token sequence; this row is the unit the classifier Trainer consumes. -->
```

## Cell 12 - Code: Beat 3 - assemble the row (bare # None)

```python
# Combine the two lanes into one trainer-ready row.
# 1. row = {
#        "input_ids": enc["input_ids"],
#        "attention_mask": enc["attention_mask"],
#        "label": LABEL2ID[FIXTURE_ROWS[0]["label"]],   # label = a single integer
#    }
# 2. print(sorted(row.keys()))                          # ['attention_mask', 'input_ids', 'label']
# 3. print("label is int:", isinstance(row["label"], int), "value:", row["label"])
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build load_clf_data in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/specialists/data_clf.py`, a sibling of
the `data_summ.py` we wrote in video 3 inside the same `specialists/` package. We package the whole
pipeline into one function, `load_clf_data(tokenizer=None, rows=None, max_length=64)`, plus the module
constants `LABELS = ["local", "remote", "web"]`, `ID2LABEL`, and `LABEL2ID`:
- it encodes each row's string label to an integer through `LABEL2ID` and builds a
  `Dataset.from_list(...)` of {text, label-int} rows (from `rows` if given, else the tiny built-in
  fixture, so production can pass `datasets.load_dataset(...)` rows while the unit layer stays offline),
- if no tokenizer is given it returns `(dataset, list(LABELS))` so the pairs and the label set stay
  inspectable,
- otherwise it runs `dataset.map(tokenize, batched=True)` where `tokenize` tokenizes only the text
  (the integer `label` column rides along untouched), and returns `(tokenized, list(LABELS))`.

<!-- on camera: emphasize this is a SIBLING of video 3's specialists/data_summ.py; the LABELS list is
the three Module 4 routing sources and its ORDER is the contract the head learns; the label is encoded
once via LABEL2ID; the tokenizer-is-None branch keeps the pairs inspectable; only the text is tokenized
(no text_target). This exact dataset and label set are what video 7's train_classifier will consume. -->
```

## Cell 14 - Code: Beat 4 - module constants + label-encoded raw branch (bare # None)

```python
# In medassist/specialists/data_clf.py - the label constants and the raw (inspectable) branch.
# LABELS = ["local", "remote", "web"]                 # the three Module 4 routing sources; ORDER is the contract
# ID2LABEL = {i: label for i, label in enumerate(LABELS)}
# LABEL2ID = {label: i for i, label in enumerate(LABELS)}
#
# def load_clf_data(tokenizer=None, rows=None, max_length=64):
#     from datasets import Dataset
#     source_rows = rows if rows is not None else FIXTURE_ROWS          # production passes load_dataset rows
#     int_rows = [{"text": r["text"], "label": LABEL2ID[r["label"]]} for r in source_rows]  # encode labels
#     dataset = Dataset.from_list(int_rows)
#     if tokenizer is None:
#         return dataset, list(LABELS)                                 # raw pairs + labels stay inspectable (V6.2)
#     ...                                                              # tokenized branch in the next cell
# None
```

## Cell 15 - Code: Beat 4 - the tokenize lane and map (bare # None)

```python
# The tokenize function: the single TEXT lane over a whole BATCH, then map it across the dataset.
#     def tokenize(batch):
#         return tokenizer(batch["text"], truncation=True, max_length=max_length)   # text only; no text_target
#
#     tokenized = dataset.map(tokenize, batched=True)   # adds input_ids + attention_mask; label rides along
#     return tokenized, list(LABELS)                    # the label set builds num_labels/id2label in video 7
# None
```

## Cell 16 - Markdown: Beat 4 - run the loader both ways

```markdown
Run `load_clf_data` both ways to confirm the contract, with no training and no model call. With no
tokenizer it returns inspectable {text, label-int} rows plus the label set. With the DistilBERT
tokenizer it returns rows carrying `input_ids` and `attention_mask` alongside the integer `label`
column, plus the same label set. This is exactly what the unit test for this video checks and what the
Trainer in the next video reads.

<!-- on camera: call load_clf_data() with no tokenizer and print a row (text + integer label) and the
labels; call it with the tokenizer and print the column names (input_ids, attention_mask, label) and the
labels. This is the trainer-ready shape and the label contract the head needs. -->
```

## Cell 17 - Code: Beat 4 - verify the loader contract (bare # None)

```python
# Verify both branches of load_clf_data (no training, no model call).
# 1. raw_ds, labels = load_clf_data()                  # no tokenizer -> inspectable rows + labels
# 2. print("raw columns:", raw_ds.column_names, "labels:", labels); print("row 0:", raw_ds[0])
# 3. tok_ds, labels = load_clf_data(tokenizer=tokenizer)   # with tokenizer -> trainer-ready shape
# 4. cols = set(tok_ds.column_names)
# 5. print("tokenized columns:", sorted(cols))
# 6. assert {"input_ids", "attention_mask", "label"} <= cols   # text tokenized, integer label present
# 7. assert labels == ["local", "remote", "web"]      # the label set / order is the contract for the head
# None
```

## Cell 18 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: trainer-ready classification data

You turned clean (question, label) rows into a tokenized Hugging Face `Dataset` an encoder classifier
can read, plus the explicit label set. The shape is the lesson: tokenize ONLY the text into `input_ids`
+ `attention_mask`, keep the `label` as a single INTEGER encoded through a fixed `label2id`, and carry
the `LABELS` list so the next video can build the head. We packaged it as `load_clf_data(...)` in
`medassist/specialists/data_clf.py`, a sibling of video 3's `data_summ.py`, with a tokenizer-is-None
branch that keeps the rows inspectable and a fixture that keeps the unit layer offline.

Production take-homes:
- The label mapping is a CONTRACT, not a cosmetic detail. The head learns to predict integer indices,
  so `id2label` / `label2id` must be defined once and reused identically at training (video 7) and at
  inference (video 8). If the order drifts, the head predicts the right index but you decode it to the
  wrong class, or you get generic "LABEL_0" names. Save the mapping into the model config and reuse it.
- Watch class imbalance. A medical classifier trained on a skewed set will over-predict the majority
  class. In production, check the per-class counts and consider stratified sampling or class weights;
  a single accuracy number can hide a class the model never gets right.
- A classifier is NOT seq2seq. There is no target sequence and no `text_target=` here: only the text is
  tokenized, and the label stays one integer. Sending the label through the seq2seq path (as a token
  sequence) is a common copy-paste bug when you move from a summarizer recipe to a classifier recipe.
- Keep the data module provider-agnostic and offline-testable. `load_clf_data` takes an optional `rows`
  argument so production can pass `datasets.load_dataset("openlifescienceai/medmcqa")` rows mapped to
  {text, label} while tests and the notebook use a tiny fixture; the tokenized shape and the label maps
  are identical either way.

Next video: we feed this exact dataset and label set to a DistilBERT encoder with a classification head,
adapted with LoRA (`TaskType.SEQ_CLS`). PEFT freezes the encoder body, trains the small adapters, and
keeps the new head trainable (its `modules_to_save`), then saves and reloads the adapters - the second
specialist, and the other main fine-tuning shape.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (prepare trainer-ready classification text/label pairs)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 5 after/app recorded (byte-for-byte); app_artifact_in == Video 5 app_artifact_out
- [ ] Colab setup: install (datasets + transformers) + imports + DistilBERT tokenizer load, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (clf-data-pipeline), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (tokenize one question, encode one label), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds specialists/data_clf.py (LABELS + ID2LABEL + LABEL2ID + load_clf_data)
- [ ] Beat 4 references the prior app artifact by exact name (specialists package + data_summ.py sibling)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: HF datasets + transformers; DistilBERT WordPiece (no sentencepiece); no LLM call, no training this video
- [ ] Classification shape taught: text tokenized only, label kept as an integer, fixed id2label/label2id contract
- [ ] Library paths web-verified current stable (datasets .map batched, AutoTokenizer DistilBERT, DataCollatorWithPadding downstream)
- [ ] Recording timing reasonable for one video (~34 min)
- [ ] Bridges to Video 7 (DistilBERT + LoRA SEQ_CLS Trainer over this dataset and label set) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/docs/transformers/en/tasks/sequence_classification - the canonical HF text
   classification recipe: a dataset has a `text` field and an integer `label`; preprocess by
   `tokenizer(examples["text"], truncation=True)` mapped with `batched=True`, collate with
   `DataCollatorWithPadding`, and load the model with `AutoModelForSequenceClassification` carrying
   `id2label` / `label2id`. Confirms tokenizing only the text, keeping the integer label, and the
   label-mapping contract that load_clf_data produces.
2. https://huggingface.co/docs/datasets/process - the datasets `.map(function, batched=True)` pattern
   applies a tokenize function across batches efficiently; non-tokenized columns (the integer `label`)
   ride along untouched. Confirms the dataset build/map mechanic and that the label column survives map.
3. https://discuss.huggingface.co/t/errors-with-label2id-id2label-with-muticlass-classification - a
   common failure is an inconsistent or missing id2label/label2id mapping, which yields wrong or generic
   "LABEL_0" class names at inference. Supports the take-home that the label mapping is a contract that
   must be defined once and reused at training and inference (saved into the model config).
4. https://huggingface.co/distilbert/distilbert-base-uncased - DistilBERT is a smaller, faster encoder
   distilled from BERT, the standard compact encoder for text classification; its tokenizer is WordPiece,
   loaded via AutoTokenizer.from_pretrained("distilbert-base-uncased"). Confirms the encoder/tokenizer
   choice and that no SentencePiece dependency is needed (unlike FLAN-T5 in video 3).
5. https://huggingface.co/datasets/openlifescienceai/medmcqa - MedMCQA is a large-scale medical
   multiple-choice QA dataset covering 21 subjects and 194k+ questions, loadable via
   datasets.load_dataset; a real medical-question source whose subject tags can map to class labels, the
   production source the tiny routing-label fixture stands in for with the identical {text, label} shape.
6. https://huggingface.co/datasets/lavita/medical-qa-datasets - a curated collection of medical QA
   datasets on the HF Hub, another production source for medical-question rows mapped to {text, label};
   supports the provider-agnostic loader (rows= passes real load_dataset rows; fixture keeps tests offline).
7. https://arxiv.org/abs/2510.09015 - Fine-Tuning LLMs on Small Medical Datasets: Text Classification
   and Normalization Effectiveness on Cardiology reports and Discharge records - fine-tuning on small
   medical classification sets is effective but sensitive to class imbalance; supports the take-home to
   check per-class counts and consider stratified sampling or class weights rather than trusting a single
   accuracy number.


