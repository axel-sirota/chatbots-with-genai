# Module 5 Video 7: Fine-Tune the Classifier with LoRA - Build Plan

sub_folders: [app, notebooks, slides]
slug: finetune-classifier

## Context

Module 5 fills the optional specialist slots Module 4 left open: a fine-tuned summarizer and a
fine-tuned classifier. The first specialist is now done end to end: video 3 prepared the seq2seq
summarization data (`specialists/data_summ.py` `load_summ_data`), video 4 trained the FLAN-T5
summarizer with LoRA (`specialists/train_summarizer.py` `train_summarizer`), and video 5 checked it
in isolation (`specialists/summarizer.py` `summarize`). We then turned to the SECOND specialist: video
6 prepared the classification data, adding `medassist/specialists/data_clf.py` `load_clf_data(...)`
plus the explicit label set `LABELS = ["local", "remote", "web"]` (the three retrieval sources, so the
classifier can later assist `agent/routing.route_source`) with `ID2LABEL` / `LABEL2ID` maps. That gave
us text/label pairs tokenized into `input_ids`, `attention_mask`, and an integer `label` column.

This video trains the second specialist: a compact ENCODER (DistilBERT) with a classification head,
adapted with LoRA. It teaches the OTHER main fine-tuning shape, side by side with the seq2seq
summarizer of video 4. Where the summarizer was `TaskType.SEQ_2_SEQ_LM` (an encoder-decoder that
GENERATES text, target_modules `["q", "v"]`), the classifier is `TaskType.SEQ_CLS` (an encoder body
plus a small head that PREDICTS one of N labels, target_modules `["q_lin", "v_lin"]`). The key teaching
beat is what SEQ_CLS trains: the encoder body is frozen, the LoRA adapters on the attention q/v
projections train, AND the classification head trains too. The head is randomly initialized (a fresh
encoder has no task head), so it MUST be learned; PEFT keeps it trainable for SEQ_CLS via its
`modules_to_save`, and saves it alongside the adapter so the reloaded model predicts correctly. This
video adds `medassist/specialists/train_classifier.py` `train_classifier(data, labels, out_dir)`.

The key insight the learner leaves with: fine-tuning is not one recipe. The task type drives the
shape. A seq2seq model adapts its q/v projections and generates; an encoder classifier adapts its q/v
projections AND learns a brand new head on top of a frozen body. For SEQ_CLS, "train only the adapters"
is not the whole story; the head trains too, because it starts random and there is nothing to adapt
until it is learned.

**Coordination with Video 6**: Video 6 hands forward `medassist/specialists/data_clf.py`
`load_clf_data(tokenizer=None, rows=None, max_length=64) -> (Dataset, labels)`, the module constants
`LABELS` / `ID2LABEL` / `LABEL2ID`, and the offline `_FIXTURE_ROWS`. So `before/app` of this video
equals Video 6 `after/app` byte-for-byte. `app_artifact_in` of this video equals `app_artifact_out` of
Video 6: `medassist.specialists.data_clf.load_clf_data` and `medassist.specialists.data_clf.LABELS`,
plus the inherited Module 2-4 symbols and the video 3-5 summarizer trio (`load_summ_data`,
`train_summarizer`, `summarize`). Video 7 consumes `load_clf_data(tokenizer=tok)` directly to get the
tokenized dataset, and consumes `LABELS` to set `num_labels`, `id2label`, and `label2id` for the head.

**Coordination with Video 8**: This video hands forward `medassist/specialists/train_classifier.py`
`train_classifier(data, labels, out_dir, config=None)` and the `ClassifierTrainConfig` dataclass. Video
8 (check-classifier) consumes the SAVED adapter dir: it reloads with
`base = AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=len(labels), id2label,
label2id)` then `PeftModel.from_pretrained(base, adapter_dir)`, runs a forward pass, softmaxes the
logits, and maps `id2label[argmax]` to a label + confidence (`specialists/classifier.py` `classify`).
So this video's `app_artifact_out` (the saved adapter artifact + the training function) is video 8's
`app_artifact_in`. Video 9 then registers `classify` as an agent tool to assist routing.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). The training in this
  video is a SMOKE-TRAIN: a few CPU steps on the tiny fixture from video 6, not a full GPU run. It runs
  offline once the DistilBERT base + tokenizer are cached.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist (from Module 2 on), but this
  video makes NO LLM call. The work here is HF `transformers` + `peft` training of a LOCAL encoder, not
  a chat call.
- **Library choices** (web-verified, June 2026): `peft` (`LoraConfig`, `get_peft_model`,
  `TaskType.SEQ_CLS`, `PeftModel`), `transformers` (`AutoModelForSequenceClassification`,
  `AutoTokenizer`, `Trainer`, `TrainingArguments`, `DataCollatorWithPadding`), `torch`, `datasets`
  (from video 6, via `load_clf_data`). Validated against peft 0.19.1 + transformers 5.12.1: PEFT 0.19
  does NOT auto-infer `target_modules` for DistilBERT, so the attention projection names `["q_lin",
  "v_lin"]` are passed explicitly. transformers 5.x `TrainingArguments` use `eval_strategy` (not the
  removed `evaluation_strategy`) and `use_cpu` (not `no_cuda`); the smoke path passes `report_to=[]`,
  `save_strategy="no"`, and a few `max_steps`.
- **Dataset / source choices**: the tokenized dataset from video 6's `load_clf_data(tokenizer=tok)`
  over the tiny offline `_FIXTURE_ROWS` (medical question -> source-label pairs). In production this
  swaps for a real medical text-classification set via `datasets.load_dataset(...)`; the tokenized
  shape and the label maps are identical either way. Large corpora are never copied into the app.
- **App artifact**: carried IN = `medassist.specialists.data_clf.load_clf_data`,
  `medassist.specialists.data_clf.LABELS`. Produced OUT =
  `medassist.specialists.train_classifier.train_classifier` and the
  `medassist.specialists.train_classifier.ClassifierTrainConfig` dataclass.
- **Diagram index**:
  - Diagram slug: `clf-lora-anatomy.mmd`
  - Diagram path: `plans/module5/video_7/diagrams/clf-lora-anatomy.mmd`
  - Description: a contrast-and-anatomy diagram of the encoder-classifier LoRA shape, drawn next to
    the seq2seq summarizer shape so the two fine-tuning shapes sit side by side. TOP, a small two-box
    legend contrasting the shapes: LEFT box "Summarizer (video 4): TaskType.SEQ_2_SEQ_LM, FLAN-T5
    encoder-decoder, GENERATES text, target_modules q/v"; RIGHT box "Classifier (this video):
    TaskType.SEQ_CLS, DistilBERT encoder + head, PREDICTS 1 of N labels, target_modules q_lin/v_lin".
    MAIN panel, the classifier anatomy, bottom to top: a "tokenized text/label row (input_ids,
    attention_mask, label)" box flows UP into a tall "DistilBERT encoder body" block drawn FROZEN
    (shade it / lock icon, label "frozen, NOT trained"). Inside the encoder draw the attention
    q_lin / v_lin projections with small LoRA adapter side-branches attached (label "LoRA adapters
    A,B (r=8): the only encoder params that train"). On TOP of the encoder draw a separate
    "classification head (3 logits -> local / remote / web)" box drawn TRAINABLE and highlighted, with
    a callout "randomly initialized -> MUST be learned -> PEFT modules_to_save keeps it trainable".
    Show the head outputting 3 logits to the three labels. To the RIGHT, a "save_pretrained(out_dir)"
    box producing a small artifact box listing "adapter_config.json + adapter_model.safetensors +
    saved head", with a note "only the small adapter + head, NOT the frozen encoder". An arrow from
    that artifact into a faded "reload (video 8): PeftModel.from_pretrained(base, out_dir)" box.
    Caption the punchline: SEQ_CLS trains TWO things, the q/v LoRA adapters AND the random head;
    the frozen encoder is reused, only the small adapter + head are saved.

## App Delta

What `before/app/` already contains (== Video 6 `after/app/`, byte-for-byte):
- `medassist/specialists/__init__.py` and the specialist family so far:
  - `baseline.py` `generalist_baseline(...)` (video 2, the felt-pain baseline).
  - `data_summ.py` `load_summ_data(...)` + `SUMM_PREFIX` (video 3).
  - `train_summarizer.py` `train_summarizer(...)` + its config (video 4).
  - `summarizer.py` `summarize(...)` (video 5).
  - `data_clf.py` `load_clf_data(tokenizer=None, rows=None, max_length=64) -> (Dataset, labels)`,
    the constants `LABELS = ["local", "remote", "web"]`, `ID2LABEL`, `LABEL2ID`, and `_FIXTURE_ROWS`
    (video 6, the classification data this video trains on).
- The inherited Module 2-4 spine: `medassist/agent/medassist.py` `build_medassist(...)` with the
  OPTIONAL specialist slots this module fills later, `medassist/agent/routing.py` `route_source(...)`
  (the heuristic router the classifier will later assist), `medassist/llm/client.py` `chat()`,
  `medassist/rag/eval.py` `run_eval(...)`, `medassist/app.py` `respond()` driving the Gradio UI, the
  RAG / memory / guardrails / tracing / budget modules, `config`.

What `after/app/` must add this video (one new file, `medassist/specialists/train_classifier.py`):
- A `ClassifierTrainConfig` dataclass holding the LoRA + training knobs with smoke-train defaults:
  `encoder="distilbert-base-uncased"`, `target_modules=("q_lin", "v_lin")`, `r=8`, `lora_alpha=16`,
  `lora_dropout=0.1`, `learning_rate=1e-3`, `per_device_train_batch_size=2`, `num_train_epochs=1.0`,
  `max_steps=0` (when >0 it caps training to a few steps for the smoke-train; 0 uses the epoch count).
- NEW function `train_classifier(data, labels, out_dir, config=None) -> str`:
  - builds `id2label` / `label2id` from `labels` (its length is `num_labels`).
  - loads the encoder WITH a classification head:
    `AutoModelForSequenceClassification.from_pretrained(cfg.encoder, num_labels=len(labels),
    id2label=..., label2id=...)`.
  - wraps it with a SEQ_CLS LoRA config:
    `LoraConfig(task_type=TaskType.SEQ_CLS, target_modules=list(cfg.target_modules), r=cfg.r,
    lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout)` then `get_peft_model(model, lora)`;
    calls `model.print_trainable_parameters()` (the on-camera proof that only the adapters + head
    train, encoder body frozen).
  - builds `DataCollatorWithPadding(tokenizer)` and `TrainingArguments(output_dir=out_dir, ...,
    eval_strategy / use_cpu / report_to=[] / save_strategy="no" / max_steps for the smoke path)`, then
    a `Trainer(model, args, train_dataset=data, data_collator=collator)` and runs `trainer.train()`.
  - `model.save_pretrained(out_dir)` writes the adapter artifact (adapters + the saved head) and
    returns `out_dir`; it reloads against a fresh base via `PeftModel.from_pretrained(base, out_dir)`.
- No change to `data_clf.py`, the summarizer trio, `baseline.py`, the agent, routing, the UI, RAG,
  memory, guardrails, config, or the LiteLLM client. The Gradio UI keeps running unchanged; this video
  only adds a training module that produces the classifier the next video checks.

Beat 4 builds on the Video 6 artifact by exact name: `train_classifier` is a SIBLING of `data_clf.py`
and `train_summarizer.py` inside the SAME `medassist/specialists/` package. It calls `load_clf_data`
(video 6) for the tokenized dataset and uses `LABELS` (video 6) to size the head. The saved adapter dir
is exactly what video 8's `classifier.classify` reloads.

app_artifact_in: `medassist.specialists.data_clf.load_clf_data`,
`medassist.specialists.data_clf.LABELS` (plus the video 3-5 summarizer trio and the inherited Module
2-4 spine: `build_medassist` optional specialist slots, `route_source`, `config`)
app_artifact_out: `medassist.specialists.train_classifier.train_classifier`,
`medassist.specialists.train_classifier.ClassifierTrainConfig`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(fine-tune an encoder classifier with LoRA - the other main fine-tuning shape):
- Slide 1: Title hook - "Fine-Tune the Classifier with LoRA." Subtitle: the second fine-tuning shape,
  an encoder plus a head, next to the seq2seq summarizer.
- Slide 2: The problem felt - video 6 gave us clean text/label pairs and a label set (local / remote /
  web), but data is not a classifier. We need a model that maps a medical question to one of those
  three sources. Training a whole encoder from scratch is expensive; we want the cheap LoRA path again,
  but the shape is different from the summarizer.
- Slide 3: The concept and the two shapes - contrast SEQ_2_SEQ_LM (summarizer, generates text, q/v)
  with SEQ_CLS (classifier, an encoder body plus a classification head that predicts 1 of N labels,
  q_lin/v_lin on DistilBERT). Present `clf-lora-anatomy.mmd` (the side-by-side legend + the classifier
  anatomy: frozen encoder, LoRA on q_lin/v_lin, trainable head).
- Slide 4: The SEQ_CLS gotcha - "train only the adapters" is not the whole story here. The
  classification head is RANDOMLY INITIALIZED (a fresh encoder has no task head), so it must be learned
  too. PEFT keeps it trainable for SEQ_CLS via `modules_to_save` and saves it WITH the adapter, so the
  reloaded model predicts correctly. `print_trainable_parameters()` shows adapters + head training,
  encoder body frozen (a tiny fraction of the total). DistilBERT's attention projections are q_lin /
  v_lin, and PEFT 0.19 does not auto-infer them, so we pass them explicitly.
- Slide 5: The bridge into the build - we add `medassist/specialists/train_classifier.py`
  `train_classifier(data, labels, out_dir)` (a sibling of video 4's `train_summarizer.py` and video
  6's `data_clf.py`). It consumes `load_clf_data` and `LABELS`, smoke-trains a DistilBERT classifier,
  and saves an adapter + head that reloads. Next video checks it in isolation.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_7/before/notebooks/finetune_classifier.ipynb`
- **After notebook (solved)**:    `module_5/video_7/after/notebooks/finetune_classifier.ipynb`
- **Before app (full copy)**:     `module_5/video_7/before/app/`  (== Video 6 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_7/after/app/`   (adds specialists/train_classifier.py: ClassifierTrainConfig + train_classifier)
- **Before slides (HTML deck)**:  `module_5/video_7/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - clean labels are not a classifier (and the shape differs) | 5 min | Problem markdown + naive "data has no predict" demo (runnable) |
| Section 2: The two-shapes anatomy diagram (SEQ_2_SEQ_LM vs SEQ_CLS) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - wrap a DistilBERT classifier with SEQ_CLS LoRA, read print_trainable_parameters | 8 min | Beat 3, live-fill # None |
| Section 4: App build - train_classifier in specialists/train_classifier.py | 10 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 8 | 3 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (fine-tune an encoder classifier with LoRA - the second fine-tuning shape),
taught with the full 4-beat arc. Setup cells are fully runnable in both before and after. Teaching code
cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Fine-Tune the Classifier with LoRA 🎯

In the last video we prepared the classification data: `load_clf_data(...)` gives us medical
question -> source-label pairs, tokenized, with the label set `LABELS = ["local", "remote", "web"]`
(the three retrieval sources). Now we train the SECOND specialist: a compact encoder (DistilBERT) with
a classification head, adapted with LoRA.

This is the OTHER main fine-tuning shape. The summarizer (video 4) was sequence-to-sequence
(`TaskType.SEQ_2_SEQ_LM`): an encoder-decoder that GENERATES text. The classifier is
`TaskType.SEQ_CLS`: an encoder body plus a small head that PREDICTS one of N labels.

In this video you will:
- Feel why a clean labeled dataset is not yet a classifier, and why the fine-tuning shape differs from
  the summarizer.
- Learn the SEQ_CLS LoRA shape: the encoder body is FROZEN, LoRA adapters train on the attention
  projections (`q_lin`, `v_lin` for DistilBERT), and the classification HEAD trains too because it
  starts randomly initialized. PEFT keeps the head trainable for SEQ_CLS via `modules_to_save`.
- Build `train_classifier(data, labels, out_dir)` in `medassist/specialists/train_classifier.py`, a
  sibling of video 4's `train_summarizer.py`, that smoke-trains a DistilBERT classifier and saves an
  adapter + head that reloads.

The big idea: fine-tuning is not one recipe. The task type drives the shape. For an encoder classifier,
"train only the adapters" is incomplete - the random head must be learned too.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the fine-tuning stack: `transformers` (the DistilBERT encoder + classification head and the
Trainer), `peft` (the LoRA adapters and the SEQ_CLS task type), `datasets` (the dataset from video 6),
and `torch`. We make NO OpenAI call this video; the classifier is a LOCAL model we train on CPU. These
setup cells are fully runnable; you fill in only the teaching cells later.

We smoke-train for a few CPU steps on a tiny fixture, so this runs in the free Colab tier without a GPU.
```

## Cell 2 - Code: Installs

```python
!pip install -q transformers peft datasets accelerate torch
```

## Cell 3 - Code: Imports + the classifier base/tokenizer (runnable setup)

```python
import os

# Keep training offline-friendly and quiet the tokenizers fork warning.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

# The classifier base is a compact encoder: DistilBERT. We load its tokenizer here so the data and the
# model agree on tokenization. distilbert-base-uncased keeps the download small for the notebook.
ENCODER = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(ENCODER)
print("tokenizer ready:", tokenizer.__class__.__name__)
```

## Cell 4 - Code: The labeled dataset from video 6 (runnable setup)

```python
# Reuse video 6's loader: tokenized medical question -> source-label pairs, plus the explicit label set.
# In production load_clf_data swaps the fixture for datasets.load_dataset(...); the shape is identical.
from medassist.specialists.data_clf import load_clf_data, LABELS

data, labels = load_clf_data(tokenizer=tokenizer)
print("labels:", labels)                       # ['local', 'remote', 'web']
print("columns:", data.column_names)           # input_ids, attention_mask, label
print("one row label:", data[0]["label"])      # an integer class id
```

## Cell 5 - Code: Inspect the tokenized shape video 6 produced (runnable setup)

```python
# A quick look at what the trainer will read, so the rest of the notebook is concrete. The dataset
# carries the tokenized text plus an integer label; the labels list is the head's target classes.
print("num examples:", len(data))
print("first input_ids (truncated):", data[0]["input_ids"][:10])
print("first label id:", data[0]["label"], "->", labels[data[0]["label"]])  # int -> source label
print("num_labels for the head:", len(labels))                              # head emits this many logits
```

## Cell 6 - Markdown: Beat 1 - the problem (labels are not a classifier)

```markdown
## Section 1: The problem - a labeled dataset is not a classifier

We have nice (question, label) pairs and a clean label set. It is tempting to think the hard part is
done. But data does not predict anything. We need a MODEL that maps a question to one of the three
labels, and a fresh encoder has no such ability: it has no classification head at all, and even after
we attach one the head starts with random weights. On top of that, the fine-tuning shape is not the
same as the summarizer's: the summarizer generated text (SEQ_2_SEQ_LM); the classifier predicts a
label (SEQ_CLS), so what trains is different.

<!-- on camera: stress that "I have labeled data" is NOT a classifier. A fresh encoder has no head; the
head we add is random. Show that loading the base for sequence classification warns the head is newly
initialized and that the raw base predicts nonsense before training. -->
```

## Cell 7 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# Load the encoder WITH a fresh classification head - and watch transformers warn the head is random.
base = AutoModelForSequenceClassification.from_pretrained(ENCODER, num_labels=len(labels))
# A random head predicts essentially nothing useful. Show one prediction before any training.
enc = tokenizer("What is a normal resting heart rate for an adult?", return_tensors="pt", truncation=True)
with torch.no_grad():
    logits = base(**enc).logits
print("raw (untrained) logits:", logits.tolist())          # ~uniform / arbitrary - the head is random
print("raw argmax label id:", int(logits.argmax()))        # meaningless until we train the head
# So labeled data is not enough: the head is random and must be LEARNED. That is what we build next.
```

## Cell 8 - Markdown: Beat 2 - the two-shapes anatomy diagram

```markdown
## Section 2: The two fine-tuning shapes (diagram first)

Before any code: here is the anatomy, drawn next to the summarizer so the two shapes sit side by side.
The summarizer (video 4) was `TaskType.SEQ_2_SEQ_LM`: a FLAN-T5 encoder-decoder that GENERATES text,
with LoRA on its `q` / `v` projections. The classifier (this video) is `TaskType.SEQ_CLS`: a DistilBERT
encoder BODY (frozen) plus a small classification HEAD that predicts one of N labels, with LoRA on its
`q_lin` / `v_lin` projections.

<!-- DIAGRAM: clf-lora-anatomy -->

The diagram shows what trains and what is saved. The encoder body is frozen. Two things train: the LoRA
adapters on q_lin/v_lin, AND the classification head (highlighted) - because the head is randomly
initialized and there is nothing to adapt until it is learned. PEFT keeps the head trainable for
SEQ_CLS via `modules_to_save` and saves it WITH the adapter, so the small saved artifact
(adapter_config.json + adapter_model.safetensors + the head) reloads into a fresh base and predicts
correctly (video 8).
```

## Cell 9 - Markdown: Beat 3 - isolated demo lead-in (wrap a classifier with SEQ_CLS LoRA)

```markdown
## Section 3: Isolated demo - wrap an encoder classifier with SEQ_CLS LoRA

Let's wrap a DistilBERT classifier with a SEQ_CLS LoRA config in isolation and read what trains.
Nothing here knows about the MedAssist training function yet; this is just the PEFT mechanic. We will
build the `LoraConfig` for SEQ_CLS, wrap the model with `get_peft_model`, and call
`print_trainable_parameters()` to SEE that only a tiny fraction trains (the q_lin/v_lin adapters plus
the head), with the encoder body frozen.

<!-- on camera: build LoraConfig with task_type=TaskType.SEQ_CLS and target_modules=["q_lin","v_lin"]
(DistilBERT's attention projections; PEFT 0.19 does not auto-infer them for distilbert). Wrap with
get_peft_model and read print_trainable_parameters - point out the ~tiny percent trainable and that the
classifier head shows up among the trainable params via modules_to_save. -->
```

## Cell 10 - Code: Beat 3 - build the SEQ_CLS LoRA config and wrap (bare # None)

```python
# Wrap a fresh DistilBERT classifier with a SEQ_CLS LoRA config and read what trains.
# 1. base = AutoModelForSequenceClassification.from_pretrained(ENCODER, num_labels=len(labels))
# 2. lora = LoraConfig(
#        task_type=TaskType.SEQ_CLS,               # the encoder-classifier shape
#        target_modules=["q_lin", "v_lin"],        # DistilBERT attention projections (not auto-inferred)
#        r=8, lora_alpha=16, lora_dropout=0.1,
#    )
# 3. demo_model = get_peft_model(base, lora)
# 4. demo_model.print_trainable_parameters()       # tiny % trainable: q/v adapters + the head
# None
```

## Cell 11 - Code: Beat 3 - confirm the head is trainable, the body frozen (bare # None)

```python
# Confirm WHICH parameters train: LoRA adapters and the classification head, NOT the encoder body.
# 1. lora_params = [n for n, p in demo_model.named_parameters() if "lora_" in n and p.requires_grad]
# 2. head_params = [n for n, p in demo_model.named_parameters() if "classifier" in n and p.requires_grad]
# 3. frozen_body = [n for n, p in demo_model.named_parameters() if "distilbert" in n and "lora_" not in n and not p.requires_grad]
# 4. print("trainable LoRA params:", len(lora_params))     # > 0: q_lin/v_lin adapters
# 5. print("trainable head params:", len(head_params))     # > 0: the random head is kept via modules_to_save
# 6. print("frozen encoder params:", len(frozen_body))     # > 0: the encoder body is reused, not trained
# None
```

## Cell 12 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build train_classifier in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/specialists/train_classifier.py`, a
sibling of video 4's `train_summarizer.py` and video 6's `data_clf.py` inside the same `specialists/`
package. We package the whole training step into one function,
`train_classifier(data, labels, out_dir, config=None)`:
- it builds `id2label` / `label2id` from `labels` and loads the encoder WITH a head
  (`AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=len(labels), ...)`),
- wraps it with the SEQ_CLS LoRA config and prints the trainable parameters,
- runs a `Trainer` with `DataCollatorWithPadding` and `TrainingArguments` (smoke-train: a few
  `max_steps` on CPU, `report_to=[]`, `save_strategy="no"`),
- calls `model.save_pretrained(out_dir)` (adapter + head) and returns `out_dir`.

A `ClassifierTrainConfig` dataclass holds the knobs (encoder, target_modules, r, lora_alpha,
lora_dropout, learning_rate, batch size, epochs, max_steps) with smoke-train defaults.

<!-- on camera: emphasize this is a SIBLING of train_summarizer.py; the config dataclass keeps the
smoke defaults (encoder distilbert-base-uncased, target_modules q_lin/v_lin, r=8, max_steps small);
TrainingArguments use the transformers 5.x names eval_strategy and use_cpu (NOT evaluation_strategy /
no_cuda). This is the function video 8's classify reloads from. The smoke-train is a few steps, not a
full GPU run. -->
```

## Cell 13 - Code: Beat 4 - the ClassifierTrainConfig dataclass (bare # None)

```python
# In medassist/specialists/train_classifier.py - the LoRA + training knobs, smoke-train defaults.
# from dataclasses import dataclass
#
# @dataclass
# class ClassifierTrainConfig:
#     encoder: str = "distilbert-base-uncased"
#     target_modules: tuple = ("q_lin", "v_lin")     # DistilBERT attention projections (explicit)
#     r: int = 8
#     lora_alpha: int = 16
#     lora_dropout: float = 0.1
#     learning_rate: float = 1e-3
#     per_device_train_batch_size: int = 2
#     num_train_epochs: float = 1.0
#     max_steps: int = 0                              # >0 caps to a few steps (smoke-train); 0 = epochs
# None
```

## Cell 14 - Code: Beat 4 - load the encoder + head and wrap with SEQ_CLS LoRA (bare # None)

```python
# The first half of train_classifier(data, labels, out_dir, config=None): model + LoRA.
# def train_classifier(data, labels, out_dir, config=None):
#     cfg = config or ClassifierTrainConfig()
#     id2label = {i: label for i, label in enumerate(labels)}
#     label2id = {label: i for i, label in enumerate(labels)}
#     tok = AutoTokenizer.from_pretrained(cfg.encoder)
#     model = AutoModelForSequenceClassification.from_pretrained(
#         cfg.encoder, num_labels=len(labels), id2label=id2label, label2id=label2id,
#     )
#     lora = LoraConfig(task_type=TaskType.SEQ_CLS, target_modules=list(cfg.target_modules),
#                       r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout)
#     model = get_peft_model(model, lora)
#     model.print_trainable_parameters()             # adapters + head train; encoder body frozen
#     ...                                            # Trainer + save in the next cell
# None
```

## Cell 15 - Code: Beat 4 - the Trainer, train, and save (bare # None)

```python
# The second half of train_classifier: the Trainer (smoke-train), train, and save the adapter + head.
#     collator = DataCollatorWithPadding(tok)
#     args = TrainingArguments(
#         output_dir=out_dir,
#         per_device_train_batch_size=cfg.per_device_train_batch_size,
#         num_train_epochs=cfg.num_train_epochs,
#         max_steps=cfg.max_steps if cfg.max_steps > 0 else -1,   # >0 = smoke-train a few steps
#         learning_rate=cfg.learning_rate,
#         report_to=[], use_cpu=True, save_strategy="no", logging_steps=1,
#     )                                              # transformers 5.x: eval_strategy / use_cpu names
#     trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=collator)
#     trainer.train()
#     model.save_pretrained(out_dir)                 # writes adapters + the saved head
#     return out_dir
# None
```

## Cell 16 - Markdown: Beat 4 - smoke-train and confirm the artifact reloads

```markdown
Run `train_classifier` as a smoke-train (a few CPU steps) on video 6's dataset, then confirm the saved
artifact is just the adapter + head and that it reloads into a fresh base. This is exactly what the unit
test for this video checks and what video 8's `classify` reloads.

<!-- on camera: call train_classifier with a tiny max_steps config; list out_dir and point out
adapter_config.json + adapter_model.safetensors (small - not the whole encoder); reload with a fresh
AutoModelForSequenceClassification base + PeftModel.from_pretrained and confirm LoRA params and the head
are present after reload. -->
```

## Cell 17 - Code: Beat 4 - smoke-train, save, reload (bare # None)

```python
# Smoke-train the classifier and confirm the saved adapter + head reloads (no full GPU run).
# 1. out_dir = "/tmp/medassist_classifier_adapter"
# 2. cfg = ClassifierTrainConfig(encoder=ENCODER, max_steps=2)          # a few CPU steps
# 3. returned = train_classifier(data, labels, out_dir, config=cfg)
# 4. print("saved to:", returned, "files:", sorted(os.listdir(out_dir)))  # adapter_config.json + adapter_model.safetensors
# 5. fresh = AutoModelForSequenceClassification.from_pretrained(ENCODER, num_labels=len(labels))
# 6. reloaded = PeftModel.from_pretrained(fresh, out_dir)               # adapters + head load back
# 7. has_lora = any("lora_" in n for n, _ in reloaded.named_parameters())
# 8. has_head = any("classifier" in n for n, _ in reloaded.named_parameters())
# 9. print("LoRA present:", has_lora, "| head present:", has_head)      # both True
# None
```

## Cell 18 - Markdown: Beat 4 - the reloaded classifier predicts a label

```markdown
One last check before we hand off to the next video: confirm the reloaded model actually maps a medical
question to one of our three source labels. We will not judge quality here (that is video 8 in
isolation, and video 11 with DeepEval); we only confirm the reload path produces a real label from
`id2label`, so the artifact this video saved is sound.

<!-- on camera: run a forward pass on the reloaded model for one question, softmax the logits, take the
argmax, and map it through the model's id2label to a source label string. Stress this is a wiring check,
not a quality check; the few-step smoke-train will not predict well yet, but it must return a valid
label from the set. -->
```

## Cell 19 - Code: Beat 4 - one prediction from the reloaded model (bare # None)

```python
# Confirm the reloaded classifier returns a valid source label (a wiring check, not a quality check).
# 1. import torch.nn.functional as F
# 2. enc = tokenizer("What are the symptoms of pneumonia?", return_tensors="pt", truncation=True, max_length=64)
# 3. with torch.no_grad():
# 4.     logits = reloaded(**enc).logits
# 5. probs = F.softmax(logits, dim=-1)[0]
# 6. idx = int(probs.argmax())
# 7. print("predicted label:", labels[idx], "| confidence:", round(float(probs[idx]), 3))  # a valid source label
# 8. assert labels[idx] in labels                                  # always one of local / remote / web
# None
```

## Cell 20 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the second specialist is trained

You fine-tuned the second specialist: a DistilBERT encoder classifier adapted with LoRA. The shape was
the lesson. The summarizer was `TaskType.SEQ_2_SEQ_LM` and generated text; this classifier is
`TaskType.SEQ_CLS` and predicts one of three labels (local / remote / web). The encoder body stays
FROZEN; two things train: the LoRA adapters on q_lin/v_lin AND the classification head, because the head
is randomly initialized and must be learned. PEFT keeps the head trainable for SEQ_CLS via
`modules_to_save` and saves it WITH the adapter, so the small saved artifact reloads into a fresh base.
We packaged it as `train_classifier(...)` in `medassist/specialists/train_classifier.py`, a sibling of
video 4's `train_summarizer.py`, and smoke-trained it on video 6's dataset.

Production take-homes:
- Match the task type to the job. An encoder + head (`SEQ_CLS`) is cheaper and usually more reliable
  for a fixed-label classification task than asking a seq2seq or decoder model to emit a label string.
  Save generation for tasks that genuinely need generated text (the summarizer).
- For `SEQ_CLS`, "train only the adapters" is incomplete: the random head must be learned, and PEFT
  keeps it trainable via `modules_to_save`. If you forget that the head is part of what is saved, a
  reloaded model predicts garbage even though the adapters loaded fine.
- Pass `target_modules` explicitly for models PEFT does not auto-infer. DistilBERT's attention
  projections are `q_lin` / `v_lin`; other encoders differ (BERT/RoBERTa use `query` / `value`). A
  wrong name silently attaches no adapters or raises, so verify against the model's module names.
- Watch class imbalance in real medical routing data. A tiny LoRA classifier learns the majority class
  if the label distribution is skewed; use class-balanced loss or resampling, and keep the label set
  small and well separated (here just three retrieval sources) so the head has a clean target.
- Keep the trainer provider-agnostic and offline-testable. The smoke-train (a few CPU `max_steps` on a
  tiny fixture) proves the wiring saves + reloads without a GPU; a full run swaps the fixture for
  `datasets.load_dataset(...)` and lifts `max_steps`. The tokenized shape is identical either way.

Next video: we load this saved adapter + head and check the classifier in isolation -
`classify(text) -> (label, confidence)` over sample medical questions, reading where it is confident
and where it is unsure, before the agent delegates routing to it.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (fine-tune an encoder classifier with LoRA, the second shape)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 6 after/app recorded (byte-for-byte); app_artifact_in == Video 6 app_artifact_out
- [ ] Colab setup: install (transformers + peft + datasets + accelerate + torch) + imports + tokenizer + dataset load, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (clf-lora-anatomy), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (wrap a classifier with SEQ_CLS LoRA, read print_trainable_parameters), no MedAssist train function
- [ ] Beat 4 advances MedAssist: adds specialists/train_classifier.py (ClassifierTrainConfig + train_classifier)
- [ ] Beat 4 references the prior app artifact by exact name (load_clf_data + LABELS from video 6; train_summarizer.py sibling)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: transformers + peft + datasets + torch; SEQ_CLS LoRA; no LLM call; smoke-train only (a few CPU steps)
- [ ] SEQ_CLS gotcha taught: encoder frozen, LoRA on q_lin/v_lin trains, the random head trains too via modules_to_save and is saved with the adapter
- [ ] transformers 5.x API used (eval_strategy / use_cpu), DistilBERT target_modules explicit (q_lin/v_lin), web-verified
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 8 (load the saved adapter + head; classify in isolation) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://achimoraites.medium.com/lightweight-roberta-sequence-classification-fine-tuning-with-lora-using-the-hugging-face-peft-8dd9edf99d19 -
   the canonical SEQ_CLS LoRA recipe: AutoModelForSequenceClassification.from_pretrained(base,
   id2label=...), LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.1),
   get_peft_model, then a Trainer with DataCollatorWithPadding; ~0.70% of params train with LoRA.
   Confirms the LoraConfig values and the encoder+head training shape used in train_classifier.
2. https://www.kaggle.com/ (Demystifying PEFT: LoRA and QLoRA) - "Determining target modules for
   distilbert-base-uncased ... Using DistilBERT target modules: ['q_lin', 'v_lin']". Confirms
   DistilBERT's attention projection names are q_lin / v_lin, which is why target_modules is passed
   explicitly (PEFT does not auto-infer them for distilbert).
3. https://github.com/huggingface/transformers (deprecation issue #512 / #30190) and
   https://stackoverflow.com/ - "evaluation_strategy is deprecated and will be removed in version 4.46
   of Transformers. Use eval_strategy instead." Confirms the transformers 5.x TrainingArguments names
   (eval_strategy, and use_cpu over the old no_cuda) used by the smoke-train args.
4. https://github.com/huggingface/peft/issues/850 - "This is an issue specifically for those cases
   where the modules_to_save are randomly initialized, like the classification head for a LM."
   Confirms that for SEQ_CLS the classification head is randomly initialized and is kept trainable +
   saved via PEFT's modules_to_save, which is the core teaching gotcha of this video.
5. https://huggingface.co/docs/peft (PeftModel / load adapters) - PeftModel.from_pretrained loads the
   adapter configuration and weights onto a provided base model; PEFT freezes the base and trains only
   the small added parameters. Confirms the save (save_pretrained writes the small adapter artifact)
   and reload (PeftModel.from_pretrained against a fresh AutoModelForSequenceClassification base) path
   that video 8's classify depends on.
6. https://discuss.huggingface.co/ (Handling class imbalance when finetuning ... text classification) -
   "Use a small encoder classifier trained with class-balanced loss." Supports the production take-home
   on preferring a small encoder classifier and handling class imbalance with balanced loss / resampling.
7. https://arxiv.org/ (Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs.
   Instruction) - attaching a classification head to a pretrained model and fine-tuning is a standard,
   efficient approach for text classification; supports the take-home on matching the task type
   (encoder + head for fixed-label classification) rather than generating label strings.
```
