# Module 5 Video 4: Fine-Tune the Summarizer with LoRA - Build Plan

sub_folders: [app, notebooks, slides]
slug: finetune-summarizer

## Context

Module 5 fills the optional specialist slots Module 4 left open: a fine-tuned summarizer and a
fine-tuned classifier. Video 1 introduced fine-tuning and PEFT/LoRA on slides. Video 2 made the pain
concrete with `medassist/specialists/baseline.py` `generalist_baseline(...)`: the general model is
slow and inconsistent on the narrow, repeated jobs (summarize a passage, classify a question). Video 3
prepared the data: it added `medassist/specialists/data_summ.py` `load_summ_data(tokenizer=None, ...)`
and the constant `SUMM_PREFIX = "summarize: "`, which loads medical passage -> summary pairs and
tokenizes them into the seq2seq trainer shape (`input_ids`, `attention_mask`, `labels`, with the
target tokenized through `text_target=`).

This video trains the first specialist. We fine-tune a small FLAN-T5 with LoRA adapters on the data
from video 3, training ONLY the small adapter matrices while the base weights stay frozen, and save
the result as an adapter artifact that reloads against a fresh base. This video adds
`medassist/specialists/train_summarizer.py` with the `SummarizerTrainConfig` dataclass and the
`train_summarizer(data, out_dir, config=None)` function. It is the FIRST HALF of the isolated demo
(train the specialist now; judge it on its own in video 5).

The key insight the learner leaves with: you do not have to retrain a whole model to specialize it.
LoRA freezes the pretrained weights W and learns a tiny low-rank update B*A alongside them, so for a
seq2seq base only a small fraction of parameters train (here the attention q and v projections). The
saved artifact is just the adapter (`adapter_config.json` + `adapter_model.safetensors`), a few
megabytes, and it reloads by attaching back onto a fresh base via `PeftModel.from_pretrained`. The
training loop is the familiar `Seq2SeqTrainer` over the tokenized dataset, with a
`DataCollatorForSeq2Seq(label_pad_token_id=-100)` so padded label positions are ignored by the loss.

**Coordination with Video 3**: Video 3 hands forward `medassist/specialists/data_summ.py`
`load_summ_data(tokenizer=None, pairs=None, max_input_length=256, max_target_length=64)` and the
constant `SUMM_PREFIX`. So `before/app` of this video equals Video 3 `after/app` byte-for-byte.
`app_artifact_in` of this video equals `app_artifact_out` of Video 3:
`medassist.specialists.data_summ.load_summ_data` and `medassist.specialists.data_summ.SUMM_PREFIX`,
plus the inherited specialists package (`baseline.generalist_baseline`) and the Module 2-4 spine
(`agent/medassist.py` `build_medassist` with its optional specialist slots, `config`). This video
consumes `load_summ_data(tokenizer=tok)` directly to get the tokenized dataset it trains on. It does
NOT touch the agent or the UI; it adds a sibling training module under `specialists/`.

**Coordination with Video 5**: This video hands forward `medassist/specialists/train_summarizer.py`
`train_summarizer(data, out_dir, config=None)` (which returns `out_dir`) and the
`SummarizerTrainConfig` dataclass, plus the SAVED ADAPTER ARTIFACT it writes at `out_dir`
(`adapter_config.json` + `adapter_model.safetensors`). Video 5 (check-summarizer) consumes that exact
artifact: `medassist/specialists/summarizer.py` `summarize(text)` reloads it via
`PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(base), adapter_dir)` and calls
`model.generate(...)` on held-out passages. So this video's `app_artifact_out` (and the saved adapter
contract) is video 5's `app_artifact_in`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). The notebook runs a
  TINY SMOKE-TRAIN of FLAN-T5-small for a few steps on CPU so it finishes on a free Colab; a full
  GPU run is noted as the production path, not executed in the lesson.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist (from Module 2 on), but this
  video makes NO LLM call. The work is HF `transformers` + `peft` + `datasets` LoRA training, not a
  chat call.
- **Library choices** (web-verified, June 2026): `peft` 0.19.1 (`LoraConfig`, `TaskType`,
  `get_peft_model`, `PeftModel`); `transformers` 5.x (`AutoModelForSeq2SeqLM`, `AutoTokenizer`,
  `DataCollatorForSeq2Seq`, `Seq2SeqTrainer`, `Seq2SeqTrainingArguments`); `datasets`;
  `sentencepiece` (FLAN-T5 tokenizer); `accelerate` (Trainer dependency). peft 0.19 does NOT
  auto-infer target_modules, so they are named explicitly (`["q","v"]`, the T5 attention q/v
  projections). transformers 5.x `Seq2SeqTrainingArguments` use `eval_strategy` (not
  evaluation_strategy) and `use_cpu` (not no_cuda); peft 0.18+ is required for transformers v5.
- **Dataset / source choices**: the tokenized dataset from video 3's `load_summ_data(tokenizer=tok)`,
  built over the tiny offline fixture (production swaps in MeQSum / a PubMed set via
  `datasets.load_dataset(...)`). No corpus is copied into the app; data is referenced.
- **App artifact**: carried IN = `medassist.specialists.data_summ.load_summ_data`,
  `medassist.specialists.data_summ.SUMM_PREFIX` (and the `specialists` package). Produced OUT =
  `medassist.specialists.train_summarizer.train_summarizer`,
  `medassist.specialists.train_summarizer.SummarizerTrainConfig`, plus the saved adapter artifact.
- **Diagram index**:
  - Diagram slug: `lora-seq2seq-attach.mmd`
  - Diagram path: `plans/module5/video_4/diagrams/lora-seq2seq-attach.mmd`
  - Description: a two-panel diagram of WHERE LoRA attaches on a frozen FLAN-T5 seq2seq base and WHY
    only a tiny fraction trains. LEFT PANEL ("the model, frozen base + LoRA adapters"): show the
    FLAN-T5 encoder-decoder stack as two stacked boxes (Encoder, Decoder), each containing an
    "Attention" block. Zoom into one attention block and show its four projections q, k, v, o as
    boxes; mark q and v with a snowflake-plus-adapter (these get LoRA) and k, o with just a snowflake
    (frozen, untouched). On the q box draw the LoRA math: the frozen weight W (locked) PLUS a small
    two-box low-rank path "A (d x r)" -> "B (r x d)" feeding back in, captioned "h = W*x + (alpha/r) *
    B*A*x; W stays frozen, only A and B train; rank r=16". Same on the v box. RIGHT PANEL ("what
    trains"): a bar or pie contrasting "frozen base params (millions, ~99.x percent)" vs "LoRA adapter
    params (thousands, the small fraction)", with the note "print_trainable_parameters() shows this".
    Below, the SAVE/RELOAD strip: "model.save_pretrained(out_dir)" -> two file chips
    "adapter_config.json" + "adapter_model.safetensors" (a few MB, NOT the full model) -> arrow
    "PeftModel.from_pretrained(fresh base, out_dir)" -> "base + adapters reattached". Caption the
    punchline: freeze the big base, train a tiny low-rank add-on on q and v, ship only the adapter.

## App Delta

What `before/app/` already contains (== Video 3 `after/app/`, byte-for-byte):
- `medassist/specialists/__init__.py` (the specialists package, added in video 2).
- `medassist/specialists/baseline.py` -> `generalist_baseline(...)` and `TaskResult` (video 2).
- `medassist/specialists/data_summ.py` -> `SUMM_PREFIX = "summarize: "`, `_FIXTURE_PAIRS`, and
  `load_summ_data(tokenizer=None, pairs=None, max_input_length=256, max_target_length=64)` returning a
  tokenized `datasets.Dataset` (`input_ids`, `attention_mask`, `labels`) when a tokenizer is passed
  (video 3). This is the exact dataset this video trains on.
- The inherited Module 2-4 spine: `medassist/llm/client.py` `chat()`, `medassist/agent/medassist.py`
  `build_medassist(tools=None, specialists=None)` (with the OPTIONAL specialist slots this module
  fills later), `medassist/app.py` `respond()` driving the Gradio UI, the RAG / routing / memory /
  guardrails / tracing / budget modules, `config`.

What `after/app/` must add this video (one new file, `medassist/specialists/train_summarizer.py`):
- NEW dataclass `SummarizerTrainConfig` with the LoRA + training knobs (smoke-train fixture defaults):
  `base_model="google/flan-t5-small"`, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`,
  `learning_rate=1e-3`, `per_device_train_batch_size=2`, `num_train_epochs=1.0`, `max_steps=0`
  (`max_steps > 0` caps to a few steps for the smoke-train; `0` falls back to `num_train_epochs`).
- NEW function `train_summarizer(data, out_dir, config=None) -> str`:
  - imports inside the function (so importing the module is cheap): `from peft import LoraConfig,
    TaskType, get_peft_model`; `from transformers import AutoModelForSeq2SeqLM, AutoTokenizer,
    DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments`.
  - `cfg = config or SummarizerTrainConfig()`.
  - loads `tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)` and
    `model = AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model)`.
  - builds `LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q","v"], r=cfg.r,
    lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none")`, wraps with
    `model = get_peft_model(model, lora)`, then `model.print_trainable_parameters()` (shows the tiny
    trainable fraction; printed for the on-camera read - V4.2).
  - `collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)`.
  - `args = Seq2SeqTrainingArguments(output_dir=out_dir, per_device_train_batch_size=..., 
    num_train_epochs=..., max_steps=cfg.max_steps if cfg.max_steps > 0 else -1,
    learning_rate=..., report_to=[], use_cpu=True, save_strategy="no", logging_steps=1)`.
  - `trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=data, data_collator=collator)`,
    then `trainer.train()`.
  - `model.save_pretrained(out_dir)` (writes the adapter artifact, NOT the full model - V4.2),
    `return out_dir`.
- No change to `data_summ.py`, `baseline.py`, the agent, the UI, RAG, routing, memory, guardrails,
  config, or the LiteLLM client. The Gradio UI keeps running unchanged; this video only adds the
  training module that produces the adapter video 5 will load.

Beat 4 builds on the Video 3 artifact by exact name: `train_summarizer` calls
`data_summ.load_summ_data(tokenizer=tok)` to get its `train_dataset`, and `train_summarizer.py` is a
SIBLING of `data_summ.py` and `baseline.py` inside the SAME `medassist/specialists/` package. The
saved adapter at `out_dir` is exactly what video 5's `summarizer.summarize` will reload.

app_artifact_in: `medassist.specialists.data_summ.load_summ_data`,
`medassist.specialists.data_summ.SUMM_PREFIX`, the `medassist.specialists` package,
`medassist.agent.medassist.build_medassist` (optional specialist slots), `config`
app_artifact_out: `medassist.specialists.train_summarizer.train_summarizer`,
`medassist.specialists.train_summarizer.SummarizerTrainConfig`, and the saved adapter artifact
(`adapter_config.json` + `adapter_model.safetensors` at `out_dir`)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(fine-tune a seq2seq summarizer with LoRA, training only the adapters on the frozen base):
- Slide 1: Title hook - "Fine-Tune the Summarizer with LoRA." Subtitle: we have the data; now we teach
  a small model to do one thing well.
- Slide 2: The problem felt - video 2 showed the generalist is slow and inconsistent summarizing
  passages. Full fine-tuning of the whole model is expensive and needs big hardware; retraining all
  the weights for one narrow task is overkill. We want the quality of a specialist without the cost.
- Slide 3: The concept - LoRA. Freeze the pretrained base weights W and learn a tiny low-rank update
  B*A alongside them; for FLAN-T5 we attach it to the attention q and v projections. Only the small
  adapter trains, which `print_trainable_parameters()` confirms. Present `lora-seq2seq-attach.mmd`
  (where the adapters attach on the frozen seq2seq base, and what fraction trains).
- Slide 4: The training loop - feed video 3's tokenized dataset to a `Seq2SeqTrainer` with
  `Seq2SeqTrainingArguments` and a `DataCollatorForSeq2Seq(label_pad_token_id=-100)` so padded labels
  are ignored by the loss; `trainer.train()`. In the lesson we smoke-train FLAN-T5-small for a few
  steps on CPU; production runs a full pass on a GPU.
- Slide 5: The artifact - `model.save_pretrained(out_dir)` writes ONLY the adapter
  (`adapter_config.json` + `adapter_model.safetensors`, a few MB), and it reloads onto a fresh base via
  `PeftModel.from_pretrained`. This is what makes LoRA cheap to train, store, and ship.
- Slide 6: The bridge into the build - we add `medassist/specialists/train_summarizer.py`
  `train_summarizer(data, out_dir)` (a sibling of video 3's `data_summ.py`). Next video reloads this
  exact adapter and reads the summaries on held-out passages.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_4/before/notebooks/finetune_summarizer.ipynb`
- **After notebook (solved)**:    `module_5/video_4/after/notebooks/finetune_summarizer.ipynb`
- **Before app (full copy)**:     `module_5/video_4/before/app/`  (== Video 3 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_4/after/app/`   (adds specialists/train_summarizer.py: SummarizerTrainConfig + train_summarizer)
- **Before slides (HTML deck)**:  `module_5/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 4 min | Code (runnable) |
| Section 1: The problem - full fine-tuning is overkill for one narrow job | 5 min | Problem markdown + naive "count all base params" demo (runnable) |
| Section 2: The LoRA-on-seq2seq diagram (where adapters attach, what trains) | 7 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - wrap a base with LoRA and see only adapters train | 8 min | Beat 3, live-fill # None |
| Section 4: App build - train_summarizer in specialists/train_summarizer.py | 10 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 5 | 4 min | Markdown |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (fine-tune a seq2seq summarizer with LoRA, training only the adapters on the
frozen base), taught with the full 4-beat arc. Setup cells are fully runnable in both before and
after. Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Fine-Tune the Summarizer with LoRA 🧩

In the last video we built `load_summ_data`, which turns medical (passage -> summary) pairs into the
tokenized shape a seq2seq trainer reads. Now we train our first specialist: a small FLAN-T5 summarizer
fine-tuned with LoRA. The twist is that we do NOT retrain the whole model. We freeze the pretrained
base and learn a tiny low-rank add-on alongside it, so only a small fraction of parameters train.

In this video you will:
- Feel why full fine-tuning of a whole model is overkill for one narrow, repeated job.
- Learn LoRA: freeze the base weights W, attach a small low-rank update B*A to the attention q and v
  projections, and train ONLY that add-on (which `print_trainable_parameters()` confirms).
- Build `train_summarizer(data, out_dir)` in `medassist/specialists/train_summarizer.py`, a sibling of
  the `data_summ.py` we wrote in video 3, that wraps FLAN-T5 with a SEQ_2_SEQ_LM LoRA config, runs a
  `Seq2SeqTrainer`, and saves the adapter artifact that reloads onto a fresh base.

The big idea: you can specialize a model by training a tiny fraction of it. The saved result is just
the adapter (a few megabytes), and it reloads by re-attaching onto a fresh base.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the fine-tuning stack: `transformers` (the FLAN-T5 base and the `Seq2SeqTrainer`), `peft`
(LoRA), `datasets` (the dataset from video 3), `sentencepiece` (the FLAN-T5 tokenizer), and
`accelerate` (a Trainer dependency). We make NO OpenAI call this video, so no key is needed here. We
will run a TINY smoke-train of FLAN-T5-small for a few steps on CPU so this finishes on a free Colab;
a real run uses a GPU and a full pass. These setup cells are fully runnable; you fill only the
teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q "transformers>=5.0" "peft>=0.19" datasets sentencepiece accelerate
```

## Cell 3 - Code: Imports + tokenizer/base load (runnable setup)

```python
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # quiet the tokenizers fork warning

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

# A small FLAN-T5 keeps the download and the smoke-train tiny for the notebook. Production uses a
# larger FLAN-T5 (e.g. flan-t5-base) on a GPU.
BASE_MODEL = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
print("tokenizer ready:", tokenizer.__class__.__name__)
```

## Cell 4 - Code: Load the tokenized dataset from video 3 (runnable setup)

```python
# Reuse the loader we built in video 3 (here inlined so the notebook is self-contained; in the app it
# lives in medassist/specialists/data_summ.py). It returns input_ids/attention_mask/labels.
from datasets import Dataset

SUMM_PREFIX = "summarize: "
FIXTURE_PAIRS = [
    {"text": ("The patient is a 54 year old man with crushing substernal chest pain radiating to the "
              "left arm, shortness of breath, and diaphoresis for the past hour."),
     "summary": "Man with chest pain radiating to the left arm, dyspnea, and sweating."},
    {"text": ("Type 2 diabetes mellitus is a chronic condition in which the body becomes resistant to "
              "insulin, leading to elevated blood glucose managed with diet, exercise, and metformin."),
     "summary": "Type 2 diabetes is insulin resistance managed with lifestyle and metformin."},
]

def load_summ_data(tokenizer, pairs=FIXTURE_PAIRS, max_input_length=256, max_target_length=64):
    dataset = Dataset.from_list([{"text": r["text"], "summary": r["summary"]} for r in pairs])
    def preprocess(batch):
        model_inputs = tokenizer([SUMM_PREFIX + t for t in batch["text"]],
                                 max_length=max_input_length, truncation=True)
        labels = tokenizer(text_target=batch["summary"], max_length=max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    return dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)

train_data = load_summ_data(tokenizer)
print("tokenized columns:", train_data.column_names, "| rows:", len(train_data))
```

## Cell 5 - Markdown: Beat 1 - the problem (full fine-tuning is overkill)

```markdown
## Section 1: The problem - retraining the whole model is overkill

The straightforward way to specialize a model is to fine-tune ALL of its weights. For even a small
FLAN-T5 that is tens of millions of parameters, each needing gradients and optimizer state, which
means a lot of memory and a GPU we may not have. For one narrow, repeated job (summarize a passage)
that is a heavy hammer. We want a specialist without paying the full-fine-tuning cost.

<!-- on camera: load the base model, count its total parameters, and stress that classic fine-tuning
would update ALL of them - too much memory, too slow, needs big hardware. This is the cost LoRA avoids
by freezing the base and training a tiny add-on instead. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# Load the base and count how many parameters full fine-tuning would have to train.
base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
total = sum(p.numel() for p in base.parameters())
print(f"FLAN-T5-small total params: {total:,}")
print("Full fine-tuning would update ALL of these (gradients + optimizer state for every one).")
# Even at 'small' that is tens of millions. For one narrow task, training all of them is overkill.
# LoRA freezes this whole base and trains a tiny low-rank add-on instead - shown next.
```

## Cell 7 - Markdown: Beat 2 - the LoRA-on-seq2seq diagram

```markdown
## Section 2: Where LoRA attaches and what trains (diagram first)

Before any code: here is the whole idea. FLAN-T5 is an encoder-decoder stack; inside each attention
block sit the q, k, v, o projections. LoRA leaves the pretrained weight W frozen and adds a small
low-rank path A then B beside it, so the layer computes `W*x + (alpha/r) * B*A*x`. We attach it to the
q and v projections (the standard FLAN-T5 LoRA target). Only A and B train; the base stays frozen, so
only a tiny fraction of parameters update. The saved result is just that adapter, and it reloads by
re-attaching onto a fresh base.

<!-- DIAGRAM: lora-seq2seq-attach -->

The diagram shows the two panels: where the adapter attaches (q and v inside the frozen encoder-decoder
attention) and how little trains (a thin slice next to the big frozen base), plus the save/reload strip
that turns the adapter into a small file pair and back. Keep this picture in mind while we wrap the
model with LoRA in code next.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (wrap with LoRA)

```markdown
## Section 3: Isolated demo - wrap a base with LoRA and see only adapters train

Let's apply LoRA to the base model in isolation and confirm the claim: only the adapter trains. We
build a `LoraConfig` for the seq2seq task targeting the q and v projections, wrap the base with
`get_peft_model`, and call `print_trainable_parameters()` to see the trainable fraction. Nothing here
knows about MedAssist or runs a training loop yet; this is just the LoRA mechanic in isolation.

<!-- on camera: build LoraConfig(task_type=SEQ_2_SEQ_LM, target_modules=["q","v"], r, lora_alpha);
wrap with get_peft_model; call print_trainable_parameters() and read out the tiny trainable percentage
- this is the proof that the base is frozen and only the adapter trains. -->
```

## Cell 9 - Code: Beat 3 - build the LoRA config (bare # None)

```python
# Build the LoRA config for the seq2seq summarizer and apply it to the base.
# 1. lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q", "v"],
#                      r=16, lora_alpha=32, lora_dropout=0.05, bias="none")
# 2. lora_model = get_peft_model(base, lora)        # wraps the frozen base with trainable adapters
# 3. print(type(lora_model).__name__)               # PeftModel / PeftModelForSeq2SeqLM
# None
```

## Cell 10 - Code: Beat 3 - confirm only the adapters train (bare # None)

```python
# Confirm the base is frozen and only the LoRA adapters train.
# 1. lora_model.print_trainable_parameters()        # prints trainable vs total, and the percentage
# 2. trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
# 3. all_params = sum(p.numel() for p in lora_model.parameters())
# 4. print(f"trainable {trainable:,} of {all_params:,} ({100 * trainable / all_params:.3f}%)")  # tiny
# None
```

## Cell 11 - Markdown: Beat 3 - what the adapter looks like saved

```markdown
The trainable fraction is a fraction of a percent: the base is frozen, only A and B on the q and v
projections train. When we save this model PEFT writes ONLY that adapter, not the whole base, which is
why the artifact is a few megabytes. Let's confirm what the saved files are.

<!-- on camera: save the (untrained) adapter to a temp dir and list the files - adapter_config.json
and adapter_model.safetensors, NOT a full model checkpoint; this is the small artifact LoRA ships. -->
```

## Cell 12 - Code: Beat 3 - save and list the adapter files (bare # None)

```python
# Save the adapter (even untrained) and look at what PEFT writes - just the small adapter, not the base.
# 1. import os, tempfile
# 2. demo_dir = tempfile.mkdtemp()
# 3. lora_model.save_pretrained(demo_dir)
# 4. print(sorted(os.listdir(demo_dir)))    # adapter_config.json + adapter_model.safetensors (small)
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build train_summarizer in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/specialists/train_summarizer.py`, a
sibling of the `data_summ.py` we wrote in video 3 inside the same `specialists/` package. We package
the whole training run into one function plus a small config:
- `SummarizerTrainConfig`: a dataclass of LoRA + training knobs (base model, r, lora_alpha,
  lora_dropout, learning_rate, batch size, epochs, and a `max_steps` that caps the run for the
  smoke-train).
- `train_summarizer(data, out_dir, config=None)`: loads the base + tokenizer, wraps with the SEQ_2_SEQ_LM
  LoRA config (q/v), builds a `DataCollatorForSeq2Seq(label_pad_token_id=-100)`, runs a
  `Seq2SeqTrainer` on `data` (the tokenized dataset from video 3's `load_summ_data`), saves the adapter
  to `out_dir`, and returns `out_dir`.

<!-- on camera: emphasize this is a SIBLING of video 3's specialists/data_summ.py; data is the output
of load_summ_data(tokenizer=tok); the LoRA config targets q and v for SEQ_2_SEQ_LM; the collator pads
labels with -100; we use use_cpu=True and a few max_steps for the smoke-train; save_pretrained writes
only the adapter. This exact adapter is what video 5's summarize() will reload. -->
```

## Cell 14 - Code: Beat 4 - the SummarizerTrainConfig dataclass (bare # None)

```python
# In medassist/specialists/train_summarizer.py - the LoRA + training knobs (smoke-train defaults).
# from dataclasses import dataclass
#
# @dataclass
# class SummarizerTrainConfig:
#     base_model: str = "google/flan-t5-small"
#     r: int = 16
#     lora_alpha: int = 32
#     lora_dropout: float = 0.05
#     learning_rate: float = 1e-3
#     per_device_train_batch_size: int = 2
#     num_train_epochs: float = 1.0
#     max_steps: int = 0   # >0 caps to a few steps (smoke-train); 0 uses num_train_epochs
# None
```

## Cell 15 - Code: Beat 4 - load base, wrap with LoRA, build the collator (bare # None)

```python
# train_summarizer part 1: load the base + tokenizer, wrap with the seq2seq LoRA config, build collator.
# def train_summarizer(data, out_dir, config=None):
#     cfg = config or SummarizerTrainConfig()
#     tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
#     model = AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model)
#     lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q", "v"],
#                       r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none")
#     model = get_peft_model(model, lora)
#     model.print_trainable_parameters()            # confirms only the adapters train (V4.2)
#     collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)
#     ...                                           # training args + trainer in the next cell
# None
```

## Cell 16 - Code: Beat 4 - training args, train, save the adapter (bare # None)

```python
# train_summarizer part 2: training arguments, run the trainer, save the adapter, return out_dir.
#     args = Seq2SeqTrainingArguments(
#         output_dir=out_dir,
#         per_device_train_batch_size=cfg.per_device_train_batch_size,
#         num_train_epochs=cfg.num_train_epochs,
#         max_steps=cfg.max_steps if cfg.max_steps > 0 else -1,   # cap for the smoke-train
#         learning_rate=cfg.learning_rate,
#         report_to=[], use_cpu=True, save_strategy="no", logging_steps=1,
#     )
#     trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=data, data_collator=collator)
#     trainer.train()
#     model.save_pretrained(out_dir)                # writes ONLY the adapter artifact (V4.2)
#     return out_dir
# None
```

## Cell 17 - Markdown: Beat 4 - run the smoke-train and confirm the artifact

```markdown
Run `train_summarizer` on video 3's tokenized dataset with a few `max_steps` (a smoke-train, not a
full run), then confirm what landed at `out_dir`: the adapter files, NOT a full model. This is exactly
what the unit test for this video checks and what the next video will reload.

<!-- on camera: call train_summarizer(train_data, out_dir, config with max_steps=2) so it finishes in
seconds on CPU; show the loss logging; then list out_dir and confirm adapter_config.json +
adapter_model.safetensors are there. Note a real run uses a GPU and many more steps. -->
```

## Cell 18 - Code: Beat 4 - run train_summarizer (smoke-train) (bare # None)

```python
# Smoke-train the summarizer for a few steps on CPU and confirm the saved adapter artifact.
# 1. out_dir = "summarizer_adapter"
# 2. cfg = SummarizerTrainConfig(base_model=BASE_MODEL, max_steps=2, r=8, lora_alpha=16)
# 3. returned = train_summarizer(train_data, out_dir, config=cfg)   # a few CPU steps, seconds
# 4. import os; print("returned:", returned, "| files:", sorted(os.listdir(out_dir)))
# 5. assert {"adapter_config.json", "adapter_model.safetensors"} <= set(os.listdir(out_dir))  # adapter only
# None
```

## Cell 19 - Markdown: Beat 4 - reload the adapter onto a fresh base

```markdown
The whole point of saving just the adapter is that it re-attaches onto a fresh base. Load a clean
FLAN-T5 base and reattach the adapter we just saved via `PeftModel.from_pretrained`, then confirm the
LoRA parameters are present and far fewer than the full base. This reload is exactly how video 5 will
use the trained summarizer.

<!-- on camera: load a fresh base, call PeftModel.from_pretrained(fresh_base, out_dir), and show the
LoRA params are injected and tiny relative to the total - the adapter rode in on top of the frozen base.
This is the reload contract video 5 (summarize) depends on. -->
```

## Cell 20 - Code: Beat 4 - reload + verify the adapter (bare # None)

```python
# Reload the saved adapter onto a fresh base and verify the LoRA params came back.
# 1. fresh_base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
# 2. reloaded = PeftModel.from_pretrained(fresh_base, out_dir)
# 3. lora_params = [p.numel() for n, p in reloaded.named_parameters() if "lora_" in n]
# 4. assert lora_params, "no LoRA adapter parameters found after reload"
# 5. total = sum(p.numel() for p in reloaded.parameters())
# 6. print(f"reloaded LoRA params: {sum(lora_params):,} of {total:,} (tiny fraction)")
# None
```

## Cell 21 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: a summarization specialist trained with LoRA

You fine-tuned your first specialist. You froze a FLAN-T5 base, attached LoRA adapters to its q and v
attention projections, trained ONLY those adapters on video 3's tokenized dataset with a
`Seq2SeqTrainer`, and saved the result as a small adapter artifact that reloads onto a fresh base. We
packaged it as `train_summarizer(data, out_dir)` in `medassist/specialists/train_summarizer.py`, a
sibling of video 3's `data_summ.py`, with a `SummarizerTrainConfig` whose `max_steps` lets us
smoke-train in the lesson and run fully in production.

Production take-homes:
- LoRA freezes the base and trains a tiny low-rank add-on, so memory and compute drop sharply versus
  full fine-tuning, and the shipped artifact is megabytes, not gigabytes. You can keep many task
  adapters over one base and swap them in.
- `r` and `lora_alpha` are the main LoRA knobs: `r` is the rank (capacity of the add-on), and the
  effective scale is `alpha/r`, so people often set `lora_alpha` to about 2x `r` (here 16 and 32). For
  FLAN-T5 the standard target is the attention `q` and `v` projections; peft 0.19 does not auto-infer
  them, so name them explicitly.
- LoRA usually wants a HIGHER learning rate than full fine-tuning (often an order of magnitude higher).
  Watch the loss; if it does not move, the data shape, the target modules, or the learning rate is the
  usual culprit.
- The `DataCollatorForSeq2Seq(label_pad_token_id=-100)` pads labels with -100 so the loss ignores
  padded positions; this pairs with the `labels` column video 3 produced through `text_target=`.
- This was a SMOKE-TRAIN (a few CPU steps) so it runs anywhere. A real specialist needs a full pass on
  a GPU over a real medical summarization set (MeQSum / PubMed). For a clinical summarizer, faithfulness
  is the bar: a summary that adds a fact the passage never stated is a failure, which we read for next.

Next video: we reload this exact adapter and run the summarizer ALONE on held-out medical passages,
reading the output for faithful, concise summaries before we wire anything into the agent.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (fine-tune a seq2seq summarizer with LoRA)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 3 after/app recorded (byte-for-byte); app_artifact_in == Video 3 app_artifact_out
- [ ] Colab setup: install (transformers + peft + datasets + sentencepiece + accelerate) + imports + base/tokenizer + dataset load, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (lora-seq2seq-attach), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (wrap a base with LoRA, see only adapters train), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds specialists/train_summarizer.py (SummarizerTrainConfig + train_summarizer)
- [ ] Beat 4 references the prior app artifact by exact name (data_summ.load_summ_data, specialists package sibling)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (6-slide concept deck, before side only)
- [ ] Stack: HF transformers 5.x + peft 0.19 + datasets; no LLM call this video; smoke-train only (no full GPU run)
- [ ] LoRA taught: freeze base W, train low-rank B*A on q/v; SEQ_2_SEQ_LM; print_trainable_parameters shows the fraction
- [ ] Save/reload contract taught: save_pretrained writes adapter_config.json + adapter_model.safetensors; PeftModel.from_pretrained reloads onto a fresh base
- [ ] Library paths web-verified current stable (peft 0.19 LoraConfig/get_peft_model, transformers 5.x Seq2SeqTrainer, use_cpu, -100 collator)
- [ ] Recording timing reasonable for one video (~38 min)
- [ ] Bridges to Video 5 (reload the adapter, read summaries on held-out passages) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.philschmid.de/fine-tune-flan-t5-peft - the canonical LoRA + Hugging Face FLAN-T5
   fine-tuning recipe: build a LoraConfig (SEQ_2_SEQ_LM), wrap the base with get_peft_model so the base
   stays frozen, train with Seq2SeqTrainer + DataCollatorForSeq2Seq, and save only the small adapter.
   Confirms the train_summarizer pipeline (get_peft_model, Seq2SeqTrainer, adapter save).
2. https://pypi.org/project/peft/ - peft 0.19.1 is the current release (Released Apr 16, 2026), and
   peft 0.18.0+ is required to use transformers v5 with PEFT. Confirms the pinned peft version and the
   transformers 5.x compatibility note.
3. https://huggingface.co/docs/peft/package_reference/lora - LoraConfig defines target_modules, r,
   lora_alpha, lora_dropout, bias, and task_type; get_peft_model wraps a base into a trainable
   PeftModel; print_trainable_parameters() reports the trainable fraction. Confirms the exact LoRA
   config and the only-adapters-train claim for q/v on FLAN-T5.
4. https://discuss.huggingface.co/t/expected-workflow-100-and-padding-in-labels-in-seq2seq/27001 -
   in seq2seq training, padded label positions are set to -100 so CrossEntropyLoss ignores them, which
   is what DataCollatorForSeq2Seq(label_pad_token_id=-100) does. Confirms the collator setting paired
   with video 3's labels.
5. https://huggingface.co/docs/peft/main/en/tutorial/peft_model_config - model.save_pretrained writes
   only the adapter (adapter_config.json + adapter_model.safetensors), and PeftModel.from_pretrained
   loads that adapter onto a provided fresh base. Confirms the save/reload artifact contract video 5
   depends on.
6. https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide - LoRA
   hyperparameter guidance: r is the rank (adapter capacity), lora_alpha sets the scale (effective
   alpha/r), and LoRA typically uses a higher learning rate than full fine-tuning. Supports the
   r/lora_alpha and learning-rate take-homes.
7. https://github.com/huggingface/peft/releases - PEFT release notes confirm transformers v5 users
   must upgrade PEFT to 0.18.0+, supporting the pinned-version and API-compatibility decisions.
