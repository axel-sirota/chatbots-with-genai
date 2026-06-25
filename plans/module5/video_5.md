# Module 5 Video 5: Check the Summarizer on Its Own - Build Plan

sub_folders: [app, notebooks, slides]
slug: check-summarizer

## Context

Module 5 fills the optional specialist slots Module 4 left open: a fine-tuned summarizer and a
fine-tuned classifier. Video 1 (slides only) introduced fine-tuning and PEFT/LoRA and the two shapes.
Video 2 made the pain concrete with `medassist/specialists/baseline.py` `generalist_baseline(...)`:
the integrated agent's GENERAL model is slow and inconsistent on the two narrow jobs (summarize a
passage, classify a question). Video 3 added `medassist/specialists/data_summ.py` `load_summ_data(...)`
and the constant `SUMM_PREFIX = "summarize: "`, turning medical (passage -> summary) pairs into the
tokenized `input_ids` / `attention_mask` / `labels` shape a seq2seq trainer reads. Video 4 added
`medassist/specialists/train_summarizer.py` `train_summarizer(data, out_dir, config=...)` and the
`SummarizerTrainConfig` dataclass: it wraps a FLAN-T5 base with a `LoraConfig(task_type=SEQ_2_SEQ_LM,
target_modules=["q","v"], r=16, lora_alpha=32)`, runs a `Seq2SeqTrainer`, and writes the LoRA adapter
artifact (`adapter_config.json` + `adapter_model.safetensors`) to `out_dir`.

This video is the payoff of that training: we LOAD the saved adapters back and actually use the
summarizer on held-out medical passages. It adds `medassist/specialists/summarizer.py` with two
functions, `load_summarizer(adapter_dir, base_model="google/flan-t5-small")` and
`summarize(text, adapter_dir, base_model="google/flan-t5-small", max_new_tokens=64, min_new_tokens=4)`.
The teaching beat is the PEFT INFERENCE path, which is the mirror image of training: you load the base
seq2seq model with `AutoModelForSeq2SeqLM.from_pretrained(base_model)`, then layer the trained adapters
on top with `PeftModel.from_pretrained(base, adapter_dir)`, switch to `model.eval()`, prepend the same
`SUMM_PREFIX` the data used, tokenize, run `model.generate(...)` inside `torch.no_grad()`, and decode
with `tokenizer.decode(..., skip_special_tokens=True)`. Two small but important details make it work in
practice: the loaded `(tokenizer, model)` is CACHED per `(base_model, adapter_dir)` so repeated calls do
not reload the weights, and `min_new_tokens` is set so a lightly trained adapter does not emit an empty
sequence.

The key insight the learner leaves with: a LoRA fine-tune is not "a new model file", it is a small
adapter you snap back onto the SAME frozen base at inference time, and inference must mirror the data
contract (same task prefix in, decode special tokens out). The on-camera read (v5.3, manual) is where
we judge whether the summaries are faithful and concise; the wiring under test is only "summarize
returns a string".

**Coordination with Video 4**: Video 4 hands forward `medassist/specialists/train_summarizer.py`
`train_summarizer(data, out_dir, config=...)` and `SummarizerTrainConfig` (which carries the same
`base_model` default `google/flan-t5-small`), producing a saved adapter dir. So `before/app` of this
video equals Video 4 `after/app` byte-for-byte. `app_artifact_in` of this video equals
`app_artifact_out` of Video 4: `medassist.specialists.train_summarizer.train_summarizer` and
`SummarizerTrainConfig`, plus the inherited `medassist.specialists.data_summ.load_summ_data` /
`SUMM_PREFIX` and the Module 2-4 spine (`build_medassist` with its optional specialist slots,
`route_source`, `rag.eval.run_eval`, `app.respond`, `config`). This video adds a SIBLING inference
module under `specialists/`; it does NOT touch the agent, the UI, or the trainer.

**Coordination with Video 6**: This video hands forward `medassist/specialists/summarizer.py`
`summarize(text, adapter_dir, ...)` and `load_summarizer(adapter_dir, ...)`. Video 6
(classification-data) starts the SECOND specialist (the classifier) and does not consume the summarizer
directly; the summarizer is consumed later by Video 9 (delegate-specialists), where the agent calls
`summarize` to condense retrieved passages before answering. So this video's `app_artifact_out`
(`summarize`) is the exact symbol Video 9 registers as an agent tool. `before/app` of Video 6 equals
this video's `after/app` byte-for-byte.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). The summarizer is a
  LOCAL seq2seq model, so there is NO live provider call this video; once the base + tokenizer are
  cached the notebook runs offline. To keep the notebook self-contained we smoke-train a tiny adapter
  in setup (a few CPU steps) so there is a real adapter dir to load, exactly as the unit test does.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist (the baseline the specialist must
  beat), but this video makes NO chat call. The work is HF `transformers` + `peft` local inference.
- **Library choices** (web-verified, June 2026): `peft` `PeftModel.from_pretrained(base, adapter_dir)`
  is the standard adapter-inference load path; `transformers` `AutoModelForSeq2SeqLM` +
  `AutoTokenizer`, `model.generate(...)` decoded with `tokenizer.decode(..., skip_special_tokens=True)`.
  Greedy search is `generate`'s default and caps output at 20 new tokens unless `max_new_tokens` is set,
  so we set `max_new_tokens` (and `min_new_tokens` to avoid an empty summary from a light adapter).
  `torch.no_grad()` + `model.eval()` for inference. `sentencepiece` for the T5 tokenizer.
- **Dataset / source choices**: held-out medical passages are short inline strings in the notebook (and
  the v5.2 test fixture); the trained adapter comes from the SAME `SUMM_PREFIX` + `load_summ_data`
  fixture pipeline as videos 3 and 4. No large corpus copied into the app; production summarizes real
  retrieved passages.
- **App artifact**: carried IN = `medassist.specialists.train_summarizer.train_summarizer` +
  `SummarizerTrainConfig`, `medassist.specialists.data_summ.load_summ_data` + `SUMM_PREFIX`, the
  `specialists` package, and the Module 2-4 spine. Produced OUT =
  `medassist.specialists.summarizer.summarize` and `medassist.specialists.summarizer.load_summarizer`.
- **Diagram index**:
  - Diagram slug: `peft-inference-load.mmd`
  - Diagram path: `plans/module5/video_5/diagrams/peft-inference-load.mmd`
  - Description: a left-to-right PEFT inference-load pipeline that is explicitly the MIRROR of training.
    TOP lane (faded, "training, video 4"): base FLAN-T5 frozen + small LoRA adapters trained ->
    `model.save_pretrained(out_dir)` -> a small adapter artifact box listing `adapter_config.json` +
    `adapter_model.safetensors` (note "only the adapter is saved, NOT a full model"). BOTTOM lane
    ("inference, this video"): START two parallel inputs that MERGE: (1)
    `AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")` producing the FRESH frozen base, and
    (2) the saved adapter artifact box from above (a dashed arrow down from the training lane). They
    merge at `PeftModel.from_pretrained(base, adapter_dir)` -> a "loaded summarizer (base + adapters)"
    box with a small note "model.eval()". NEXT: a request flow box: input passage -> prepend
    `SUMM_PREFIX "summarize: "` (callout "same prefix the data used") -> `tokenizer(...)` ->
    `model.generate(max_new_tokens, min_new_tokens)` inside `torch.no_grad()` ->
    `tokenizer.decode(skip_special_tokens=True)` -> output summary string. Draw a dashed "CACHE" box
    wrapping the load step keyed by `(base_model, adapter_dir)` with a note "load once, reuse: repeat
    calls skip the reload". Caption the punchline: a LoRA fine-tune is the SAME frozen base plus a tiny
    adapter snapped on at load time; inference mirrors the data contract (same prefix in, special tokens
    stripped out).

## App Delta

What `before/app/` already contains (== Video 4 `after/app/`, byte-for-byte):
- `medassist/specialists/__init__.py`, `medassist/specialists/baseline.py` `generalist_baseline(...)`
  (video 2), `medassist/specialists/data_summ.py` `load_summ_data(...)` + `SUMM_PREFIX` (video 3).
- `medassist/specialists/train_summarizer.py` `train_summarizer(data, out_dir, config=...)` and the
  `SummarizerTrainConfig` dataclass (video 4): wraps `AutoModelForSeq2SeqLM` with a SEQ_2_SEQ_LM
  `LoraConfig(target_modules=["q","v"], r=16, lora_alpha=32)`, runs a `Seq2SeqTrainer`, and writes the
  LoRA adapter artifact to `out_dir`. `SummarizerTrainConfig.base_model` defaults to
  `"google/flan-t5-small"`.
- The inherited Module 2-4 spine: `medassist/llm/client.py` `chat()`, `medassist/agent/medassist.py`
  `build_medassist(tools=None, specialists=None)` (with the OPTIONAL specialist slots this module fills
  in video 9), `medassist/agent/routing.py` `route_source()`, `medassist/rag/eval.py` `run_eval()`
  (DeepEval, Module 3), `medassist/app.py` `respond()` driving the Gradio UI, `config`.

What `after/app/` must add this video (one new file, `medassist/specialists/summarizer.py`):
- Module-level cache `_LOADED: dict[tuple[str, str], tuple] = {}` keyed by `(base_model, adapter_dir)`.
- NEW function `load_summarizer(adapter_dir, base_model="google/flan-t5-small") -> (tokenizer, model)`:
  returns the cached tuple if present, else loads `tokenizer = AutoTokenizer.from_pretrained(base_model)`,
  `base = AutoModelForSeq2SeqLM.from_pretrained(base_model)`, wraps with
  `model = PeftModel.from_pretrained(base, adapter_dir)`, calls `model.eval()`, caches and returns
  `(tokenizer, model)` (V5.1; the cache is the basis of the second unit test).
- NEW function `summarize(text, adapter_dir, base_model="google/flan-t5-small", max_new_tokens=64,
  min_new_tokens=4) -> str`: calls `load_summarizer(...)`, builds
  `inputs = tokenizer(SUMM_PREFIX + text, return_tensors="pt", truncation=True, max_length=512)`,
  runs `model.generate(**inputs, max_new_tokens=..., min_new_tokens=...)` inside `torch.no_grad()`, and
  returns `tokenizer.decode(output_ids[0], skip_special_tokens=True)` (V5.1 / V5.2). `min_new_tokens`
  keeps a lightly trained adapter from emitting an empty string.
- The module imports `SUMM_PREFIX` from `medassist.specialists.data_summ` by exact name (same prefix as
  the data and the trainer used) and imports `peft` / `transformers` / `torch` lazily inside the
  functions so `import medassist` stays side-effect free (no model download at import).
- No change to `baseline.py`, `data_summ.py`, `train_summarizer.py`, the agent, the UI, RAG, routing,
  memory, guardrails, config, or the LiteLLM client. The Gradio UI keeps running unchanged; this video
  only adds an inference module the agent will delegate to in video 9.

Beat 4 builds on the Video 4 artifact by exact name: `summarizer.py` LOADS what
`train_summarizer.train_summarizer` saved (the adapter dir, against `SummarizerTrainConfig.base_model`
`"google/flan-t5-small"`), and prepends the SAME `medassist.specialists.data_summ.SUMM_PREFIX` the
data and the trainer used. It is a SIBLING of `baseline.py`, `data_summ.py`, and `train_summarizer.py`
inside the same `medassist/specialists/` package.

app_artifact_in: `medassist.specialists.train_summarizer.train_summarizer`,
`medassist.specialists.train_summarizer.SummarizerTrainConfig`,
`medassist.specialists.data_summ.load_summ_data`, `medassist.specialists.data_summ.SUMM_PREFIX`,
the `medassist.specialists` package, `medassist.agent.medassist.build_medassist` (optional specialist
slots), `config`
app_artifact_out: `medassist.specialists.summarizer.summarize`,
`medassist.specialists.summarizer.load_summarizer`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(load the trained LoRA adapters and run the summarizer on held-out passages):
- Slide 1: Title hook - "Check the Summarizer on Its Own." Subtitle: we trained adapters last video;
  now let's load them back and actually summarize.
- Slide 2: The problem felt - we have a saved adapter dir, but a LoRA fine-tune is NOT a standalone
  model file. It is a tiny adapter that means nothing without its base. To use it we have to reconstruct
  the model: fresh base plus adapters on top. And inference has to mirror the data contract or the
  output is wrong or empty.
- Slide 3: The concept - the PEFT inference path is the mirror of training:
  `AutoModelForSeq2SeqLM.from_pretrained(base)` then `PeftModel.from_pretrained(base, adapter_dir)`,
  `model.eval()`, prepend the SAME `SUMM_PREFIX "summarize: "`, tokenize, `model.generate(...)`, decode
  with `skip_special_tokens=True`. Present `peft-inference-load.mmd` (training mirror + request flow +
  cache).
- Slide 4: The gotchas - greedy `generate` defaults to only 20 new tokens, so set `max_new_tokens`;
  set `min_new_tokens` so a lightly trained adapter does not return an empty summary; cache the loaded
  `(tokenizer, model)` per `(base_model, adapter_dir)` so repeat calls do not reload the weights; load
  lazily so `import medassist` stays side-effect free.
- Slide 5: The bridge into the build - we add `medassist/specialists/summarizer.py` `summarize(...)` /
  `load_summarizer(...)` (a sibling of video 4's `train_summarizer.py`). Quality is judged by eye on
  held-out passages (the manual v5.3 read). In video 9 the agent will call this exact `summarize` to
  condense retrieved passages before answering.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_5/before/notebooks/check_summarizer.ipynb`
- **After notebook (solved)**:    `module_5/video_5/after/notebooks/check_summarizer.ipynb`
- **Before app (full copy)**:     `module_5/video_5/before/app/`  (== Video 4 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_5/after/app/`   (adds specialists/summarizer.py: load_summarizer + summarize)
- **Before slides (HTML deck)**:  `module_5/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install + tiny smoke-trained adapter to load) | 4 min | Code (runnable) |
| Section 1: The problem - an adapter dir is not a usable model | 5 min | Problem markdown + naive "load the adapter alone" demo (runnable) |
| Section 2: The PEFT inference-load diagram (training mirror + request flow) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - load base + adapters, generate one summary | 8 min | Beat 3, live-fill # None |
| Section 4: App build - load_summarizer + summarize in specialists/summarizer.py | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to the classifier and to video 9 | 3 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (load the trained LoRA adapters and run the summarizer on held-out passages),
taught with the full 4-beat arc. Setup cells are fully runnable in both before and after. Teaching code
cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Check the Summarizer on Its Own 🔍

Last video we fine-tuned a FLAN-T5 summarizer with LoRA and SAVED the adapters. But a saved adapter is
not yet a working summarizer: it is a tiny set of weights that means nothing on its own. This video is
the payoff. We LOAD the adapters back, snap them onto a fresh frozen base, and actually summarize
held-out medical passages so we can read whether the fine-tune worked.

In this video you will:
- Feel why an adapter directory by itself is not a usable model.
- Learn the PEFT inference path, which is the mirror of training:
  `AutoModelForSeq2SeqLM.from_pretrained(base)` then `PeftModel.from_pretrained(base, adapter_dir)`,
  `model.eval()`, prepend the SAME `SUMM_PREFIX`, `model.generate(...)`, and decode with
  `skip_special_tokens=True`.
- Build `load_summarizer(...)` and `summarize(...)` in `medassist/specialists/summarizer.py`, a sibling
  of the `train_summarizer.py` we wrote last video, with a cache so repeat calls do not reload the
  weights.

The big idea: a LoRA fine-tune is not a new model file, it is a small adapter you re-attach to the same
frozen base at inference time, and inference must mirror the data contract (same task prefix in, special
tokens stripped out).
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the Hugging Face inference stack: `transformers` + `peft` (to load the base and the LoRA
adapters), `sentencepiece` (the T5 tokenizer needs it), and `datasets` (so we can rebuild the tiny
training fixture and produce a real adapter to load). We make NO chat call this video; the summarizer is
a LOCAL seq2seq model. To keep the notebook self-contained we smoke-train a tiny adapter for a couple of
steps in setup, exactly the way last video did, so there is a real adapter dir to load. These setup
cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q transformers peft datasets sentencepiece
```

## Cell 3 - Code: Imports + offline flags (runnable setup)

```python
import os

# A local seq2seq model, no provider key needed. Quiet the tokenizers fork warning.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

BASE_MODEL = "google/flan-t5-small"  # tiny base so the notebook stays fast and offline-friendly
SUMM_PREFIX = "summarize: "          # the SAME T5 task prefix the data and trainer used
print("torch:", torch.__version__)
```

## Cell 4 - Code: Smoke-train a tiny adapter to load (runnable setup)

```python
# Reproduce last video's tiny adapter so this notebook is self-contained: a few CPU steps on a tiny
# fixture, then save the adapter. In the real course this dir already exists from video 4; here we
# rebuild it so "load the adapter" has something to load. This is NOT a full training run.
import tempfile

PAIRS = [
    {"text": ("The patient is a 54 year old man with crushing substernal chest pain radiating to the "
              "left arm, shortness of breath, and diaphoresis for the past hour."),
     "summary": "Man with chest pain radiating to the left arm, dyspnea, and sweating."},
    {"text": ("Community acquired pneumonia presents with fever, productive cough, and pleuritic chest "
              "pain; a chest x-ray confirms consolidation and empiric antibiotics are started."),
     "summary": "Pneumonia: fever, cough, chest pain; x-ray confirms it and antibiotics begin."},
]

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

def _preprocess(batch):
    mi = tokenizer([SUMM_PREFIX + t for t in batch["text"]], max_length=256, truncation=True)
    labels = tokenizer(text_target=batch["summary"], max_length=64, truncation=True)
    mi["labels"] = labels["input_ids"]
    return mi

ds = Dataset.from_list(PAIRS).map(_preprocess, batched=True, remove_columns=["text", "summary"])

_base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
_lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q", "v"], r=8, lora_alpha=16)
_model = get_peft_model(_base, _lora)
_collator = DataCollatorForSeq2Seq(tokenizer, model=_model, label_pad_token_id=-100)
_args = Seq2SeqTrainingArguments(output_dir=tempfile.mkdtemp(), max_steps=2, per_device_train_batch_size=2,
                                 learning_rate=1e-3, report_to=[], use_cpu=True, save_strategy="no",
                                 logging_steps=1)
Seq2SeqTrainer(model=_model, args=_args, train_dataset=ds, data_collator=_collator).train()

ADAPTER_DIR = tempfile.mkdtemp()
_model.save_pretrained(ADAPTER_DIR)
print("adapter saved to:", ADAPTER_DIR)
print("adapter files:", sorted(os.listdir(ADAPTER_DIR)))  # adapter_config.json + adapter_model.safetensors
```

## Cell 5 - Markdown: Beat 1 - the problem (an adapter dir is not a usable model)

```markdown
## Section 1: The problem - a saved adapter is not a model

We have a folder with `adapter_config.json` and `adapter_model.safetensors`. It is tiny, a few hundred
KB, not hundreds of MB. That is the whole point of LoRA: we only saved the small adapter, not a full
copy of FLAN-T5. But that means the folder ALONE cannot summarize anything. To use it we have to
reconstruct the model: load the SAME base the adapter was trained against, then layer the adapter on top.
If we forget the base, or load a different base, or skip the task prefix the data used, the summarizer
either errors or produces nonsense.

<!-- on camera: stress that the adapter dir is NOT a standalone model. Show how small the files are
versus a full model. Point out we need the base + the adapter + the same prefix - the inference path has
to mirror the training path. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# The adapter dir is small and incomplete on its own - it is just the LoRA delta, not a full model.
sizes = {f: os.path.getsize(os.path.join(ADAPTER_DIR, f)) for f in os.listdir(ADAPTER_DIR)}
print("adapter dir contents (bytes):", sizes)
print("no model weights file like pytorch_model.bin / model.safetensors here:",
      not any("model.safetensors" == f or "pytorch_model.bin" == f for f in sizes))
# So we cannot load this folder as a full model. We must load the BASE first, then attach the adapter.
# That reconstruction - base + adapter - is what the rest of this notebook builds.
```

## Cell 7 - Markdown: Beat 2 - the PEFT inference-load diagram

```markdown
## Section 2: The PEFT inference path (diagram first)

Before any code: here is the whole load-and-run path, drawn as the MIRROR of training. Training (last
video) froze the base, trained the small adapters, and saved ONLY the adapter artifact. Inference (this
video) loads a FRESH frozen base, then re-attaches that saved adapter with
`PeftModel.from_pretrained(base, adapter_dir)`. The reconstructed model is set to `eval()`, the request
passage gets the SAME `"summarize: "` prefix, we tokenize, `model.generate(...)`, and decode with
`skip_special_tokens=True`. We CACHE the loaded model per `(base_model, adapter_dir)` so repeat calls
skip the reload.

<!-- DIAGRAM: peft-inference-load -->

The diagram makes the symmetry unmistakable: the saved adapter from training flows down into the
inference lane and merges with a freshly loaded base; the request flow underneath mirrors the data
contract (same prefix in, special tokens stripped out); the cache wraps the load so it happens once.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (load base + adapters, generate one summary)

```markdown
## Section 3: Isolated demo - reconstruct the model and summarize once

Let's do the load-and-run by hand, in isolation, with no MedAssist code involved. We will load the base
FLAN-T5, attach the adapter we saved in setup with `PeftModel.from_pretrained`, switch to eval mode,
then summarize ONE held-out passage: prepend the prefix, tokenize, `generate`, decode. We will set
`max_new_tokens` (greedy `generate` defaults to only 20 new tokens) and `min_new_tokens` (so a lightly
trained adapter does not return an empty string).

<!-- on camera: load the base, then PeftModel.from_pretrained(base, ADAPTER_DIR), call model.eval();
show the reconstructed model type is a PeftModel. Then run one summary end to end and read the output.
Note this is the tokenizer mechanic + generate in isolation, nothing about the app yet. -->
```

## Cell 9 - Code: Beat 3 - reconstruct the model from base + adapter (bare # None)

```python
# Reconstruct the summarizer: fresh base, then attach the saved LoRA adapter, then eval mode.
# 1. base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
# 2. model = PeftModel.from_pretrained(base, ADAPTER_DIR)      # snap the adapter onto the base
# 3. model.eval()                                              # inference mode, no dropout
# 4. print(type(model).__name__)                               # PeftModel - base + adapters
# None
```

## Cell 10 - Markdown: Beat 3 - summarize one passage lead-in

```markdown
Now run one summary through the reconstructed model. The contract has to mirror the data: prepend the
SAME `"summarize: "` prefix the data used, tokenize to tensors, generate inside `torch.no_grad()`, and
decode with `skip_special_tokens=True` so the `</s>` and pad tokens do not leak into the text. We pass
`max_new_tokens` and `min_new_tokens` explicitly.

<!-- on camera: prepend the prefix, tokenize with return_tensors="pt", generate under no_grad with
max_new_tokens and min_new_tokens, decode skip_special_tokens=True. Read the summary out loud - this is
the on-camera "is it any good" judgment (manual v5.3). -->
```

## Cell 11 - Code: Beat 3 - generate and decode one summary (bare # None)

```python
# Summarize one held-out passage with the reconstructed model.
# 1. passage = ("The patient is a 60 year old woman with shortness of breath, a productive cough, and a "
#               "fever; a chest x-ray shows consolidation consistent with pneumonia.")
# 2. inputs = tokenizer(SUMM_PREFIX + passage, return_tensors="pt", truncation=True, max_length=512)
# 3. with torch.no_grad():
#        output_ids = model.generate(**inputs, max_new_tokens=64, min_new_tokens=4)
# 4. summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
# 5. print("summary:", summary)
# None
```

## Cell 12 - Markdown: Beat 3 - why max_new_tokens and min_new_tokens

```markdown
Two parameters mattered above. `max_new_tokens` caps the summary length: greedy `generate` defaults to
only 20 new tokens, so without setting it a longer summary would be cut short. `min_new_tokens` forces
at least a few tokens: a lightly trained adapter can otherwise emit the end token immediately and return
an EMPTY string, which looks like a broken summarizer. Setting both keeps the output in a sensible band.

<!-- on camera: demonstrate the empty-output failure mode by lowering min_new_tokens to 0 (optional) and
showing how a thin adapter can return ""; then restore min_new_tokens. This is a real production gotcha,
not a theoretical one. -->
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build the summarizer module in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/specialists/summarizer.py`, a sibling of
the `train_summarizer.py` we wrote last video inside the same `specialists/` package. We package the
load-and-run path into two functions:
- `load_summarizer(adapter_dir, base_model="google/flan-t5-small")` reconstructs and returns the
  `(tokenizer, model)` pair, CACHED in a module dict `_LOADED` keyed by `(base_model, adapter_dir)` so
  repeat calls do not reload the weights,
- `summarize(text, adapter_dir, base_model="google/flan-t5-small", max_new_tokens=64, min_new_tokens=4)`
  calls `load_summarizer`, prepends `SUMM_PREFIX`, generates under `torch.no_grad()`, and decodes.

The base default matches `SummarizerTrainConfig.base_model` from video 4, and `SUMM_PREFIX` is imported
from `medassist.specialists.data_summ` so the inference prefix is the SAME one the data and trainer used.
Imports of `peft` / `transformers` / `torch` go INSIDE the functions so `import medassist` downloads no
model.

<!-- on camera: emphasize this is a SIBLING of video 4's specialists/train_summarizer.py; the cache keyed
by (base_model, adapter_dir) means we pay the load cost once; SUMM_PREFIX is imported from data_summ, not
re-typed, so it can never drift from the training prefix; lazy imports keep import medassist clean. In
video 9 the agent will call this exact summarize to condense retrieved passages. -->
```

## Cell 14 - Code: Beat 4 - load_summarizer with the cache (bare # None)

```python
# In medassist/specialists/summarizer.py - the cached loader.
# from medassist.specialists.data_summ import SUMM_PREFIX
# _LOADED = {}   # cache keyed by (base_model, adapter_dir) so inference does not reload the weights
#
# def load_summarizer(adapter_dir, base_model="google/flan-t5-small"):
#     key = (base_model, adapter_dir)
#     if key in _LOADED:
#         return _LOADED[key]                                    # reuse the cached (tokenizer, model)
#     from peft import PeftModel
#     from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
#     tokenizer = AutoTokenizer.from_pretrained(base_model)
#     base = AutoModelForSeq2SeqLM.from_pretrained(base_model)
#     model = PeftModel.from_pretrained(base, adapter_dir)       # base + adapters
#     model.eval()
#     _LOADED[key] = (tokenizer, model)
#     return _LOADED[key]
# None
```

## Cell 15 - Code: Beat 4 - summarize using the loader (bare # None)

```python
# The summarize function: load (cached), prepend the prefix, generate under no_grad, decode.
# def summarize(text, adapter_dir, base_model="google/flan-t5-small", max_new_tokens=64, min_new_tokens=4):
#     import torch
#     tokenizer, model = load_summarizer(adapter_dir, base_model=base_model)
#     inputs = tokenizer(SUMM_PREFIX + text, return_tensors="pt", truncation=True, max_length=512)
#     with torch.no_grad():
#         output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens)
#     return tokenizer.decode(output_ids[0], skip_special_tokens=True)
# None
```

## Cell 16 - Markdown: Beat 4 - exercise the module

```markdown
Exercise the module the way the unit test and (later) the agent will. Call `summarize(passage,
ADAPTER_DIR)` and confirm it returns a string. Then call `load_summarizer` twice and confirm the cache
returns the SAME object both times (no reload). No training and no chat call here - just the inference
contract.

<!-- on camera: call summarize once and print the result; then call load_summarizer twice and assert the
two returns are the same cached tuple (is). That is exactly what the v5 unit test checks: summarize
returns a string, and the loader is cached. -->
```

## Cell 17 - Code: Beat 4 - verify the module contract (bare # None)

```python
# Verify the summarizer module contract (no training, no chat call).
# 1. from medassist.specialists.summarizer import load_summarizer, summarize   # if running against the app
# 2. out = summarize(passage, ADAPTER_DIR, base_model=BASE_MODEL, max_new_tokens=32)
# 3. print("summary:", out); print("is str:", isinstance(out, str))            # V5.2: returns a string
# 4. a = load_summarizer(ADAPTER_DIR, base_model=BASE_MODEL)
# 5. b = load_summarizer(ADAPTER_DIR, base_model=BASE_MODEL)
# 6. print("cached (same object):", a is b)                                    # cache hit, no reload
# None
```

## Cell 18 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the summarizer, checked on its own

You loaded the LoRA adapters back, reconstructed the summarizer (fresh frozen base plus adapters), and
summarized held-out medical passages. The shape is the lesson: a LoRA fine-tune is the SAME base plus a
tiny adapter snapped on at load time, and inference must mirror the data contract (same `"summarize: "`
prefix in, special tokens stripped out). We packaged it as `load_summarizer(...)` and `summarize(...)`
in `medassist/specialists/summarizer.py`, a sibling of video 4's `train_summarizer.py`, with a cache so
the load cost is paid once.

Production take-homes:
- Faithfulness is the whole game in medical summarization. Read held-out summaries by eye (the manual
  v5.3 check): a summary that adds a fact the passage never stated is worse than no summary. ROUGE/BLEU
  measure overlap, not faithfulness, so pair them with an entailment or entity-overlap check before you
  trust a medical summarizer.
- Set `max_new_tokens` AND `min_new_tokens`. Greedy `generate` defaults to only 20 new tokens, so long
  summaries get cut off; and a lightly trained adapter can emit the end token immediately and return an
  empty string. Setting both keeps the output in a sensible band.
- Load once, reuse. Reconstructing base + adapter is the expensive step. Cache the loaded
  `(tokenizer, model)` per `(base_model, adapter_dir)` (as we did) so a chat turn does not reload the
  weights on every summary; in a server, warm the model at startup.
- For serving, you can `merge_and_unload()` the adapter into the base to get a single standalone model
  (no PEFT dependency at inference, slightly faster), at the cost of losing the swap-an-adapter
  flexibility. We keep the adapter separate here; the epilogue revisits merging for Bedrock Custom Model
  Import.
- Keep loads lazy and side-effect free. Importing `transformers` / `peft` inside the functions means
  `import medassist` never downloads a model, which keeps app startup and tests fast and offline.

Next video: we start the SECOND specialist, the classifier. Video 6 prepares the classification data
(text/label pairs), video 7 fine-tunes a compact encoder with LoRA, and video 8 checks it on its own,
mirroring what we just did for the summarizer. Then video 9 registers BOTH `summarize` (this video's
exact function) and `classify` as tools the integrated agent delegates to, filling the Module 4
specialist slots.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (load LoRA adapters and run the summarizer on held-out passages)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 4 after/app recorded (byte-for-byte); app_artifact_in == Video 4 app_artifact_out
- [ ] Colab setup: install (transformers + peft + datasets + sentencepiece) + imports + tiny smoke-trained adapter, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (peft-inference-load), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (reconstruct base + adapter, generate one summary), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds specialists/summarizer.py (load_summarizer + summarize)
- [ ] Beat 4 references the prior app artifact by exact name (train_summarizer.py sibling, SummarizerTrainConfig.base_model, SUMM_PREFIX from data_summ)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: HF transformers + peft + datasets + sentencepiece; local model, no chat call, no full training run this video
- [ ] PEFT inference path taught: AutoModelForSeq2SeqLM base, PeftModel.from_pretrained, eval, prefix, generate, decode skip_special_tokens
- [ ] Inference gotchas taught: max_new_tokens (greedy default 20), min_new_tokens (avoid empty), cache keyed by (base_model, adapter_dir), lazy imports
- [ ] Library paths web-verified current stable (PeftModel.from_pretrained inference, model.generate defaults, tokenizer.decode skip_special_tokens)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 6 (classifier) and Video 9 (agent delegates to this exact summarize) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://apxml.com/courses/hands-on-llm-fine-tuning/chapter-2-lora-low-rank-adaptation/lora-finetuning-walkthrough -
   for adapter inference you load the ORIGINAL base model and then load the LoRA adapter weights on top
   via `from peft import PeftModel` `PeftModel.from_pretrained(base, adapter_dir)`; confirms the
   reconstruction path (fresh base + attached adapter) that load_summarizer implements, and that the
   saved adapter is not a standalone model.
2. https://huggingface.co/docs/transformers/en/generation_strategies - greedy search is `generate`'s
   default decoding strategy and, unless set in GenerationConfig, generates a maximum of 20 new tokens;
   confirms why summarize sets max_new_tokens explicitly (otherwise summaries are capped at 20 tokens).
3. https://huggingface.co/docs/peft/main/en/quicktour - PEFT saves only the small adapter
   (adapter_config.json + adapter_model.safetensors) and reloads it onto a freshly loaded base with
   PeftModel.from_pretrained; confirms the small-artifact + base-required inference contract and the
   adapter-dir-is-not-a-model framing of Beat 1.
4. https://www.philschmid.de/fine-tune-flan-t5 - FLAN-T5 summarization uses the "summarize: " task
   prefix on the input at both training and inference, runs model.generate, and decodes the output;
   confirms summarize must prepend the SAME SUMM_PREFIX the data used and decode the generated ids.
5. https://huggingface.co/docs/transformers/main_classes/tokenizer - tokenizer.decode supports
   skip_special_tokens=True to strip the pad/eos special tokens from the decoded string; confirms the
   final decode step returns clean summary text rather than leaking </s>/<pad>.
6. https://rocm.blogs.amd.com/artificial-intelligence/flan-t5/README.html - fine-tuned FLAN-T5
   summarization sets generation length bounds (max/min new tokens) and runs generation in inference
   mode; supports setting max_new_tokens and min_new_tokens (the latter avoids an empty summary from a
   lightly trained adapter) and using model.eval() / torch.no_grad() for inference.
7. https://tianpan.co/notes/2025-lora-adapter-composition-production - in production, loaded LoRA
   adapters are kept warm and reused rather than reloaded per request to control latency; supports the
   cache-keyed-by-(base_model, adapter_dir) decision in load_summarizer and the "load once, warm at
   startup" take-home.


