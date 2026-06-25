# Module 5 Video 8: Check the Classifier on Its Own - Build Plan

sub_folders: [app, notebooks, slides]
slug: check-classifier

## Context

Module 5 fills the optional specialist slots Module 4 left open: a fine-tuned summarizer and a
fine-tuned classifier. By this video the summarizer half is already done end to end (data in v3,
LoRA training in v4, isolated inference in v5), and the classifier half is most of the way there:
v6 added `medassist/specialists/data_clf.py` `load_clf_data(...)` with the explicit label set
`LABELS = ["local", "remote", "web"]` (the three retrieval sources, matching Module 4's
`route_source`), and v7 added `medassist/specialists/train_classifier.py` `train_classifier(...)`,
which fine-tunes a DistilBERT encoder plus a classification head with LoRA (`TaskType.SEQ_CLS`),
freezing the encoder body, training only the adapters plus the head, and saving the adapter
artifact (`adapter_config.json` + `adapter_model.safetensors` plus the saved head) to a directory.

This video is the classifier's counterpart to v5: we LOAD the trained classifier and use it. We add
`medassist/specialists/classifier.py` `classify(text, adapter_dir, labels) -> (label, confidence)`,
which loads the LoRA classifier (cached), runs one forward pass, softmaxes the logits into
probabilities, takes the argmax for the predicted label through `id2label`, and returns that label
plus its confidence. We check it ON ITS OWN, before the agent delegates routing to it (v9, v10) and
before we measure it against the generalist (v11). This is the second fine-tuning shape closed off
in isolation: an encoder classifier, the mirror of v5's seq2seq summarizer.

The key insight the learner leaves with: a classifier does not emit a label, it emits LOGITS, one
raw score per class. You turn logits into a decision in three steps that are the same for every
classifier: softmax to get probabilities that sum to 1, argmax to pick the winning class index, and
`id2label` to turn that index back into a human label. The probability of the winning class is the
confidence, and confidence is a first-class output: a low-confidence prediction is a signal to fall
back, not a verdict to trust. There is also a SEQ_CLS-specific gotcha that we must teach: when you
reload a PEFT sequence-classification model you have to tell the base model `num_labels` and the
`id2label`/`label2id` maps again, because those live in the BASE model's config, not in the saved
adapter. Forget them and the head is rebuilt with the wrong shape or random labels.

**Coordination with Video 7**: Video 7 hands forward `medassist/specialists/train_classifier.py`
`train_classifier(data, labels, out_dir, config=None)` and its `ClassifierTrainConfig` dataclass
(default `encoder="distilbert-base-uncased"`, `target_modules=("q_lin","v_lin")`, `r=8`,
`lora_alpha=16`, `lora_dropout=0.1`), which writes the saved adapter dir this video loads. So
`before/app` of this video equals Video 7 `after/app` byte-for-byte, and this video's
`app_artifact_in` equals Video 7's `app_artifact_out`:
`medassist.specialists.train_classifier.train_classifier` (and `ClassifierTrainConfig`), plus the
inherited classifier-data symbols from v6 (`medassist.specialists.data_clf.load_clf_data`,
`LABELS`, `ID2LABEL`, `LABEL2ID`) and the Module 2-4 spine (`agent/medassist.py`
`build_medassist` with its OPTIONAL specialist slots, `agent/routing.py` `route_source`,
`app.py` `respond`, `config`). This video does NOT touch the agent or the UI; it adds a sibling
inference module under `specialists/`, the mirror of v5's `summarizer.py`.

**Coordination with Video 9**: This video hands forward `medassist/specialists/classifier.py`
`classify(text, adapter_dir, labels, encoder=...)` and its cached loader
`load_classifier(adapter_dir, labels, encoder=...)`. Video 9 (delegate-specialists) registers both
`summarize` (from v5's `summarizer.py`) and `classify` (from this video) as structured agent tools
into the Module 4 tool registry, filling the optional specialist slots by exact name; the agent then
calls `classify` to tag/route a question and `summarize` to condense retrieved passages. So this
video's `app_artifact_out` is part of video 9's `app_artifact_in`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). The classifier is a
  LOCAL encoder model, so there is NO provider call this video; once the encoder is cached the
  notebook runs offline. The smoke-train of a tiny adapter to make the load path real is a few CPU
  steps, not a GPU run.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited generalist (from Module 2 on), but this
  video makes NO LLM call. The whole point of the specialist is to NOT use the big model for this
  narrow job. No `getpass` for the OpenAI key is needed here; the setup cell notes this explicitly.
- **Library choices** (web-verified, June 2026): `peft` (`PeftModel.from_pretrained` to reload the
  adapter over a freshly loaded base), `transformers` (`AutoTokenizer`,
  `AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=N, id2label, label2id)`),
  `torch` + `torch.nn.functional` (`softmax(logits, dim=-1)`, `argmax`), and `datasets` +
  `train_classifier` only to produce a tiny adapter to load in the notebook. peft 0.19 keeps the
  classification head in `modules_to_save` for SEQ_CLS, so the saved artifact carries the head;
  reload still requires re-stating `num_labels` and the label maps on the base.
- **Dataset / source choices**: no NEW dataset this video. We reuse v6's `load_clf_data()` fixture
  (the medical-question -> source-label pairs and the `LABELS` set) only to smoke-train a tiny
  adapter so `classify` has something real to load; in production the adapter dir is the one v7's
  `train_classifier` wrote on a real medical classification set. Held-out sample questions for the
  manual read (V8.3) are short medical questions, not a new corpus.
- **App artifact**: carried IN = `medassist.specialists.train_classifier.train_classifier`
  (+ `ClassifierTrainConfig`), `medassist.specialists.data_clf.load_clf_data` / `LABELS`,
  `agent.routing.route_source`, `build_medassist` (optional specialist slots), `config`.
  Produced OUT = `medassist.specialists.classifier.classify` and
  `medassist.specialists.classifier.load_classifier`.
- **Diagram index**:
  - Diagram slug: `classifier-inference.mmd`
  - Diagram path: `plans/module5/video_8/diagrams/classifier-inference.mmd`
  - Description: a left-to-right inference pipeline for the LoRA encoder classifier, showing how raw
    logits become a (label, confidence) pair. START: a box "question text" with an example
    ("What is a normal resting heart rate?"). ARROW into "tokenizer(text, truncation, max_length=64)"
    producing input_ids + attention_mask. ARROW into a STACKED box "DistilBERT encoder (frozen) +
    LoRA adapters (q_lin, v_lin) + classification head", with a callout "loaded via
    PeftModel.from_pretrained(base, adapter_dir); base needs num_labels + id2label restated". ARROW
    into a "logits" box drawn as a 3-cell vector with raw scores, one cell per class
    [local, remote, web] (e.g. [-0.4, 2.1, 0.3]), labeled "raw scores, NOT probabilities". ARROW
    into "softmax(logits, dim=-1)" producing a "probabilities" box, the same 3 cells now summing to
    1 (e.g. [0.07, 0.80, 0.13]) with a note "sum = 1". From the probabilities box, TWO arrows: one
    to "argmax -> index 1" then to "id2label[1] = 'remote'" (the LABEL output), and one to
    "probs[argmax] = 0.80" (the CONFIDENCE output). END: a "(label, confidence)" box = ("remote",
    0.80). Add a caution callout near the confidence output: "softmax confidence is not a calibrated
    probability; a small classifier can be overconfident, so treat a low score as a fall-back
    signal." Caption the punchline: a classifier emits logits; softmax + argmax + id2label turn them
    into a label, and the winning probability is the confidence.

## App Delta

What `before/app/` already contains (== Video 7 `after/app/`, byte-for-byte):
- `medassist/specialists/__init__.py` (the specialists package).
- `medassist/specialists/baseline.py` `generalist_baseline(...)` (v2, the felt-pain baseline).
- `medassist/specialists/data_summ.py` `load_summ_data(...)` + `SUMM_PREFIX` (v3).
- `medassist/specialists/train_summarizer.py` `train_summarizer(...)` (v4).
- `medassist/specialists/summarizer.py` `summarize(...)` + `load_summarizer(...)` (v5) - the sibling
  pattern this video mirrors for the classifier.
- `medassist/specialists/data_clf.py` `load_clf_data(tokenizer=None, rows=None, max_length=64)`,
  `LABELS = ["local","remote","web"]`, `ID2LABEL`, `LABEL2ID` (v6).
- `medassist/specialists/train_classifier.py` `train_classifier(data, labels, out_dir, config=None)`
  and `ClassifierTrainConfig` (v7): DistilBERT + classification head + LoRA (SEQ_CLS), encoder
  frozen, adapters + head trained, `model.save_pretrained(out_dir)` writes the artifact.
- The inherited Module 2-4 spine: `medassist/agent/medassist.py` `build_medassist(tools=None,
  specialists=None)` (OPTIONAL specialist slots, still empty), `medassist/agent/routing.py`
  `route_source(...)`, `medassist/app.py` `respond()` driving the live Gradio UI, RAG / memory /
  guardrails / tracing / budget modules, `config`.

What `after/app/` must add this video (one new file, `medassist/specialists/classifier.py`):
- A module-level cache `_LOADED: dict[(encoder, adapter_dir, num_labels)] = (tokenizer, model,
  id2label)` so repeated calls do not reload the weights.
- NEW function `load_classifier(adapter_dir, labels, encoder="distilbert-base-uncased") -> (tokenizer,
  model, id2label)`:
  - returns the cached entry if present (keyed by `(encoder, adapter_dir, len(labels))`);
  - otherwise imports `peft.PeftModel` and `transformers.AutoModelForSequenceClassification,
    AutoTokenizer` INSIDE the function (so `import medassist` stays side-effect free), builds
    `id2label`/`label2id` from `labels`, loads
    `base = AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=len(labels),
    id2label=id2label, label2id=label2id)`, wraps it with
    `model = PeftModel.from_pretrained(base, adapter_dir)`, calls `model.eval()`, caches and returns
    `(tokenizer, model, id2label)`.
- NEW function `classify(text, adapter_dir, labels, encoder="distilbert-base-uncased") ->
  (label, confidence)`:
  - imports `torch` and `torch.nn.functional as F` inside the function;
  - `tokenizer, model, id2label = load_classifier(adapter_dir, labels, encoder=encoder)`;
  - `inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)`;
  - `with torch.no_grad(): logits = model(**inputs).logits`;
  - `probs = F.softmax(logits, dim=-1)[0]`; `idx = int(probs.argmax())`;
  - returns `id2label[idx], float(probs[idx])` (the predicted label and its confidence).
- No change to `summarizer.py`, `train_classifier.py`, `data_clf.py`, the agent, routing, the UI,
  RAG, memory, guardrails, config, or the LiteLLM client. The Gradio UI keeps running unchanged;
  this video only adds an inference module the agent (v9) will call as a tool.

Beat 4 builds on the prior artifacts by exact name: `classifier.py` is the SIBLING of v5's
`summarizer.py` inside the SAME `medassist/specialists/` package; it loads the adapter dir written
by v7's `train_classifier`, uses v6's `LABELS` to rebuild `id2label`, and produces the
`(label, confidence)` that the classifier-routing the agent learns in v9/v10 depends on. The new
`classify` / `load_classifier` are what v9 registers as the `classify` tool by exact name.

app_artifact_in: `medassist.specialists.train_classifier.train_classifier` (+
`ClassifierTrainConfig`), `medassist.specialists.data_clf.load_clf_data` / `LABELS` / `ID2LABEL`,
`medassist.agent.routing.route_source`, `medassist.agent.medassist.build_medassist` (optional
specialist slots), `config`
app_artifact_out: `medassist.specialists.classifier.classify`,
`medassist.specialists.classifier.load_classifier`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(load the fine-tuned classifier and turn its logits into a label plus a confidence):
- Slide 1: Title hook - "Check the Classifier on Its Own." Subtitle: a classifier does not hand you
  a label, it hands you logits.
- Slide 2: The problem felt - we trained the classifier in v7, but a trained adapter on disk is not
  a prediction. To USE it we have to reload it correctly (and SEQ_CLS reload has a trap), run a
  forward pass, and turn the raw output into a label we can act on AND a confidence we can trust.
  Skip any step and you get the wrong label, a crash, or a number you should not believe.
- Slide 3: The concept and the pipeline - text -> tokenizer -> encoder + adapters + head -> logits
  -> softmax -> probabilities -> argmax -> id2label. The probability of the winning class is the
  confidence. Present `classifier-inference.mmd` (the logits-to-(label, confidence) pipeline with
  the example vector).
- Slide 4: The SEQ_CLS reload gotcha - with PEFT sequence classification the `num_labels` and the
  `id2label`/`label2id` maps live in the BASE model config, NOT in the saved adapter. So when you
  reload you must pass them again to `AutoModelForSequenceClassification.from_pretrained` before
  wrapping with `PeftModel.from_pretrained`; otherwise the head is the wrong shape or the labels are
  meaningless. Also: softmax confidence is not a calibrated probability, treat low confidence as a
  fall-back signal.
- Slide 5: The bridge into the build - we add `medassist/specialists/classifier.py`
  `classify(...)` (a sibling of v5's `summarizer.py`), load once and cache, and read labels +
  confidence on sample medical questions. Next video the agent delegates routing to this exact
  `classify` and condensing to `summarize`.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_8/before/notebooks/check_classifier.ipynb`
- **After notebook (solved)**:    `module_5/video_8/after/notebooks/check_classifier.ipynb`
- **Before app (full copy)**:     `module_5/video_8/before/app/`  (== Video 7 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_8/after/app/`   (adds specialists/classifier.py: load_classifier + classify)
- **Before slides (HTML deck)**:  `module_5/video_8/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (no OpenAI key) | 3 min | Code (runnable) |
| Section 0b: Train a tiny adapter to load | 4 min | Code (runnable, reuses v6+v7) |
| Section 1: The problem - an adapter on disk is not a prediction | 4 min | Problem markdown + naive demo (runnable) |
| Section 2: The inference-pipeline diagram (logits -> label + confidence) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - logits -> softmax -> argmax -> id2label | 8 min | Beat 3, live-fill # None |
| Section 4: App build - classify + load_classifier in specialists/classifier.py | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 9 | 3 min | Markdown |
| **Total** | **~37 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (load the fine-tuned classifier and turn its logits into a label plus a
confidence), taught with the full 4-beat arc. Setup cells are fully runnable in both before and
after. Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Check the Classifier on Its Own 🔎

In the last video we fine-tuned a small DistilBERT classifier with LoRA and saved its adapters. But
a trained adapter sitting in a folder is not a prediction. In this video we LOAD that classifier and
actually use it, on its own, before the agent ever delegates to it.

In this video you will:
- Feel why a saved adapter dir is not yet a usable classifier: you still have to reload it correctly,
  run a forward pass, and turn the raw output into something you can act on.
- Learn the universal classifier-inference pipeline: a model emits LOGITS (one raw score per class);
  `softmax` turns them into probabilities that sum to 1; `argmax` picks the winning class index; and
  `id2label` turns that index back into a human label. The winning probability is the confidence.
- Learn the SEQ_CLS reload gotcha: with a PEFT sequence classifier, `num_labels` and the
  `id2label`/`label2id` maps live in the BASE model config, not in the saved adapter, so you must
  restate them when you reload.
- Build `classify(...)` in `medassist/specialists/classifier.py`, a sibling of the `summarize(...)`
  we wrote in video 5, that loads the LoRA classifier (cached) and returns `(label, confidence)`.

The big idea: a classifier does not give you a label, it gives you logits; softmax + argmax +
id2label turn them into a label, and the winning probability is a confidence you should treat as a
signal, not gospel.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the inference stack: `transformers` (the encoder + tokenizer), `peft` (to reload the LoRA
adapter), `datasets` (only to build a tiny training set so we have an adapter to load), and `torch`
(already on Colab). There is NO OpenAI key this video: the classifier is a LOCAL model, and the whole
point is to NOT call the big model for this narrow job. These setup cells are fully runnable; you fill
in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q transformers peft datasets accelerate
```

## Cell 3 - Code: Imports + offline-friendly env (runnable setup, NO OpenAI key)

```python
import os

# Keep the encoder load fast and offline-friendly; quiet the tokenizers fork warning. No OpenAI key
# is needed this video: the classifier is a local model, so there is no provider/getpass call here.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ENCODER = "distilbert-base-uncased"
print("torch", torch.__version__, "| device:", "cuda" if torch.cuda.is_available() else "cpu")
```

## Cell 4 - Code: Train a tiny adapter to load (runnable setup, reuses v6 + v7)

```python
# We need a SAVED classifier to load. Reuse v6's data loader and v7's trainer to smoke-train a tiny
# adapter (a couple of steps) on the medical question -> source-label fixture. In production this dir
# is whatever train_classifier wrote on a real dataset; here we make one so the load path is real.
from medassist.specialists import data_clf, train_classifier

tokenizer = AutoTokenizer.from_pretrained(ENCODER)
data, LABELS = data_clf.load_clf_data(tokenizer=tokenizer)   # tokenized pairs + LABELS=["local","remote","web"]
ADAPTER_DIR = "/content/clf_adapter"
cfg = train_classifier.ClassifierTrainConfig(encoder=ENCODER, max_steps=2)  # smoke-train, a few CPU steps
train_classifier.train_classifier(data, LABELS, ADAPTER_DIR, config=cfg)
print("labels:", LABELS, "| adapter saved to:", ADAPTER_DIR, "| files:", sorted(os.listdir(ADAPTER_DIR)))
```

## Cell 5 - Markdown: Beat 1 - the problem (a saved adapter is not a prediction)

```markdown
## Section 1: The problem - a saved adapter is not a prediction

We have an adapter dir on disk. It is tempting to think the classifier is "done". But the folder is
just `adapter_config.json` + `adapter_model.safetensors` (plus the saved head). It does not classify
anything until we (1) reload it over a fresh base, (2) run a forward pass, and (3) turn the raw output
into a label and a confidence. And step 1 has a trap for sequence classifiers: the number of labels
and the id2label map are NOT in the adapter, they are in the base model's config, so we have to pass
them again or the head comes back wrong.

<!-- on camera: open the adapter dir and show it is just config + safetensors + the saved head, no
"predict" anywhere. Stress that loading a SEQ_CLS PEFT model REQUIRES restating num_labels and
id2label on the base; otherwise the head is the wrong shape or the labels are meaningless. Make the
"it is not a prediction yet" gap concrete before writing any inference code. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# The adapter dir is just files. Look at it, and confirm there is no "predict" - only weights + config.
import json
print("adapter files:", sorted(os.listdir(ADAPTER_DIR)))
with open(os.path.join(ADAPTER_DIR, "adapter_config.json")) as fh:
    acfg = json.load(fh)
print("adapter task_type:", acfg.get("task_type"))            # SEQ_CLS
print("num_labels / id2label in the ADAPTER config?",
      "num_labels" in acfg, "id2label" in acfg)               # False, False -> they live on the BASE
# So to use this we must reload over a base that knows num_labels + id2label, then run a forward pass.
```

## Cell 7 - Markdown: Beat 2 - the inference-pipeline diagram

```markdown
## Section 2: From logits to a label and a confidence (diagram first)

Before any code: here is the whole inference pipeline. The question text is tokenized, the frozen
encoder plus the LoRA adapters plus the classification head produce LOGITS (one raw score per class),
`softmax` turns the logits into probabilities that sum to 1, `argmax` picks the winning class index,
and `id2label` turns that index back into a label. The probability of the winning class is the
confidence.

<!-- DIAGRAM: classifier-inference -->

The diagram shows the logits as a small vector of raw scores (one per label: local / remote / web),
then the same vector after softmax (now summing to 1), then the two outputs split off: argmax +
id2label gives the LABEL, and the winning probability gives the CONFIDENCE. It also flags the reload
note (num_labels + id2label restated on the base) and the caution that softmax confidence is not a
calibrated probability, so a low score is a fall-back signal, not a verdict.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (logits by hand)

```markdown
## Section 3: Isolated demo - turn logits into a label and a confidence

Let's do the three steps by hand on a fake logits vector, with NO MedAssist code, so the mechanic is
crystal clear. We will make up a logits tensor for three classes, softmax it, argmax it, and map the
index through a tiny id2label. This is the exact arithmetic the real classifier will do; seeing it on
made-up numbers first makes the real call obvious.

<!-- on camera: build a fake logits tensor for [local, remote, web]; show softmax turning it into
probabilities that sum to ~1; show argmax giving the index; map the index through id2label to a label;
read the winning probability as the confidence. Nothing here loads a model - it is pure tensor math. -->
```

## Cell 9 - Code: Beat 3 - softmax + argmax + id2label on fake logits (bare # None)

```python
# Isolated mechanic: turn a made-up logits vector into a (label, confidence). No model involved.
# 1. id2label = {0: "local", 1: "remote", 2: "web"}
# 2. logits = torch.tensor([[-0.4, 2.1, 0.3]])                 # one raw score per class (fake)
# 3. probs = F.softmax(logits, dim=-1)[0]                      # probabilities, sum to 1
# 4. print("probs:", probs, "| sum:", float(probs.sum()))     # sum ~ 1.0
# 5. idx = int(probs.argmax())                                 # winning class index -> 1
# 6. print("label:", id2label[idx], "| confidence:", float(probs[idx]))   # remote, ~0.80
# None
```

## Cell 10 - Markdown: Beat 3 - read the confidence honestly

```markdown
One more thing before we touch the model: the confidence we just read is just the winning softmax
probability. It is NOT a calibrated "80 percent chance I am right". A small classifier trained on a
little data is often OVERCONFIDENT, so a high number does not prove the label is correct, and a low
number is a useful signal that the model is unsure. We will keep returning the confidence so the
caller (the agent, next videos) can choose to fall back when it is low.

<!-- on camera: stress that softmax confidence is not a true probability of correctness; modern nets
are overconfident; the right mental model is "treat low confidence as a fall-back signal, not the
label as gospel". This motivates why classify returns the confidence at all, not just the label. -->
```

## Cell 11 - Code: Beat 3 - eyeball a low-confidence case (bare # None)

```python
# Show what a near-tie looks like: similar logits -> a spread-out softmax -> low top confidence.
# 1. tie_logits = torch.tensor([[0.9, 1.0, 0.8]])             # three classes almost even
# 2. tie_probs = F.softmax(tie_logits, dim=-1)[0]
# 3. print("probs:", tie_probs)                                # all near 0.33, no clear winner
# 4. print("top confidence:", float(tie_probs.max()))         # low -> the model is unsure here
# None
```

## Cell 12 - Markdown: Beat 3 - tokenize one question (isolated)

```markdown
Now the front of the pipeline, still in isolation: tokenize one question into the tensors the model
reads. We call the tokenizer with `return_tensors="pt"`, truncation on, and a small `max_length`
(questions are short). We are not running the model yet, just seeing the `input_ids` and
`attention_mask` that go in.

<!-- on camera: tokenize a sample question with return_tensors="pt"; show the input_ids and
attention_mask shapes; note max_length=64 is plenty for a short question. This is what feeds the
forward pass in the app build next. -->
```

## Cell 13 - Code: Beat 3 - tokenize one question (bare # None)

```python
# Tokenize one question into model-ready tensors (no forward pass yet).
# 1. enc = tokenizer("What is a normal resting heart rate?", return_tensors="pt",
#                    truncation=True, max_length=64)
# 2. print("keys:", list(enc.keys()))                          # input_ids, attention_mask
# 3. print("input_ids shape:", enc["input_ids"].shape)        # [1, seq_len]
# None
```

## Cell 14 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build classify in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/specialists/classifier.py`, a sibling
of the `summarizer.py` we wrote in video 5 inside the same `specialists/` package. We write two
functions:
- `load_classifier(adapter_dir, labels, encoder="distilbert-base-uncased")`: rebuild id2label/label2id
  from `labels`, load the base with `AutoModelForSequenceClassification.from_pretrained(encoder,
  num_labels=len(labels), id2label=..., label2id=...)` (the SEQ_CLS reload step that restates the
  label info on the base), wrap it with `PeftModel.from_pretrained(base, adapter_dir)`, call
  `model.eval()`, and CACHE the result keyed by `(encoder, adapter_dir, len(labels))` so we do not
  reload the weights on every call.
- `classify(text, adapter_dir, labels, encoder=...)`: load (cached), tokenize, run a forward pass
  under `torch.no_grad()`, softmax the logits, take argmax for the index, and return
  `(id2label[idx], float(probs[idx]))`.

<!-- on camera: emphasize this is a SIBLING of video 5's specialists/summarizer.py and follows the
same load-once-and-cache shape; the SEQ_CLS reload MUST restate num_labels + id2label on the base
(point back to the Beat 1 gotcha); model.eval() + torch.no_grad() for inference; the returned
confidence is probs[argmax]. This exact classify is what video 9 registers as the agent's classify
tool. -->
```

## Cell 15 - Code: Beat 4 - load_classifier with the SEQ_CLS reload + cache (bare # None)

```python
# In medassist/specialists/classifier.py - load the LoRA classifier, restating label info, and cache.
# _LOADED = {}   # cache keyed by (encoder, adapter_dir, num_labels) -> (tokenizer, model, id2label)
#
# def load_classifier(adapter_dir, labels, encoder="distilbert-base-uncased"):
#     key = (encoder, adapter_dir, len(labels))
#     if key in _LOADED:
#         return _LOADED[key]                                  # do not reload the weights
#     id2label = {i: l for i, l in enumerate(labels)}
#     label2id = {l: i for i, l in enumerate(labels)}
#     tok = AutoTokenizer.from_pretrained(encoder)
#     base = AutoModelForSequenceClassification.from_pretrained(   # SEQ_CLS reload: restate label info
#         encoder, num_labels=len(labels), id2label=id2label, label2id=label2id)
#     model = PeftModel.from_pretrained(base, adapter_dir)     # wrap the base with the saved adapter
#     model.eval()                                             # inference mode (no dropout)
#     _LOADED[key] = (tok, model, id2label)
#     return _LOADED[key]
# None
```

## Cell 16 - Code: Beat 4 - classify: forward pass -> softmax -> (label, confidence) (bare # None)

```python
# The classify function: load (cached), forward pass, softmax, argmax, id2label.
# def classify(text, adapter_dir, labels, encoder="distilbert-base-uncased"):
#     tok, model, id2label = load_classifier(adapter_dir, labels, encoder=encoder)
#     inputs = tok(text, return_tensors="pt", truncation=True, max_length=64)
#     with torch.no_grad():                                    # no gradients at inference
#         logits = model(**inputs).logits                      # raw scores, one per class
#     probs = F.softmax(logits, dim=-1)[0]                     # probabilities, sum to 1
#     idx = int(probs.argmax())                                # winning class index
#     return id2label[idx], float(probs[idx])                  # (label, confidence)
# None
```

## Cell 17 - Markdown: Beat 4 - read labels + confidence on sample questions

```markdown
Run `classify` on a few held-out sample questions and READ the output: each gets a label from the set
and a confidence. We check the labels are sensible for the source (an upload question should lean
"local", a current-events question should lean "web") and note where confidence is low or the label
is off. This is the manual read v8 is about (V8.3); with a tiny smoke-trained adapter the labels may
be rough, which is exactly the kind of error pattern to call out.

<!-- on camera: call classify on 3-4 sample questions; read each (label, confidence); point out which
look right and which do not, and note that low confidence is a signal to fall back rather than trust.
This is the isolated quality read before the agent delegates to it in v9. -->
```

## Cell 18 - Code: Beat 4 - read labels + confidence on samples (bare # None)

```python
# Read labels + confidence on a few sample questions (no LLM, no network - a local model).
# 1. samples = [
#        "What does my uploaded lab report say about my cholesterol?",   # expect ~ local
#        "What is a normal resting heart rate for an adult?",            # expect ~ remote
#        "What is the latest CDC guidance on flu vaccines this season?", # expect ~ web
#    ]
# 2. for q in samples:
#        label, conf = classify(q, ADAPTER_DIR, LABELS, encoder=ENCODER)
#        print(f"{label:>7}  ({conf:.2f})  <- {q}")
# 3. # note: with a 2-step smoke-train the labels may be rough; that is an expected error pattern.
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the classifier, checked on its own

You loaded the fine-tuned LoRA classifier and turned its raw output into a decision. The pipeline is
the lesson and it is the same for every classifier: text -> tokenizer -> encoder + adapters + head ->
logits -> softmax -> argmax -> id2label, with the winning probability as the confidence. We packaged
it as `classify(...)` in `medassist/specialists/classifier.py`, a sibling of video 5's
`summarizer.py`, with a `load_classifier(...)` that caches the loaded model and restates the label
info on the base (the SEQ_CLS reload step).

Production take-homes:
- For a PEFT sequence classifier, num_labels and the id2label/label2id maps live in the BASE model
  config, NOT in the saved adapter. Always restate them on
  AutoModelForSequenceClassification.from_pretrained before wrapping with PeftModel.from_pretrained,
  or the head comes back the wrong shape or with meaningless labels.
- Softmax confidence is NOT a calibrated probability. Modern networks, and a small classifier trained
  on little data, are often overconfident. Treat a low confidence as a fall-back signal (ask the big
  model, or ask the user to clarify), and consider temperature scaling on a validation set if you
  need confidences you can trust.
- Load the model ONCE and cache it; reloading weights per request is the classic latency bug. Use
  model.eval() (so dropout is off) and torch.no_grad() (so no gradients are tracked) for inference.
- A small fine-tuned classifier for source/intent routing is cheaper and faster than asking the big
  LLM to route every question, which is the whole reason this specialist exists. Pair it with a
  confidence threshold so the cheap path handles the confident cases and the LLM is the fall-back.

Next video: the agent stops doing these narrow jobs itself. We register `classify` (from this video)
and `summarize` (from video 5) as structured agent tools, filling the Module 4 optional specialist
slots, so MedAssist delegates routing to the classifier and condensing to the summarizer, live in the
same Gradio window.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (load the classifier; logits -> label + confidence)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 7 after/app recorded (byte-for-byte); app_artifact_in == Video 7 app_artifact_out
- [ ] Colab setup: install (transformers + peft + datasets) + imports + tiny-adapter train, all runnable; no OpenAI key
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (classifier-inference), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (softmax/argmax/id2label on fake logits; tokenize one question), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds specialists/classifier.py (load_classifier + classify)
- [ ] Beat 4 references the prior app artifact by exact name (summarizer.py sibling, train_classifier, data_clf LABELS)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: HF transformers + peft + datasets + torch; no LLM call this video (local model)
- [ ] SEQ_CLS reload gotcha taught: num_labels + id2label restated on the base, not in the adapter
- [ ] Inference mechanic taught: softmax(dim=-1) -> argmax -> id2label; confidence = probs[argmax]
- [ ] Load-once-and-cache + model.eval() + torch.no_grad() taught
- [ ] Library paths web-verified current stable (PeftModel.from_pretrained, AutoModelForSequenceClassification, F.softmax)
- [ ] Recording timing reasonable for one video (~37 min)
- [ ] Bridges to Video 9 (register classify + summarize as agent tools) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://github.com/huggingface/peft/issues/1486 - with PEFT seq/token classification the user must
   remember num_labels (config.num_labels) and the id2label mapping (config.id2label) because they
   live in the base model config, not the saved adapter; confirms the SEQ_CLS reload gotcha taught in
   Beat 1 and realized in load_classifier (restating num_labels + id2label/label2id on the base).
2. https://discuss.huggingface.co/t/inside-the-token-classification-pipeline-pytorch - the standard
   inference path is probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)[0] then
   argmax for the predicted class; confirms F.softmax(logits, dim=-1)[0] + argmax in classify.
3. https://huggingface.co/docs/peft/package_reference/peft_model - PeftModel.from_pretrained loads a
   saved adapter over a base transformer to apply a PEFT method; confirms
   PeftModel.from_pretrained(base, adapter_dir) as the reload path in load_classifier.
4. https://geoffpleiss.com (On Calibration of Modern Neural Networks / temperature scaling) - modern
   neural networks output overconfident, poorly calibrated softmax confidences; temperature scaling
   recalibrates them; supports the take-home that softmax confidence is a fall-back signal, not a
   calibrated probability.
5. https://discuss.streamlit.io/t/pytorch-model-demo-load-the-model-inference-only-once - load the
   fine-tuned model once and reuse it for inference rather than reloading weights every request;
   supports the load-once-and-cache pattern (the _LOADED cache + model.eval()).
6. https://www.reddit.com/r/learnmachinelearning (Intent Classification vs LLM Routing: tested in
   production) - a small fine-tuned classifier for intent routing is cheaper and faster than routing
   every query through the LLM, with confidence-based fall-back; supports the take-home that the
   classifier specialist exists to make routing cheap, paired with a confidence threshold.
7. https://arxiv.org/abs/... (Intent Classification for Bank Chatbots through LLM Fine-Tuning) - a
   fine-tuned classifier over a fixed label set delivers strong routing performance for a chatbot
   with predetermined responses; supports the explicit LABELS = [local, remote, web] routing design
   the classifier assists (route_source) in v9/v10.
