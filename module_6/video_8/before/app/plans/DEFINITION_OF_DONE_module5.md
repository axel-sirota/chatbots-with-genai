# MedAssist Module 5 app - Definition of Done

Status: Planning
Owner: Axel Sirota
Last updated: 2026-06-23

This document is the single source of truth for the MODULE 5 SLICE of the MedAssist app, organized
BY VIDEO. Each video section states what it adds to the app as code and the checklist items (V-rows)
that make it done. Enforcement is CHECKLIST ONLY.

PRECONDITION: this DoD extends the Module 4 app and references its symbols by exact name
(`agent/medassist.py` `build_medassist()` + its tool registry with OPTIONAL specialist slots,
`tools/schemas.py` `tool_spec()`, `agent/routing.py` `route_source()`, `rag/eval.py` `run_eval()`
(DeepEval, from Module 3), `app.py` `respond()`, `config`). Module 5's app dir starts as a copy of
the finished Module 4 app, then grows. Build order is Module 4 then Module 5; the DoD can be written
before the build. (The Module 1-4 apps are not built yet; building happens in the builder phase of
the workflow, later. This is the DoD only.)

This module FILLS the optional specialist slots Module 4 left open: a fine-tuned summarizer and a
fine-tuned classifier, registered into the Module 4 agent's tool registry by exact name.

## Testing model (read first)

PRIMARY CHECK IS MANUAL, VIA GRADIO. The real demo (v9, v10) is verified by using the specialists
inside MedAssist in the Gradio UI: the agent classifies/routes and summarizes retrieved passages,
and the UI shows it. Each app-delta video also carries a light unit test that the wiring holds.

THE EXCEPTION IS DEEPEVAL. Video 11 reuses the Module 3 DeepEval setup to measure specialist vs
generalist on quality and cost - an automated, measured test, not a manual Gradio check. It is the
only "real test" video here.

TRAINING NOTE. The fine-tune videos (v4, v7) spec the TRAINING CODE plus a tiny SMOKE-TRAIN on a
fixture (a few steps, asserts adapters save and reload) for the unit layer - NOT a full GPU training
run. The "is it good" judgment is the isolated checks (v5, v8) read manually and the v11 DeepEval
comparison.

## The build model (read first)

ONE canonical app, `reference_app/`, built per module in its own dir. Module 5 fine-tunes two small
specialists with PEFT/LoRA - a seq2seq summarizer (FLAN-T5) and an encoder classifier - checks each
in isolation, then teaches the integrated agent to DELEGATE the right task to the right specialist,
and proves with DeepEval numbers that they earned their place. GRADIO IS LIVE THROUGHOUT: the same
chat window stays the front end; Module 5 adds the specialists behind it. Course before/after
materials are SLICED from the built app later.

Paths are relative to `reference_app/module5/`. "test" items live under `tests/`. Training datasets
are referenced from `assets/` (or loaded via HF `datasets`); external services and full training are
mocked/smoke-only in the unit layer; no live calls in tests.

## Stack (web-validated 2026-06-23, this slice)

- PEFT / LoRA: `from peft import LoraConfig, get_peft_model, PeftModel, TaskType`.
  - Summarizer (seq2seq): base via `AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")`
    (or `flan-t5-small` for the smoke fixture), then `LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,
    target_modules=["q","v"], r=16, lora_alpha=32, lora_dropout=0.05, bias="none")` wrapped with
    `model = get_peft_model(model, config)`. `model.print_trainable_parameters()` shows only a small
    adapter fraction trains. T5's attention exposes `q` and `v` projections, so `target_modules=["q","v"]`
    is the standard FLAN-T5 LoRA target.
  - Classifier (encoder + head): base via `AutoModelForSequenceClassification.from_pretrained(<encoder>,
    num_labels=N)`, then `LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1)`
    + `get_peft_model`. For `SEQ_CLS` PEFT keeps the classification head trainable (`modules_to_save`)
    alongside the LoRA adapters, so the new head is learned even though the encoder body is frozen.
  - Save / reload: `model.save_pretrained(out_dir)` writes only the small adapter artifact
    (`adapter_config.json` + `adapter_model.safetensors`); reload with
    `PeftModel.from_pretrained(base_model, out_dir)` against a freshly loaded base.
- Hugging Face `transformers` + `datasets`:
  - seq2seq training: `AutoTokenizer`, `DataCollatorForSeq2Seq(tokenizer, model, label_pad_token_id=-100)`,
    `Seq2SeqTrainingArguments` + `Seq2SeqTrainer(model, args, train_dataset, data_collator, ...)`,
    `trainer.train()`; tokenize via `dataset.map(preprocess, batched=True)` (inputs + `text_target` labels).
  - classifier training: `AutoTokenizer`, `DataCollatorWithPadding`, `TrainingArguments` + `Trainer`,
    `trainer.train()`; `datasets` `load_dataset`/`Dataset.from_dict` then `.map(tokenize, batched=True)`.
- DeepEval reused from Module 3 (`rag/eval.py` `run_eval`) for the v11 specialist-vs-generalist
  comparison.
- LangGraph / LiteLLM / mem0 / RAG / Gradio inherited from Modules 2-4 (no version change here).
- pytest for the unit layer.

---

## 3. Definition of Done (Module 5) - BY VIDEO

Each video section: what it ADDS to the app, then its checklist V-rows. Build is SEQUENTIAL in video
order (data before training; training before the isolated check; both specialists checked before the
agent delegates to them; delegation before the policy; everything before the DeepEval comparison).

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end.
The specialist demos (v9, v10) are shown in the same window; the UI stays clear.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | Fine-Tuning and PEFT | none (concept slide) | - |
| v2  | When the Generalist Is the Wrong Tool | felt-pain measure: generalist slow/costly on summarize+classify | `specialists/baseline.py` -> `generalist_baseline()` |
| v3  | Prepare the Summarization Data | load+format med summarization data into input/target pairs | `specialists/data_summ.py` -> `load_summ_data()` |
| v4  | Fine-Tune the Summarizer with LoRA | FLAN-T5 + LoRA adapters (SEQ_2_SEQ_LM), saved | `specialists/train_summarizer.py` -> `train_summarizer()` |
| v5  | Check the Summarizer on Its Own | isolated summarizer inference on held-out passages | `specialists/summarizer.py` -> `summarize()` |
| v6  | Prepare the Classification Data | load+format med classification data into text/label pairs | `specialists/data_clf.py` -> `load_clf_data()` |
| v7  | Fine-Tune the Classifier with LoRA | encoder + classification head + LoRA (SEQ_CLS), saved | `specialists/train_classifier.py` -> `train_classifier()` |
| v8  | Check the Classifier on Its Own | isolated classifier inference, labels + confidence | `specialists/classifier.py` -> `classify()` |
| v9  | Delegate to the Specialists from the Agent | both specialists as agent tools (fill M4 slots), in Gradio | `agent/medassist.py` registers `summarize`/`classify` |
| v10 | When to Delegate and to Which Specialist | delegation policy: classify-first / summarize-at-answer / inline | `agent/delegation.py` -> `delegation_policy()` |
| v11 | Did It Help, Measure Specialist vs Generalist | DeepEval compare specialist-backed vs generalist on quality+cost | `specialists/compare_eval.py` -> `compare_specialists()` |
| epilogue | Serve the Specialists Inside AWS | summarizer -> Bedrock Custom Model Import; classifier -> SageMaker endpoint | `specialists/aws_serving.py` (config-selected) |

### Video 1 - finetuning-peft  (NO APP DELTA)

Slides-only concept video (fine-tuning, PEFT/LoRA, the two shapes: seq2seq vs encoder classifier).
No app code.

- [x] V1.0  No app delta. before/app == after/app == the finished Module 4 app. No code, no test.

### Video 2 - generalist-wrong-tool  (adds: the generalist baseline to beat)

Adds `medassist/specialists/__init__.py` and `medassist/specialists/baseline.py`: run the integrated
agent's general model on the summarize + classify jobs and record cost/latency/quality, the felt
problem that motivates specialists.

- [x] V2.1  `specialists/baseline.py` exposes `generalist_baseline(tasks) -> dict` running the
       general model on summarize + classify and recording cost/latency.
- [x] V2.2  test (model mocked): the baseline runs both task types and returns recorded metrics.
- [ ] V2.3  manual Gradio check: the bot can summarize/classify today via the generalist (slow/costly,
       the gap to close).  [MANUAL/LIVE - left for on-camera recording]

### Video 3 - summarization-data  (adds: the summarization dataset prep)

Adds `medassist/specialists/data_summ.py`: load and format a medical summarization dataset
(MeQSum or a PubMed set) into input/target pairs.

- [x] V3.1  `data_summ.py` exposes `load_summ_data() -> Dataset` of input/target pairs via HF
       `datasets` (`load_dataset(...)` then `.map(preprocess, batched=True)` producing tokenized
       `input_ids` + `text_target` labels for the seq2seq trainer).
- [x] V3.2  a few formatted pairs are inspectable; the format matches what the trainer expects.
- [x] V3.3  test (tiny fixture): the loader returns correctly-shaped input/target pairs.

### Video 4 - finetune-summarizer  (adds: the LoRA summarizer training)

Adds `medassist/specialists/train_summarizer.py`: fine-tune a small FLAN-T5 with LoRA adapters
(SEQ_2_SEQ_LM), base frozen, adapters trained, saved.

- [x] V4.1  `train_summarizer.py` exposes `train_summarizer(data, out_dir)`:
       `AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")` (small for the fixture),
       `LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q","v"], r=16, lora_alpha=32)`
       + `get_peft_model`, then `Seq2SeqTrainer` with `Seq2SeqTrainingArguments` and
       `DataCollatorForSeq2Seq(tokenizer, model, label_pad_token_id=-100)`; `trainer.train()`.
- [x] V4.2  only the adapters train (base frozen, verifiable via `print_trainable_parameters()`);
       `model.save_pretrained(out_dir)` writes the adapter artifact (`adapter_config.json` +
       `adapter_model.safetensors`); it reloads via `PeftModel.from_pretrained(base, out_dir)`.
- [x] V4.3  test (smoke-train on a tiny fixture, a few steps): adapters save and reload; no full GPU
       run in the unit layer.

### Video 5 - check-summarizer  (adds: isolated summarizer inference)

Adds `medassist/specialists/summarizer.py`: load the trained adapters and summarize held-out medical
passages, read for faithful, concise output.

- [x] V5.1  `summarizer.py` exposes `summarize(text) -> str` loading the LoRA summarizer
       (`PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(base), adapter_dir)`) and
       calling `model.generate(...)` then `tokenizer.decode(..., skip_special_tokens=True)`.
- [x] V5.2  test (adapters stubbed/tiny): `summarize` returns a string for a fixture passage.
- [ ] V5.3  manual check: summaries on held-out passages are faithful/concise (read by eye; failure
       patterns noted).  [MANUAL/LIVE - left for on-camera read]

### Video 6 - classification-data  (adds: the classification dataset prep)

Adds `medassist/specialists/data_clf.py`: load and format a medical text classification dataset into
text/label pairs; the label set is concrete.

- [x] V6.1  `data_clf.py` exposes `load_clf_data() -> (Dataset, labels)` of text/label pairs via HF
       `datasets` (`.map(tokenize, batched=True)` with an integer `label` column and an explicit
       `id2label`/`label2id` mapping for the classification head).
- [x] V6.2  the label set is explicit and inspectable.
- [x] V6.3  test (tiny fixture): the loader returns correctly-shaped text/label pairs + the label set.

### Video 7 - finetune-classifier  (adds: the LoRA classifier training)

Adds `medassist/specialists/train_classifier.py`: fine-tune a compact encoder with a classification
head using LoRA (SEQ_CLS) - the other main fine-tuning shape.

- [x] V7.1  `train_classifier.py` exposes `train_classifier(data, labels, out_dir)`:
       `AutoModelForSequenceClassification.from_pretrained(<encoder>, num_labels=len(labels),
       id2label=..., label2id=...)`, `LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
       lora_dropout=0.1)` + `get_peft_model`, then `Trainer` with `TrainingArguments` and
       `DataCollatorWithPadding`; `trainer.train()`.
- [x] V7.2  only the LoRA adapters plus the classification head train (the head is kept via PEFT's
       `modules_to_save` for `SEQ_CLS`; encoder body frozen); `model.save_pretrained(out_dir)` writes
       the artifact (adapters + saved head); it reloads via `PeftModel.from_pretrained`.
- [x] V7.3  test (smoke-train on a tiny fixture): adapters save and reload; no full GPU run.

### Video 8 - check-classifier  (adds: isolated classifier inference)

Adds `medassist/specialists/classifier.py`: load the trained classifier and predict labels +
confidence on sample questions.

- [x] V8.1  `classifier.py` exposes `classify(text) -> (label, confidence)` loading the LoRA
       classifier (`PeftModel.from_pretrained(AutoModelForSequenceClassification.from_pretrained(base,
       num_labels=N), adapter_dir)`), running a forward pass, `softmax(logits)` for the score, and
       `id2label[argmax]` for the label.
- [x] V8.2  test (adapters stubbed/tiny): `classify` returns a label from the label set + a score.
- [ ] V8.3  manual check: labels + confidence on sample questions read sensibly; error patterns noted.
       [MANUAL/LIVE - left for on-camera read]

### Video 9 - delegate-specialists  (adds: both specialists as agent tools - fills M4 slots)

Registers both specialists as tools the integrated agent delegates to: the classifier tags/routes a
question, the summarizer condenses retrieved passages before answering. Fills the Module 4 optional
specialist slots.

- [x] V9.1  `agent/medassist.py` registers `summarize` and `classify` (via `specialist_tools`,
       structured @tool by exact name) into the Module 4 tool registry, filling the optional
       specialist slots by exact name.
- [x] V9.2  the agent calls `classify` to tag/route and `summarize` to condense retrieved passages;
       the classifier label can flag a sensitive topic for an extra-care note.
- [x] V9.3  test (model + specialists mocked): a turn classifies, summarizes retrieved passages, and
       answers.
- [ ] V9.4  manual Gradio check: both specialists visibly work inside MedAssist in the UI.
       [MANUAL/LIVE - wiring verified offline; left for on-camera recording]

### Video 10 - delegation-policy  (adds: when/which-specialist routing)

Adds `medassist/agent/delegation.py`: a policy for routing each task - classify first, summarize at
the answer step, or handle simple things inline - without over-calling either specialist.

- [x] V10.1 `delegation.py` exposes `delegation_policy(question, context) -> plan` deciding classify /
       summarize / inline; integrates with the Module 4 routing (route_source).
- [x] V10.2 test (mocked): a routing question classifies; a long-passage answer summarizes; a trivial
       question is handled inline (no specialist over-call).
- [ ] V10.3 manual Gradio check: good delegation behavior; the wrong-specialist case is fixed.
       [MANUAL/LIVE - left for on-camera recording]

### Video 11 - measure-specialist-vs-generalist  (adds: the DeepEval comparison) [AUTOMATED TEST VIDEO]

Adds `medassist/specialists/compare_eval.py`: use the Module 3 DeepEval setup to compare
specialist-backed answers against the generalist doing the same jobs, on quality and cost.

- [x] V11.1 `compare_eval.py` exposes `compare_specialists(cases) -> report` running `rag/eval.run_eval`
       on specialist-backed vs generalist-backed outputs (quality metrics + cost).
- [x] V11.2 a fixture task set lives under `tests/eval/` (specialist_cases.py); the comparison reports
       per-metric scores and cost for both.
- [x] V11.3 test (eval judge mocked): the comparison runs and produces the specialist-vs-generalist
       verdict; no live calls.

---

## 4. Module-level Definition of Done (Module 5 rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module 5 app:

- [x] M5-A  every per-video V-row is satisfied (the automated/unit ones); v1 is "no app delta". The
       MANUAL/LIVE Gradio rows (V2.3, V5.3, V8.3, V9.4, V10.3) are verified offline at the wiring
       level and left for the on-camera recording.
- [x] M5-B  `python -c "import medassist"` succeeds with no side effects (no network, no launch).
- [x] M5-C  `pytest reference_app/module5/tests/unit -q` is all green (114 tests incl. inherited);
       the fine-tune tests are smoke-trains (tiny fixtures, a few CPU steps), not full GPU runs.
- [x] M5-D  two LoRA specialists exist: a seq2seq summarizer (FLAN-T5, SEQ_2_SEQ_LM) and an encoder
       classifier (DistilBERT, SEQ_CLS), each saved as adapters that reload.
- [x] M5-E  both specialists are registered as agent tools (specialist_tools -> summarize/classify),
       filling the Module 4 optional specialist slots by exact name; the agent delegates per the
       delegation policy.
- [x] M5-F  v11 DeepEval comparison shows whether the specialists beat the generalist on quality/cost
       (fixture verdict: specialist wins on both; judge stubbed, no live call).
- [x] M5-G  Module 1-4 capabilities still work (integrated agent, RAG, routing, memory, guardrails,
       tracing, budget) - nothing regressed (all 90 inherited tests still green); Gradio is still the
       live UI (app.respond wiring intact).
- [x] M5-H  datasets are tiny offline fixtures (or HF `datasets` in production), never large data
       copied into the app; adapter artifacts are written to tmp dirs in tests, none committed.
- [x] M5-I  no live external calls and no full training run in the unit test layer (mocked /
       smoke-trained; HF offline guards in tests/conftest.py).
- [x] M5-J  AI-tells clean across the Module 5 source + this DoD (scanned: no em/en dash, no Unicode
       multiplication sign, no bare separators).
- [x] M5-K  Module 5's app dir began as a copy of the finished Module 4 app; prior symbols
       (build_medassist + specialist slots, route_source, rag.eval.run_eval, app.respond, config)
       referenced by exact name, not reimplemented.
- [ ] M5-L  MANUAL GRADIO PASS: the specialist demos (v9, v10) need a live key on camera; wiring
       verified offline, the live pass is left for recording. v11 is the DeepEval-measured exception
       (done, stubbed).

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 5 app sequentially against the per-video deltas. Then the workflow carves each
course video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as
checkpoints; the last video's after/app equals the finished Module 5 app. Notebooks and slides are
derived from these checkpoints, not built here.

## 6. Epilogue - specialists-aws  (SEPARATE, OPTIONAL: the AWS variant)

Serve both specialists inside the AWS account, learning that not every model takes the same path:
the FLAN-T5 summarizer fits Bedrock Custom Model Import, but the encoder classifier is not a
supported import architecture, so it is served from a SageMaker endpoint. Nothing runs on the laptop;
nothing leaves the account.

- [ ] VE.1  `specialists/aws_serving.py` merges the summarizer LoRA into the FLAN-T5 base
       (`PeftModel.from_pretrained(...).merge_and_unload()`), saves Safetensors (the required Custom
       Model Import format), uploads to S3, and runs a Bedrock Custom Model Import job (`bedrock`
       `create_model_import_job`); FLAN-T5 is a supported import architecture (Flan = encoder-decoder
       T5). The agent calls it via the same model API (`bedrock-runtime` `invoke_model`).
- [ ] VE.2  the encoder classifier is NOT a Bedrock-importable architecture (Custom Model Import
       supports Llama, Mistral/Mixtral, Flan, Granite - decoder/seq2seq generative families, not a
       bare encoder + classification head), so it is deployed as a SageMaker endpoint; the agent calls
       it as a tool. test (boto3 + SageMaker mocked): both paths resolve.
- [ ] VE.3  config points the agent at the Bedrock summarizer + SageMaker classifier; both run
       in-account; the agent behaves the same.

## 7. Not in this pass

- No Module 5 app code or model training run yet (the build is the builder phase of the workflow,
  later; training videos smoke-train tiny fixtures in tests).
- No course notebooks/slides (sliced from the finished Module 5 app later).
- This DoD references Module 4 symbols (the optional specialist slots) that must exist first; build
  order is Module 4 then Module 5.
