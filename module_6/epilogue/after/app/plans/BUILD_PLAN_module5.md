# Module 5 reference-app build plan (executed against DEFINITION_OF_DONE_module5.md)

Built sequentially in DoD video order. ONE growing package at reference_app/module5/medassist,
NOT sliced by video. Module 5 started as a byte copy of the finished Module 4 app (90 tests green).

## Validated stack (against the actually installed versions, 2026-06-24)

- peft 0.19.1, transformers 5.12.1, datasets 5.0.0, accelerate 1.13.0, torch 2.12.0 (all already
  in the shared venv ~/.venv/ai-global).
- transformers 5.x Trainer API: use `eval_strategy` (NOT `evaluation_strategy`), `use_cpu=True`
  (NOT `no_cuda`), `report_to=[]`, `save_strategy="no"`, `max_steps` for smoke. Confirmed by
  signature introspection of the installed TrainingArguments.
- peft 0.19.1 does NOT auto-infer target_modules for distilbert; must pass them explicitly.
  - FLAN-T5 seq2seq: target_modules=["q","v"] (T5 attention q/v projections).
  - DistilBERT encoder: target_modules=["q_lin","v_lin"] (distilbert attention lin names).
  - SEQ_CLS keeps the classifier head trainable automatically (modules_to_save), encoder frozen.
- Smoke-train round-trips validated offline (HF_HUB_OFFLINE=1) for BOTH shapes in under 1s each:
  train a few steps, save_pretrained writes adapter_config.json + adapter_model.safetensors,
  reload via PeftModel.from_pretrained against a fresh base.
- Cached models available offline: google/flan-t5-small (summarizer fixture base),
  distilbert-base-uncased (classifier fixture base).

## Build order (app-delta videos only; v1 is slides-only / no app delta)

- v2  specialists/__init__.py + specialists/baseline.py -> generalist_baseline(tasks) (model mocked)
- v3  specialists/data_summ.py -> load_summ_data() (tiny fixture, tokenized input/target pairs)
- v4  specialists/train_summarizer.py -> train_summarizer(data, out_dir) (LoRA SEQ_2_SEQ_LM, smoke)
- v5  specialists/summarizer.py -> summarize(text) (load adapter, generate)
- v6  specialists/data_clf.py -> load_clf_data() -> (Dataset, labels) (tiny fixture, label set)
- v7  specialists/train_classifier.py -> train_classifier(data, labels, out_dir) (LoRA SEQ_CLS, smoke)
- v8  specialists/classifier.py -> classify(text) -> (label, confidence)
- v9  agent/medassist.py: register summarize + classify into the M4 specialist slots (specialists=)
- v10 agent/delegation.py -> delegation_policy(question, context) -> plan (classify/summarize/inline)
- v11 specialists/compare_eval.py -> compare_specialists(cases) -> report (reuses rag.eval.run_eval)

## Testing model

- Each app-delta video carries a light unit test under tests/unit/ (externals mocked; smoke-train
  on tiny fixtures runs a few steps + asserts save/reload).
- v11 reuses the Module 3 DeepEval setup with a STUBBED judge (the automated-test exception); a
  fixture task set lives under tests/eval/.
- No live external calls, no full GPU training, anywhere in the unit layer.
- Tests run from within reference_app/module5/ (rootdir) so `medassist` and `tests` import cleanly.
- Smoke-train tests set HF_HUB_OFFLINE so they never hit the network for the cached base models.

## Manual-only (left unticked, noted)

- v2.3 / v5.3 / v8.3 / v9.4 / v10.3 Gradio manual checks need a live key on camera; wiring is
  verified offline, the live Gradio pass is left for recording.
- Epilogue (VE.*) is optional; built only if required for the rollup (it is not -- M5 rollup does
  not require the epilogue), so it is the optional tail and not built in this pass.
