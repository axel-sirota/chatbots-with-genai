# Transition - Module 5 Video 4: Fine-Tune the Summarizer with LoRA

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v4
- slug: finetune-summarizer
- title: Fine-Tune the Summarizer with LoRA
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_4.md

## Continuity (app artifacts)
- app_artifact_in:  [load_summ_data, SUMM_PREFIX, specialists, build_medassist, config]
  (carried from Video 3: the summarization dataset prep -- specialists/data_summ.py load_summ_data
  (tokenizer=None, pairs=None, max_input_length=256, max_target_length=64) and the module constant
  SUMM_PREFIX = "summarize: " -- plus the inherited specialists package (baseline.generalist_baseline
  from Video 2) and the Module 2-4 spine: agent/medassist.py build_medassist with its OPTIONAL
  specialist slots, config. before/app of this video equals after/app of Video 3 byte-for-byte.)
- app_artifact_out: [train_summarizer, SummarizerTrainConfig, summarizer_adapter_artifact]
  (Video 4 adds ONE new file, medassist/specialists/train_summarizer.py, a SIBLING of data_summ.py
  and baseline.py inside the same specialists package: the SummarizerTrainConfig dataclass (LoRA +
  training knobs: base_model="google/flan-t5-small", r=16, lora_alpha=32, lora_dropout=0.05,
  learning_rate=1e-3, per_device_train_batch_size=2, num_train_epochs=1.0, max_steps=0) and
  train_summarizer(data, out_dir, config=None) -> str, which wraps FLAN-T5 with a SEQ_2_SEQ_LM LoRA
  config on the q/v projections, runs a Seq2SeqTrainer, and saves the adapter. The third OUT is the
  SAVED ADAPTER ARTIFACT written at out_dir (adapter_config.json + adapter_model.safetensors), a few
  MB, NOT the full model. That artifact is exactly what Video 5 summarize() will reload via
  PeftModel.from_pretrained.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_4/before/
- module_5/video_4/after/
- plans/module5/video_4/diagrams/

## What to do
1. Read plans/module5/video_4.md fully.
2. Run /build-video 4 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 3 after/app byte-for-byte (the specialists package with baseline.py and
   data_summ.py filled, train_summarizer.py NOT yet present). after/app adds medassist/specialists/
   train_summarizer.py with the SummarizerTrainConfig dataclass and train_summarizer(data, out_dir,
   config=None): cfg = config or SummarizerTrainConfig(); load AutoTokenizer + AutoModelForSeq2SeqLM
   from cfg.base_model; build LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q","v"],
   r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none"); wrap with
   get_peft_model and call model.print_trainable_parameters() (V4.2 on-camera read); build
   DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100); Seq2SeqTrainingArguments
   with use_cpu=True, report_to=[], save_strategy="no", logging_steps=1, and
   max_steps=cfg.max_steps if cfg.max_steps > 0 else -1; run Seq2SeqTrainer(...).train(); then
   model.save_pretrained(out_dir) and return out_dir. The heavy peft/transformers imports live INSIDE
   the function so importing the package stays cheap. It does NOT touch data_summ.py, baseline.py,
   build_medassist, app.py respond, RAG, routing, memory, guardrails, tracing, budget, config, or the
   LiteLLM client; the empty specialists= slot stays empty (this video trains the adapter, it does NOT
   register anything on the agent). Build the concept notebook (before = bare # None teaching cells,
   after = filled + runnable) and the before/slides deck (about 6 slides, before side only) exactly
   per the plan. One diagram: lora-seq2seq-attach.

## Self-verify before reporting done
- before/app == prior after/app (Video 3 after/app) byte-for-byte.
- after/app imports and smoke-runs; after/app produces train_summarizer and SummarizerTrainConfig
  (the app_artifact_out) by exact name, and a smoke-train (a few max_steps on CPU) writes the saved
  adapter artifact (adapter_config.json + adapter_model.safetensors) at out_dir, which reloads via
  PeftModel.from_pretrained against a fresh base.
- Beat 4 references the app_artifact_in by exact name: train_summarizer consumes data_summ.load_summ_data
  (tokenizer=tok) for its train_dataset, and train_summarizer.py is a SIBLING of data_summ.py and
  baseline.py inside the specialists package; nothing is registered on the agent yet.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, tokenizer, base load,
  dataset load) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/ or loaded via HF datasets, never large data copied into the app;
  adapter artifacts are written to a tmp/out dir, none committed.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_4 plans/module5/video_4 && git commit.
