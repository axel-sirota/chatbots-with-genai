# Transition - Module 5 Video 7: Fine-Tune the Classifier with LoRA

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v7
- slug: finetune-classifier
- title: Fine-Tune the Classifier with LoRA
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_7.md

## Continuity (app artifacts)
- app_artifact_in:  [medassist.specialists.data_clf.load_clf_data, medassist.specialists.data_clf.LABELS]
  (the classification-data contract from Video 6: the load_clf_data loader and the explicit LABELS
  set, plus the inherited spine carried unchanged: the video 3 to 5 summarizer trio load_summ_data /
  train_summarizer / summarize, the specialists package, and the Module 2 to 4 spine route_source,
  build_medassist with its optional specialist slots, config)
- app_artifact_out: [medassist.specialists.train_classifier.train_classifier, medassist.specialists.train_classifier.ClassifierTrainConfig]
  (the new specialists/train_classifier.py: the train_classifier function that smoke-trains a
  DistilBERT encoder classifier with SEQ_CLS LoRA and saves the adapter + head, plus the
  ClassifierTrainConfig dataclass holding the LoRA + smoke-train knobs)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_7/before/
- module_5/video_7/after/
- plans/module5/video_7/diagrams/

## What to do
1. Read plans/module5/video_7.md fully.
2. Run /build-video 7 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 6 after/app byte-for-byte (the classification-data contract data_clf.py plus
   the summarizer trio and the inherited spine); after/app adds ONE new file
   medassist/specialists/train_classifier.py exposing train_classifier plus the ClassifierTrainConfig
   dataclass, and changes nothing else (no data_clf.py, summarizer trio, baseline, agent, routing, UI,
   RAG, memory, guardrails, config, or LiteLLM client edits). Build the concept notebook (before =
   bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 6 after/app byte-for-byte (the carried-in app_artifact_in symbols
  medassist.specialists.data_clf.load_clf_data and medassist.specialists.data_clf.LABELS are present and
  unchanged); after/app imports + smoke-runs.
- after/app produces app_artifact_out by exact name: medassist.specialists.train_classifier.train_classifier
  and medassist.specialists.train_classifier.ClassifierTrainConfig (encoder + head loaded, SEQ_CLS LoRA
  on q_lin/v_lin, smoke-train a few CPU steps, save_pretrained writes the adapter + head, reloads via
  PeftModel.from_pretrained).
- Beat 4 references app_artifact_in by exact name: train_classifier.py is a SIBLING of data_clf.py and
  train_summarizer.py inside the same medassist/specialists/ package; it calls load_clf_data for the
  tokenized dataset and uses LABELS to size the classification head (num_labels, id2label, label2id).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install transformers + peft + datasets +
  accelerate + torch, imports, DistilBERT tokenizer load, dataset load via load_clf_data) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/ or loaded via HF datasets, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_7 plans/module5/video_7 && git commit.
