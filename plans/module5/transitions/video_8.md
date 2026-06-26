# Transition - Module 5 Video 8: Check the Classifier on Its Own

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v8
- slug: check-classifier
- title: Check the Classifier on Its Own
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_8.md

## Continuity (app artifacts)
- app_artifact_in:  [train_classifier, ClassifierTrainConfig, load_clf_data, LABELS, ID2LABEL, route_source, build_medassist, config]
  (carried IN from Video 7 after/app: the LoRA classifier trainer train_classifier + its
  ClassifierTrainConfig, the v6 classifier-data symbols load_clf_data / LABELS / ID2LABEL, and the
  inherited Module 2-4 spine build_medassist (optional, still-empty specialist slots), route_source,
  and config. before/app of this video equals Video 7 after/app byte-for-byte.)
- app_artifact_out: [classify, load_classifier]
  (the new medassist/specialists/classifier.py: load_classifier(adapter_dir, labels, encoder=...)
  loads the LoRA classifier over a fresh base and caches it; classify(text, adapter_dir, labels,
  encoder=...) runs a forward pass, softmaxes the logits, and returns (label, confidence). This is a
  sibling of v5's summarizer.py inside the same specialists/ package. No other file changes.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_8/before/
- module_5/video_8/after/
- plans/module5/video_8/diagrams/

## What to do
1. Read plans/module5/video_8.md fully.
2. Run /build-video 8 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 7 after/app byte-for-byte (the app_artifact_in symbols, the specialist slots
   still empty). after/app adds exactly one new file, medassist/specialists/classifier.py, exposing
   load_classifier and classify (the app_artifact_out), and changes nothing else (no summarizer.py,
   train_classifier.py, data_clf.py, agent, routing, UI, RAG, memory, guardrails, config, or LiteLLM
   client edits). Build the concept notebook (before = bare # None teaching cells, after = filled +
   runnable) and the before/slides deck exactly per the plan. One diagram: classifier-inference.

## Self-verify before reporting done
- before/app == Video 7 after/app byte-for-byte (the app_artifact_in symbols present, specialist
  slots still empty); after/app imports + smoke-runs.
- after/app produces classify and load_classifier (the app_artifact_out) by exact name in
  medassist/specialists/classifier.py; classify returns a (label, confidence) from the LABELS set.
- Beat 4 references the app_artifact_in by exact name: the sibling summarizer.py (v5), the
  train_classifier adapter dir, and the data_clf LABELS used to rebuild id2label.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, tiny-adapter train)
  runnable; NO OpenAI key this video (local model only).
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/ or HF datasets, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_8 plans/module5/video_8 && git commit.
