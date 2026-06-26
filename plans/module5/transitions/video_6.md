# Transition - Module 5 Video 6: Prepare the Classification Data

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v6
- slug: classification-data
- title: Prepare the Classification Data
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_6.md

## Continuity (app artifacts)
- app_artifact_in:  [medassist.specialists.summarizer.summarize, medassist.specialists.train_summarizer.train_summarizer, medassist.specialists.data_summ.load_summ_data, medassist.specialists, medassist.agent.routing.route_source, medassist.agent.medassist.build_medassist, config]
  (the summarizer specialist trio from videos 3 to 5, the specialists package, plus the inherited
  Module 2 to 4 spine: route_source, build_medassist with its optional specialist slots, config)
- app_artifact_out: [medassist.specialists.data_clf.load_clf_data, medassist.specialists.data_clf.LABELS, medassist.specialists.data_clf.ID2LABEL, medassist.specialists.data_clf.LABEL2ID]
  (the new specialists/data_clf.py: the load_clf_data loader plus the LABELS / ID2LABEL / LABEL2ID
  label-encoding contract the classifier head and inference both reuse)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_6/before/
- module_5/video_6/after/
- plans/module5/video_6/diagrams/

## What to do
1. Read plans/module5/video_6.md fully.
2. Run /build-video 6 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 5 after/app byte-for-byte (the summarizer specialist trio plus the inherited
   spine); after/app adds ONE new file medassist/specialists/data_clf.py exposing load_clf_data plus
   the LABELS / ID2LABEL / LABEL2ID constants, and changes nothing else (no agent, routing, UI, RAG,
   memory, guardrails, config, or LiteLLM client edits). Build the concept notebook (before = bare
   # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 5 after/app byte-for-byte (the carried-in app_artifact_in symbols are present and
  unchanged); after/app imports + smoke-runs.
- after/app produces app_artifact_out by exact name: medassist.specialists.data_clf.load_clf_data and
  the constants LABELS, ID2LABEL, LABEL2ID (text tokenized only, integer label column, fixed label map).
- Beat 4 references app_artifact_in by exact name: data_clf.py is a SIBLING of data_summ.py inside the
  same medassist/specialists/ package, and its LABELS are the three sources route_source already uses.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install datasets + transformers, imports,
  DistilBERT tokenizer load) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/ or loaded via HF datasets, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_6 plans/module5/video_6 && git commit.
