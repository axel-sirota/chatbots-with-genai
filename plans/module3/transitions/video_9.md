# Transition - Module 3 Video 9: Tune RAG Hyperparameters with DeepEval

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v9
- slug: deepeval-tune
- title: Tune RAG Hyperparameters with DeepEval
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_9.md

## Continuity (app artifacts)
- app_artifact_in:  [EvalCase, EvalReport, build_metrics, run_eval]
  (the video 8 measured-RAG scoring layer in medassist/rag/eval.py; run_eval scores one setting,
  EvalReport.mean reads each metric. This video CALLS run_eval, it does not change it.)
- app_artifact_out: [DEFAULT_GRID, DEFAULT_OBJECTIVE, CHOSEN_CONFIG, SweepResult, _grid_settings, sweep, set_chosen_config, get_chosen_config]
  (all added in medassist/rag/tune.py: the sweep that scores every grid setting with run_eval and
  records the winning config in CHOSEN_CONFIG. Plus tests/unit/test_rag_tune.py mocking run_eval.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_9/before/
- module_3/video_9/after/
- plans/module3/video_9/diagrams/

## What to do
1. Read plans/module3/video_9.md fully.
2. Run /build-video 9 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the video 8 after/app (the RAG agent plus medassist/rag/eval.py and
   the tests/eval/ suite). after/app adds medassist/rag/tune.py (DEFAULT_GRID, DEFAULT_OBJECTIVE,
   CHOSEN_CONFIG, SweepResult, _grid_settings, sweep, set_chosen_config, get_chosen_config) and
   tests/unit/test_rag_tune.py; retrieval, the agent, and the metrics are unchanged. Build the
   concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 8 after/app byte-for-byte (the RAG agent plus medassist/rag/eval.py and tests/eval/).
- after/app is a FULL runnable copy that adds medassist/rag/tune.py + tests/unit/test_rag_tune.py;
  it imports and the offline test passes with run_eval mocked to deterministic scores (no live call).
- after/app exposes the app_artifact_out symbols by exact name: DEFAULT_GRID, DEFAULT_OBJECTIVE,
  CHOSEN_CONFIG, SweepResult, _grid_settings, sweep, set_chosen_config, get_chosen_config.
- Beat 4 of each concept references app_artifact_in by exact name: rag/eval.py run_eval is called per
  setting and EvalReport.mean is read for each metric; the retrieve knobs chunk_chars / overlap /
  top_k are the swept grid.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install deepeval==4.0.7, imports,
  key/getpass, judge model, grid, scored stand-in) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/video_9 plans/module3/video_9 && git commit.
