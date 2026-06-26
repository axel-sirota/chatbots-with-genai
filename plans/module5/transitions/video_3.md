# Transition - Module 5 Video 3: Prepare the Summarization Data

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v3
- slug: summarization-data
- title: Prepare the Summarization Data
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_3.md

## Continuity (app artifacts)
- app_artifact_in:  [generalist_baseline, TaskResult, specialists, chat, build_medassist, config]
  (carried from Video 2: the generalist baseline to beat -- specialists/baseline.py
  generalist_baseline + its TaskResult dataclass, the specialists package -- plus the inherited
  Module 2-4 spine: llm.client.chat, agent/medassist.py build_medassist with its OPTIONAL specialist
  slots, config. before/app of this video equals after/app of Video 2 byte-for-byte.)
- app_artifact_out: [load_summ_data, SUMM_PREFIX]
  (Video 3 adds ONE new file, medassist/specialists/data_summ.py, a SIBLING of baseline.py inside
  the same specialists package: load_summ_data(tokenizer=None, pairs=None, max_input_length=256,
  max_target_length=64) -> datasets.Dataset, and the module constant SUMM_PREFIX = "summarize: ".
  load_summ_data is exactly what Video 4 train_summarizer will call by name.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_3/before/
- module_5/video_3/after/
- plans/module5/video_3/diagrams/

## What to do
1. Read plans/module5/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 2 after/app byte-for-byte (the specialists package with baseline.py filled,
   data_summ.py NOT yet present). after/app adds medassist/specialists/data_summ.py with SUMM_PREFIX,
   the tiny offline _FIXTURE_PAIRS, and load_summ_data (raw branch when tokenizer is None; tokenized
   branch via dataset.map(preprocess, batched=True, remove_columns=...) with the input lane using the
   SUMM_PREFIX + passage and the target lane using tokenizer(text_target=...) for labels). It does NOT
   touch baseline.py, build_medassist, run_medassist, app.py respond, RAG, routing, memory, guardrails,
   tracing, budget, config, or the LiteLLM client; the empty specialists= slot stays empty.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck (about 6 slides, before side only) exactly per the plan. One diagram:
   summ-data-pipeline.

## Self-verify before reporting done
- before/app == prior after/app (Video 2 after/app) byte-for-byte.
- after/app imports and smoke-runs; after/app produces load_summ_data and SUMM_PREFIX (the
  app_artifact_out) by exact name.
- Beat 4 references the app_artifact_in by exact name: data_summ.py is a SIBLING of baseline.py inside
  the specialists package created in Video 2; nothing is registered on the agent yet.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, tokenizer, fixture) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/ or loaded via HF datasets, never large data copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_3 plans/module5/video_3 && git commit.
