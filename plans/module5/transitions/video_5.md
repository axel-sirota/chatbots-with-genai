# Transition - Module 5 Video 5: Check the Summarizer on Its Own

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v5
- slug: check-summarizer
- title: Check the Summarizer on Its Own
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_5.md

## Continuity (app artifacts)
- app_artifact_in:  [train_summarizer, SummarizerTrainConfig, load_summ_data, SUMM_PREFIX, build_medassist, config]
  (carried in == Video 4 after/app: the summarizer trainer train_summarizer + SummarizerTrainConfig,
  the data prep load_summ_data + SUMM_PREFIX, the specialists package, and the Module 2-4 spine
  build_medassist with its optional specialist slots + config. before/app of this video == Video 4
  after/app byte-for-byte.)
- app_artifact_out: [summarize, load_summarizer]
  (produced out == the new medassist/specialists/summarizer.py exposing summarize(text, adapter_dir, ...)
  and load_summarizer(adapter_dir, ...). These are the exact symbols Video 9 registers as agent tools.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_5/before/
- module_5/video_5/after/
- plans/module5/video_5/diagrams/

## What to do
1. Read plans/module5/video_5.md fully.
2. Run /build-video 5 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app == Video 4 after/app byte-for-byte. after/app adds ONE new file,
   medassist/specialists/summarizer.py, exposing load_summarizer + summarize (the load_summarizer cache
   keyed by (base_model, adapter_dir); summarize prepends SUMM_PREFIX, generates under torch.no_grad,
   decodes with skip_special_tokens=True). Touch nothing else in the app: not baseline.py, data_summ.py,
   train_summarizer.py, the agent, the UI, RAG, routing, memory, guardrails, config, or the LiteLLM
   client. Build the concept notebook (before = bare # None teaching cells, after = filled + runnable)
   and the before/slides deck (5-slide concept deck) exactly per the plan. Fill the one diagram
   placeholder peft-inference-load.mmd under plans/module5/video_5/diagrams/.

## Self-verify before reporting done
- before/app == Video 4 after/app byte-for-byte (the carried-in app is not re-sliced or guessed).
- after/app imports + smoke-runs; medassist/specialists/summarizer.py exposes summarize and
  load_summarizer (the app_artifact_out) by exact name; import medassist stays side-effect free
  (peft / transformers / torch imported lazily inside the functions, no model download at import).
- Beat 4 references app_artifact_in by exact name: it LOADS what train_summarizer.train_summarizer
  saved, against SummarizerTrainConfig.base_model "google/flan-t5-small", and prepends the SAME
  SUMM_PREFIX imported from medassist.specialists.data_summ (not re-typed). It is a sibling of
  baseline.py, data_summ.py, and train_summarizer.py in the same medassist/specialists/ package.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, tiny smoke-trained
  adapter) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/ or rebuilt as tiny inline fixtures, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_5 plans/module5/video_5 && git commit.
