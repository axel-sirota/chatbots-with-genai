# Transition - Module 7 Video 2: Prepare the App for a Space

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-v2
- slug: prepare-the-app
- title: Prepare the App for a Space
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  [main, respond, build_demo]
  (the finished Module 6.5 brain, reused by exact name: medassist.app.main the local launcher,
  medassist.app.respond the two-agent chat answer, medassist.deploy.space_app.build_demo the
  importable Gradio app object over respond. Video 1 had NO app delta, so before/app of this video
  equals Video 1 after/app equals the finished Module 6.5 app, and app_artifact_in of Video 2 equals
  app_artifact_out of Video 1.)
- app_artifact_out: [demo, launch, requirements_txt]
  (the NEW repo-root app.py exposing demo = build_demo() built-not-launched at module top, a launch()
  that lazy-imports ensure_index_ready then serves on 0.0.0.0:7860 under __main__, and re-exporting
  main; plus a NEW pinned requirements.txt with every runtime dep at ==. These two files are what a
  Gradio Space build reads to run MedAssist. The bot's brain is NOT changed this video.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/video_2/before/
- module_7/video_2/after/
- plans/module7/video_2/diagrams/

## What to do
1. Read plans/module7/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the prior after/app (== Video 1 after/app == the finished Module 6.5
   app). after/app adds the repo-root app.py entry point (demo + launch + __main__, importing
   medassist.app.main and medassist.deploy.space_app.build_demo by exact name) and the pinned
   requirements.txt, plus tests/unit/test_deploy_entry.py. Build the concept notebook (before = bare
   # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte (== Video 1 after/app == finished Module 6.5 app).
- after/app runs: importing app.py builds demo without launching a server (demo.local_url is None) and
  makes no network call (the V2.3 contract); requirements.txt is fully pinned with == (V2.4).
- Beat 4 references app_artifact_in by EXACT name: app.py imports main and build_demo, and build_demo
  reuses respond, so the deployed app IS the inherited two-agent window, not a reimplementation.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app and never committed into the Space repo.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_7/video_2 plans/module7/video_2 && git commit.
