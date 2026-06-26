# Transition - Module 7 Video 3: Create the Space and Push the Code

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-v3
- slug: create-and-push
- title: Create the Space and Push the Code
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_3.md

## Continuity (app artifacts)
- app_artifact_in:  [app.py, demo, requirements.txt]
  (Video 2 produced the Space entry point app.py exposing the Gradio demo via build_demo(),
  plus a fully pinned requirements.txt with gradio==6.19.0.)
- app_artifact_out: [app.py, demo, requirements.txt, README.md]
  (This video adds README.md with the Space YAML frontmatter the build reads: sdk: gradio,
  sdk_version: 6.19.0, app_file: app.py, python_version: "3.12", title, emoji, colorFrom,
  colorTo, suggested_hardware, pinned. The bot's brain is unchanged; app.py, demo, and
  requirements.txt are carried forward byte-for-byte. The OUT also includes the live public
  Space, created and pushed on camera, NOT in this reference build.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/video_3/before/
- module_7/video_3/after/
- plans/module7/video_3/diagrams/

## What to do
1. Read plans/module7/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 2's after/app byte-for-byte (app.py exposing demo, the pinned
   requirements.txt with gradio==6.19.0, the whole inherited medassist/ package, tests/unit/).
   after/app adds ONLY README.md at the repo root: the YAML frontmatter block (between two ---
   fences) followed by a markdown docs body. Do NOT change app.py, requirements.txt, or any file
   under medassist/. Build the concept notebook (before = bare # None teaching cells, after =
   filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 2 after/app byte-for-byte (app.py, demo via build_demo, requirements.txt,
  the inherited medassist/ package, tests/unit/ all identical).
- after/app runs: importing app.py builds demo without launching a server or making a network call;
  README.md frontmatter parses as YAML and carries sdk: gradio and app_file: app.py.
- Beat 4 references the prior app artifact by exact name: app_file points at app.py (the entry that
  exposes demo via build_demo), and sdk_version: 6.19.0 matches the gradio==6.19.0 pin in
  requirements.txt.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose
  (the frontmatter --- fences inside README.md are config syntax, not prose separators).
- before notebook teaching cells are bare # None; setup cells (install, imports) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app; the corpus stays gitignored and is
  never committed to the Space repo.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_7/video_3 plans/module7/video_3 && git commit.
