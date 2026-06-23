# Transition - Module 1 Video 2: Your First Call to OpenAI, Automated

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m1-v2
- slug: first-call-automation
- title: Your First Call to OpenAI, Automated
- research plan (read it first, it is the cell-by-cell skeleton): plans/module1/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  []                  (Video 1 produced no app; the project is an empty .env baseline)
- app_artifact_out: [medassist_script]  (the importable medassist_script.py exposing ask(question))

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_1/video_2/before/
- module_1/video_2/after/
- plans/module1/video_2/diagrams/

## What to do
1. Read plans/module1/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is the empty baseline the plan describes; after/app realizes medassist_script.py.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and
   the before/slides deck exactly per the plan.

## Self-verify before reporting done
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, client, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- after/app produces medassist_script (the app_artifact_out) by exact name; after/app imports + smoke-runs.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_1/video_2 plans/module1/video_2 && git commit.
