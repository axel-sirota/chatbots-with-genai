# Transition - Module 1 Video 3: A Conversation in Gradio

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m1-v3
- slug: gradio-chat
- title: A Conversation in Gradio
- research plan (read it first, it is the cell-by-cell skeleton): plans/module1/video_3.md

## Continuity (app artifacts)
- app_artifact_in:  [medassist_script]   (== Video 2 after/app, byte-for-byte)
- app_artifact_out: [medassist_app]      (the Gradio chat app: respond, gr.ChatInterface, client)

## Sub-folders to build
- sub_folders: [app, notebooks]
- NO slides this video. Build before/app, after/app, before/notebooks, after/notebooks only.

## Files you own (touch ONLY these)
- module_1/video_3/before/
- module_1/video_3/after/
- plans/module1/video_3/diagrams/

## What to do
1. Read plans/module1/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app MUST equal Video 2's after/app byte-for-byte (full copy, cp -R, never retype).
   after/app wraps medassist_script into the Gradio medassist_app. Build the concept notebook
   (before = bare # None, after = filled + runnable) per the plan.

## Self-verify before reporting done
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before/app == Video 2 after/app byte-for-byte; after/app imports + smoke-runs.
- after/app produces medassist_app by exact name; Beat 4 references medassist_script (app_artifact_in) by name.
- before notebook teaching cells bare # None (setup runnable); after every # None filled; cell-for-cell parity.
- No slides folder created.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_1/video_3 plans/module1/video_3 && git commit.
