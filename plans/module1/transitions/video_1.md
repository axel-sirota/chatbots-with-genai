# Transition - Module 1 Video 1: See the Finished MedAssist

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m1-v1
- slug: finished-demo
- title: See the Finished MedAssist
- research plan (read it first, it is the cell-by-cell skeleton): plans/module1/video_1.md

## Continuity (app artifacts)
- app_artifact_in:  []   (first video; nothing exists yet)
- app_artifact_out: []   (slides-only orientation video; produces no app artifact)

## Sub-folders to build
- sub_folders: [slides]
- This is a SLIDES-ONLY demo video. Build ONLY before/slides/. There is NO app, NO notebook, and NO
  after/ side. Do not create module_1/video_1/before/app, before/notebooks, or any after/ folder.

## Files you own (touch ONLY these)
- module_1/video_1/before/
- module_1/video_1/after/
- plans/module1/video_1/diagrams/

## What to do
1. Read plans/module1/video_1.md fully.
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build the before/slides/ concept deck (the on-camera tour script + the Mermaid roadmap diagram)
   exactly as the plan specifies.

## Self-verify before reporting done
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- Only before/slides/ exists for this video (no app, no notebooks, no after/).
- The roadmap diagram placeholder is present and named per the plan's diagram index.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_1/video_1 plans/module1/video_1 && git commit.
