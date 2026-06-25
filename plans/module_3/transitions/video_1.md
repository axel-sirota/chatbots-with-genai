# Transition: Video 1 - Representing Text as Vectors

You are a BUILD agent for ONE MedAssist course video (Module 3, video 1, slug: text-as-vectors), alone in
your own git worktree. Build ONLY this video's artifacts; touch ONLY the files you own.

## Inputs
- research plan (read fully first): plans/module3/video_1.md
- this video's DoD section: reference_app/module3/plans/DEFINITION_OF_DONE_module3.md
- the built reference app (app-code source of truth): reference_app/module3/
- sub_folders that exist: [slides]

## App-artifact continuity (by EXACT name)
- carries IN  (from prior video after/app): [respond, build_medassist, retrieve, DEFAULT_TOOLS, SYSTEM_PROMPT]
- produces OUT (this video after/app):       [respond, build_medassist, retrieve, DEFAULT_TOOLS, SYSTEM_PROMPT]

before/app and after/app are SLICED from the built reference_app/module3 (checkpoints): before/app ==
the app after videos 1..K-1, after/app == the app after videos 1..K. Do not invent app code; carve it
from reference_app/module3/medassist/.

## Build
Run /build-video 1 in BLANKET-GO mode (build straight through; still run validation + the AI-tells
scan at every batch; build notebooks cell by cell, never batch cells).

## Files you own (touch ONLY these)
- module_3/video_1/before/
- module_3/video_1/after/
- plans/module3/video_1/diagrams/

## Self-verify before reporting done
- AI-tells clean (plain ASCII: no em dash, no en dash, no Unicode multiplication, no bare separators).
- NO APP DELTA: build only before/slides; before/app == after/app == the inherited app.

- Built only the listed sub_folders; no __pycache__ committed.

Commit on your wf branch only. Do NOT push, do NOT merge. The master merges.
