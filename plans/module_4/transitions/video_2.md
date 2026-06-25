# Transition: Video 2 - One Project, One Agent

You are a BUILD agent for ONE MedAssist course video (Module 4, video 2, slug: one-project-one-agent), alone in
your own git worktree. Build ONLY this video's artifacts; touch ONLY the files you own.

## Inputs
- research plan (read fully first): plans/module4/video_2.md
- this video's DoD section: reference_app/module4/plans/DEFINITION_OF_DONE_module4.md
- the built reference app (app-code source of truth): reference_app/module4/
- sub_folders that exist: [app, notebooks, slides]

## App-artifact continuity (by EXACT name)
- carries IN  (from prior video after/app): [build_medassist, run_medassist, retrieve, public_retrieve, build_agent]
- produces OUT (this video after/app):       [build_medassist, run_medassist, respond]

before/app and after/app are SLICED from the built reference_app/module4 as checkpoints: before/app ==
the app after videos 1..K-1, after/app == the app after videos 1..K. Do not invent app code; carve it
from reference_app/module4/medassist/.

## Build
Run /build-video 2 in BLANKET-GO mode (build straight through; still run validation + the AI-tells
scan at every batch; build notebooks cell by cell, never batch cells). Build slides via /build-slides 4 2.

## Files you own (touch ONLY these)
- module_4/video_2/before/
- module_4/video_2/after/
- plans/module4/video_2/diagrams/

## Self-verify before reporting done
- AI-tells clean (plain ASCII: no em dash, no en dash, no Unicode multiplication, no bare separators).
- before notebook teaching cells bare # None + runnable setup; after notebook every # None filled + runnable; before/after cell-for-cell parity.
- before/app == prior video after/app byte-for-byte; after/app == before + this video delta (OUT artifacts by exact name); imports clean.
- Built only the listed sub_folders; no __pycache__/.deepeval/.pytest_cache committed.

Commit on your wf branch only. Do NOT push, do NOT merge. The master merges.
