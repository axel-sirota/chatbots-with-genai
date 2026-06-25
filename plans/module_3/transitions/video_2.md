# Transition: Video 2 - Embeddings and Similarity with Sentence Transformers

You are a BUILD agent for ONE MedAssist course video (Module 3, video 2, slug: embeddings-similarity), alone in
your own git worktree. Build ONLY this video's artifacts; touch ONLY the files you own.

## Inputs
- research plan (read fully first): plans/module3/video_2.md
- this video's DoD section: reference_app/module3/plans/DEFINITION_OF_DONE_module3.md
- the built reference app (app-code source of truth): reference_app/module3/
- sub_folders that exist: [app, notebooks, slides]

## App-artifact continuity (by EXACT name)
- carries IN  (from prior video after/app): [respond, build_medassist, retrieve, DEFAULT_TOOLS, SYSTEM_PROMPT]
- produces OUT (this video after/app):       [embed, cosine_sim]

before/app and after/app are SLICED from the built reference_app/module3 (checkpoints): before/app ==
the app after videos 1..K-1, after/app == the app after videos 1..K. Do not invent app code; carve it
from reference_app/module3/medassist/.

## Build
Run /build-video 2 in BLANKET-GO mode (build straight through; still run validation + the AI-tells
scan at every batch; build notebooks cell by cell, never batch cells).

## Files you own (touch ONLY these)
- module_3/video_2/before/
- module_3/video_2/after/
- plans/module3/video_2/diagrams/

## Self-verify before reporting done
- AI-tells clean (plain ASCII: no em dash, no en dash, no Unicode multiplication, no bare separators).
- before notebook teaching cells bare # None + runnable setup; after notebook every # None filled + runnable; before/after cell-for-cell parity.
- before/app runs and equals the prior video after/app byte-for-byte; after/app runs and contains the OUT artifacts by exact name; Beat 4 references the IN artifacts by exact name.
- Built only the listed sub_folders; no __pycache__ committed.

Commit on your wf branch only. Do NOT push, do NOT merge. The master merges.
