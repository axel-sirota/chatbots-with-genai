# Transition - Module 7 Video 1: What a Hugging Face Space Is

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-v1
- slug: what-a-space-is
- title: What a Hugging Face Space Is
- research plan (read it first, it is the slide-by-slide skeleton): plans/module7/video_1.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, build_researcher, research, build_agent, trace, audit_handler, respond, demo, main, get_settings]
  (the finished Module 6.5 app, copied in byte-for-byte as Module 7's starting point)
- app_artifact_out: [build_medassist, build_researcher, research, build_agent, trace, audit_handler, respond, demo, main, get_settings]
  (IDENTICAL to app_artifact_in. This is a slides-only concept opener: NO app delta. after/app == before/app == the finished Module 6.5 app. The Module 7 deploy-artifact chain begins in Video 2 with the repo-root app.py Space entry point + a pinned requirements.txt; nothing is produced here.)

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. There is NO before/app, NO after/app, NO before/notebooks, NO after/notebooks,
  and NO after/slides (slides live on the before side only and are presented, not filled in).

## Files you own (touch ONLY these)
- module_7/video_1/before/
- module_7/video_1/after/
- plans/module7/video_1/diagrams/

## What to do
1. Read plans/module7/video_1.md fully (the 13-slide outline and the two-diagram index are the spec).
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build the before/slides concept deck (the ~13 slides in the plan, slide for slide) and the two
   diagrams (laptop_to_public_space.mmd and space_anatomy_two_sdks.mmd) under
   plans/module7/video_1/diagrams/, rendered to PNG for the deck. Build NO app code and NO notebook:
   this is the slides-only Module 7 opener and the app is unchanged from finished Module 6.5.

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte: there is NO app delta this video, so after/app == before/app
  == the finished Module 6.5 app. If an app folder is materialized at all, it must be identical on both sides;
  by design this slides-only video omits before/app and after/app entirely.
- after/app runs: vacuously satisfied (no app change); the inherited Module 6.5 app is unchanged and still imports.
- Beat-4 / continuity references app_artifact_in by exact name: where the deck or diagrams name the inherited
  brain, use the exact symbols build_medassist, build_researcher, research, build_agent, trace, audit_handler,
  respond, demo, main, get_settings (the 4-beat arc and the bare # None rule apply only when notebooks is a
  declared sub-folder, which it is NOT here, so they apply vacuously).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook bare # None, after notebook filled + parity: not applicable (no notebooks sub-folder this video).
- Exactly two diagrams built, each matching its Diagram-index entry and its <!-- DIAGRAM: --> placeholder
  on Slides 7 and 8; datasets/corpora referenced from assets/, never copied into the deck.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_7/video_1 plans/module7/video_1 && git commit.
