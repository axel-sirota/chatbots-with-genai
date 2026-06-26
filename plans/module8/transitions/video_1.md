# Transition - Module 8 Video 1: Production on AWS, the Moving Parts

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v1
- slug: production-moving-parts
- title: Production on AWS, the Moving Parts
- research plan (read it first, it is the slide-by-slide skeleton): plans/module8/video_1.md

## Continuity (app artifacts)
This is the FIRST video of Module 8 and a SLIDES-ONLY concept opener. It writes NO code, so the app
artifact is carried through UNCHANGED: app_artifact_out is IDENTICAL to app_artifact_in (no delta).
Module 8's app dir began as a byte-for-byte copy of the finished prior-module app, so before/app of
this video equals that finished after/app, and after/app equals before/app.

- app_artifact_in:  [build_medassist, answer, build_researcher, research, should_delegate, build_agent, retrieve, remote_retrieve, retrieve_local, index_upload, SYSTEM_PROMPT, mem0_store, check_input, check_output, trace, audit_handler, chat, PROBES, config, respond, demo]
  (the finished prior-module symbols, copied in: the two-agent brain build_medassist / answer,
  build_researcher / research, the handoff should_delegate, the LangGraph build_agent, the retrieval
  brain retrieve / remote_retrieve / retrieve_local / index_upload, memory SYSTEM_PROMPT + mem0_store,
  guardrails check_input / check_output, observability trace and audit_handler, the LiteLLM seam chat,
  the eval PROBES, the runtime config, and app.py respond driving the Gradio demo)
- app_artifact_out: IDENTICAL to app_artifact_in (no app delta; concept slide only).

The named TARGET the module builds toward, stated on the closing deck so the learner carries the
destination forward, is the deployed stack: a Dockerfile (first written in Video 2),
deploy/build_and_push.sh (Video 3), and the terraform/ project (Videos 4 to 9). None of those are
produced here.

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. There is no app delta, no concept notebook, and no after side: no
  before/app, no after/app, no before/notebooks, no after/notebooks, no after/slides.

## Files you own (touch ONLY these)
- module_8/video_1/before/
- module_8/video_1/after/
- plans/module8/video_1/diagrams/

## What to do
1. Read plans/module8/video_1.md fully (the 14-slide outline and the two-diagram index).
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build before/slides as the ~14-slide concept deck the plan describes (the felt problem, the two
   diagrams, the moving parts each mapped to its later video, and the case for infrastructure as code
   over ClickOps). Build the two diagrams from the plan diagram index into
   plans/module8/video_1/diagrams/ : laptop_to_production.mmd and production_moving_parts.mmd.
   Do NOT build any app code, any notebook, or any after/slides.

## Self-verify before reporting done
- Continuity: before/app == the prior video's after/app byte-for-byte AND after/app == before/app
  (vacuous here: this video ships no app sub-folder, so the inherited app is unchanged; if any app
  copy is materialized it must be identical to the finished prior-module app).
- after/app runs: the inherited app still imports and smoke-runs (import medassist succeeds, no
  network, no launch); Module 8 changes nothing in the brain.
- Beat-4 app-continuity: where the deck references the inherited app, it names the app_artifact_in
  symbols by EXACT name (build_medassist, answer, build_researcher, research, should_delegate,
  build_agent, retrieve, remote_retrieve, retrieve_local, index_upload, SYSTEM_PROMPT, mem0_store,
  check_input, check_output, trace, audit_handler, chat, PROBES, config, respond, demo) and the
  deploy TARGET (Dockerfile, deploy/build_and_push.sh, the terraform/ stack) as produced from Video 2
  on, never reimplemented here.
- Notebook rules apply VACUOUSLY: there is no notebook in this slides-only video, so the bare # None
  before-cell rule and the before/after notebook parity have nothing to check.
- Exactly two diagrams exist under plans/module8/video_1/diagrams/ and match the two
  <!-- DIAGRAM: --> placeholders on Slides 8 and 9 (laptop_to_production, production_moving_parts).
- Datasets referenced from assets/, never copied into the app.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  authored prose.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. The orchestrator commits.
- Sequential tool calls only. Never delete outside your owned files; create only.
- Touch ONLY the three owned paths above.
