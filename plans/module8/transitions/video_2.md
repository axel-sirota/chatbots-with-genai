# Transition - Module 8 Video 2: Containerize MedAssist with Docker

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v2
- slug: dockerize-medassist
- title: Containerize MedAssist with Docker
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, answer, build_researcher, research, should_delegate, build_agent, retrieve, remote_retrieve, retrieve_local, index_upload, SYSTEM_PROMPT, mem0_store, check_input, check_output, trace, audit_handler, chat, PROBES, config, respond, demo]
  (the finished prior-module MedAssist brain, unchanged. Video 1 added no code, so this equals Video 1's
  app_artifact_out byte-for-byte. The integrated agent build_medassist, the researcher build_researcher /
  research, the LangGraph build_agent, tracing trace, the optional Langfuse audit_handler, the Gradio
  respond + demo, config, and the rest are all carried IN untouched.)
- app_artifact_out: [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH, requirements.txt, build_medassist, build_researcher, research, build_agent, trace, respond, config]
  (the same brain now PACKAGED: a Dockerfile and a .dockerignore at the module app root, the pinned
  requirements.txt baked into the image, and a new medassist/health.py exposing HEALTH_PATH, health_status,
  and mount_health for the later ALB probe. This set is exactly Video 3's app_artifact_in, so the chain
  out[2] == in[3] holds. The brain symbols build_medassist, build_researcher, research, build_agent, trace,
  respond, config are unchanged; only the packaging is added.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_2/before/
- module_8/video_2/after/
- plans/module8/video_2/diagrams/

## What to do
1. Read plans/module8/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the prior video after/app (== Video 1 after/app == the finished
   prior-module app); after/app adds exactly three artifacts and nothing else: a Dockerfile and a
   .dockerignore at the module app root, and a new medassist/health.py exposing HEALTH_PATH,
   health_status, and mount_health. The brain is untouched (import medassist still succeeds with no
   side effects). Build the concept notebook (before = bare # None teaching cells at cells 7, 11, 13,
   17, 19; after = filled + runnable) and the before/slides deck exactly per the plan (7 slides,
   problem-first, diagram-led; three diagrams: laptop_vs_container, dockerfile_layers, alb_health_probe).

## Self-verify before reporting done
- before/app == prior video after/app byte-for-byte (no Dockerfile, no .dockerignore, no health.py in before/app).
- after/app runs: import medassist succeeds with no side effects; the Dockerfile references app.py,
  medassist, and requirements.txt by exact name; medassist/health.py exposes HEALTH_PATH, health_status,
  and mount_health.
- Beat 4 references the app_artifact_in by exact name (app.py, the medassist package, the Gradio demo,
  requirements.txt) and adds the OUT delta (the real Dockerfile; medassist/health.py).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass, litellm import)
  runnable. The model is NOT called in this video (packaging only, zero token spend).
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app; .dockerignore excludes assets/, *.faiss, .env.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_8/video_2 plans/module8/video_2 && git commit.
