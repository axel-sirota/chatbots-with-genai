# Transition - Module 7 Video 7: A Docker Space for Full Control

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-v7
- slug: docker-space
- title: A Docker Space for Full Control
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_7.md

## Continuity (app artifacts)
- app_artifact_in:  [demo, build_demo, launch, ensure_index_ready, respond, handle_upload, index_upload, has_uploads, _upload_index, get_index, _index, build_index, search, _chunk, embed, get_settings, SessionUploads, new_session, index_into_session, session_retrieve_local, DEFAULT_CONCURRENCY_LIMIT]
  (the Video 6 multi-user-safe Space: the entry point app.py exposing demo from build_demo, launch() calling ensure_index_ready, the inherited respond brain, the RAG/upload layer, env-only get_settings, and the per-session isolation symbols. app_artifact_in of Video 7 equals app_artifact_out of Video 6.)
- app_artifact_out: [demo, build_demo, launch, ensure_index_ready, respond, handle_upload, index_upload, has_uploads, _upload_index, get_index, _index, build_index, search, _chunk, embed, get_settings, SessionUploads, new_session, index_into_session, session_retrieve_local, DEFAULT_CONCURRENCY_LIMIT, Dockerfile, README-docker.md]
  (the SAME app plus two NEW repo-root deploy artifacts: the Dockerfile (the sdk: docker build of the same app) and README-docker.md (the documented sdk: docker README variant). No medassist package symbol is added or changed. app_artifact_out of Video 7 equals app_artifact_in of Video 8.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/video_7/before/
- module_7/video_7/after/
- plans/module7/video_7/diagrams/

## What to do
1. Read plans/module7/video_7.md fully.
2. Run /build-video 7 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-identical to Video 6 after/app (the multi-user-safe Space: app.py exposing demo,
   the medassist package with the full deploy layer, the pinned requirements.txt, the managed-Gradio
   README.md). after/app adds exactly two repo-root artifacts over before/app: a Dockerfile and a
   README-docker.md. The Dockerfile reuses app.py and requirements.txt by exact name and copies the
   medassist package (NOT the corpus - the filesystem is ephemeral, rebuilt on start). No medassist
   package file changes. Build the concept notebook (before = bare # None teaching cells, after =
   filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 6 after/app byte-for-byte (the Docker variant adds two root config files; it does
  not touch the brain, app.py, requirements.txt, or the managed README.md).
- after/app imports and smoke-runs; the Dockerfile lints clean (FROM python base, pip install -r
  requirements.txt, uid-1000 user, USER user, EXPOSE 7860, bind 0.0.0.0) and README-docker.md frontmatter
  declares sdk: docker + app_port: 7860 with no sdk_version (the same checks as
  tests/unit/test_deploy_dockerfile.py).
- Beat 4 references app_artifact_in by exact name (app.py, requirements.txt, demo/build_demo,
  ensure_index_ready, the medassist package).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install pyyaml, imports) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app or the Docker image.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_7/video_7 plans/module7/video_7 && git commit.
