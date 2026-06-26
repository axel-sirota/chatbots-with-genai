# Transition - Module 7 Video 6: Handle Multiple Users and File Uploads

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-v6
- slug: multiple-users-and-uploads
- title: Handle Multiple Users and File Uploads
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_6.md

## Continuity (app artifacts)
- app_artifact_in:  [demo, build_demo, launch, ensure_index_ready, respond, handle_upload,
  index_upload, has_uploads, _upload_index, get_index, _index, build_index, search, _chunk, embed,
  get_settings]
  (the finished video-5 surface: the root app.py Space entry point `demo` / `build_demo` / `launch`,
  the ephemeral-fs `ensure_index_ready` rebuild, the two-agent `respond` + single-user `handle_upload`,
  the inherited upload global `index_upload` / `has_uploads` / `_upload_index`, the shared corpus
  `get_index` / `_index`, the FAISS recipe `build_index` / `search` / `_chunk`, `embed`, and the
  env-only `get_settings`)
- app_artifact_out: [demo, build_demo, launch, ensure_index_ready, respond, handle_upload,
  index_upload, has_uploads, _upload_index, get_index, _index, build_index, search, _chunk, embed,
  get_settings, SessionUploads, new_session, index_into_session, session_retrieve_local,
  DEFAULT_CONCURRENCY_LIMIT]
  (the same surface plus the NEW medassist/deploy/session.py module - the `SessionUploads` dataclass,
  `new_session`, `index_into_session`, `session_retrieve_local`, and `DEFAULT_CONCURRENCY_LIMIT = 8` -
  and the REWRITTEN medassist/deploy/space_app.py `build_demo` that now uses gr.State(new_session), the
  per-session upload handler, the inherited `respond` in ChatInterface, and an explicit queue
  concurrency limit. `respond` and the bot's brain are reused by exact name, never reimplemented.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/video_6/before/
- module_7/video_6/after/
- plans/module7/video_6/diagrams/

## What to do
1. Read plans/module7/video_6.md fully.
2. Run /build-video 6 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 5's after/app byte-for-byte (the deploy package with the single-user
   build_demo, ensure_index_ready, env-only config, and the README frontmatter). after/app adds the
   NEW medassist/deploy/session.py (SessionUploads, new_session, index_into_session,
   session_retrieve_local, DEFAULT_CONCURRENCY_LIMIT = 8) and rewrites medassist/deploy/space_app.py
   build_demo to use gr.State per session, the upload.change handler that calls index_into_session,
   gr.ChatInterface(fn=respond, concurrency_limit=DEFAULT_CONCURRENCY_LIMIT), and
   demo.queue(default_concurrency_limit=DEFAULT_CONCURRENCY_LIMIT). Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan.

## Self-verify before reporting done
- before/app == video 5 after/app byte-for-byte (the continuity gate: app_artifact_in of video 6
  equals app_artifact_out of video 5).
- after/app imports + smoke-runs; build_demo holds a gr.State and enables the queue, and importing the
  entry builds the Blocks WITHOUT launching a server or making a network call.
- Beat 4 (the app-build beats) references app_artifact_in by exact name: it reuses faiss_store._chunk,
  embeddings.embed, faiss.IndexFlatIP, and respond, and deliberately leaves local_upload._upload_index
  and retrieve.get_index untouched (a stranger's upload never enters the shared corpus).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, local embedder)
  runnable. The naive leak cell and the isolation-check cell are runnable, not # None.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (no medical corpus loaded this video;
  the "upload" is inline text).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_7/video_6 plans/module7/video_6 && git commit.
