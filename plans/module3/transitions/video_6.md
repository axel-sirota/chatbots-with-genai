# Transition - Module 3 Video 6: Attach Local Files from Gradio, Indexed Locally

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v6
- slug: local-file-upload
- title: Attach Local Files from Gradio, Indexed Locally
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_6.md

## Continuity (app artifacts)
- app_artifact_in (carried in == Video 5 after/app, byte-for-byte):
  - medassist.rag.retrieve.public_retrieve (config-routed local-vs-remote)
  - medassist.agent.graph.retrieve in DEFAULT_TOOLS
  - medassist.rag.faiss_store.build_index
  - medassist.rag.faiss_store.search
  - medassist.rag.faiss_store._chunk
  - medassist.rag.embeddings.embed
  - medassist.agent.graph.DEFAULT_TOOLS
  - medassist.agent.graph.build_agent
  - medassist.app.demo
  - medassist.app.respond
- app_artifact_out (produced this video):
  - medassist.rag.local_upload (index_upload, retrieve_local, has_uploads, reset_uploads)
  - medassist.agent.graph.retrieve_local registered in DEFAULT_TOOLS
  - medassist.app.handle_upload + the gr.File upload widget wired into the demo Blocks via upload.change

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_6/before/
- module_3/video_6/after/
- plans/module3/video_6/diagrams/

## What to do
1. Read plans/module3/video_6.md fully.
2. Run /build-video 6 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte equal to Video 5 after/app (it already carries
   medassist.rag.retrieve.public_retrieve config-routed local-vs-remote,
   medassist.agent.graph.retrieve in DEFAULT_TOOLS, medassist.rag.faiss_store.build_index / search /
   _chunk, medassist.rag.embeddings.embed, medassist.agent.graph.DEFAULT_TOOLS /
   medassist.agent.graph.build_agent, and the medassist.app.demo Blocks with medassist.app.respond).
   after/app adds the new medassist/rag/local_upload.py (index_upload, retrieve_local, has_uploads,
   reset_uploads, caching a module-level _upload_index over faiss.IndexFlatIP(384)), adds a
   medassist.agent.graph.retrieve_local tool registered in DEFAULT_TOOLS beside the public retrieve
   (distinct docstrings drive the routing), and edits medassist/app.py to add handle_upload plus a
   gr.File(file_count="multiple", type="filepath") widget inside the existing demo Blocks wired with
   upload.change(fn=handle_upload, inputs=upload, outputs=upload_status). Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan.

## Self-verify before reporting done
- before/app == Video 5 after/app byte-for-byte; after/app imports clean and smoke-runs.
- Beat-4 app-build cells reference app_artifact_in by exact name (medassist.rag.faiss_store._chunk /
  search, medassist.rag.embeddings.embed, medassist.agent.graph.DEFAULT_TOOLS / build_agent,
  medassist.rag.retrieve.retrieve, the medassist.app.demo Blocks and medassist.app.respond).
- after/app produces app_artifact_out by exact name: medassist.rag.local_upload with index_upload,
  retrieve_local, has_uploads, reset_uploads; medassist.agent.graph.retrieve_local registered in
  DEFAULT_TOOLS beside the public retrieve; medassist.app.handle_upload plus the gr.File upload widget
  wired into the demo Blocks via upload.change. Uploads index locally only and are never sent remote.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass keys) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Public corpus referenced from assets/medical_textbooks/, never copied into the app; uploads are tiny
  on-camera text fixtures written in-cell; tests mock the providers (no live calls).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/video_6 plans/module3/video_6 && git commit.
