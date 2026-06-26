# Transition - Module 3 Video 5: Going Remote with Pinecone and Haystack

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v5
- slug: remote-pinecone-haystack
- title: Going Remote with Pinecone and Haystack
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_5.md

## Continuity (app artifacts)
- app_artifact_in (carried in == Video 4 after/app, byte-for-byte):
  - medassist.rag.retrieve.public_retrieve (local-only)
  - medassist.agent.graph.retrieve in DEFAULT_TOOLS
  - medassist.rag.embeddings.EMBED_MODEL_ID
  - medassist.config.get_settings
- app_artifact_out (produced this video):
  - medassist.rag.remote (build_document_store, build_indexing_pipeline, build_query_pipeline, build_remote_index, remote_retrieve)
  - medassist.config extended (retrieval_source + Pinecone settings)
  - medassist.rag.retrieve.public_retrieve routing local-vs-remote on config.retrieval_source

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_5/before/
- module_3/video_5/after/
- plans/module3/video_5/diagrams/

## What to do
1. Read plans/module3/video_5.md fully.
2. Run /build-video 5 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte equal to Video 4 after/app (it already carries
   medassist.rag.retrieve.public_retrieve local-only, medassist.agent.graph.retrieve in DEFAULT_TOOLS,
   medassist.rag.embeddings.EMBED_MODEL_ID, medassist.config.get_settings). after/app adds the new
   medassist/rag/remote.py (build_document_store, build_indexing_pipeline, build_query_pipeline,
   build_remote_index, remote_retrieve), extends medassist/config.py with retrieval_source + the
   Pinecone settings, and edits medassist/rag/retrieve.py so public_retrieve routes local-vs-remote on
   config.retrieval_source. Build the concept notebook (before = bare # None teaching cells, after =
   filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 4 after/app byte-for-byte; after/app imports clean and smoke-runs.
- Beat-4 app-build cells reference app_artifact_in by exact name (medassist.config.get_settings /
  Settings, medassist.rag.embeddings.EMBED_MODEL_ID, medassist.rag.retrieve.public_retrieve / retrieve,
  medassist.agent.graph.run_agent, the faiss_store.search result shape).
- after/app produces app_artifact_out by exact name: medassist.rag.remote with build_document_store,
  build_indexing_pipeline, build_query_pipeline, build_remote_index, remote_retrieve; config extended
  with retrieval_source + Pinecone settings; public_retrieve routing local-vs-remote on config.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass keys) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Public corpus referenced from assets/medical_textbooks/, never copied into the app; the remote demo
  indexes a tiny in-cell passage set; tests mock Pinecone + Haystack (no live calls).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/video_5 plans/module3/video_5 && git commit.
