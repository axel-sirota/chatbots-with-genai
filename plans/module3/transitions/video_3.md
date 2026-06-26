# Transition - Module 3 Video 3: Store and Search with FAISS

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v3
- slug: faiss-index
- title: Store and Search with FAISS
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_3.md

## Continuity (app artifacts)
- app_artifact_in:  [embed, cosine_sim, EMBED_MODEL_ID]
  (the finished Module 2 app PLUS medassist/rag/embeddings.py from Video 2, exposing embed(),
  cosine_sim(), and EMBED_MODEL_ID; before/app of this video is byte-identical to Video 2 after/app)
- app_artifact_out: [embed, cosine_sim, EMBED_MODEL_ID, build_index, search, Index, CHUNK_CHARS, DEFAULT_CORPUS_DIR]
  (the same app PLUS the new medassist/rag/faiss_store.py exposing build_index(), search(), the Index
  dataclass, CHUNK_CHARS, and DEFAULT_CORPUS_DIR; the agent behavior is unchanged this video)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_3/before/
- module_3/video_3/after/
- plans/module3/video_3/diagrams/

## What to do
1. Read plans/module3/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-identical to Video 2 after/app (the finished Module 2 app plus
   medassist/rag/embeddings.py); after/app adds medassist/rag/faiss_store.py exposing build_index(),
   search(), the Index dataclass, CHUNK_CHARS, and DEFAULT_CORPUS_DIR, reusing embed() from Video 2 by
   exact name. The new file does not touch the agent graph, tools, guardrails, or app.py. Build the
   concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior Video 2 after/app byte-for-byte (the finished Module 2 app + rag/embeddings.py).
- after/app produces the app_artifact_out (build_index, search, Index, CHUNK_CHARS, DEFAULT_CORPUS_DIR)
  by exact name in medassist/rag/faiss_store.py; after/app imports + smoke-runs.
- Beat 4 references app_artifact_in by exact name: it imports embed from medassist/rag/embeddings.py.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (Cells 8, 10, 14, 16); setup cells (install, imports,
  getpass, LiteLLM smoke, inlined embed) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- The full corpus is referenced from the gitignored assets/medical_textbooks/ via DEFAULT_CORPUS_DIR,
  never copied into the app; teaching cells use a tiny mini corpus so the index builds instantly on camera.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/video_3 plans/module3/video_3 && git commit.
