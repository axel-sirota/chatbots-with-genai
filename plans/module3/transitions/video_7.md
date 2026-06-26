# Transition - Module 3 Video 7: Compare Local RAG vs Remote RAG

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v7
- slug: local-vs-remote
- title: Compare Local RAG vs Remote RAG
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_7.md

## Continuity (app artifacts)
- app_artifact_in:  [retrieve, remote_retrieve, retrieve_local, DEFAULT_TOOLS, build_agent, demo, respond]
  (carried in from Video 6 after/app: the local FAISS retriever `retrieve`, the remote Pinecone
  retriever `remote_retrieve`, the private-upload retriever `retrieve_local`, the agent `DEFAULT_TOOLS`
  list and `build_agent`, and the Gradio `demo` Blocks + `respond` handler. All present and unchanged.)
- app_artifact_out: [compare_sources, _timed, COMPARISON_AXES, RULE_OF_THUMB]
  (the NEW standalone module medassist/rag/compare.py: `compare_sources(query, k=5)` times both
  retrievers head to head, `_timed(fn, query, k)` wraps a call with time.perf_counter, plus the static
  `COMPARISON_AXES` five-axis table and the `RULE_OF_THUMB` guidance string. The agent, DEFAULT_TOOLS,
  and respond are NOT touched - this is a comparison harness, not a tool.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_7/before/
- module_3/video_7/after/
- plans/module3/video_7/diagrams/

## What to do
1. Read plans/module3/video_7.md fully.
2. Run /build-video 7 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 6 after/app byte-for-byte (it already exposes retrieve, remote_retrieve,
   retrieve_local, DEFAULT_TOOLS, build_agent, demo, respond). after/app adds the single new module
   medassist/rag/compare.py realizing compare_sources, _timed, COMPARISON_AXES, RULE_OF_THUMB and
   nothing else. Build the concept notebook (before = bare # None teaching cells, after = filled +
   runnable) and the before/slides deck exactly per the plan (two diagrams: compare_harness.mmd,
   tradeoff_axes.mmd).

## Self-verify before reporting done
- before/app == Video 6 after/app byte-for-byte (no edits to the carried-in code; compare.py is the
  only addition in after/app).
- after/app imports + smoke-runs; compare_sources/_timed/COMPARISON_AXES/RULE_OF_THUMB present by
  exact name; compare.py imports the prior retrievers by exact name
  (from medassist.rag import remote; from medassist.rag import retrieve as retrieve_mod).
- Beat 4 cells reference app_artifact_in by exact name (retrieve_mod.retrieve, remote.remote_retrieve);
  the harness times each via time.perf_counter.
- before notebook teaching cells are bare # None; setup cells (install, imports, embed helper, getpass)
  runnable. after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- Datasets referenced from assets/medical_textbooks/, never copied into the app; no new dataset this video.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/video_7 plans/module3/video_7 && git commit.
