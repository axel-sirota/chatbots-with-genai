# Transition - Module 3 Video 4: Integrate Retrieval into the Agent as a Retrieve Tool

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v4
- slug: retrieve-tool
- title: Integrate Retrieval into the Agent as a Retrieve Tool
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_4.md

## Continuity (app artifacts)
- app_artifact_in:  [medassist.rag.faiss_store.build_index, medassist.rag.faiss_store.search, medassist.rag.faiss_store.Index, medassist.agent.graph.DEFAULT_TOOLS, medassist.agent.graph.build_agent, medassist.tools.file_search.file_search]
  (carried IN == Video 3 after/app: the FAISS store build_index/search/Index plus the inherited
  Module 2 agent DEFAULT_TOOLS/build_agent and the keyword tools.file_search.file_search)
- app_artifact_out: [medassist.rag.retrieve.retrieve, medassist.rag.retrieve.get_index, medassist.rag.retrieve.set_index, medassist.agent.graph.retrieve, medassist.agent.graph.DEFAULT_TOOLS]
  (produced OUT: the cached local-index wrapper rag/retrieve.py exposing retrieve/get_index/set_index,
  the new agent.graph.retrieve tool, and the rewired agent.graph.DEFAULT_TOOLS with the keyword
  file_search superseded by the semantic retrieve)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_4/before/
- module_3/video_4/after/
- plans/module3/video_4/diagrams/

## What to do
1. Read plans/module3/video_4.md fully.
2. Run /build-video 4 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 3 after/app byte-for-byte (the FAISS store exists, the agent still carries the
   keyword file_search in DEFAULT_TOOLS). after/app adds medassist/rag/retrieve.py (retrieve,
   get_index, set_index over the cached local FAISS index) and rewires medassist/agent/graph.py so
   DEFAULT_TOOLS lists the semantic retrieve tool in place of the keyword file_search (file_search
   stays defined and importable, just off the toolset). Build the concept notebook (before = bare
   # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.
   In THIS video retrieve reads the LOCAL FAISS index only; the config-routed public_retrieve and the
   second retrieve_local tool arrive in Videos 5 and 6, do NOT build them here.

## Self-verify before reporting done
- before/app == Video 3 after/app byte-for-byte (the carried-IN artifacts present by exact name).
- after/app imports + smoke-runs; after/app exposes the app_artifact_out symbols by exact name
  (medassist.rag.retrieve.retrieve, get_index, set_index; medassist.agent.graph.retrieve; the
  rewired medassist.agent.graph.DEFAULT_TOOLS).
- Beat 4 references the app_artifact_in by exact name (faiss_store.build_index, faiss_store.search,
  agent.graph.DEFAULT_TOOLS, agent.graph.build_agent, tools.file_search.file_search).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass, the search())
  runnable. after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/, never copied into the app.

## Rules
- Sequential tool calls only. Never delete outside your owned files; create only.
- Leave the commit to the orchestrator. Touch ONLY module_3/video_4 and plans/module3/video_4.
