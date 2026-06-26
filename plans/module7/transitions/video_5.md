# Transition - Module 7 Video 5: Choosing Hardware and Handling Persistence

Build ONLY this video. Touch ONLY the files you own (the three paths below). Do NOT push, merge, or
commit - the orchestrator commits.

## Identity
- id: m7-v5
- slug: hardware_and_persistence
- title: Choosing Hardware and Handling Persistence
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_5.md

## Continuity (app artifacts)
- app_artifact_in:  [medassist.config.get_settings, medassist.config.require_secret,
  medassist.rag.retrieve.get_index, medassist.rag.retrieve.set_index, medassist.rag.retrieve.retrieve,
  medassist.rag.faiss_store.build_index, medassist.deploy.space_app.build_demo, README.md frontmatter]
  (the deployable Space repo after videos 1..4: env-only secrets, the inherited FAISS retrieval stack,
  the deploy entry build_demo, and the README frontmatter with NO suggested_hardware yet)
- app_artifact_out: [medassist.deploy.startup.ensure_index_ready, README.md suggested_hardware cpu-upgrade]
  (a new medassist/deploy/startup.py ensure_index_ready that rebuilds the in-memory FAISS index on a
  wiped filesystem, plus README.md suggested_hardware: cpu-upgrade and the "Hardware and persistence"
  section. Both VERIFIED present in reference_app/module7/.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/video_5/before/
- module_7/video_5/after/
- plans/module7/video_5/diagrams/

## What to do
1. Read plans/module7/video_5.md fully.
2. Run /build-video 5 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the prior video after/app (video 4): env-only medassist/config.py
   (get_settings, require_secret), .env.example, the deploy entry app.py + medassist/deploy/space_app.py
   build_demo, the README.md frontmatter with NO suggested_hardware, the inherited
   medassist/rag/faiss_store.py build_index and medassist/rag/retrieve.py get_index/set_index/retrieve,
   and the pinned requirements.txt. after/app adds medassist/deploy/startup.py ensure_index_ready
   (delegating to retrieve.get_index, idempotent, rebuilds the in-memory index on a wiped filesystem),
   sets README.md suggested_hardware: cpu-upgrade, and adds the "Hardware and persistence" section.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior video after/app (video 4) byte-for-byte.
- after/app runs: import medassist with no side effects; ensure_index_ready() makes retrieve.get_index()
  ready after a simulated wipe (retrieve.set_index(None)) and is a no-op when warm.
- Beat-4 app cells reference app_artifact_in by exact name (medassist.rag.retrieve.get_index /
  set_index / retrieve, medassist.rag.faiss_store.build_index, the Space README.md frontmatter).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key, yaml) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/, never copied into the app; a tiny fixture corpus
  is used in the rebuild test.

## Rules
- Sequential tool calls only. Touch ONLY the three owned paths. Do NOT push, merge, switch branches, or
  commit - the orchestrator commits.
