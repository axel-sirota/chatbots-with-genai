# Transition - Module 4 Video 8: Memory, RAG, and PII Working Together

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v8
- slug: memory-rag-pii
- title: Memory, RAG, and PII Working Together
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_8.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, run_medassist, route_source, dispatch_retrieval, mem0_store.remember, mem0_store.recall, conversation.SYSTEM_PROMPT]
  (carried from Video 7 after/app byte-for-byte: the one integrated agent entry point, the explicit
  source routing, the inherited mem0 long-term memory read/write, and the short-term conversation prompt)
- app_artifact_out: [safe_to_remember, safe_remember, _SSN, _PHONE, _EMAIL, _DOB, _MRN, _PII_PHRASES]
  (NEW medassist/memory/pii_filter.py: the rule-based PII gate safe_to_remember(text), the gated write
  path safe_remember(user_id, text) that calls the inherited mem0_store.remember only when the gate
  passes, the compiled identifier patterns _SSN / _PHONE / _EMAIL / _DOB / _MRN, and the _PII_PHRASES
  tuple)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_8/before/
- module_4/video_8/after/
- plans/module4/video_8/diagrams/

## What to do
1. Read plans/module4/video_8.md fully.
2. Run /build-video 8 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 7 after/app byte-for-byte; after/app adds medassist/memory/pii_filter.py with
   safe_to_remember and safe_remember (plus the _SSN / _PHONE / _EMAIL / _DOB / _MRN patterns and the
   _PII_PHRASES tuple), and routes the integrated agent's long-term memory write through
   pii_filter.safe_remember instead of calling mem0_store.remember directly. recall is unchanged.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan (two concept groups, the memory_vs_retrieval_split and
   safe_to_remember_decision diagrams).

## Self-verify before reporting done
- before/app == Video 7 after/app byte-for-byte (the carried-in chain holds).
- after/app imports + smoke-runs; safe_to_remember and safe_remember (the app_artifact_out) exist by
  exact name, and safe_remember calls the inherited mem0_store.remember by exact name only when the
  gate passes.
- Beat 4 cells reference the app_artifact_in by exact name (mem0_store.remember, mem0_store.recall, and
  the LOCAL retrieve_local route whose private-file results must not leak into memory).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app; nothing new loaded this video.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_8 plans/module4/video_8 && git commit.
