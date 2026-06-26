# Transition - Module 3 Epilogue: Secure Retrieval with Bedrock Knowledge Bases

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-epilogue
- slug: bedrock-kb
- title: Secure Retrieval with Bedrock Knowledge Bases
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_epilogue.md

## Continuity (app artifacts)
- app_artifact_in:  [retrieve, public_retrieve, get_index, set_index, remote_retrieve, build_index,
  search, Index, embed, get_settings, retrieval_source, DEFAULT_RETRIEVAL_SOURCE, graph.retrieve,
  retrieve_local, DEFAULT_TOOLS, build_agent, respond, app.demo]
  (== video_9 after/app surface, byte-for-byte; the full Module 3 retrieval stack plus the agent,
  Gradio app, memory, and guardrails)
- app_artifact_out: [retrieve, public_retrieve, get_index, set_index, remote_retrieve, build_index,
  search, Index, embed, get_settings, retrieval_source, DEFAULT_RETRIEVAL_SOURCE, graph.retrieve,
  retrieve_local, DEFAULT_TOOLS, build_agent, respond, app.demo, bedrock_retrieve, DEFAULT_KB_ID,
  MEDASSIST_BEDROCK_KB_ID]
  (the SAME artifacts, PLUS new medassist/rag/bedrock_kb.py bedrock_retrieve, a "bedrock" branch in
  rag/retrieve.public_retrieve, and config additions DEFAULT_KB_ID / MEDASSIST_BEDROCK_KB_ID + the AWS
  region. No agent, tool, memory, or guardrail body is rewritten.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/epilogue/before/
- module_3/epilogue/after/
- plans/module3/epilogue/diagrams/

## What to do
1. Read plans/module3/video_epilogue.md fully.
2. Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video_9 after/app byte-for-byte. after/app adds ONE new module
   (medassist/rag/bedrock_kb.py with bedrock_retrieve), ONE "bedrock" branch in public_retrieve, and
   the config additions (DEFAULT_KB_ID, MEDASSIST_BEDROCK_KB_ID, the AWS region). Do NOT rewrite the
   agent graph, the retrieve tool, mem0, or the guardrails; flipping config to "bedrock" re-points
   them. Build the concept notebook (before = bare # None teaching cells, after = filled + runnable)
   and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video_9 after/app byte-for-byte (the carried-in app is unchanged).
- after/app imports and smoke-runs; bedrock_retrieve returns the {source, text, score} contract with
  boto3 mocked; public_retrieve routes to bedrock_kb.bedrock_retrieve when retrieval_source == "bedrock".
- Beat 4 of every concept references the app_artifact_in by exact name (public_retrieve,
  retrieval_source, get_settings, run_agent / respond); it extends them, never reinvents them.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (Cells 9, 11, 15, 17, 21, 23); setup cells (install
  boto3, imports, AWS creds via getpass, Region) runnable in both notebooks.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/ (the same MedQA corpus), uploaded once to S3 in
  the demo; never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/epilogue plans/module3/epilogue && git commit.
