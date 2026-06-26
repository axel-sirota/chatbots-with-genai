# Transition - Module 4 Epilogue: The Whole MedAssist on Bedrock

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-epilogue
- slug: bedrock-whole
- title: The Whole MedAssist on Bedrock
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_epilogue.md

## Continuity (app artifacts)
- app_artifact_in (carried IN, == video_12 app_artifact_out, each verified present in
  reference_app/module4/medassist/):
  build_medassist, run_medassist, default_tools, remote_retrieve, build_agent, run_agent,
  _model_string, DEFAULT_TOOLS, SYSTEM_PROMPT, grounding_policy, route_source, dispatch_retrieval,
  budget_guard, BudgetReport, safe_to_remember, check_input, check_output, request_trace,
  reset_traces, get_trace_tree, public_retrieve, retrieve, get_settings, DEFAULT_MODEL_ID,
  DEFAULT_RETRIEVAL_SOURCE, score_probes, PROBES, respond
- app_artifact_out (produced OUT == the SAME IN set, PLUS the epilogue delta):
  all of the IN symbols above, PLUS bedrock_retrieve (new medassist/rag/bedrock_kb.py) and
  DEFAULT_KB_ID (config; read via MEDASSIST_BEDROCK_KB_ID), and a new "bedrock" branch added to
  public_retrieve by exact name. No agent / tool / routing / policy / memory / guardrail / trace /
  budget body is rewritten.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/epilogue/before/
- module_4/epilogue/after/
- plans/module4/epilogue/diagrams/

## What to do
1. Read plans/module4/video_epilogue.md fully.
2. Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video_12's after/app byte-for-byte (the OpenAI/local integrated agent). after/app
   adds the Bedrock delta only: a new medassist/rag/bedrock_kb.py exposing bedrock_retrieve, a
   "bedrock" branch in rag/retrieve.public_retrieve by exact name, and config additions (DEFAULT_KB_ID
   None by default, read MEDASSIST_BEDROCK_KB_ID and the AWS Region; DEFAULT_MODEL_ID settable to a
   bedrock/... or bedrock_converse/... string). Build the concept notebook (before = bare # None
   teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video_12 after/app byte-for-byte (the carried-IN baseline; do not re-slice or guess).
- after/app imports + smoke-runs; the new bedrock_retrieve and the "bedrock" public_retrieve branch
  exist by exact name and return the same {source, text, score} contract.
- Beat 4 of each concept references the app_artifact_in by exact name (public_retrieve,
  retrieval_source, get_settings, run_agent, run_medassist, _model_string, score_probes, PROBES); it
  changes config or adds the one bedrock backend, never reinventing the carried-IN symbols.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, AWS creds via
  getpass, Region) runnable. after notebook: every # None filled and runnable; before/after notebooks
  cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/ (same MedQA corpus, uploaded once to S3 for the
  KB), never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/epilogue plans/module4/epilogue && git commit.
