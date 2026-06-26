# Transition - Module 7 Epilogue: A Public Space Backed by Bedrock

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m7-epilogue
- slug: public-space-backed-by-bedrock
- title: A Public Space Backed by Bedrock
- research plan (read it first, it is the cell-by-cell skeleton): plans/module7/video_epilogue.md

## Continuity (app artifacts)
- app_artifact_in:  [demo, main, launch, build_demo, SessionUploads, new_session, index_into_session,
  DEFAULT_CONCURRENCY_LIMIT, ensure_index_ready, run_probes_against, scoreboard_markdown, get_settings,
  require_secret, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, REQUIRED_SECRET_ENV_VARS,
  OPTIONAL_SECRET_ENV_VARS, chat, public_retrieve, retrieve, get_index, set_index, respond, PROBES]
  (the full deployable Space repo carried in from video_8 after/app, byte-for-byte: app.py exposing
  demo/main/launch; medassist.deploy.space_app.build_demo; medassist.deploy.session.SessionUploads /
  new_session / index_into_session / DEFAULT_CONCURRENCY_LIMIT; medassist.deploy.startup.ensure_index_ready;
  medassist.deploy.probe_runner.run_probes_against / scoreboard_markdown; medassist.config.get_settings /
  require_secret / DEFAULT_MODEL_ID / DEFAULT_RETRIEVAL_SOURCE / REQUIRED_SECRET_ENV_VARS /
  OPTIONAL_SECRET_ENV_VARS; medassist.llm.client.chat; medassist.rag.retrieve.public_retrieve / retrieve /
  get_index / set_index; medassist.app.respond; medassist.eval.probes.PROBES; plus the README.md
  frontmatter, requirements.txt, .env.example, and Dockerfile.)
- app_artifact_out: [demo, main, launch, build_demo, SessionUploads, new_session, index_into_session,
  DEFAULT_CONCURRENCY_LIMIT, ensure_index_ready, run_probes_against, scoreboard_markdown, get_settings,
  require_secret, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, REQUIRED_SECRET_ENV_VARS,
  OPTIONAL_SECRET_ENV_VARS, chat, public_retrieve, retrieve, get_index, set_index, respond, PROBES,
  bedrock_retrieve, DEFAULT_KB_ID, MEDASSIST_BEDROCK_KB_ID, aws_region]
  (the SAME artifacts, PLUS this video's delta: new medassist/rag/bedrock_kb.py bedrock_retrieve; a
  "bedrock" branch added to medassist.rag.retrieve.public_retrieve BY EXACT NAME; config additions
  DEFAULT_KB_ID / MEDASSIST_BEDROCK_KB_ID / aws_region, with DEFAULT_MODEL_ID settable to a bedrock/...
  string and the AWS secret names documented in the optional secret set. No deploy shell - app.py, demo,
  build_demo, the served respond, the README frontmatter, requirements.txt beyond pinning boto3, the
  Dockerfile - and no agent / routing / memory / guardrail / trace / audit body is rewritten.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_7/epilogue/before/
- module_7/epilogue/after/
- plans/module7/epilogue/diagrams/

## What to do
1. Read plans/module7/video_epilogue.md fully.
2. Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video_8 after/app byte-for-byte (the OpenAI / local-FAISS Space repo). after/app adds
   ONLY medassist/rag/bedrock_kb.py (bedrock_retrieve), the "bedrock" branch in public_retrieve, and the
   config additions (bedrock_kb_id / aws_region read from MEDASSIST_BEDROCK_KB_ID and the AWS Region, the
   AWS secret names added to the documented optional secret set). Do NOT rewrite app.py, build_demo, the
   served respond, the README frontmatter, or the Dockerfile. Build the concept notebook (before = bare
   # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

NOTE (drift guard): the OUT symbols bedrock_retrieve, DEFAULT_KB_ID, MEDASSIST_BEDROCK_KB_ID, and
aws_region are this video's DELTA and are intentionally NOT yet present in reference_app/module7/medassist
(that tree is the OpenAI / local baseline == video_8 after/app). They are what after/app must CREATE here;
do not expect to copy them from the reference app. Every carried-IN symbol above IS present and verified in
reference_app/module7/medassist and forms before/app unchanged.

## Self-verify before reporting done
- before/app == video_8 after/app byte-for-byte (the carried-IN Space repo; no deploy-shell edits).
- after/app imports + smoke-runs; the served respond reaches the model through llm.client.chat (chat) and
  retrieval through public_retrieve by name; the new "bedrock" branch returns the same {source, text,
  score} contract.
- Beat 4 of every concept references app_artifact_in by exact name (get_settings / model_id, chat,
  respond; public_retrieve / retrieval_source; build_demo; bedrock_retrieve).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install boto3, imports, AWS creds via
  getpass, Region, KB id, model string) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/ (same MedQA corpus), never copied into the app or the
  public Space repo.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the result for the orchestrator to commit.
- Sequential tool calls only. Never delete outside your owned files; create only.
