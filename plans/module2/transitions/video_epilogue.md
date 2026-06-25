# Transition - Module 2 Epilogue: The Agent on Bedrock

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-epilogue
- slug: bedrock-agent
- title: The Agent on Bedrock
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_epilogue.md

## Continuity (app artifacts)
- app_artifact_in:  [respond, build_agent, run_agent, _model_string, chat, get_settings, DEFAULT_MODEL_ID, SYSTEM_PROMPT, web_search, file_search, calculator, now, bmi, remember, recall, check_input, check_output]
  (carried IN byte-for-byte from video_12 after/app; this is the finished Module 2 agent on OpenAI)
- app_artifact_out: [respond, build_agent, run_agent, _model_string, chat, get_settings, DEFAULT_MODEL_ID, SYSTEM_PROMPT, web_search, file_search, calculator, now, bmi, remember, recall, check_input, check_output]
  (the SAME artifacts; config DEFAULT_MODEL_ID / MEDASSIST_MODEL_ID is now a bedrock/... string so every
  model call runs on Bedrock. NO function body is rewritten; OUT == IN as symbols, only config changes.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/epilogue/before/
- module_2/epilogue/after/
- plans/module2/epilogue/diagrams/

## What to do
1. Read plans/module2/video_epilogue.md fully (3 concepts, 4 beats each, ~25 cells, 3 diagrams).
2. Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video_12 after/app byte-for-byte. after/app realizes the config-only Bedrock swap:
   config DEFAULT_MODEL_ID / MEDASSIST_MODEL_ID becomes bedrock/us.anthropic.claude-3-5-haiku-20241022-v1:0.
   No other code edit. build_agent, run_agent, _model_string, chat, respond, the tools, mem0, and the
   guardrails are UNCHANGED; they only ever named the model string from config, never a provider.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck (8-slide Bedrock deck) exactly per the plan.

## Self-verify before reporting done
- before/app == video_12 after/app byte-for-byte (the carried-IN finished Module 2 agent).
- after/app imports + smoke-runs; the only delta vs before/app is the config model string.
- Beat 4 of every concept references the app_artifact_in by exact name (chat, _model_string, run_agent,
  respond, app.demo); it changes config or wraps these, it never reinvents them.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None (Cells 9, 11, 15, 17, 21, 23); setup cells (install,
  imports, AWS creds via getpass, region) runnable in BOTH notebooks.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/ (same MedQA corpus file_search uses), never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/epilogue plans/module2/epilogue && git commit.
