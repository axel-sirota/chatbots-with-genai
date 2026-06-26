# Transition - Module 6 Epilogue: Both Agents on Bedrock

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-epilogue
- slug: both-agents-bedrock
- title: Both Agents on Bedrock
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_epilogue.md

## Continuity (app artifacts)
- app_artifact_in: [build_chatbot, answer, delegate_to_researcher, delegate_to_researcher_tool, build_researcher, research, RESEARCHER_TOOLS, ResearchRequest, ResearchBrief, Citation, should_delegate, guarded_research, build_medassist, run_medassist, default_tools, remote_retrieve, build_agent, _model_string, web_search, budget_guard, BudgetReport, delegate_span, researcher_span, find_span, public_retrieve, retrieve, remote.remote_retrieve, get_settings, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, TWO_AGENT_PROBES, score_two_agent, run_two_agent_scorecard]
  (the exact artifacts video_10 produced; before/app of this epilogue equals after/app of video_10 byte-for-byte. app_artifact_in of this epilogue equals app_artifact_out of video_10.)
- app_artifact_out: [build_chatbot, answer, delegate_to_researcher, delegate_to_researcher_tool, build_researcher, research, RESEARCHER_TOOLS, ResearchRequest, ResearchBrief, Citation, should_delegate, guarded_research, build_medassist, run_medassist, default_tools, remote_retrieve, build_agent, _model_string, web_search, budget_guard, BudgetReport, delegate_span, researcher_span, find_span, public_retrieve, retrieve, remote.remote_retrieve, get_settings, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, TWO_AGENT_PROBES, score_two_agent, run_two_agent_scorecard, bedrock_retrieve]
  (the SAME carried-in artifacts PLUS the one new public symbol bedrock_retrieve in the new medassist/rag/bedrock_kb.py. The other deltas are edits-by-name, not new symbols: a "bedrock" branch added to rag/retrieve.public_retrieve, and config additions DEFAULT_KB_ID / MEDASSIST_BEDROCK_KB_ID / aws_region plus DEFAULT_MODEL_ID settable to a bedrock/... string for BOTH agents. No agent / contract / policy / guard / trace / scorecard body is rewritten.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/epilogue/before/
- module_6/epilogue/after/
- plans/module6/epilogue/diagrams/

## What to do
1. Read plans/module6/video_epilogue.md fully.
2. Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the prior after/app (video_10 after/app). after/app realizes the delta:
   new medassist/rag/bedrock_kb.py exposing bedrock_retrieve, a "bedrock" branch in
   rag/retrieve.public_retrieve, and config additions (DEFAULT_KB_ID / MEDASSIST_BEDROCK_KB_ID /
   aws_region, DEFAULT_MODEL_ID settable to a bedrock/... string for BOTH agents). Both agents reach the
   model through _model_string and the researcher reaches retrieval through public_retrieve by name;
   flipping config to Bedrock is what re-points them. Build the concept notebook (before = bare # None
   teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior after/app (video_10 after/app) byte-for-byte.
- after/app runs: imports cleanly and smoke-runs; bedrock_retrieve importable from medassist.rag.bedrock_kb
  by exact name; the "bedrock" branch lives in public_retrieve next to the "remote" and local branches.
- Beat 4 of every concept references app_artifact_in by exact name (Concept 1: _model_string /
  build_chatbot / build_researcher / MEDASSIST_MODEL_ID; Concept 2: public_retrieve / retrieval_source /
  get_settings / remote_retrieve; Concept 3: answer / should_delegate / score_two_agent / budget_guard /
  run_two_agent_scorecard); it never reinvents these symbols.
- One model seam flips BOTH agents (both read _model_string), one retrieval branch for the researcher:
  no agent / contract / policy / guard / trace / scorecard body rewritten.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (installs, imports, AWS creds via getpass,
  Region) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/ (same MedQA corpus), never copied into the app; the
  KB corpus is uploaded once to S3 as the earlier Bedrock epilogues showed.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/epilogue plans/module6/epilogue && git commit.
