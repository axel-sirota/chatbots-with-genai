# Transition - Module 6 Video 1: When One Agent Is Not Enough

You are a build agent for this ONE video. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v1
- slug: one-agent-not-enough
- title: When One Agent Is Not Enough
- research plan (read it first, it is the slide-by-slide skeleton): plans/module6/video_1.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, build_agent, web_search, remote_retrieve, tool_spec, trace, budget_guard, check_input, check_output, respond]
  (the finished Module 5 symbols, copied in byte-for-byte; this is the first video of Module 6)
- app_artifact_out: [build_medassist, build_agent, web_search, remote_retrieve, tool_spec, trace, budget_guard, check_input, check_output, respond]
  (IDENTICAL to app_artifact_in; this is a slides-only concept opener with NO app delta)

This video writes no code. after/app == before/app == the finished Module 5 app. The named TARGET the
deck points the learner toward (built from Video 2 on, NOT in this video) is the two-agent split:
agents/medassist.py build_chatbot() with its delegate_to_researcher tool, agents/researcher.py
build_researcher() / research(), and the agents/contract.py ResearchRequest / ResearchBrief typed
handoff. These are destination names spoken on the closing slides, not artifacts this video produces.

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. No before/app, no after/app, no before/notebooks, no after/notebooks, and
  no after/slides (slides are presented, not filled in). This is the slides-only concept opener.

## Files you own (touch ONLY these)
- module_6/video_1/before/
- module_6/video_1/after/
- plans/module6/video_1/diagrams/

## What to do
1. Read plans/module6/video_1.md fully (13-slide concept deck + the two-diagram index).
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build module_6/video_1/before/slides/ as the ~13-slide Dometrain concept deck exactly per the plan.
   Fill the two <!-- DIAGRAM --> placeholders (Slides 7 and 8) as Mermaid .mmd files under
   plans/module6/video_1/diagrams/: one_agent_to_chatbot_researcher.mmd and
   second_agent_upside_vs_cost.mmd, rendered to PNG for the deck.

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte: this video has NO app sub-folder; after/app == before/app
  == the finished Module 5 app (no delta). Nothing under app/ is created or changed.
- after/app runs: vacuously satisfied (no app delta); the inherited Module 5 app already imports and runs.
- Beat-4 / app-continuity references app_artifact_in by exact name where the deck names inherited symbols
  (build_medassist, build_agent, web_search, remote_retrieve, tool_spec, trace, budget_guard, check_input,
  check_output, respond); the target names (build_chatbot, build_researcher, delegate_to_researcher,
  ResearchRequest, ResearchBrief) are spoken as the destination only, produced from Video 2 on.
- before notebook bare # None / after notebook filled + parity: vacuously satisfied; this video has no
  notebooks sub-folder (slides-only). No # None cells, no 4-beat notebook arc.
- Exactly two diagrams built, matching the two <!-- DIAGRAM --> placeholders in the deck.
- AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication sign, no bare separators in
  authored prose.

## Rules
- Build only this video. Never delete outside your owned files; create only.
- Sequential tool calls only. Do NOT push, merge, or switch branches; the orchestrator commits.
