# Transition - Module 4 Video 2: One Project, One Agent

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v2
- slug: one-project-one-agent
- title: One Project, One Agent
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  [build_agent, run_agent, DEFAULT_TOOLS, _format_passages, _model_string, public_retrieve, remote_retrieve, retrieve_local, web_search, tool_spec, calculator, now, bmi, check_input, check_output, chat, trace, mem0_store, SYSTEM_PROMPT, get_settings, respond]
  (the finished Module 3 symbols, carried in unchanged; Video 1 of Module 4 is slides-only with no app delta, so its OUT equals this set. The one Beat 4 names by exact name is build_agent from agent/graph.py, plus app.py respond that gets rewired.)
- app_artifact_out: [build_medassist, run_medassist, respond]
  (NEW agent/medassist.py exposing build_medassist() (the wiring; builds the Module 3 build_agent as-is) and run_medassist() (the request lane; one turn in, one answer string out), and app.py respond() rewired from graph.run_agent to run_medassist.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_2/before/
- module_4/video_2/after/
- plans/module4/video_2/diagrams/

## What to do
1. Read plans/module4/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the finished Module 3 app (== Video 1 after/app, which has no delta).
   after/app adds the NEW medassist/agent/medassist.py with build_medassist() + run_medassist() and
   rewires app.py respond() to drive run_medassist (was graph.run_agent). For the Video 2 SLICE,
   build_medassist returns build_agent AS-IS (the v3 tool list and v5 SYSTEM_PROMPT are filled in
   their own videos), and run_medassist is the bare build-invoke-return contract (the v9 guardrail
   and v10 trace slots are introduced in the diagram only, not coded yet). Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck per the
   plan.

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte (== Video 1 after/app == finished Module 3 app).
- after/app imports and smoke-runs; build_medassist and run_medassist exist by exact name and
  app.py respond drives run_medassist.
- Beat 4 references app_artifact_in by exact name: build_agent (from agent/graph.py) in the
  build_medassist teaching cell, and the graph.run_agent -> run_medassist rewire in the respond cell.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, client, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_2 plans/module4/video_2 && git commit.
