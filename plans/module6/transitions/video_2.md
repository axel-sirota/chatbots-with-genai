# Transition - Module 6 Video 2: Watch the Single Agent Struggle on Deep Research

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v2
- slug: single-agent-struggles
- title: Watch the Single Agent Struggle on Deep Research
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, build_agent, web_search, remote_retrieve, tool_spec, trace, budget_guard, check_input, check_output, respond]
  (the finished Module 5 symbols, carried in unchanged from Video 1 after/app == finished Module 5 app)
- app_artifact_out: [build_medassist, build_agent, web_search, remote_retrieve, tool_spec, trace, budget_guard, check_input, check_output, respond, deep_probe, StruggleReport]
  (the SAME inherited symbols PLUS the new agents/ package members: agents/struggle_probe.py deep_probe()
  and the StruggleReport dataclass, the recorded single-agent struggle that motivates the two-agent split)

This video DOES add app code. before/app of Video 2 is byte-for-byte equal to after/app of Video 1
(which equals the finished Module 5 app, since Video 1 had no app delta). after/app adds the NEW package
medassist/agents/ (medassist/agents/__init__.py with no import side effects, and
medassist/agents/struggle_probe.py exposing deep_probe + StruggleReport + the _context_size helper). It
does NOT touch build_medassist, run_medassist, build_agent, or app.py respond - the agent behaves exactly
as in Module 5; it is only MEASURED, not changed.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_2/before/
- module_6/video_2/after/
- plans/module6/video_2/diagrams/

## What to do
1. Read plans/module6/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the finished Module 5 app (== Video 1 after/app). after/app adds
   medassist/agents/__init__.py and medassist/agents/struggle_probe.py (deep_probe over the inherited
   build_medassist, plus StruggleReport and _context_size). Build the concept notebook
   (single_agent_struggles: before = bare # None teaching cells, after = filled + runnable) and the
   ~12-slide before/slides deck exactly per the plan, with the three diagrams
   (context_bloat_per_step, measure_then_split, where_struggle_probe_lives).

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte (== Video 1 after/app == finished Module 5 app).
- after/app imports and smoke-runs; importing medassist.agents has NO side effects (no model call, no
  network); deep_probe runs with the single agent MOCKED (a MagicMock whose .invoke returns a scripted
  multi-step run) and reports steps >= 4 and a context that grew (no live call).
- Beat 4 references app_artifact_in by EXACT name: deep_probe defaults its agent to
  medassist.agent.medassist.build_medassist() (the inherited Module 5 single agent) and reads the
  result["messages"] list that build_agent's create_react_agent returns.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key load) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (this video loads no dataset; the deep
  question is an inline medical string and the corpus is only named).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_2 plans/module6/video_2 && git commit.
