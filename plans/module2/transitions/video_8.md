# Transition - Module 2 Video 8: Add a Few Small Tools for Practice

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v8
- slug: small-tools
- title: Add a Few Small Tools for Practice
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_8.md

## Continuity (app artifacts)
- app_artifact_in:  [run_loop, TOOLS, _run_tool, tool_spec, chat_with_tools, SYSTEM_PROMPT, web_search, file_search, build_agent, run_agent, DEFAULT_TOOLS, DEFAULT_MODEL_ID, remember, recall]
  (carried in == video 7 after/app, exact spelling from video 7's app_artifact_out: the LiteLLM-backed
  LangGraph react agent build_agent / run_agent with DEFAULT_TOOLS = web_search, file_search; the
  tool_spec schema helper and the hand-loop teaching artifacts (run_loop, TOOLS, _run_tool,
  chat_with_tools); the SYSTEM_PROMPT persona; DEFAULT_MODEL_ID; and the mem0 remember / recall memory
  functions.)
- app_artifact_out: [run_loop, TOOLS, _run_tool, tool_spec, chat_with_tools, SYSTEM_PROMPT, web_search, file_search, build_agent, run_agent, DEFAULT_TOOLS, DEFAULT_MODEL_ID, remember, recall, calculator, now, bmi]
  (this video adds medassist/tools/utilities.py exposing calculator, now, bmi, and registers all three
  into the SAME graph.DEFAULT_TOOLS list so the react agent can call all five tools. build_agent and
  run_agent are unchanged in signature.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_8/before/
- module_2/video_8/after/
- plans/module2/video_8/diagrams/

## What to do
1. Read plans/module2/video_8.md fully.
2. Run /build-video 8 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte equal to video 7 after/app (the agent with mem0 memory, DEFAULT_TOOLS =
   web_search, file_search). after/app adds medassist/tools/utilities.py (calculator, now, bmi) and
   extends graph.DEFAULT_TOOLS to include utilities.calculator, utilities.now, utilities.bmi alongside
   web_search and file_search; build_agent / run_agent signatures stay the same. Build the concept
   notebook small_tools.ipynb (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 7 after/app, byte-for-byte (the agent with mem0, DEFAULT_TOOLS = web_search + file_search).
- after/app is a FULL runnable copy: it imports and smoke-runs, and adds tools/utilities.py + the extended DEFAULT_TOOLS.
- after/app exposes app_artifact_out by exact name: calculator, now, bmi present in medassist/tools/utilities.py
  and registered into graph.DEFAULT_TOOLS; build_agent, run_agent, web_search, file_search, tool_spec carried unchanged.
- Beat 4 of both concepts references app_artifact_in by exact name (graph.DEFAULT_TOOLS, build_agent, web_search, file_search).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install, imports, key, agent builder)
  runnable in both before and after; felt-pain demos (cells 6, 13) are runnable, not # None.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (no dataset this video; probes are hand-written questions).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_8 plans/module2/video_8 && git commit.
