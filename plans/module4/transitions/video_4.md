# Transition - Module 4 Video 4: Fixing Tool Selection with Better Descriptions

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v4
- slug: tool-selection-descriptions
- title: Fixing Tool Selection with Better Descriptions
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_4.md

## Continuity (app artifacts)
- app_artifact_in:  [remote_retrieve, default_tools, build_medassist]
  (carried IN from Video 3 after/app, by exact name: the agent-tool wrapper remote_retrieve, the
  full-but-plainly-described default_tools, and the one entry point build_medassist; their inherited
  tool functions graph.retrieve / graph.retrieve_local / graph.web_search and
  utilities.calculator / now / bmi come along in the same app and are wrapped by name this video.)
- app_artifact_out: [agent_tools, retrieve, remote_retrieve, retrieve_local, web_search, calculator, now, bmi, default_tools]
  (the NEW module medassist/tools/agent_tools.py: structured @tool(args_schema=...) wrappers
  retrieve / remote_retrieve / retrieve_local / web_search / calculator / now / bmi plus the
  agent_tools() list; and default_tools in agent/medassist.py re-pointed to return
  agent_tools.agent_tools(). Same seven capabilities, same wiring, sharper selection contract.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_4/before/
- module_4/video_4/after/
- plans/module4/video_4/diagrams/

## What to do
1. Read plans/module4/video_4.md fully.
2. Run /build-video 4 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 3 after/app byte-for-byte (the FULL but plainly-described Module 3 tool
   functions on the one agent). after/app adds the new module medassist/tools/agent_tools.py (the
   structured @tool(args_schema=...) wrappers + agent_tools()) and re-points default_tools() in
   medassist/agent/medassist.py to return agent_tools.agent_tools(). No tool is added or removed; no
   router; only the selection contract is sharpened. Build the concept notebook (before = bare # None
   teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan, with
   both diagram placeholders (selection-by-description, descriptions-before-after).

## Self-verify before reporting done
- before/app == Video 3 after/app byte-for-byte; after/app imports + smoke-runs.
- after/app produces the app_artifact_out by exact name: the new medassist.tools.agent_tools module
  with the structured wrappers retrieve / remote_retrieve / retrieve_local / web_search / calculator /
  now / bmi and agent_tools(), and default_tools() re-pointed to return agent_tools.agent_tools().
- Beat 4 references the app_artifact_in by exact name: the wrappers call the inherited graph.retrieve /
  graph.retrieve_local / graph.web_search, medassist.remote_retrieve, and utilities.calculator / now /
  bmi; the re-pointed default_tools() is the SAME function Video 3 created.
- args_schema-vs-docstring nuance present (create_react_agent can drop docstring-only ARGUMENT
  descriptions, so they live on an explicit args_schema; langchain-ai issue #31070).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_4 plans/module4/video_4 && git commit.
