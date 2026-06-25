# Transition - Module 2 Video 5: The Hand Rolled Loop Gets Clunky, Enter LangGraph

You are a build agent building ONE video. Touch ONLY the files you own. Build straight through.

## Identity
- id: m2-v5
- slug: langgraph-react-agent
- title: The Hand Rolled Loop Gets Clunky, Enter LangGraph
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_5.md

## Continuity (app artifacts)
- app_artifact_in:  [run_loop, web_search, file_search, _run_tool, tool_spec]
  (the two-tool hand loop carried in from video 4 after/app, byte-for-byte equal to video 4's
  app_artifact_out: run_loop with TOOLS={web_search, file_search}, _run_tool dispatch, tool_spec, and
  the Module 1 web_search/file_search; chat_with_tools and SYSTEM_PROMPT are also present in the
  carried-in app and the graph reuses SYSTEM_PROMPT by exact name)
- app_artifact_out: [run_loop, web_search, file_search, _run_tool, tool_spec, build_agent, run_agent, DEFAULT_TOOLS, _model_string]
  (the same surface PLUS the new medassist/agent/graph.py: build_agent(tools, prompt) and
  run_agent(user_message) over a LangGraph react agent, DEFAULT_TOOLS=[web_search, file_search] plus
  _model_string deriving the init-chat-model string from config, using SYSTEM_PROMPT by exact name;
  loop.py is RETAINED as the teaching reference, not removed)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_5/before/
- module_2/video_5/after/
- plans/module2/video_5/diagrams/

## What to do
1. Read plans/module2/video_5.md fully.
2. Run /build-video 5 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte equal to video 4 after/app (the two-tool hand loop). after/app adds
   medassist/agent/graph.py exposing build_agent and run_agent over create_react_agent from
   langgraph.prebuilt, with DEFAULT_TOOLS=[web_search, file_search], _model_string deriving the model
   string from config, and the SYSTEM_PROMPT imported from memory.conversation by exact name; loop.py
   stays in place as the teaching reference. Build the concept notebook (before = bare # None teaching
   cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 4 after/app byte-for-byte (the two-tool hand loop is carried, not re-sliced).
- after/app runs: import medassist succeeds with no side effects; graph.py build_agent/run_agent are
  importable by exact name; loop.py still present as the reference.
- Beat 4 references app_artifact_in by exact name: the Module 1 web_search/file_search functions, and
  SYSTEM_PROMPT from memory.conversation (present in the carried-in app), all by exact name.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, model string, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the work for the orchestrator to commit.
- Sequential tool calls only. Never delete outside your owned files; create only.
