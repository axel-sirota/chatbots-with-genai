# Transition - Module 2 Video 7: Real Memory with mem0

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v7
- slug: mem0-memory
- title: Real Memory with mem0
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_7.md

## Continuity (app artifacts)
- app_artifact_in:  [run_loop, TOOLS, _run_tool, tool_spec, chat_with_tools, SYSTEM_PROMPT, web_search, file_search, build_agent, run_agent, DEFAULT_TOOLS, DEFAULT_MODEL_ID]
  (carried in from Video 6 after/app byte-for-byte: the LiteLLM-backed LangGraph agent build_agent/run_agent,
   the hand-loop run_loop, chat_with_tools routed through litellm.completion, the messages list +
   SYSTEM_PROMPT short-term memory, DEFAULT_MODEL_ID default openai/gpt-4o-mini.)
- app_artifact_out: [run_loop, TOOLS, _run_tool, tool_spec, chat_with_tools, SYSTEM_PROMPT, web_search, file_search, build_agent, run_agent, DEFAULT_TOOLS, DEFAULT_MODEL_ID, remember, recall]
  (the IN set unchanged PLUS the new medassist/memory/mem0_store.py exposing remember(user_id, text) and
   recall(user_id, query) -> list[str], thin wrappers over mem0 add/search, alongside an unchanged messages list.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_7/before/
- module_2/video_7/after/
- plans/module2/video_7/diagrams/

## What to do
1. Read plans/module2/video_7.md fully.
2. Run /build-video 7 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte Video 6 after/app. after/app adds medassist/memory/mem0_store.py with
   remember and recall (lazy Memory.from_config(_MEM0_CONFIG) pinning gpt-4o-mini); the messages list,
   graph, and call layer are unchanged. Build the concept notebook (before = bare # None teaching cells,
   after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 6 after/app, byte-for-byte (the LiteLLM-backed LangGraph agent, no mem0 yet).
- after/app is a FULL runnable copy: imports + smoke-runs, with memory/mem0_store.py added and the
  messages list (conversation.py) unchanged.
- after/app exposes app_artifact_out by exact name: remember and recall are added; the carried-in
  symbols (build_agent, run_agent, run_loop, chat_with_tools, SYSTEM_PROMPT, web_search, file_search,
  TOOLS, _run_tool, tool_spec, DEFAULT_TOOLS, DEFAULT_MODEL_ID) remain present and unchanged.
- Beat-4 cells reference app_artifact_in by exact name: SYSTEM_PROMPT / the messages list kept as
  short-term memory, mem0 added alongside (not a replacement).
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install mem0ai,
  imports, getpass, fake Memory) and the felt-pain/proof demos (cells 6, 13, 19) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- Datasets referenced from assets/, never copied into the app (none new this video).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_7 plans/module2/video_7 && git commit.
