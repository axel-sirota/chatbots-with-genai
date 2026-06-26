# Transition - Module 2 Video 6: What If I Want Sonnet Instead, Enter LiteLLM

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v6
- slug: litellm-provider-swap
- title: What If I Want Sonnet Instead, Enter LiteLLM
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_6.md

## Continuity (app artifacts)
- app_artifact_in:  [run_loop, web_search, file_search, _run_tool, tool_spec, build_agent, run_agent, DEFAULT_TOOLS, _model_string]
  (== Video 5 app_artifact_out, byte-for-byte: the hand-loop symbols plus the LangGraph react agent.
  At this point medassist.llm.client.chat still calls OpenAI DIRECTLY, and config.DEFAULT_MODEL_ID is
  the bare "gpt-4o-mini" form. The carried set keeps the prior-video spelling exactly so the chain
  app_artifact_in[6] == app_artifact_out[5] holds.)
- app_artifact_out: [run_loop, web_search, file_search, _run_tool, tool_spec, build_agent, run_agent, DEFAULT_TOOLS, _model_string, chat, DEFAULT_MODEL_ID]
  (same carried set, with chat() now UPGRADED to route through litellm.completion using the model id
  from config (so chat is re-exposed as the LiteLLM call layer), and DEFAULT_MODEL_ID added as the
  LiteLLM provider-prefixed string "openai/gpt-4o-mini". The chat(messages) -> str contract is identical
  to Module 1, so the loop, the graph, and the tools keep working untouched. agent/graph.py
  _model_string() already normalizes the prefixed string for init_chat_model, so the LangGraph path is
  unchanged.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_6/before/
- module_2/video_6/after/
- plans/module2/video_6/diagrams/

## What to do
1. Read plans/module2/video_6.md fully.
2. Run /build-video 6 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 5 after/app byte-for-byte (the LangGraph agent with the OpenAI-direct chat()
   and DEFAULT_MODEL_ID == "gpt-4o-mini"). after/app rewrites medassist/llm/client.py chat() to route
   through litellm.completion reading the model id from config (same signature, same return type), and
   flips config.py DEFAULT_MODEL_ID to "openai/gpt-4o-mini" (still overridable via MEDASSIST_MODEL_ID).
   The graph is untouched: _model_string() already normalizes the slash form to the colon form for
   init_chat_model. Build the concept notebook (before = bare # None teaching cells, after = filled +
   runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 5 after/app byte-for-byte (the carried app_artifact_in, no edits on the before side).
- after/app imports + smoke-runs: chat() calls litellm.completion; the agent (build_agent, run_agent)
  and tools keep working through the unchanged chat() contract; DEFAULT_MODEL_ID == "openai/gpt-4o-mini".
- Beat-4 app-build cells reference the app_artifact_in by EXACT name (medassist.llm.client.chat,
  medassist.agent.graph.run_agent, config.get_settings().model_id, _model_string).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, keys via getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (no dataset this video; corpus unchanged).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_6 plans/module2/video_6 && git commit.
