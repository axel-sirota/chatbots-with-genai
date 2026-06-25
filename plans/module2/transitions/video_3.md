# Transition - Module 2 Video 3: Give the Agent Hands, the Web Search Tool

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v3
- slug: web-search-tool
- title: Give the Agent Hands, the Web Search Tool
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_3.md

## Continuity (app artifacts)
- app_artifact_in:  [medassist.agent.loop.run_loop, medassist.agent.loop.DEFAULT_MAX_STEPS, medassist.tools.web_search.web_search, medassist.llm.client.chat, medassist.memory.conversation.new_conversation, medassist.memory.conversation.add_user, medassist.memory.conversation.add_assistant, medassist.memory.conversation.SYSTEM_PROMPT]
  (== Video 2 app_artifact_out plus the carried Module 1 web_search, client.chat, and conversation helpers the loop is built on; before/app exposes exactly these by exact name)
- app_artifact_out: [medassist.tools.schemas.tool_spec, medassist.llm.client.chat_with_tools, medassist.agent.loop.TOOLS, medassist.agent.loop.run_loop]
  (NEW tools/schemas.py tool_spec; UPGRADED llm/client.py chat_with_tools; agent/loop.py now exposes a TOOLS registry with web_search registered and a tool-dispatching run_loop. file_search joins TOOLS only in Video 4, not here.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_3/before/
- module_2/video_3/after/
- plans/module2/video_3/diagrams/

## What to do
1. Read plans/module2/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 2 after/app byte-for-byte (the bare run_loop with no tools). after/app adds
   the new tools/schemas.py tool_spec, upgrades llm/client.py with chat_with_tools, and upgrades
   agent/loop.py with the TOOLS registry (web_search registered), _tool_specs, _run_tool, and the
   tool-dispatching run_loop. app.py is NOT repointed at the agent this video. Build the concept
   notebook (before = bare # None teaching cells, after = filled + runnable) and the before/slides
   deck exactly per the plan. The notebook teaches tool-calling on the raw openai SDK; do NOT
   introduce litellm in the notebook (litellm arrives Video 6).

## Self-verify before reporting done
- before/app == Video 2 after/app byte-for-byte; before/app exposes app_artifact_in by exact name.
- after/app imports + smoke-runs; it exposes app_artifact_out by exact name (tool_spec,
  chat_with_tools, TOOLS with web_search registered, the tool-dispatching run_loop).
- Beat 4 (Section 4, the app build) references app_artifact_in by exact name: run_loop,
  DEFAULT_MAX_STEPS, web_search, client, conversation.new_conversation/add_user/add_assistant.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install openai 2.43.0 + httpx,
  imports, OpenAI client, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Two diagram placeholders present (tool-schema-anatomy, tool-call-loop), rendered from
  plans/module2/video_3/diagrams/.
- Datasets referenced from assets/, never copied into the app (this video touches no corpus).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_3 plans/module2/video_3 && git commit.
