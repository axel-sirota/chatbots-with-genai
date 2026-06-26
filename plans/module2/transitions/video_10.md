# Transition - Module 2 Video 10: Make It Not Break, Errors, Retries, and Limits

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v10
- slug: error-handling
- title: Make It Not Break, Errors, Retries, and Limits
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_10.md

## Continuity (app artifacts)
- app_artifact_in:  [build_agent, run_agent, web_search, file_search, tool_spec, SYSTEM_PROMPT, remember, recall, calculator, now, bmi, respond, check_input, check_output, Verdict, REFUSAL_MESSAGE]
  (the full guarded agent spine carried from video 9 after/app, byte-for-byte: graph.build_agent / graph.run_agent, the tools web_search / file_search, tool_spec, SYSTEM_PROMPT, the mem0 helpers remember / recall, the utilities calculator / now / bmi, the Gradio respond callback, and the guardrails check_input / check_output / Verdict / REFUSAL_MESSAGE. This list equals video 9 app_artifact_out verbatim.)
- app_artifact_out: [build_agent, run_agent, web_search, file_search, tool_spec, SYSTEM_PROMPT, remember, recall, calculator, now, bmi, respond, check_input, check_output, Verdict, REFUSAL_MESSAGE, safe_tool, with_retries, DEFAULT_RETRIES, DEFAULT_BASE_DELAY]
  (everything carried in, PLUS the new medassist/agent/hardening.py exposing safe_tool, with_retries, DEFAULT_RETRIES, DEFAULT_BASE_DELAY; loop._run_tool now dispatches each tool wrapped in safe_tool)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_10/before/
- module_2/video_10/after/
- plans/module2/video_10/diagrams/

## What to do
1. Read plans/module2/video_10.md fully.
2. Run /build-video 10 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 9 after/app carried in byte-for-byte. after/app adds the new module
   medassist/agent/hardening.py (safe_tool, with_retries, DEFAULT_RETRIES, DEFAULT_BASE_DELAY) and
   edits medassist/agent/loop.py so _run_tool dispatches the tool wrapped in safe_tool
   (result = safe_tool(fn)(**kwargs)); the existing max_steps cap (DEFAULT_MAX_STEPS = 6 in
   run_loop) and the LangGraph recursion_limit / GraphRecursionError are surfaced as the iteration
   cap. Build the concept notebook (before = bare # None teaching cells, after = filled + runnable)
   and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 9 after/app, byte-for-byte (no re-slice, no guessing); after/app imports + smoke-runs.
- after/app produces app_artifact_out by exact name: safe_tool, with_retries, DEFAULT_RETRIES,
  DEFAULT_BASE_DELAY are present in medassist/agent/hardening.py, and loop._run_tool wraps the
  dispatched tool in safe_tool.
- Beat 4 cells reference app_artifact_in by exact name: the carried-in spine. The build cells name
  loop._run_tool, run_loop, DEFAULT_MAX_STEPS, build_agent, run_agent, and client.chat_with_tools as
  the prior call sites being hardened, and the video 9 guardrails (check_input, check_output, Verdict)
  as the independent safety layer that stays beside the new reliability layer.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, client, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_10 plans/module2/video_10 && git commit.
