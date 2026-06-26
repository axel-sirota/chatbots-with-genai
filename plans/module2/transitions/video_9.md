# Transition - Module 2 Video 9: Safety Guardrails for a Medical Assistant

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v9
- slug: guardrails
- title: Safety Guardrails for a Medical Assistant
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_9.md

## Continuity (app artifacts)
- app_artifact_in:  [run_loop, TOOLS, _run_tool, tool_spec, chat_with_tools, SYSTEM_PROMPT, web_search, file_search, build_agent, run_agent, DEFAULT_TOOLS, DEFAULT_MODEL_ID, remember, recall, calculator, now, bmi]
  (this is video 8 after/app, carried in by exact name and byte-for-byte: the LangGraph react agent
  build_agent / run_agent with DEFAULT_TOOLS = web_search, file_search, calculator, now, bmi; the
  hand-loop teaching reference run_loop / TOOLS / _run_tool / chat_with_tools; tool_spec; the
  MedAssist SYSTEM_PROMPT persona; the mem0 remember / recall helpers; DEFAULT_MODEL_ID; and
  app.respond calling graph.run_agent DIRECTLY with NO guardrails.)
- app_artifact_out: [run_loop, TOOLS, _run_tool, tool_spec, chat_with_tools, SYSTEM_PROMPT, web_search, file_search, build_agent, run_agent, DEFAULT_TOOLS, DEFAULT_MODEL_ID, remember, recall, calculator, now, bmi, check_input, check_output, Verdict, REFUSAL_MESSAGE]
  (this video adds the guardrails layer medassist/guardrails/policy.py exposing check_input,
  check_output, the Verdict frozen dataclass, and REFUSAL_MESSAGE, and rewires app.respond to wrap
  the SAME graph.run_agent with check_input before it and check_output after it. The agent, tools,
  persona, and memory are untouched, so every carried-in symbol stays in OUT unchanged.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_9/before/
- module_2/video_9/after/
- plans/module2/video_9/diagrams/

## What to do
1. Read plans/module2/video_9.md fully (context, App Delta, the cell-by-cell notebook, the two
   diagram specs input-guardrail-gate.mmd and output-guardrail-gate.mmd, the slides outline).
2. Run /build-video 9 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 8 after/app byte-for-byte (the agent with the five utility tools registered,
   app.respond calling graph.run_agent with no guardrails). after/app adds
   medassist/guardrails/__init__.py (package docstring only) and medassist/guardrails/policy.py
   exposing the Verdict frozen dataclass, REFUSAL_MESSAGE, check_input(text) -> Verdict, and
   check_output(text) -> Verdict; and changes app.respond to call policy.check_input(message) first
   (return the safe message if not allowed), then answer = graph.run_agent(message), then
   policy.check_output(answer) (return the safe message if not allowed, else the answer). The
   gr.ChatInterface object demo and main() stay unchanged. after/app stays a FULL runnable copy of
   the whole package. Add tests/unit/test_guardrails.py per V9.1, V9.2, V9.3. Build the concept
   notebook (before = bare # None teaching cells, after = filled + runnable) and the before/slides
   deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 8 after/app byte-for-byte (the agent with utilities registered, no guardrails package).
- after/app is a FULL runnable copy: it adds guardrails/policy.py + the guarded respond, imports + smoke-runs.
- after/app exposes the app_artifact_out delta by exact name: check_input, check_output, Verdict,
  REFUSAL_MESSAGE in guardrails/policy.py, and the guarded respond in app.py wrapping graph.run_agent.
- Beat 4 references the app_artifact_in by exact name (app.respond and graph.run_agent): check_input
  runs before graph.run_agent, check_output runs after.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install, imports,
  client, getpass) and the felt-pain demo cells (6, 13) are runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets: none this video; nothing copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_9 plans/module2/video_9 && git commit.
