# Transition - Module 2 Video 11: See Inside the Agent, Observability

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v11
- slug: observability
- title: See Inside the Agent, Observability
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_11.md

## Continuity (app artifacts)
- app_artifact_in:  [run_agent, build_agent, DEFAULT_TOOLS, web_search, file_search, calculator, now, bmi, SYSTEM_PROMPT, respond, check_input, check_output, Verdict, REFUSAL_MESSAGE, safe_tool, with_retries, DEFAULT_RETRIES, DEFAULT_BASE_DELAY]
  (carried IN from Video 10 after/app, byte-for-byte: the hardened LangGraph react agent. run_agent and
  build_agent in medassist/agent/graph.py over DEFAULT_TOOLS (web_search, file_search, calculator, now,
  bmi) with SYSTEM_PROMPT; the LiteLLM chat layer reached through respond; the guardrails check_input,
  check_output, Verdict, REFUSAL_MESSAGE; and the hardening safe_tool, with_retries, DEFAULT_RETRIES,
  DEFAULT_BASE_DELAY. This equals the Video 10 card app_artifact_out exactly, so the chain holds.)
- app_artifact_out: [run_agent, build_agent, DEFAULT_TOOLS, web_search, file_search, calculator, now, bmi, SYSTEM_PROMPT, respond, check_input, check_output, Verdict, REFUSAL_MESSAGE, safe_tool, with_retries, DEFAULT_RETRIES, DEFAULT_BASE_DELAY, trace, Span, reset_traces, get_traces]
  (the same agent, now instrumented, plus the four NEW symbols this video adds: the medassist.observability
  package exposes trace (a class usable as both a context manager and a decorator), the Span dataclass,
  reset_traces(), and get_traces(). run_agent is unchanged in behavior; it only calls reset_traces() at the
  start of a turn so every model call and tool call leaves a Span.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_11/before/
- module_2/video_11/after/
- plans/module2/video_11/diagrams/

## What to do
1. Read plans/module2/video_11.md fully.
2. Run /build-video 11 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the Video 10 after/app (the hardened agent). after/app adds the new
   medassist/observability/ package (trace.py with trace, Span, reset_traces, get_traces; __init__.py)
   and instruments the existing path: the model call inside chat() and chat_with_tools() in
   medassist/llm/client.py is wrapped in trace("model_call", model=settings.model_id) recording
   tokens/cost, and the tool functions web_search and file_search (plus the utilities calculator, now,
   bmi) registered in medassist/agent/graph.py DEFAULT_TOOLS are decorated with @trace(...); run_agent
   calls reset_traces() at the start of a turn. No agent behavior changes; we only observe it.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan. Fill the three diagram placeholders (agent_black_box,
   span_capture, trace_hooks_in_graph) as Mermaid .mmd files.

## Self-verify before reporting done
- before/app == Video 10 after/app, byte-for-byte (the hardened agent; no agent-behavior change here).
- after/app imports + smoke-runs; run_agent still returns the final answer string, and after a turn
  get_traces() holds one span per model call and per tool call.
- after/app produces the app_artifact_out by exact name: the cumulative set carried in, plus the four
  new symbols trace, Span, reset_traces, get_traces from medassist.observability.
- Beat 4 of each concept references the prior app_artifact_in by exact name (run_agent, build_agent,
  chat, web_search, file_search); Beat 3 cells are isolated demos.
- before notebook teaching cells are bare # None; setup cells (install, imports, LiteLLM client,
  getpass) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- No dataset this video; the medical corpus is referenced only by file_search from assets/, never copied.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_11 plans/module2/video_11 && git commit.
