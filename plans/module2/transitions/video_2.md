# Transition - Module 2 Video 2: Build the Agent as a Pure Python Loop

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v2
- slug: pure-python-loop
- title: Build the Agent as a Pure Python Loop
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  [chat, web_search, file_search, SYSTEM_PROMPT, new_conversation, add_user, add_assistant, respond]
  (the finished Module 1 app, byte-for-byte. Video 1 was slides-only with NO app delta, so this IN set
  equals Video 1's app_artifact_out exactly, by exact name.)
- app_artifact_out: [chat, web_search, file_search, SYSTEM_PROMPT, new_conversation, add_user, add_assistant, respond, run_loop, DEFAULT_MAX_STEPS]
  (the carried-in Module 1 symbols PLUS this video's delta: the NEW medassist/agent/ package with
  loop.py exposing run_loop(user_message, max_steps=...) and the DEFAULT_MAX_STEPS = 6 cap.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_2/before/
- module_2/video_2/after/
- plans/module2/video_2/diagrams/

## What to do
1. Read plans/module2/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 1's after/app (== the finished Module 1 app, byte-for-byte). after/app adds
   the NEW medassist/agent/ package: medassist/agent/__init__.py and medassist/agent/loop.py with
   DEFAULT_MAX_STEPS = 6 and run_loop(user_message, max_steps=DEFAULT_MAX_STEPS) -> str. The loop
   seeds a fresh conversation with new_conversation(), appends the user turn with add_user(), then
   loops up to max_steps times calling client.chat(messages) (the Module 1 chat function by exact
   name), appends each reply with add_assistant(), and treats a plain text reply as the final answer.
   The for _ in range(max_steps) guarantees termination, returning the last reply at the cap. No tools
   are wired this video (tool_spec, TOOLS dispatch, chat_with_tools all arrive in Video 3); app.py is
   NOT repointed at the agent (the Gradio UI keeps driving the Module 1 chat() so the app still runs
   unchanged). Build the concept notebook (before = bare # None teaching cells, after = filled +
   runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 1 after/app byte-for-byte (the finished Module 1 app, unchanged). Datasets
  referenced from assets/, never copied into the app.
- after/app imports + smoke-runs; importing medassist has no side effects (no network, no launch). It
  produces app_artifact_out by exact name: run_loop and DEFAULT_MAX_STEPS in medassist/agent/loop.py,
  and the medassist/agent/ package. The Gradio app still runs unchanged on the Module 1 chat() path.
- Beat 4 references app_artifact_in by exact name: it builds run_loop on chat (client.chat),
  new_conversation, add_user, add_assistant (the Module 1 functions, not reimplemented).
- AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication sign, no bare separators
  in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, client, getpass)
  runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.

## Rules
- run /build-video 2 in BLANKET-GO mode.
- Do NOT push, do NOT merge, do NOT switch branches. Leave the result for the orchestrator to commit.
- Sequential tool calls only. Never delete outside your owned files; create only.
