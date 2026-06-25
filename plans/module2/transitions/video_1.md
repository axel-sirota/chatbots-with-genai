# Transition - Module 2 Video 1: What Makes Something an Agent

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v1
- slug: what-makes-an-agent
- title: What Makes Something an Agent
- research plan (read it first, it is the slide-by-slide skeleton): plans/module2/video_1.md

## Continuity (app artifacts)
- app_artifact_in:  [chat, web_search, file_search, SYSTEM_PROMPT, new_conversation, add_user, add_assistant, respond]
  (the finished Module 1 app, copied into Module 2 byte-for-byte: chat() the OpenAI call layer,
  web_search and file_search the two direct-call helpers, SYSTEM_PROMPT plus the messages-list memory
  helpers new_conversation / add_user / add_assistant, and app.py respond driving the Gradio window.
  All eight verified present in reference_app/module2/medassist/.)
- app_artifact_out: [chat, web_search, file_search, SYSTEM_PROMPT, new_conversation, add_user, add_assistant, respond]
  (IDENTICAL to app_artifact_in: this is a slides-only concept video with NO app delta. The Module 2
  code artifact chain begins in Video 2 with agent/loop.py run_loop.)

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides only. No after/slides (slides are presented, not filled in). No before/app or
  after/app delta to author, no before/notebooks, no after/notebooks. This is the slides-only concept
  opener for the module.

## Files you own (touch ONLY these)
- module_2/video_1/before/
- module_2/video_1/after/
- plans/module2/video_1/diagrams/

## What to do
1. Read plans/module2/video_1.md fully (the ~11-slide concept deck, slide by slide).
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation plus the AI-tells scan at every batch boundary.
3. Build the before/slides deck exactly per the plan (the chatbot-vs-agent concept opener). Build the
   one diagram chatbot_vs_agent_loop.mmd at plans/module2/video_1/diagrams/ and render it to PNG for
   Slide 6. There is no app code to write and no notebook this video: after/app equals before/app
   equals the finished Module 1 app, carried in unchanged.

## Self-verify before reporting done
- before/app == prior after/app: the Module 2 app dir is a byte-for-byte copy of the finished Module 1
  app; this video changes nothing, so after/app == before/app byte-for-byte (no delta authored).
- after/app runs: importing the carried-in medassist package succeeds with no side effects; the
  app_artifact_in symbols (chat, web_search, file_search, SYSTEM_PROMPT, new_conversation, add_user,
  add_assistant, respond) are present by exact name.
- Beat 4 / module-continuity references app_artifact_in by exact name: the deck names the Module 1
  symbols (web_search, file_search called directly today) and frames Module 2 as the model deciding to
  call them itself inside a loop.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  authored prose.
- Notebook rules apply vacuously: there is no before/notebooks and no after/notebooks this video, so
  the bare # None rule and before/after parity have nothing to check; the concept arc is carried by
  the deck. Do not invent a notebook.
- Exactly one diagram (chatbot_vs_agent_loop.mmd) with one matching placeholder on Slide 6.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_1 plans/module2/video_1 and git commit.
