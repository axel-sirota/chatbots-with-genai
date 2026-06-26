# Transition - Module 4 Video 1: From Parts to a System

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v1
- slug: parts-to-system
- title: From Parts to a System
- research plan (read it first, it is the slide-by-slide skeleton): plans/module4/video_1.md

## Continuity (app artifacts)
This is the FIRST video of Module 4 and it writes NO code. The Module 4 app dir began as a
byte-for-byte copy of the finished Module 3 app, so before/app equals the finished Module 3 after/app,
and because this video adds nothing, after/app equals before/app equals the finished Module 3 app.
app_artifact_out is therefore IDENTICAL to app_artifact_in (no delta).

- app_artifact_in:  [build_agent, run_agent, web_search, file_search, calculator, now, bmi, tool_spec, retrieve, remote_retrieve, retrieve_local, SYSTEM_PROMPT, mem0_store, check_input, check_output, trace, chat, respond]
  (the finished Module 3 symbols, copied in: the LangGraph react agent build_agent / run_agent; the
  tools web_search, file_search, calculator, now, bmi and the spec helper tool_spec; the three
  retrieval sources retrieve (local public FAISS), remote_retrieve (Pinecone + Haystack),
  retrieve_local (private uploads); memory mem0_store and the SYSTEM_PROMPT; guardrails check_input /
  check_output; the trace hook; the LiteLLM chat client; and app.py respond driving Gradio.)
- app_artifact_out: [build_agent, run_agent, web_search, file_search, calculator, now, bmi, tool_spec, retrieve, remote_retrieve, retrieve_local, SYSTEM_PROMPT, mem0_store, check_input, check_output, trace, chat, respond]
  (IDENTICAL to app_artifact_in: this is the slides-only concept opener, no app delta.)

The named TARGET the module builds toward, stated on the closing slide so the learner carries the
destination forward, is agent/medassist.py build_medassist(), first written in Video 2. It is NOT an
artifact of this video and is NOT imported by anything here.

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. No before/app, no after/app (no app delta), no before/notebooks, no
  after/notebooks (this is a slides-only concept video), and no after/slides (slides are presented,
  not filled in).

## Files you own (touch ONLY these)
- module_4/video_1/before/
- module_4/video_1/after/
- plans/module4/video_1/diagrams/

## What to do
1. Read plans/module4/video_1.md fully.
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build the before/slides deck exactly per the plan: the ~13-slide Dometrain-themed concept deck
   that frames the integration problem (a pile of working parts is not a working system; integration
   is its own discipline) and maps the whole module to eight problems solved across videos 2 to 12.
4. Build the two diagrams the deck references into plans/module4/video_1/diagrams/:
   scattered_parts_to_one_agent.mmd (the before / after split: disconnected Module 3 parts named by
   real symbol on the left, the same parts wired into build_medassist fed by app.py respond / Gradio
   on the right) and integration_problems_emerge.mmd (the ring of eight integration problems around
   build_medassist, each mapped to its video v3 to v11, with a v12 scorecard banner), then render
   both to PNG for the deck.

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte: there is NO app delta this video; the Module 4 app dir
  equals the finished Module 3 app, and after/app equals before/app. Confirm no app code is written.
- after/app runs: vacuously satisfied here (no app side is built); the inherited Module 3 app is the
  unchanged ground truth.
- Beat 4 / continuity references app_artifact_in by exact name: the deck and diagrams name the
  Module 3 symbols by exact name where referenced (build_agent / run_agent, web_search, file_search,
  calculator / now / bmi, tool_spec, retrieve, remote_retrieve, retrieve_local, SYSTEM_PROMPT,
  mem0_store, check_input / check_output, trace, chat, app.py respond) and name the target
  build_medassist as the destination produced from Video 2 on.
- AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication sign, no bare separators
  in authored prose.
- Notebook rules apply vacuously: there is no before/notebooks and no after/notebooks for this
  slides-only video, so the bare # None rule and before/after notebook parity have nothing to check.
- Exactly two diagrams built and rendered, matching the two `<!-- DIAGRAM: -->` placeholders in the
  deck (Slides 7 and 8).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_1 plans/module4/video_1 && git commit.
