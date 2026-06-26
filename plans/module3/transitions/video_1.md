# Transition - Module 3 Video 1: Representing Text as Vectors

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v1
- slug: text-as-vectors
- title: Representing Text as Vectors
- research plan (read it first, it is the slide-by-slide skeleton): plans/module3/video_1.md

## Continuity (app artifacts)
This is the FIRST video of Module 3 and it is SLIDES-ONLY with NO APP DELTA. Module 3's app dir began
as a byte-for-byte copy of the finished Module 2 app, so before/app already equals the finished
Module 2 app, and after/app equals before/app (this video writes no code). app_artifact_out is
IDENTICAL to app_artifact_in (no delta). The first Module 3 code arrives in Video 2 (rag/embeddings.py
embed, cosine_sim), not here.

- app_artifact_in:  [build_agent, run_agent, DEFAULT_TOOLS, file_search, build_index, web_search,
  tool_spec, check_input, check_output, SYSTEM_PROMPT, new_conversation, add_user, add_assistant,
  get_settings, respond]   (the finished Module 2 symbols, carried in)
- app_artifact_out: [build_agent, run_agent, DEFAULT_TOOLS, file_search, build_index, web_search,
  tool_spec, check_input, check_output, SYSTEM_PROMPT, new_conversation, add_user, add_assistant,
  get_settings, respond]   (IDENTICAL to app_artifact_in; no app delta)

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. No before/app, no after/app, no before/notebooks, no after/notebooks,
  no after/slides. This is the slides-only concept opener for Module 3.

## Files you own (touch ONLY these)
- module_3/video_1/before/
- module_3/video_1/after/
- plans/module3/video_1/diagrams/

## What to do
1. Read plans/module3/video_1.md fully (the 12-slide concept deck and the three diagrams).
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build the before/slides deck exactly per the plan: one concept (matching words misses meaning;
   turn text into vectors so closeness in space means closeness in meaning), taught with the three
   diagrams indexed in the plan (words_vs_meaning on Slide 6, text_to_vector on Slide 7, and the
   embedding_space_neighbors scatter on Slide 8, which is the primary teaching device).

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte: the Module 3 app dir is a byte-for-byte copy of the
  finished Module 2 app, and this video adds no code, so after/app == before/app == that app. (If the
  build emits app folders at all here, they must be that unchanged Module 2 app; this video declares
  sub_folders = [slides], so normally no app folder is written.)
- after/app runs: the carried-in Module 2 app imports and smoke-runs unchanged (no code was added).
- Beat 4 / app continuity references app_artifact_in by exact name where the deck names the carried-in
  Module 2 symbols it builds on (file_search, build_index, build_agent, DEFAULT_TOOLS - the keyword
  lookup Module 3 replaces with semantic retrieve).
- AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication sign, no bare separators
  in authored prose.
- Notebook parity applies VACUOUSLY: there is no before/notebooks and no after/notebooks (slides-only),
  so the bare # None rule and before/after notebook parity have nothing to check this video.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. The orchestrator commits.
- Sequential tool calls only. Never delete outside your owned files; create only.
