# Plan: Build Module 1 (MedAssist) - one agent per video

Date: 2026-06-21
Target: /Users/axelsirota/repos/chatbots-with-genai/module_1/
Scope: MODULE 1 ONLY. No other module touched. Source design: new_version/plans/MedAssist_Module_1.md
Authoritative model: CLAUDE.md (module -> video, before/after x app/notebooks/slides).

## Decisions (locked by Axel this session)
- Mapping: MERGE automation into V2 (source V2+V3 -> one video_2). Module 1 = 6 videos + epilogue.
- Agent model: one agent per video, FILL THE EXISTING SCAFFOLD IN PLACE. Each agent touches ONLY
  its own module_1/video_K/ folder (folders are disjoint -> no conflicts, safe in parallel).
- App chain: FULLY PARALLEL, reconcile after. Agents build independently; the master reconciles
  `before/app == prior after/app` equality at the end.

## The 6 videos + epilogue (exact scaffold shape on disk)
| Video    | Content                              | before/                | after/          |
|----------|--------------------------------------|------------------------|-----------------|
| video_1  | Finished-product demo (tour)         | slides                 | (none)          |
| video_2  | First OpenAI API call + automation   | app, notebooks, slides | app, notebooks  |
| video_3  | Gradio chat UI                       | app, notebooks         | app, notebooks  |
| video_4  | Simple memory (messages list + sys)  | app                    | app             |
| video_5  | Web search tool (serper.dev)         | app, notebooks, slides | app, notebooks  |
| video_6  | File search over medical files       | app, notebooks, slides | app, notebooks  |
| epilogue | Same calls on Bedrock                | app, notebooks, slides | app, notebooks  |

Agents fill ONLY the sub-folders that already exist for their video. Do NOT create new sub-folders
(e.g. do not add slides to video_3, do not add an after/ to video_1).

## The app spine (MedAssist, Module 1 end state)
A small Gradio chat app calling OpenAI, with conversation memory, a serper.dev web-search function,
and a keyword file-search function over medical files. By end of video_6 the app has both functions
as plain Python (NOT yet agent tools - that is Module 2). Stack: python, openai, gradio, requests,
python-dotenv. Key via getpass/env (.env). Model id: leave as a CORE_TECH manifest value / env var,
default to a current OpenAI chat model; do not hardcode a brittle id.

App state per video (each after/app is a FULL runnable copy):
- v2 after/app: a script that calls OpenAI (single call + a small automation over inputs).
- v3 after/app: + a Gradio chat UI in front of the call.
- v4 after/app: + conversation memory (running messages list) + MedAssist system prompt.
- v5 after/app: + web_search(query) function using serper.dev, runnable by hand from the app.
- v6 after/app: + file_search(query) keyword function over assets medical files, runnable by hand.
- video_1 has no app (demo only). epilogue before/app = v6 after/app, epilogue after/app = same on Bedrock.

## Per-video artifact rules (from CLAUDE.md)
- before/app = the prior video's after/app, FULL self-contained runnable copy (reconciled by master).
- before/notebooks = concept notebook(s) UNSOLVED: teaching cells bare `# None`; setup cells
  (pip/imports/key load) fully runnable; each `# None` has a markdown lead-in + an HTML-comment
  narration cue `<!-- on camera: ... -->`. Diagram-first: a `<!-- DIAGRAM: ... -->` per concept.
- after/notebooks = SAME notebook cell-for-cell, every `# None` filled + runnable.
- before/slides = an HTML concept deck (presented, not filled). No after/slides.
- No AI-tells (plain ASCII, no em/en dash, no unicode x, no bare --- separators). Emojis in headers ok.

## Shared assets
Module 1 needs a small folder of medical files for video_6 file search. Put them ONCE at repo-root
`assets/medical_files/` and reference from the app (do NOT copy into each after/app). The master
creates `assets/medical_files/` with a few public sample medical text files BEFORE spawning video_6
(video_6 depends on it). serper.dev needs an API key (env: SERPER_API_KEY).

## Execution
1. Master: create `assets/medical_files/` with a few small public-domain medical text samples.
2. Spawn 6 video agents (one per video) + leave epilogue for a follow-up pass (or 7th agent).
   - FOREGROUND, sequential per Axel's no-parallel-tools rule UNLESS Axel approves a parallel batch.
   - Each agent gets: the CLAUDE.md model, the source video spec, its exact folder + sub-folders,
     the app-state contract (what its after/app must contain), and the no-AI-tells + notebook rules.
   - Each agent touches ONLY module_1/video_K/. It builds before/ and after/ for its video.
3. Master reconcile pass: for K in 2..6, assert before/app(K) == after/app(K-1) byte-for-byte;
   fix any drift (the parallel agents each guessed the prior state). video_1 has no app.
   epilogue/before/app == video_6/after/app.
4. Validate: each after/app runs (at least imports + smoke); notebooks unsolved/solved correct;
   AI-tells clean; before==prior-after equality holds.

## Out of scope (Module 1 only)
- No Module 2+ content. The web-search and file-search are plain FUNCTIONS here, not agent tools.
- Do not stage old_version/ in this pass. Do not build other modules.
