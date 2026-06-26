# Transition - Module 4 Video 7: Routing Retrieval: Local, Remote, or Web

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v7
- slug: routing-retrieval
- title: Routing Retrieval: Local, Remote, or Web
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_7.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, run_medassist, grounding_policy, retrieve_local, public_retrieve, web_search, trace, request_trace]
  (carried in from Video 6 after/app: the one integrated agent entry point build_medassist /
  run_medassist, the Video 6 grounding policy grounding_policy with its {source,text,score} passage
  shape, the three inherited retrieval functions retrieve_local (private uploads) / public_retrieve
  (public corpus) / web_search (serper current info), and the tracing hooks trace / request_trace.)
- app_artifact_out: [route_source, dispatch_retrieval, VALID_SOURCES, _heuristic_route, _LOCAL_CUES, _WEB_CUES]
  (the NEW agent/routing.py module: VALID_SOURCES = ("local","remote","web"); the _LOCAL_CUES and
  _WEB_CUES wording lists; _heuristic_route(question); route_source(question, classifier=None) with
  the optional Module 5 classifier slot; dispatch_retrieval(question, classifier=None) that runs the
  routed source and normalizes web hits to the {source,text,score} shape. Plus the wiring of
  route_source into run_medassist's routing trace span, with the chosen source recorded on the
  model_call span. The module keeps the test-patchable import handles local_upload_mod / retrieve_mod
  / web_search_mod.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_7/before/
- module_4/video_7/after/
- plans/module4/video_7/diagrams/

## What to do
1. Read plans/module4/video_7.md fully.
2. Run /build-video 7 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app equals Video 6 after/app byte-for-byte. after/app adds medassist/agent/routing.py
   (route_source, dispatch_retrieval, VALID_SOURCES, _heuristic_route, _LOCAL_CUES, _WEB_CUES) and
   wires route_source into run_medassist's routing span (source recorded on model_call), reusing the
   inherited retrieve_local / public_retrieve / web_search by exact name. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck
   exactly per the plan.

## Self-verify before reporting done
- before/app == Video 6 after/app byte-for-byte (the chain carries forward, it is not re-sliced).
- after/app imports + smoke-runs: python -c "import medassist" succeeds with no network and no launch.
- after/app produces the app_artifact_out symbols by exact name (route_source, dispatch_retrieval,
  VALID_SOURCES, _heuristic_route, _LOCAL_CUES, _WEB_CUES in medassist/agent/routing.py).
- Beat 4 of each concept references app_artifact_in by exact name (retrieve_local, public_retrieve,
  web_search, the run_medassist routing / model_call trace spans, the grounding policy's
  {source,text,score} passage shape).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key load) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (public corpus from
  assets/medical_textbooks/; private uploads indexed in-process; web from serper at run time).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_7 plans/module4/video_7 && git commit.
