# Transition - Module 3 Video 8: Evaluate RAG with DeepEval

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m3-v8
- slug: deepeval-eval
- title: Evaluate RAG with DeepEval
- research plan (read it first, it is the cell-by-cell skeleton): plans/module3/video_8.md

## Continuity (app artifacts)
- app_artifact_in:  [retrieve, compare_sources, remote_retrieve, retrieve_local]
  (the video-7 after/app state: medassist/rag/retrieve.py retrieve - the function whose answers this
  video scores - plus compare.py compare_sources, remote.py remote_retrieve, local_upload.py
  retrieve_local; the inherited RAG stack is unchanged)
- app_artifact_out: [EvalCase, EvalReport, build_metrics, run_eval, EVAL_CASES]
  (medassist/rag/eval.py exposes EvalCase, EvalReport, build_metrics, run_eval - plus _to_test_case as
  an internal helper; the test layer adds tests/eval/cases.py EVAL_CASES and tests/eval/test_rag_deepeval.py.
  This video only ADDS a scoring module that reads the existing retrieve output; it changes no retriever.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_3/video_8/before/
- module_3/video_8/after/
- plans/module3/video_8/diagrams/

## What to do
1. Read plans/module3/video_8.md fully.
2. Run /build-video 8 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the video-7 after/app (both retrievers + compare + the Gradio upload
   widget present). after/app adds medassist/rag/eval.py (EvalCase, EvalReport, build_metrics,
   _to_test_case, run_eval) and the test layer tests/eval/cases.py (EVAL_CASES) +
   tests/eval/test_rag_deepeval.py, with all prior modules unchanged. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan. The DeepEval judge is stubbed (deterministic stand-in) so the suite stays offline.

## Self-verify before reporting done
- before/app == video 7 after/app byte-for-byte (no retriever changed; only eval.py + tests/eval added).
- after/app is a FULL runnable copy: imports and smoke-runs; medassist.rag.eval exposes the
  app_artifact_out symbols (EvalCase, EvalReport, build_metrics, run_eval) by exact name and EVAL_CASES
  lives in tests/eval/cases.py.
- Beat 4 references the prior app artifact by exact name: rag/retrieve.py retrieve is the function whose
  answers are scored; medassist.rag.eval is the new module built on top of its output.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key load, judge stub)
  runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- The fixture question set is offline and deterministic and the judge is stubbed, so the suite makes no
  live provider call.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_3/video_8 plans/module3/video_8 && git commit.
