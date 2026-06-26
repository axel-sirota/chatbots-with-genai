# Transition - Module 5 Video 11: Did It Help, Measure Specialist vs Generalist

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v11
- slug: measure-specialist-vs-generalist
- title: Did It Help, Measure Specialist vs Generalist
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_11.md

## Continuity (app artifacts)
- app_artifact_in:  [run_eval, EvalCase, EvalReport, generalist_baseline, specialist_tools, build_medassist, delegation_policy, config]
  (== Video 10 after/app. The inherited spine this video reuses by exact name: the Module 3 DeepEval
  harness medassist.rag.eval.run_eval plus its EvalCase row and EvalReport.mean rollup; the video-2
  generalist baseline medassist.specialists.baseline.generalist_baseline; the registered
  summarize/classify specialist tools on medassist.agent.medassist.build_medassist via specialist_tools;
  the video-10 medassist.agent.delegation.delegation_policy; and config.)
- app_artifact_out: [run_eval, EvalCase, EvalReport, generalist_baseline, specialist_tools, build_medassist, delegation_policy, config, compare_specialists, CompareCase, CompareReport, SPECIALIST_CASES]
  (IN carried forward unchanged PLUS this video's four new symbols: medassist.specialists.compare_eval
  .compare_specialists and its CompareCase / CompareReport dataclasses (CompareReport carries
  quality_winner() and cost_winner()), and the fixture tests.eval.specialist_cases.SPECIALIST_CASES.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_11/before/
- module_5/video_11/after/
- plans/module5/video_11/diagrams/

## What to do
1. Read plans/module5/video_11.md fully.
2. Run /build-video 11 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 10 after/app byte-for-byte. after/app adds exactly two files and nothing else:
   the new app module medassist/specialists/compare_eval.py (the CompareCase / CompareReport
   dataclasses, the private _to_eval_cases case builder, and compare_specialists, which imports the
   Module 3 harness as `from medassist.rag import eval as rag_eval` and calls run_eval twice with the
   SAME judge), and the fixture tests/eval/specialist_cases.py exposing SPECIALIST_CASES. Do NOT touch
   rag/eval.py, baseline.py, the agent, the delegation policy, the UI, RAG, routing, memory, guardrails,
   config, or the LiteLLM client. Build the concept notebook (before = bare # None teaching cells,
   after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 10 after/app byte-for-byte (this video adds a sibling measurement module, it does
  not change any inherited code).
- after/app imports and smoke-runs; after/app exposes the app_artifact_out symbols by exact name
  (compare_specialists, CompareCase, CompareReport with quality_winner() / cost_winner(),
  SPECIALIST_CASES), and the comparison runs offline with a stub judge (no live provider call).
- Beat 4 references the app_artifact_in by exact name: compare_eval imports medassist.rag.eval and
  calls run_eval and EvalReport.mean (Module 3), over the specialist-vs-generalist split the module has
  been about (the specialists from videos 4-8 vs baseline.generalist_baseline from video 2).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, stub judge, fixture)
  runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets/fixtures stay tiny and offline; no large corpus copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the work for the orchestrator to commit.
- Sequential tool calls only. Never delete outside your owned files; create only.
