# Transition - Module 4 Video 11: A Cost and Latency Budget for the Whole Agent

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v11
- slug: cost-latency-budget
- title: A Cost and Latency Budget for the Whole Agent
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_11.md

## Continuity (app artifacts)
- app_artifact_in:  [run_medassist, request_trace, Span.children, _STACK, get_trace_tree]
  (video 10's integrated agent: `run_medassist` runs the whole turn inside `request_trace`, with the
  nested `observability/trace.py` tracer - `Span.children`, the `_STACK` of open spans, `request_trace`
  opening the one root, `get_trace_tree` returning it - each span timed with `time.perf_counter()`.)
- app_artifact_out: [BudgetConfig, BudgetReport, budget_guard, _cost_from_response, _usage_from_response]
  (the new `agent/budget.py`: `BudgetConfig` caps, `BudgetReport` totals, the `budget_guard` context
  manager with `record_call`/`over_budget`/`cap`/`report`, and the module-level `_cost_from_response`
  / `_usage_from_response` readers. Cost + tokens are READ from LiteLLM; latency is hand-rolled with
  `time.perf_counter()`. Also produced: `tests/unit/test_budget.py`.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_11/before/
- module_4/video_11/after/
- plans/module4/video_11/diagrams/

## What to do
1. Read plans/module4/video_11.md fully.
2. Run /build-video 11 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte video 10's after/app (the integrated agent whose `run_medassist` opens
   one end-to-end trace tree via `request_trace`, no budget yet). after/app adds the new module
   `medassist/agent/budget.py` (`BudgetConfig`, `BudgetReport`, `budget_guard` with
   `record_call`/`over_budget`/`cap`/`report`, `_cost_from_response`, `_usage_from_response`) plus
   `tests/unit/test_budget.py`, and stays a FULL runnable copy of the whole package. Build the concept
   notebook (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck
   exactly per the plan.

## Self-verify before reporting done
- before/app == video 10 after/app, byte-for-byte (the integrated agent + one end-to-end trace tree,
  each span timed with `perf_counter`, NO `agent/budget.py` yet).
- after/app runs: `python -c "import medassist"` succeeds with no side effects; the new
  `agent/budget.py` imports and `tests/unit/test_budget.py` is green (LiteLLM mocked, no live call).
- Beat 4 of each concept references app_artifact_in by exact name: `agent/medassist.py` `run_medassist`,
  the `observability/trace.py` `perf_counter` latency / the video-10 trace tree (`request_trace`,
  `get_trace_tree`), and the LiteLLM `response_cost` / `usage` / `completion_cost` the budget reads.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install, imports,
  key, mock-LiteLLM-response helper) and the felt-pain / read-the-report demos are runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_11 plans/module4/video_11 && git commit.
