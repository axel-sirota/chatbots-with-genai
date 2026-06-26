# Transition - Module 4 Video 10: One End to End Trace, Observability

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v10
- slug: end-to-end-trace
- title: One End to End Trace, Observability
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_10.md

## Continuity (app artifacts)
- app_artifact_in:  [check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist, run_medassist, safe_to_remember, safe_remember, trace, _TRACES, reset_traces, get_traces]
  (the video 9 guardrailed agent: run_medassist already wraps policy.check_input before and
  policy.check_output after on every path; plus the Module 2 FLAT-list tracer in
  observability/trace.py: the trace class, the flat _TRACES list, reset_traces, get_traces. The Span
  here has NO children field; there is no _STACK, no _ROOTS, no request_trace, no get_trace_tree.)
- app_artifact_out: [check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist, run_medassist, safe_to_remember, safe_remember, trace, _TRACES, reset_traces, get_traces, Span, _ROOTS, _STACK, request_trace, get_trace_tree]
  (the SAME observability/trace.py extended into a trace TREE: Span gains a children list
  (field(default_factory=list)); two module lists _ROOTS (the trace trees) and _STACK (the open
  spans) are added and reset_traces clears them too; trace.__enter__ nests under _STACK[-1].children
  else appends to _ROOTS then pushes; trace.__exit__ sets latency_s, appends to _TRACES, pops _STACK
  (always), returns False; get_trace_tree() returns _ROOTS; request_trace("request", **info) opens
  the one root span. AND run_medassist is rewritten so the EXISTING guardrailed body runs inside one
  request_trace, with named child spans guardrail_input, routing, model_call, guardrail_output,
  starting with reset_traces(). Same refusal/return behavior. PLUS the unit test
  tests/unit/test_end_to_end_trace.py.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_10/before/
- module_4/video_10/after/
- plans/module4/video_10/diagrams/

## What to do
1. Read plans/module4/video_10.md fully.
2. Run /build-video 10 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte equal to video 9's after/app (the integrated, guardrailed agent whose
   observability/trace.py is still the Module 2 flat-list tracer). after/app extends the SAME
   observability/trace.py into a trace tree (Span.children, _ROOTS, _STACK, request_trace,
   get_trace_tree, reset_traces clearing all three lists) and rewrites run_medassist to run its
   existing guardrailed body inside one request_trace with nested guardrail_input / routing /
   model_call / guardrail_output spans, and adds tests/unit/test_end_to_end_trace.py. This video does
   NOT touch the guardrails; it upgrades the tracer and wraps the existing run_medassist. Build the
   concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior video 9 after/app, byte-for-byte.
- after/app imports + smoke-runs; after/app exposes the app_artifact_out symbols by exact name
  (Span with children, _ROOTS, _STACK, request_trace, get_trace_tree, the rewritten run_medassist).
- Beat 4 (app-build) cells reference the app_artifact_in by exact name (run_medassist, trace, Span,
  _TRACES, reset_traces, get_traces, policy.check_input, policy.check_output, routing.route_source,
  build_medassist).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, client, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_10 plans/module4/video_10 && git commit.
