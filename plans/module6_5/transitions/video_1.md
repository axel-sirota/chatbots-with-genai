# Transition - Module 6.5 Video 1: Why Auditability, Not Just Debugging

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6_5-v1
- slug: why-auditability
- title: Why Auditability, Not Just Debugging
- research plan (read it first, it is the slide-by-slide skeleton): plans/module6_5/video_1.md

## Continuity (app artifacts)
This is the FIRST video of Module 6.5 and a slides-only concept opener with NO APP DELTA. Module 6.5's
app dir began as a byte-for-byte copy of the finished Module 6 app, so app_artifact_in is the inherited
finished Module 6 spine, and app_artifact_out is IDENTICAL (this video writes no code).

- app_artifact_in:  [build_chatbot, answer, delegate_to_researcher, delegate_to_researcher_tool, delegate_to_researcher_spec, build_researcher, research, build_medassist, respond, trace, request_trace, delegate_span, researcher_span, get_trace_tree, get_traces, reset_traces, Span]
  (the finished Module 6 symbols, copied in: the chatbot agents/medassist.py build_chatbot/answer and
  its delegate_to_researcher handoff, the researcher agents/researcher.py build_researcher/research,
  the integrated agent/medassist.py build_medassist entry point, app.py respond driving Gradio, and the
  lightweight observability/trace.py debugger trace/request_trace/delegate_span/researcher_span/
  get_trace_tree/get_traces/reset_traces/Span)
- app_artifact_out: [build_chatbot, answer, delegate_to_researcher, delegate_to_researcher_tool, delegate_to_researcher_spec, build_researcher, research, build_medassist, respond, trace, request_trace, delegate_span, researcher_span, get_trace_tree, get_traces, reset_traces, Span]
  (IDENTICAL to app_artifact_in; no delta. This is the concept slide. The named TARGET the module builds
  toward, stated on the closing deck so the learner carries the destination forward, is
  observability/langfuse_audit.py audit_handler() / audit_context(), first written in Video 2.)

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. There is no app delta, so do NOT build before/app or after/app; there is no
  concept notebook, so do NOT build before/notebooks or after/notebooks; there is no after/slides
  (slides are presented, not filled in). The deck is the ~13-slide concept opener in the research plan,
  taught with the two diagrams debug_trace_vs_audit_trail and audit_alongside_debugger.

## Files you own (touch ONLY these)
- module_6_5/video_1/before/
- module_6_5/video_1/after/
- plans/module6_5/video_1/diagrams/

## What to do
1. Read plans/module6_5/video_1.md fully.
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. This is slides-only with NO APP DELTA: build before/slides (the ~13-slide deck per the plan) and the
   two diagrams under plans/module6_5/video_1/diagrams/ (debug_trace_vs_audit_trail.mmd and
   audit_alongside_debugger.mmd). Build NO app code and NO notebook; after/app equals before/app equals
   the finished Module 6 app, untouched.

## Self-verify before reporting done
- before/app == prior after/app byte-for-byte: since there is no app delta, after/app == before/app ==
  the finished Module 6 app, unchanged (no app folder is created or modified for this video).
- after/app runs: the inherited finished Module 6 app still imports and smoke-runs (it is unchanged).
- Beat-4 app-continuity: the 4-beat concept arc, the bare # None rule, and Beat 4 app-continuity apply
  vacuously here (no notebook). The deck instead references app_artifact_in by exact name where it cites
  the inherited spine: build_chatbot / answer, delegate_to_researcher, build_researcher / research,
  build_medassist, app.py respond, and the tracer trace / request_trace / delegate_span /
  researcher_span / get_trace_tree / reset_traces; and names the Video 2 target langfuse_audit.py
  audit_handler() / audit_context().
- before notebook bare # None, after notebook filled + parity: N/A this video (no notebook; sub_folders
  is [slides] only).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  authored slide prose.
- Exactly two diagrams built (debug_trace_vs_audit_trail.mmd, audit_alongside_debugger.mmd), one per
  the two DIAGRAM placeholders on Slides 7 and 8.
- Datasets referenced from assets/, never copied into the app (the medical corpus is named only as the
  source of the audit trail's "sources used"; nothing is loaded this video).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6_5/video_1 plans/module6_5/video_1 && git commit.
