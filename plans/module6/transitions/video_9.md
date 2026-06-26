# Transition - Module 6 Video 9: Observability Across Two Agents

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v9
- slug: observability-two-agents
- title: Observability Across Two Agents
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_9.md

## Continuity (app artifacts)
- app_artifact_in:  [Span, trace, request_trace, get_trace_tree, reset_traces, get_traces, _STACK, _ROOTS, delegate_to_researcher, research, guarded_research]
  (carried in from video 8 after/app: the Module 4 nested tracer in observability/trace.py plus the
  two-agent call sites - the chatbot's delegate_to_researcher, the researcher's research, and the v8
  guarded_research wrapper - with NO cross-agent span helpers and the delegate / research paths NOT
  yet trace-wrapped)
- app_artifact_out: [Span, trace, request_trace, get_trace_tree, reset_traces, get_traces, _STACK, _ROOTS, delegate_to_researcher, research, guarded_research, delegate_span, researcher_span, find_span]
  (observability/trace.py gains delegate_span(question), researcher_span(name), find_span(root, name);
  agents/medassist.py delegate_to_researcher now wraps guarded_research in
  `with trace.delegate_span(question=question):`; agents/researcher.py research now wraps agent.invoke
  in `with trace.researcher_span("run", question=request.question[:80]):`; plus
  tests/unit/test_two_agent_trace.py)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_9/before/
- module_6/video_9/after/
- plans/module6/video_9/diagrams/

## What to do
1. Read plans/module6/video_9.md fully.
2. Run /build-video 9 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte video 8 after/app (the two agents + typed handoff + researcher_guard
   + Module 4 nested observability/trace.py, with NO delegate_span / researcher_span / find_span and
   the delegate / research paths NOT yet trace-wrapped). after/app adds the three trace helpers, wraps
   the two real call sites, and adds tests/unit/test_two_agent_trace.py. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan.

## Self-verify before reporting done
- before/app == video 8 after/app, byte-for-byte.
- after/app runs: `python -c "import medassist"` succeeds (no network, no launch).
- Beat 4 of each concept references app_artifact_in by exact name (observability/trace.py Span, trace,
  _STACK, get_trace_tree; agents/medassist.py delegate_to_researcher, guarded_research; agents/
  researcher.py research, agent.invoke).
- after/app produces app_artifact_out by exact name: delegate_span, researcher_span, find_span exist
  in observability/trace.py; delegate_to_researcher wraps guarded_research in delegate_span; research
  wraps agent.invoke in researcher_span("run"); tests/unit/test_two_agent_trace.py present.
- AI-tells clean: plain ASCII, no em / en dashes, no Unicode multiplication sign, no bare separators
  in prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install, imports,
  key, the nested-tracer recap) and the felt-pain / read-the-tree demos (cells 6, 13, 19) runnable.
- after notebook: every # None filled and runnable; before / after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (this video adds no data).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_9 plans/module6/video_9 && git commit.
