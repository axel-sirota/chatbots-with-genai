# Transition - Module 6.5 Video 2: Wire Langfuse for Full Reasoning Traces

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6_5-v2
- slug: wire-langfuse
- title: Wire Langfuse for Full Reasoning Traces
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6_5/video_2.md

## Continuity (app artifacts)
- app_artifact_in:  [answer, should_delegate, delegate_to_researcher, build_chatbot, build_researcher,
  research, ResearchBrief, BudgetReport.cost_usd, trace, request_trace, delegate_span, researcher_span,
  get_trace_tree, chat, respond]
  (the finished Module 6 app, copied in byte-for-byte; this equals Video 1 after/app, since Video 1 had
  no app delta. NOTE on naming: the research plan calls the chatbot entry respond_with_medassist, but the
  BUILT reference app exposes it as answer() in agents/medassist.py. The code is ground truth: the entry
  symbol is answer, and app.py exposes respond. Use those names.)
- app_artifact_out: [answer, should_delegate, delegate_to_researcher, build_chatbot, build_researcher,
  research, ResearchBrief, BudgetReport.cost_usd, trace, request_trace, delegate_span, researcher_span,
  get_trace_tree, chat, respond, audit_handler, audit_client, audit_metadata, audit_context, observe, audit]
  (the same inherited set PLUS the new observability/langfuse_audit.py module exposing audit_handler,
  audit_client, audit_metadata, audit_context, and observe/audit; plus the audit wiring inside
  agents/medassist.py (the direct chatbot branch of answer) and agents/researcher.py (the researcher
  branch in research, with the sources + cost metadata write via audit_client().update_current_span).)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides
  (slides are presented on camera, not filled in).

## Files you own (touch ONLY these)
- module_6_5/video_2/before/
- module_6_5/video_2/after/
- plans/module6_5/video_2/diagrams/

## What to do
1. Read plans/module6_5/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is the finished Module 6 app the plan describes (== Video 1 after/app, byte-for-byte).
   after/app adds medassist/observability/langfuse_audit.py and the audit wiring across both agents
   (the direct branch of agents/medassist.py answer, and agents/researcher.py research). Build the
   concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior after/app (== finished Module 6) byte-for-byte; nothing in before/app changed.
- after/app imports and smoke-runs; it exposes the app_artifact_out symbols by exact name
  (audit_handler, audit_client, audit_metadata, audit_context, observe, audit), and constructing the
  client/handler makes no live Langfuse call.
- Beat-4 app-build cells reference app_artifact_in by exact name (answer, should_delegate,
  delegate_to_researcher, build_chatbot, build_researcher, research, ResearchBrief.citations.source,
  BudgetReport.cost_usd, trace.researcher_span). Do NOT use the name respond_with_medassist; the built
  code uses answer.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass keys) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6_5/video_2 plans/module6_5/video_2 && git commit.
