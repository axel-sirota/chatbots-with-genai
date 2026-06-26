# Transition - Module 5 Video 10: When to Delegate and to Which Specialist

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v10
- slug: delegation-policy
- title: When to Delegate and to Which Specialist
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_10.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, run_medassist, specialist_tools, summarize, classify, route_source, LABELS, chat, run_eval, get_settings, respond]
  (the Video 9 symbols, unchanged: the integrated agent entry point build_medassist / run_medassist,
  the specialist_tools helper returning the summarize / classify @tool functions, the Module 4
  route_source source router, the classifier LABELS set, the LiteLLM chat client, the DeepEval
  run_eval harness, get_settings, and app.respond)
- app_artifact_out: [delegation_policy, DelegationPlan, _is_trivial, _context_length, _SUMMARIZE_MIN_CHARS, _INLINE_CUES]
  (the NEW module medassist/agent/delegation.py: the public delegation_policy(question, context=None,
  classifier=None) -> DelegationPlan, the DelegationPlan dataclass, the _is_trivial and
  _context_length helpers, and the _SUMMARIZE_MIN_CHARS / _INLINE_CUES module constants)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_10/before/
- module_5/video_10/after/
- plans/module5/video_10/diagrams/

## What to do
1. Read plans/module5/video_10.md fully.
2. Run /build-video 10 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte the Video 9 after/app; after/app adds the new module
   medassist/agent/delegation.py exposing delegation_policy and DelegationPlan (plus the _is_trivial /
   _context_length helpers and the _SUMMARIZE_MIN_CHARS / _INLINE_CUES constants). Do NOT touch
   specialist_tools, build_medassist, run_medassist, or app.respond - the tools are already wired;
   this video only adds the decision in front of them. delegation_policy calls
   routing.route_source(question, classifier=classifier) by EXACT name. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan.

## Self-verify before reporting done
- before/app == Video 9 after/app byte-for-byte (the continuity gate; app_artifact_in of v10 equals
  app_artifact_out of v9).
- after/app imports + smoke-runs; the new delegation_policy and DelegationPlan exist by exact name in
  medassist/agent/delegation.py.
- Beat 4 references the prior artifact by EXACT name: delegation_policy calls
  routing.route_source(question, classifier=classifier), and its DelegationPlan flags (use_classify,
  use_summarize) gate the inherited Video 9 summarize / classify tools.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (this video loads no dataset; inline
  strings only, no adapter load in teaching cells).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_10 plans/module5/video_10 && git commit.
