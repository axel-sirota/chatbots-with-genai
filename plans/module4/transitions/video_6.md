# Transition - Module 4 Video 6: A Grounding First, Cited Answer Policy

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v6
- slug: grounding-citation-policy
- title: A Grounding First, Cited Answer Policy
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_6.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, run_medassist, SYSTEM_PROMPT, agent_tools, public_retrieve, web_search]
  (carried from Video 5 after/app: the one integrated agent entry point build_medassist plus
  run_medassist, the structured SYSTEM_PROMPT with its TOOL_POLICY section, agent_tools, and the
  inherited retrieval and web tools public_retrieve and web_search)
- app_artifact_out: [grounding_policy, GroundedAnswer, UNGROUNDED_REFUSAL, _format_passages]
  (the NEW module medassist/agent/policy.py: grounding_policy(question, retrieve_fn, web_fn) over the
  GroundedAnswer dataclass, the UNGROUNDED_REFUSAL constant, and _format_passages for cited text)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_6/before/
- module_4/video_6/after/
- plans/module4/video_6/diagrams/

## What to do
1. Read plans/module4/video_6.md fully.
2. Run /build-video 6 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 5 after/app byte-for-byte; after/app adds the new medassist/agent/policy.py
   realizing grounding_policy, GroundedAnswer, UNGROUNDED_REFUSAL, and _format_passages.
   build_medassist itself is unchanged this video; the policy ships as a standalone, test-driven
   module that makes the grounding rule the SYSTEM_PROMPT TOOL_POLICY only states in words true.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and
   the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 5 after/app byte-for-byte (no edits to inherited files).
- after/app imports and smoke-runs; "import medassist" has no side effects (no network, no launch).
- after/app produces grounding_policy, GroundedAnswer, UNGROUNDED_REFUSAL, _format_passages (the
  app_artifact_out) by exact name, in medassist/agent/policy.py.
- Beat 4 references the app_artifact_in by exact name (public_retrieve, web_search,
  SYSTEM_PROMPT.TOOL_POLICY, and the GroundedAnswer carried from Concept A into Concept B).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, client, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_6 plans/module4/video_6 && git commit.
