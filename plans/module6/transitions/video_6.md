# Transition - Module 6 Video 6: Deciding When to Delegate to the Researcher

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v6
- slug: when-to-delegate
- title: Deciding When to Delegate to the Researcher
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_6.md

## Continuity (app artifacts)
- app_artifact_in:  [build_chatbot, delegate_to_researcher, answer, research, ResearchRequest, ResearchBrief, guarded_research]
  (carried forward from Video 5 after/app: the conversational chatbot build_chatbot(), its
  delegate_to_researcher() body and answer() path, the standalone researcher research(), the
  ResearchRequest / ResearchBrief contract types, and the guarded_research() wrapper)
- app_artifact_out: [should_delegate, _is_trivial, _TRIVIAL_CUES, _DEEP_CUES, _LONG_QUESTION_WORDS]
  (NEW medassist/agents/delegate_policy.py exposing should_delegate(question, context) plus its
  _is_trivial helper and the _TRIVIAL_CUES / _DEEP_CUES / _LONG_QUESTION_WORDS module constants;
  no model call. PLUS the gate added to medassist/agents/medassist.py answer(): answer() now calls
  should_delegate(question, context) FIRST and only delegates when it returns True. answer itself is
  carried IN and is changed in place, not produced as a new symbol.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_6/before/
- module_6/video_6/after/
- plans/module6/video_6/diagrams/

## What to do
1. Read plans/module6/video_6.md fully.
2. Run /build-video 6 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 5 after/app byte-for-byte (the two-agent chatbot + researcher, NO trigger yet).
   after/app adds medassist/agents/delegate_policy.py (should_delegate, _is_trivial, _TRIVIAL_CUES,
   _DEEP_CUES, _LONG_QUESTION_WORDS) and gates medassist/agents/medassist.py answer() on
   should_delegate before invoking delegate_to_researcher. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck
   exactly per the plan (two concept groups: the trigger, then the gated answer path).

## Self-verify before reporting done
- before/app == Video 5 after/app byte-for-byte (no trigger, no delegate_policy.py in before/app).
- after/app imports and smoke-runs: python -c "import medassist" succeeds with no side effects;
  agents/delegate_policy.py exposes should_delegate / _is_trivial / _TRIVIAL_CUES / _DEEP_CUES /
  _LONG_QUESTION_WORDS by exact name; agents/medassist.py answer() gates on should_delegate.
- Beat 4 references the app_artifact_in symbols by exact name (answer, delegate_to_researcher,
  build_chatbot) and the inherited delegation._is_trivial style.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- No dataset this video; the shared corpus is referenced from assets/ only when the researcher runs.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_6 plans/module6/video_6 && git commit.
