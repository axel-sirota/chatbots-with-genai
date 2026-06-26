# Transition - Module 6 Video 7: Passing Context and Returning a Structured Brief

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v7
- slug: typed-handoff
- title: Passing Context and Returning a Structured Brief
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_7.md

## Continuity (app artifacts)
- app_artifact_in:  [should_delegate, delegate_to_researcher, research, ResearchRequest, ResearchBrief, Citation]
  (carried IN from Video 6: the delegate policy gate should_delegate, the chatbot's delegate_to_researcher,
  the researcher's research, and the video-3 contract types ResearchRequest / ResearchBrief / Citation.)
- app_artifact_out: [delegate_to_researcher, _format_brief]
  (Produced OUT: the ENFORCED typed round-trip inside delegate_to_researcher - build a ResearchRequest,
  model_dump() across the agent boundary, ResearchBrief.model_validate(...) on return, reject a malformed
  brief via pydantic.ValidationError - plus the _format_brief helper that weaves the validated brief
  (summary + a Sources block from brief.citations) into the reply. NO new module is added this video.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_7/before/
- module_6/video_7/after/
- plans/module6/video_7/diagrams/

## What to do
1. Read plans/module6/video_7.md fully.
2. Run /build-video 7 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app equals Video 6 after/app byte-for-byte (the delegate path could still pass loose prose).
   after/app ENFORCES the typed round-trip inside the existing medassist/agents/medassist.py
   delegate_to_researcher: construct a ResearchRequest, serialize with model_dump() across the boundary,
   rebuild the typed request, call research, parse the return with ResearchBrief.model_validate(...) so a
   malformed brief raises pydantic.ValidationError and is rejected, then weave it in with _format_brief.
   No new module; the contract types, researcher, delegate policy, agent spine, RAG, memory, guardrails,
   tracing, budget, config, and the Gradio UI are unchanged. Build the concept notebook (before = bare
   # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 6 after/app byte-for-byte (no drift in the carried-forward spine).
- after/app imports + smoke-runs; the enforced delegate_to_researcher does model_dump() out and
  ResearchBrief.model_validate(...) back, and rejects a malformed brief via pydantic.ValidationError.
- Beat 4 references the app_artifact_in by exact name (ResearchRequest, ResearchBrief, research,
  delegate_to_researcher, should_delegate) - nothing reimplemented; the contract is ENFORCED in place.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, contract types, fixture)
  runnable. after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_7 plans/module6/video_7 && git commit.
