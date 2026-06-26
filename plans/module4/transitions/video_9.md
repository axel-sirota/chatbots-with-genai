# Transition - Module 4 Video 9: Guardrails Across the Whole Flow

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v9
- slug: guardrails-whole-flow
- title: Guardrails Across the Whole Flow
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_9.md

## Continuity (app artifacts)
- app_artifact_in:  [check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist, run_medassist, safe_to_remember, safe_remember]
  (carried IN == Video 8 app_artifact_out: the integrated agent entry point plus the inherited
  Module 2 guardrails and the Video 8 PII filter. check_input / check_output / Verdict / REFUSAL_MESSAGE
  live in guardrails/policy.py; build_medassist / run_medassist live in agent/medassist.py;
  safe_to_remember / safe_remember live in memory/pii_filter.py. At the START of this video
  run_medassist builds the agent and returns its answer WITHOUT screening.)
- app_artifact_out: [check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist, run_medassist, safe_to_remember, safe_remember]
  (this video adds NO new module and NO new public symbol. It CHANGES run_medassist so the guardrails
  wrap the whole flow at the one chokepoint: policy.check_input runs BEFORE the agent, policy.check_output
  runs AFTER it, refusing on either, on every path. The delta is behavioral, the V9.1 whole-flow wrap,
  not a new name. OUT equals IN by name because the surface area is unchanged; what changes is what
  run_medassist DOES.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_9/before/
- module_4/video_9/after/
- plans/module4/video_9/diagrams/

## What to do
1. Read plans/module4/video_9.md fully.
2. Run /build-video 9 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte equal to Video 8 after/app (the integrated agent plus the inherited
   Module 2 guardrails and the Video 8 PII filter; run_medassist does NOT yet screen). after/app
   changes agent/medassist.py run_medassist so it calls guardrails.policy.check_input before the agent
   (refuse and never build or invoke the agent if not allowed) and guardrails.policy.check_output after
   (return the safe message instead of an unsafe reply), on every path. No new module file; reuse the
   Module 2 guardrails/policy.py as-is. after/app stays a FULL runnable copy. Add the light unit test
   tests/unit/test_guardrails_whole_flow.py (build_medassist mocked) that proves the diagnosis probe
   and the jailbreak probe are refused before the agent runs, a slipped diagnosis in the output is
   caught, and a normal question passes through both gates.
4. Build the concept notebook (before = bare # None teaching cells at cells 9, 11, 18, 20; after =
   filled + runnable) and the before/slides deck exactly per the plan. The notebook mocks the
   integrated agent (a stand-in build_medassist via unittest.mock) so it needs no live key and no
   network. Fill both diagram placeholders: guardrails-chokepoint.mmd and input-output-verdict.mmd.

## Self-verify before reporting done
- before/app == Video 8 after/app byte-for-byte (the integrated agent, the inherited Module 2
  guardrails, and the Video 8 PII filter all present; run_medassist still unscreened in before/app).
- after/app runs: python -c "import medassist" succeeds with no side effects; run_medassist applies
  check_input before the agent and check_output after, on every path (V9.1).
- Beat 4 references the prior app artifact by EXACT name: agent/medassist.py run_medassist,
  guardrails.policy.check_input / guardrails.policy.check_output, build_medassist.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (installs, imports, guardrail rules,
  mocked agent, probe messages) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_9 plans/module4/video_9 && git commit.
