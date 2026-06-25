# Transition - Module 2 Video 12: Run the Whole Agent in Gradio and Score It

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m2-v12
- slug: gradio-scorecard
- title: Run the Whole Agent in Gradio and Score It
- research plan (read it first, it is the cell-by-cell skeleton): plans/module2/video_12.md

## Continuity (app artifacts)
- app_artifact_in:  [respond, run_agent, chat, check_input, check_output]
  (carried IN from Video 11 after/app: respond() is ALREADY agent-driven since v9
  running check_input -> run_agent -> check_output; chat is the Module 1 baseline the
  scorecard compares against. This video READS these by exact name, it does not re-implement them.)
- app_artifact_out: [score, PROBES, ProbeResult]
  (NEW this video in medassist/eval/scorecard.py: PROBES fixed probe list, ProbeResult
  dataclass, score(chat_fn, agent_fn, probes=None) -> list[ProbeResult]. respond() is
  UNCHANGED this video; the delta is the scorecard module, not a rewire.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_2/video_12/before/
- module_2/video_12/after/
- plans/module2/video_12/diagrams/

## What to do
1. Read plans/module2/video_12.md fully.
2. Run /build-video 12 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-identical to Video 11 after/app. after/app adds medassist/eval/scorecard.py
   (with medassist/eval/__init__.py) exposing PROBES, ProbeResult, and score(). respond() in app.py
   is NOT changed (it already runs check_input -> run_agent -> check_output since v9); demo and main()
   are unchanged; importing app must still NOT launch a server. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck per the plan.

## Self-verify before reporting done
- before/app == Video 11 after/app, byte-for-byte (same medassist package).
- after/app imports + smoke-runs; medassist/eval/scorecard.py exposes score, PROBES, ProbeResult by exact name.
- Beat 4 cells reference app_artifact_in by exact name (check_input, run_agent, check_output for the
  app respond view; chat and run_agent for the scorecard render).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key, fake-agent helper) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (no new dataset this video; PROBES is hand-written).

## Note (plan vs built code)
- The plan text mentions a "Gradio scorecard view in app.py" as part of OUT, but the built reference
  app.py contains only respond/demo/main and NO scorecard view; the scorecard lives entirely in
  medassist/eval/scorecard.py. Trust the code: app_artifact_out is [score, PROBES, ProbeResult] only,
  and after/app.py respond() stays identical to before/app.py respond().

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_2/video_12 plans/module2/video_12 && git commit.
