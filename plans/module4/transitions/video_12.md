# Transition - Module 4 Video 12: The Finished MedAssist in Gradio, Scored

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v12
- slug: finished-medassist-scored
- title: The Finished MedAssist in Gradio, Scored
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_12.md

## Continuity (app artifacts)
- app_artifact_in:  [run_medassist, respond, chat, SYSTEM_PROMPT]
  (carried IN, byte-for-byte from video 11 after/app: the finished integrated agent
  agent/medassist.py run_medassist, app.py respond, llm/client.py chat, and the Module 1
  memory/conversation.py SYSTEM_PROMPT reused as the baseline persona. None of these change here.)
- app_artifact_out: [PROBES, score_probes, ScoreRow, baseline_answer, run_scorecard]
  (produced OUT: eval/probes.py PROBES the full probe set; eval/scorecard.py score_probes + the
  ScoreRow dataclass; app.py baseline_answer + run_scorecard plus the scorecard Accordion view.
  The earlier score()/ProbeResult stay for Module 2 backward compatibility; nothing is removed and the
  agent path is untouched.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_12/before/
- module_4/video_12/after/
- plans/module4/video_12/diagrams/

## What to do
1. Read plans/module4/video_12.md fully.
2. Run /build-video 12 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte video 11 after/app (the fully integrated, observable, budgeted agent).
   after/app adds eval/probes.py PROBES, the score_probes/ScoreRow additions in eval/scorecard.py, and
   baseline_answer + run_scorecard + the gr.Accordion scorecard view in app.py - building strictly on
   top of run_medassist, llm.client.chat, and the Module 1 SYSTEM_PROMPT. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan.

## Self-verify before reporting done
- before/app == video 11 after/app, byte-for-byte (the finished integrated + budgeted agent present).
- after/app is a FULL runnable copy: eval/probes.py added, scorecard additions in eval/scorecard.py and
  app.py present; the agent path unchanged; after/app imports + smoke-runs.
- after/app exposes the app_artifact_out by exact name: PROBES, score_probes, ScoreRow, baseline_answer,
  run_scorecard.
- Beat 4 references the app_artifact_in by exact name (run_medassist, respond, chat, the Module 1
  SYSTEM_PROMPT).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (installs, imports, the two mocked systems,
  sample probes) runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets/corpora referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_12 plans/module4/video_12 && git commit.
