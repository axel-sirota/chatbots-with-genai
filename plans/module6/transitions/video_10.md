# Transition - Module 6 Video 10: Run the Two-Agent MedAssist in Gradio, Scored

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v10
- slug: two-agent-scored
- title: Run the Two-Agent MedAssist in Gradio, Scored
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_10.md

## Continuity (app artifacts)
- app_artifact_in:  [Span, trace, request_trace, get_trace_tree, reset_traces, get_traces, _STACK, _ROOTS, delegate_to_researcher, research, guarded_research, delegate_span, researcher_span, find_span]
  (== Video 9 app_artifact_out, byte-for-byte: the fully wired, traced two-agent MedAssist. The wider
  carried-IN surface the plan names in prose is all present in before/app too - chatbot answer,
  build_chatbot, the researcher build_researcher/research, the delegation policy should_delegate, the
  typed contract ResearchRequest/ResearchBrief, the Module 4 single agent run_medassist/build_medassist/
  default_tools, the eval score/score_probes/ProbeResult/ScoreRow, and app respond/run_scorecard/demo.
  Beat 4 names answer, should_delegate, and run_medassist by exact name and SCORES them, it does not
  change any of them.)
- app_artifact_out: [Span, trace, request_trace, get_trace_tree, reset_traces, get_traces, _STACK, _ROOTS, delegate_to_researcher, research, guarded_research, delegate_span, researcher_span, find_span, TWO_AGENT_PROBES, score_two_agent, TwoAgentRow, run_two_agent_scorecard]
  (the four NEW symbols this video produces, each verified present in reference_app/module6/medassist:
  TWO_AGENT_PROBES in eval/probes.py; score_two_agent + TwoAgentRow in eval/scorecard.py;
  run_two_agent_scorecard plus the second Gradio scorecard Accordion in app.py.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_10/before/
- module_6/video_10/after/
- plans/module6/video_10/diagrams/

## What to do
1. Read plans/module6/video_10.md fully.
2. Run /build-video 10 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte equal to Video 9 after/app (the fully wired, traced two-agent
   MedAssist). after/app adds ONLY the delta: TWO_AGENT_PROBES in eval/probes.py, the score_two_agent
   + TwoAgentRow additions in eval/scorecard.py, and run_two_agent_scorecard + the two-agent scorecard
   Accordion in app.py. The Module 4 PROBES, score(), score_probes(), and the chat window / upload
   widget / Module 4 scorecard Accordion stay untouched. Build the concept notebook (before = bare
   # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 9 after/app, byte-for-byte (continuity gate: app_artifact_in of v10 ==
  app_artifact_out of v9).
- after/app imports and smoke-runs: python -c "import medassist" with no network and no launch.
- after/app produces the app_artifact_out by exact name: TWO_AGENT_PROBES, score_two_agent,
  TwoAgentRow, run_two_agent_scorecard, plus the Gradio two-agent scorecard view in demo.
- Beat 4 references app_artifact_in by exact name: run_two_agent_scorecard defaults single_fn to
  run_medassist (Module 4 single agent), two_agent_fn to answer (Module 6 chatbot), and
  should_delegate_fn to should_delegate (the delegation policy); it scores them, it does not rebuild
  them.
- before notebook teaching cells are bare # None (Cells 8, 12, 14, 16, 18); setup/naive cells
  (install, imports, key via getpass, the runnable naive check, the fake fns) are runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication sign, no bare separators
  in authored prose.
- Datasets referenced from assets/ only (conceptually, through the researcher tools on camera), never
  copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_10 plans/module6/video_10 && git commit.
