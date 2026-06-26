# Transition - Module 5 Video 9: Delegate to the Specialists from the Agent

You are a build agent. Build ONLY this video. Touch ONLY the files you own. No worktree, no git, no
commit - the orchestrator commits.

## Identity
- id: m5-v9
- slug: delegate-specialists
- title: Delegate to the Specialists from the Agent
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_9.md

## Continuity (app artifacts)
- app_artifact_in:  [classify, load_classifier]
  (carried in from Video 8 after/app == the symbols Video 8 produced: the isolated LoRA classifier
  inference in specialists/classifier.py. The chain holds: this list is identical to Video 8's
  app_artifact_out. The summarizer specialist (specialists.summarizer.summarize, v5) and the
  still-EMPTY specialists= slot on agent/medassist.build_medassist are also present in before/app,
  inherited from Videos 5 and 4; this video WRAPS them, it does not redefine them.)
- app_artifact_out: [specialist_tools]
  (NEW this video, and the ONLY new public symbol: agent/medassist.py
  specialist_tools(summarizer_dir, classifier_dir, classifier_labels=None) returns the two structured
  @tool functions by EXACT name summarize + classify. Passing specialists=specialist_tools(...) now
  EXERCISES the existing build_medassist(specialists=...) slot-fill path, so both specialists reach
  create_react_agent alongside the inherited tools. build_medassist's slot-fill code already exists in
  before/app and is not redefined; summarizer.py and classifier.py are NOT modified, they are WRAPPED.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_9/before/
- module_5/video_9/after/
- plans/module5/video_9/diagrams/

## What to do
1. Read plans/module5/video_9.md fully.
2. Run /build-video 9 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte Video 8 after/app (the two isolated specialists + the empty
   specialists= slot). after/app adds specialist_tools to agent/medassist.py and exercises the filled
   specialists= slot on build_medassist; it does NOT touch summarizer.py, classifier.py, routing.py,
   run_medassist's guardrail/trace wrapping, or app.py respond. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck
   (~12 slides) exactly per the plan, filling the three DIAGRAM placeholders
   (specialist_trapped_vs_reachable, delegate_flow_classify_then_summarize, classify_tool_care_flag)
   as Mermaid .mmd files under plans/module5/video_9/diagrams/.

## Self-verify before reporting done
- before/app == prior after/app (Video 8 after/app) byte-for-byte.
- after/app runs: importing medassist never loads transformers/peft (specialists imported lazily);
  after/app imports + smoke-runs.
- Beat 4 references app_artifact_in by EXACT name: specialist_tools wraps summarizer.summarize (v5)
  and classifier.classify (v8), reads data_clf.LABELS, and passes the two @tools into
  build_medassist(specialists=...) (the Module 4 entry point with the empty slot).
- after/app produces app_artifact_out by exact name: specialist_tools returns [summarize, classify]
  ([t.name for t in tools] == ["summarize", "classify"]) and the filled build_medassist(specialists=...)
  path routes both tools to create_react_agent alongside the inherited tools.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, client, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (no dataset loaded this video; classifier
  labels are the inherited data_clf.LABELS).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches, do NOT commit. Leave the result for the
  orchestrator to commit.
- Sequential tool calls only. Never delete outside your owned files; create only.
