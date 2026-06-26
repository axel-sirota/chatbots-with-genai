# Transition - Module 5 Video 2: When the Generalist Is the Wrong Tool

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v2
- slug: generalist-wrong-tool
- title: When the Generalist Is the Wrong Tool
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_2.md

## Continuity (app artifacts)
- app_artifact_in:
  - medassist.agent.medassist.build_medassist  (the integrated Module 4 agent + composition root, with the OPTIONAL empty specialists= slot)
  - medassist.llm.client.chat                  (the inherited LiteLLM model layer, provider as a string)
  - medassist.agent.budget                     (Module 4 cost / latency accounting)
  - medassist.agent.routing.route_source       (Module 4 source routing)
  - medassist.app.respond                      (the Gradio UI driver)
  - config                                     (the model string and settings)
- app_artifact_out:
  - medassist.specialists                              (NEW package marker, no import side effects)
  - medassist.specialists.baseline.generalist_baseline (runs the generalist on summarize + classify, records latency + output)
  - medassist.specialists.baseline.TaskResult          (the dataclass: task_type, inp, output, latency_s)

Video 1 was slide-only (fine-tuning + PEFT/LoRA concept), so it produced NO app delta. before/app of
this video equals Video 1 after/app, which equals the finished Module 4 app byte-for-byte; the IN set
above is the inherited Module 4 spine, not anything from Video 1's slides.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/video_2/before/
- module_5/video_2/after/
- plans/module5/video_2/diagrams/

## What to do
1. Read plans/module5/video_2.md fully.
2. Run /build-video 2 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is the finished Module 4 app the plan describes (byte-for-byte the prior after/app).
   after/app ADDS the new package marker medassist/specialists/__init__.py (docstring only, no import
   side effects) and the new module medassist/specialists/baseline.py exposing generalist_baseline and
   TaskResult. No change to the agent, UI, RAG, routing, memory, guardrails, budget, config, or the
   LiteLLM client. Build the concept notebook (before = bare # None teaching cells, after = filled +
   runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == prior video after/app (finished Module 4 app) byte-for-byte; after/app imports and
  smoke-runs (python -c "import medassist" succeeds with no side effects).
- after/app produces the app_artifact_out by exact name: the medassist.specialists package,
  medassist.specialists.baseline.generalist_baseline, and medassist.specialists.baseline.TaskResult.
- Beat 4 references the app_artifact_in by exact name: medassist.llm.client.chat (reused for the
  baseline call) and the empty build_medassist(specialists=) slot.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install litellm, imports, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (no dataset this video).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_2 plans/module5/video_2 && git commit.
