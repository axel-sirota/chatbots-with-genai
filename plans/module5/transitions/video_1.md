# Transition - Module 5 Video 1: Fine-Tuning and PEFT

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-v1
- slug: finetuning-peft
- title: Fine-Tuning and PEFT
- research plan (read it first, it is the slide-by-slide skeleton): plans/module5/video_1.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, run_medassist, default_tools, specialists, tool_spec, route_source, run_eval, budget_guard, BudgetConfig, chat, get_settings, respond]
  (the finished Module 4 app, copied in byte-for-byte; specialists is the EMPTY optional slot on build_medassist that this module fills later)
- app_artifact_out: [build_medassist, run_medassist, default_tools, specialists, tool_spec, route_source, run_eval, budget_guard, BudgetConfig, chat, get_settings, respond]
  (IDENTICAL to app_artifact_in; this is a slides-only concept opener with NO app delta, matching DoD V1.0)

This is the FIRST video of Module 5. app_artifact_in equals the finished Module 4 symbols; app_artifact_out is identical (no code is added this video). The first real Module 5 code lands in Video 2 (the NEW medassist/specialists/ package and specialists/baseline.py generalist_baseline); nothing here is a dependency Video 2 imports.

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. No before/app, no after/app, no before/notebooks, no after/notebooks, no after/slides. This is the slides-only concept video per the research plan header and CLAUDE.md.

## Files you own (touch ONLY these)
- module_5/video_1/before/
- module_5/video_1/after/
- plans/module5/video_1/diagrams/

## What to do
1. Read plans/module5/video_1.md fully (the ~12-slide outline plus the two-diagram index).
2. Run /build-video 1 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build the before/slides deck exactly per the plan: the ~12-slide concept opener that frames
   fine-tuning, PEFT, and LoRA (freeze the base, train tiny low-rank adapters) and the TWO shapes
   (seq2seq summarizer FLAN-T5; encoder classifier DistilBERT). Fill the two DIAGRAM placeholders
   (prompting_vs_finetuned_specialist on Slide 6, lora_two_shapes on Slide 8) as Mermaid .mmd under
   plans/module5/video_1/diagrams/, rendered to PNG for the deck.
4. There is no app and no notebook this video, so build neither. after/ stays empty of app and
   notebooks; there is no after/slides.

## Self-verify before reporting done
- before/app continuity: this video adds no app, so before/app == prior after/app (the finished
  Module 4 after/app) byte-for-byte, and after/app == before/app. No app delta is the correct state.
- after/app runs: vacuously satisfied, since no app folder is built this video; the carried-in
  Module 4 app must import + smoke-run if present.
- Beat 4 app-continuity: vacuous (no notebook this video); the deck references app_artifact_in by
  exact name where it names the destinations (build_medassist and the empty specialists= slot on
  Slides 2 and 9), so the learner carries the target forward.
- before notebook bare # None / after notebook filled + parity: vacuous (no notebooks this video).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators
  in authored prose.
- Exactly two diagrams built: prompting_vs_finetuned_specialist.mmd and lora_two_shapes.mmd, each
  matching its Slide 6 / Slide 8 placeholder.
- Datasets referenced from assets/, never copied into the app (no data is loaded this video).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/video_1 plans/module5/video_1 && git commit.
