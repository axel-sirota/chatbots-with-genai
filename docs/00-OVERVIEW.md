# 00 - Overview

## The product

The course builds ONE application, MedAssist (a medical-knowledge chatbot), incrementally. The unit
of the course is `module -> video`. Each video advances the same app by one slice. Nothing is a
throwaway toy: every video moves the same codebase toward the finished product shown in the very
first demo video.

The instructor records on camera. For each video the instructor presents concept slides, explains
the concept in a notebook (filling code cells live), then builds the next slice of the app live.

## The DoD spine, then the phases

The per-module Definition of Done is the SPINE. It is written FIRST and every downstream phase is
pinned to it: research, workflow-plan, and build each READ it as a HARD GATE (they refuse to run if
it is missing, and stop to reconcile if their video list or app_artifact in/out disagree with it).
See `diagrams/pipeline.mmd`.

```
DoD (SPINE)            ->  BUILD APP            ->  CARDS          ->  SLICE
/iterative-app-building    /build-reference-app     /workflow-plan     /build-module + /build-video
DEFINITION_OF_DONE_N       the real app per DoD     reads the DoD      slice videos FROM the built app
```

(Research - `/run-research-module N` - and audit enrich the DoD and are pinned to it; run them around
the DoD as needed. The hard chain is: DoD exists -> reference app built -> course videos sliced.)

- DoD: `/iterative-app-building N` writes the by-video Definition of Done at
  `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`. For N>1 it inherits module N-1's
  DoD rollup (M<N-1>-I) by exact name, so Module N builds ON TOP of Module N-1 (DoD-to-DoD).
- RESEARCH produces a per-video build plan (`plans/module<N>/video_<K>.md`) for every video, reading
  the DoD as the authoritative video list + continuity chain. Each plan is a cell-by-cell
  specification: the slide content, the concept notebook cell by cell, the exact app delta in and out.
- AUDIT gates the research: each plan must PASS `/verify-research`, the continuity chain must hold
  across all videos, and the AI-tells scan must be clean. The module status index
  (`plans/module<N>/INDEX.md`) records what passed.
- BUILD APP: `/build-reference-app N` builds the REAL `reference_app/module<N>/` app sequentially
  against the DoD - the whole app up to that module's point, NOT sliced by video. The DoD is its hard
  prerequisite. For N>1 it starts as a copy of the finished module N-1 app.
- CARDS: `/workflow-plan N` validates the per-video plans against the DoD and emits the build cards.
- SLICE: `/build-module N` + `/build-video N` carve the course before/after videos (app, concept
  notebook unsolved and solved, slides, under `module_<N>/video_<K>/`) FROM the built reference app -
  the built app is the single source of truth, checked against each video's DoD V-rows. They refuse to
  run if the reference app is not built green.

This handbook documents all of it, but be honest about maturity: DoD is written for all 9 modules,
RESEARCH is proven, AUDIT is proven for the gate and reconcile, BUILD has not been run end to end yet
(see [06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md)).

## The six inputs a module needs

Before a module can be researched, six things must exist:

1. DoD (the spine) - `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`. The by-video
   Definition of Done. Research, workflow-plan, and build all read it as a hard gate and refuse to run
   if it is missing. Written by `/iterative-app-building N`.
2. Source design - `new_version/plans/MedAssist_Module_<N>.md`. The high-level, human-authored
   per-video spec (description, what it teaches, before, after, learning objective).
3. Manifest - `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`. The course-wide decisions: audience,
   stack, the corpus, the continuity rules, the AI-tells rule. Every engine command reads this
   first and hard-stops if it is missing.
4. Corpus - `assets/medical_textbooks/` (gitignored). The shared medical text the RAG videos use.
5. Scaffold - the empty `module_<N>/video_<K>/{before,after}/...` folder tree.
6. A confirmed video list - the ordered set of videos for the module (human gate 1), matched against
   the DoD.

## The continuity spine

The app is the spine that carries the course. The one invariant that ties videos together:

> video K `app_artifact_in` == video K-1 `app_artifact_out`

and, at build time,

> video K `before/app` == video K-1 `after/app`, byte for byte.

Module 1's real chain (the worked example used throughout these docs):

```
v1  []                                  ->  []                 (demo only)
v2  []                                  ->  medassist_script
v3  medassist_script                    ->  medassist_app
v4  medassist_app                       ->  medassist_app + memory + sysprompt
v5  medassist_app, messages, prompt     ->  + web_search
v6  medassist_app, web_search           ->  + file_search
ep  all of the above                    ->  same app on Bedrock
```

## Two human gates

The pipeline pauses for a human twice:

1. Confirm the video list (before any research runs).
2. Approve the cards (after research, before build), inside `/workflow-plan`.

Everything else runs without a checkpoint, but nothing destructive happens without these two
confirmations and the rules in [07-ENFORCED-RULES.md](07-ENFORCED-RULES.md).
