# 10 - The reference_app Model (per-module DoD, build, then slice)

This supersedes the build half of the earlier pipeline. Docs 03 and 06 describe a model where the
per-video research plans drive the build directly. We changed that. This doc is the current model
for how the MedAssist app gets built.

## The canonical per-module pipeline (the DoD is the SPINE)

```
/iterative-app-building N  ->  /build-reference-app N  ->  /workflow-plan N  ->  /build-module N
   write DoD N (the spine)     build the real app          cards READ the DoD    slice course videos
                               sequentially, vs the DoD                          FROM the built app
```

(Research, `/run-research-module N`, enriches the DoD and is also pinned to it; run it before or after
the DoD as needed. The invariant that matters: DoD exists -> reference app built -> course videos
sliced from the built app.)

The build is split into two explicit phases:
- `/build-reference-app N` builds the REAL app at `reference_app/module<N>/`, the whole app up to that
  module's point, as ONE coherent codebase (NOT sliced by video). The DoD is its hard prerequisite.
- `/build-module N` + `/build-video N` then SLICE the course before/after videos FROM that built app.
  The built reference app is their hard prerequisite and their single source of truth.

The DoD comes FIRST and everything downstream is PINNED to it (a HARD GATE: each phase refuses to run
if the DoD is missing, and stops to reconcile if its video list / app_artifact in/out disagree with
the DoD).

- /iterative-app-building N writes the by-video DoD at
  `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`. This is the spine. For N>1 it reads
  module N-1's DoD rollup (M<N-1>-I) for the inherited symbols (DoD-to-DoD inheritance), so Module N
  builds ON TOP of Module N-1.
- /run-research-module N produces the per-video research at `plans/module<N>/video_<K>.md`, READING
  DoD N as the authoritative video list + continuity chain (hard gate; refuses if DoD missing).
- /audit gates that research.
- /build-reference-app N builds the REAL `reference_app/module<N>/` app sequentially against the DoD
  (hard gate; refuses if DoD missing; for N>1 starts as a copy of the finished module N-1 app). This
  is the whole app up to that module's point, NOT sliced by video.
- /workflow-plan N turns the DoD into cards/waves, validating the cards against DoD N (hard gate).
- /build-module N + /build-video N SLICE the course before/after videos FROM the built reference app
  (hard gate; refuse if the reference app is not built green) and check each video's DoD V-rows.

Note: `/iterative-app-building` can still FALL BACK to outline + focused web-validation when no
research exists yet (the order above is the from-scratch ideal). Once research exists, the DoD can be
re-enriched from it. The invariant that matters: the DoD exists and is the spine before research,
workflow-plan, and build run.

## Why we changed it

The videos are incremental slices of ONE app. If each video's `after/app` is built independently
from a research plan, nothing guarantees the seven slices converge to the same coherent MedAssist -
they drift. And you cannot write a good "teach toward X" plan until X exists. The finished app is
the ground truth; the videos are cuts of it, not the other way around.

So the order inverts: build the real app first (gated by a Definition of Done), then carve the
course videos out of it as checkpoints.

## The unit is the module, and each module is built per its own DoD

Each module changes the app so much - especially early, where Module 1 has no agent, no LangGraph,
no RAG infrastructure at all - that one whole-app spec up front would force later-module architecture
into early modules where it does not belong and is not even used. So the app is defined and built
PER MODULE:

```
DoD(module N)  ->  build app(module N) sequentially  ->  slice videos(module N)
                                                          ->  DoD(module N+1) extends it
```

Module N+1's app dir starts as a copy of module N's finished app, then grows. Nothing is thrown
away between modules; the app accretes.

## Where it lives

```
reference_app/
  module1/
    plans/DEFINITION_OF_DONE_module1.md     # the by-video DoD for Module 1
    medassist/                              # the one installable package (grows per module)
    tests/unit/
    pyproject.toml  README.md  .env.example
  module2/
    plans/DEFINITION_OF_DONE_module2.md     # extends Module 1, references its symbols by name
    ...
```

The course repo's `plans/module<N>/video_*.md` research plans and the GATE 2 cards stay on disk as
history. They are NOT the build driver anymore. The driver is the per-module DoD.

## The Definition of Done is by-video, checked at two granularities

Each `DEFINITION_OF_DONE_module<N>.md` is organized BY VIDEO: every video section states what that
video ADDS to the app as code, and the checklist items (V-rows) that make that video done. Then a
"Module-level Definition of Done" rollup checks the whole module app.

- Per-video: the V-rows under each `## Video K` section.
- Per-module: the `## Module-level Definition of Done` rollup section.

Enforcement is CHECKLIST ONLY (matching the Test Constitution's checklist discipline): the V-rows
are human-checkable boxes plus a unit test per slice. There is no dod-gate script and no marker
files - those belong to SDD/kryla repos, and this is not one.

## The build is sequential WITHIN a module; parallel ACROSS modules

Within a module the videos genuinely depend on each other (the agent loop must exist before tools
attach to it; LangGraph replaces the loop; LiteLLM rewires the call layer the loop uses), and each
video's `before/app` is the prior video's `after/app` byte-for-byte. So a module's build is
SEQUENTIAL: build video K, commit it, codex-review it, then video K+1 - never parallel videos (a
parallel agent would have to guess the intermediate app state, which drifts).

Across MODULES it is different. A module's course build reads only `reference_app/module<N-1>`,
`reference_app/module<N>`, and its own cards/research/DoD - never another module's course-slice
output. So once every reference app is built, modules are INDEPENDENT and build in PARALLEL. The
whole course is therefore TWO PHASES:

- PHASE 1 (SERIAL): build every module's reference app in order (`/build-reference-app 1 -> 2 -> ...`),
  each needing the prior. Research is pinned to these, so they come first.
- PHASE 2 (PARALLEL across modules): one git worktree per module; each module runs its SEQUENTIAL
  per-module build inside (`/build-module N` -> sequential `/build-video`). A single merger fan-ins
  the disjoint `module_<N>/` dirs. Driven by the COURSE-mode runner (`/workflow-execute --course`).

Rule: parallelism is MODULE-LEVEL ONLY - never within a module. (This course is being built fully
sequential, one module at a time; COURSE mode is the enforced model for future course-wide runs.)

## Build then slice: how the course videos come off the app

Once a module's app is built and green, the workflow carves each course video's before/after app
from it as checkpoints:

```
video K  before/app = the app after videos 1..K-1
video K  after/app  = the app after videos 1..K
last video after/app = the finished module app
```

The before/after course notebooks and slides are derived from these checkpoints. The video is the
slice boundary, which is exactly why the DoD is organized by video.

## The shape, end to end

See `diagrams/pipeline.mmd` for the research/audit phases (still valid for producing plans as
reference material). The build half is now:

```
write DoD(module N)        ->  human approves the DoD
build app(module N)        ->  sequential, video-ordered, each slice tested green
check module rollup        ->  the per-module Definition of Done
slice course videos        ->  before/after app checkpoints per video
write DoD(module N+1)       ->  extends the finished module N app
```

## Status

- Module 1 DoD: written (`reference_app/module1/plans/DEFINITION_OF_DONE_module1.md`), by-video plus
  the module rollup. App NOT built yet (package is skeleton only).
- Module 2 DoD: written (`reference_app/module2/plans/DEFINITION_OF_DONE_module2.md`), extends
  Module 1. App NOT built (waits on Module 1 being built and green).
- A reusable DoD template for Modules 3-8 lives at `reference_app/DOD_TEMPLATE.md`.
