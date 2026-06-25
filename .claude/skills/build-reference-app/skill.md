---
name: build-reference-app
description: Build the REAL MedAssist app for one module at reference_app/module<N>/ sequentially against its Definition of Done. Builds the WHOLE app up to that module's point as ONE coherent codebase - NOT sliced by video. This is the build half of the build-then-slice model: it runs AFTER /iterative-app-building N (the DoD must exist - hard gate) and BEFORE /workflow-plan + /build-module (which slice the course before/after videos FROM the app this skill builds). For N>1 the app dir starts as a copy of the finished module N-1 app and grows. Sequential, in-place on a branch, each DoD V-row tested green before the next. Usage: /build-reference-app <module-number>
argument-hint: "<module-number>"
disable-model-invocation: false
user-invocable: true
---

# build-reference-app (DoD -> the real app, built sequentially)

The BUILDER half of build-then-slice. Turns a module's approved Definition of Done into the real,
running MedAssist app at `reference_app/module<N>/`. It builds the WHOLE app up to that module's point
as ONE coherent, growing Python package - it does NOT slice the app by video. The course before/after
videos are SLICED from this built app later by `/workflow-plan` + `/build-module` + `/build-video`.

One app per module dir; the app accretes across modules (module N starts as a copy of module N-1).

## Where this sits in the pipeline (the spine -> app -> slice chain)

```
/iterative-app-building N  ->  /build-reference-app N  ->  /workflow-plan N  ->  /build-module N
   DoD (spine)                 build the real app          cards (vs DoD)        slice course videos
   HARD PREREQ ----------->    (reads DoD; refuses         HARD PREREQ ------->  (read the built app;
   for this skill             if DoD missing)              for build-module      refuse if app unbuilt)
```

- /iterative-app-building N writes `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`.
  It is a HARD PREREQUISITE: this skill REFUSES to run if the DoD is missing.
- THIS skill builds `reference_app/module<N>/` against that DoD, sequentially, in-place on a branch.
- /build-module N and /build-video N are downstream: they REFUSE to run unless this module's
  reference app is built green, and they SLICE the course before/after app from it (the built app is
  the single source of truth, never re-invented from research plans).

## What this skill IS / IS NOT

IS: a sequential builder of the real per-module app, gated by the DoD, each V-row tested green.

IS NOT:
- NOT a DoD writer (the DoD must already exist; run /iterative-app-building N first).
- NOT the course slicer (it does NOT create `module_<N>/video_<K>/before|after`; that is
  /build-module + /build-video, which run after this and read the built app).
- NOT a parallel worktree swarm (the build is sequential; videos genuinely depend on each other -
  the agent loop must exist before tools attach, etc.).

## What this skill READS (grounding, never invention)

1. `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` - THE SPINE. Every per-video app
   delta, every V-row (the acceptance criteria), the module-wide gates (VM.*), the rollup (M<N>-A..),
   and the sequential build order. (6.5 -> dir `reference_app/module6_5/`.)
2. For N>1: the FINISHED `reference_app/module<N-1>/` app - the starting point this module copies and
   the exact symbols it inherits by name (the prior DoD's rollup M<N-1>-I lists them).
3. `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - the pinned stack + corpus decision.
4. `docs/10-REFERENCE-APP-MODEL.md` - the build-then-slice model (authoritative).
5. `CLAUDE.md` - house rules (venv python, requirements.txt, AI-tells, sequential tool calls).

## The process (sequential, gated)

### Step 0 - HARD GATE: the DoD must exist
Resolve `<N>`. Confirm `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists. If it
does NOT, STOP and say:

> No DoD for module <N>. Run `/iterative-app-building <N>` first. The DoD is the spine; the reference
> app is built against it and cannot be built without it.

This is a REFUSAL, not a warning. Read the full DoD: the per-video deltas, the V-rows, the module-wide
gates, and the sequential build order.

### Step 1 - Inherit (N>1) or start from skeleton (N==1)
For N==1: build into the existing `reference_app/module1/` skeleton (package dirs with `__init__.py`).
For N>1: confirm `reference_app/module<N-1>/` is built GREEN first (its module rollup satisfied,
`pytest` green). If module N-1 is NOT built, STOP and say:

> Module <N-1> reference app is not built. Run `/build-reference-app <N-1>` first. Module <N> starts
> as a copy of the finished module <N-1> app.

This is a REFUSAL. Then start `reference_app/module<N>/` as a copy of the finished
`reference_app/module<N-1>/` app (the `medassist/` package + `tests/` + `pyproject.toml`, via
`cp -R`, never retype), so prior symbols are inherited by exact name, then grow it.

### Step 2 - Environment
Create/refresh the module venv with the virtualenv python (`.venv/bin/python3 -m venv
reference_app/module<N>/.venv` or the module's own venv path), install the pinned deps from the
module `pyproject.toml` / `requirements.txt`. Every package you install is added to the module's
`requirements.txt`. Never bare `python3` / `pip`.

### Step 3 - [HUMAN GATE] Show the build order, then build sequentially
Derive the build order straight from the DoD's video sections (skip NO-APP-DELTA videos). Show it:
for each app-delta video, the files/symbols it adds and its V-rows. Wait for approval.

Then build in DoD video order. For each app-delta video:
1. Write exactly the files/symbols the DoD section names - no more, no less.
2. Reference inherited symbols (the video's `app_artifact_in`) by EXACT name; never reimplement a
   prior video's or prior module's symbol.
3. Web-validate any NEW library's current API before writing code against it (the DoD records
   validated patterns; re-confirm anything whose version may have moved). No framework patterns from
   memory.
4. Write the unit test the V-row names (externals - OpenAI, serper, boto3 - mocked; no live calls;
   RAG over a tiny fixture corpus, not the full set).
5. Run `reference_app/module<N>/.venv/bin/python3 -m pytest <the new test> -q`. Confirm green.
6. Commit the slice on the branch (small, video-labeled commits). Then the next video.

This is ONE growing package. Do NOT create `module_<N>/video_<K>/` folders here.

### Step 4 - Module-wide gates (the rollup)
Run the DoD's module-wide V-rows (VM.*) and rollup (M<N>-A..) over the whole app:
- `import medassist` clean, no side effects (no network, no launch);
- full `pytest reference_app/module<N>/tests/unit -q` green;
- MANUAL run check: the Gradio app actually launches and answers a turn (matching the DoD "app runs"
  item). DeepEval where a later module's DoD requires it (M3 RAG eval/tune, M5 specialist compare) -
  that is the automated-test exception;
- corpus referenced from `assets/medical_textbooks/`, never copied into the app;
- no live external calls in the unit layer;
- AI-tells clean across the module source.
Tick the DoD boxes as each holds.

### Step 5 - Report
Show what was built (files + passing tests per video), the rollup status, and the next step:

> Module <N> reference app built and green. Next: `/workflow-plan <N>` then `/build-module <N>` to
> slice the course before/after videos FROM this built app.

### Optional - the epilogue
Build the optional Bedrock epilogue variant only if asked (it is OPTIONAL in the DoD: boto3 Bedrock
Converse behind the same `chat(messages) -> str` contract, selected by config, boto3 mocked in units).

## Output contract
- Builds the real app at `reference_app/module<N>/medassist/` + `reference_app/module<N>/tests/`,
  in-place on the current branch, committing per slice.
- Does NOT create `module_<N>/video_<K>/before|after` (the course slices - that is /build-module).
- Does NOT write or modify the DoD (read-only on the DoD, except ticking its checklist boxes).

## Non-negotiables
1. The DoD is the spine: REFUSE without it (requires /iterative-app-building N first).
2. For N>1: start as a copy of the FINISHED module N-1 app; reference prior symbols by EXACT name,
   never reimplement; REFUSE if module N-1 is not built green. The reference-app builds are the
   SERIAL CHAIN (Phase 1) of the course: /build-reference-app 1 -> 2 -> ... -> M, each needing the
   prior reference app. They MUST complete (and research needs them) BEFORE the COURSE-mode runner
   builds modules in parallel (Phase 2). This serial chain cannot be parallelized.
3. Sequential build in DoD video order; each slice's unit test green before the next.
4. Build the WHOLE app, NOT sliced by video. No `module_<N>/video_<K>/` folders created here.
5. MANUAL run check: the Gradio app launches and answers a turn (DoD "app runs"). DeepEval only where
   a module's DoD specifies it (M3/M5).
6. `.venv/bin/python3` always (never bare python3/pip); add every installed package to the module's
   `requirements.txt`.
7. Web-validate every NEW library's current API before writing code against it.
8. Plain ASCII, zero AI-tells (no em/en dash, no Unicode multiplication sign, no bare separators).
9. Sequential tool calls (house rule).

## Reference
- THE SPINE: `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` (authored by
  `/iterative-app-building N`).
- The build-then-slice model: `docs/10-REFERENCE-APP-MODEL.md`.
- The stack/corpus manifest: `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`.
- Downstream slicers (run AFTER this, and READ the built app): `/workflow-plan`, `/build-module`,
  `/build-video`.
