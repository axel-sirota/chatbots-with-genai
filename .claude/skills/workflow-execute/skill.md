---
name: workflow-execute
description: EXECUTE one course MODULE's plan (the plans/module_<N>/ directory produced by /workflow-plan) as a SEQUENTIAL build, one video at a time in continuity order: build video K, then codex review + audit video K, and only on PASS advance to video K+1. The course app is a SEQUENTIAL CHAIN, so before/app[K] is carried forward from after/app[K-1] BYTE-FOR-BYTE (not re-sliced or guessed) - this is why the build is sequential, not a parallel swarm. Each video slices its before/after app from the built reference_app/module<N>/ (the source of truth) plus the card, DoD, and research plan. After all videos pass - one codex audit of the whole module. HARD GATE: refuses to run if research/cards or the built reference app are missing. This is the RUNNER half; /workflow-plan is the PLANNER. Usage: /workflow-execute <plans/module_N dir> [--only video_K] [--dry-run]
argument-hint: "<plans/module_N | INDEX.md> [--only video_K] [--dry-run]"
disable-model-invocation: false
user-invocable: true
---

# workflow-execute (course module runner)

The execution half of the workflow pair. **`/workflow-plan` is the PLANNER** - it produces the
`plans/module_<N>/` directory (one `.card.yaml` + one transition prompt per video) that THIS skill
consumes. One workflow per module.

The course structure:

```
module  ->  many videos  ->  each video has its OWN research plan and its OWN build (app + notebooks + slides)
```

The course builds ONE app, **MedAssist**, incrementally: the app grows video by video. Each video
has a `before/` side (what the learner starts with) and an `after/` side (the result of the video).

`$ARGUMENTS` = `<plans/module_<N> dir | INDEX.md> [flags]`.

## HARD GATE: no execution without research
The first thing this skill does is confirm the plan dir exists and that EVERY video card points to a
`research_plan` (`plans/module<N>/video_<K>.md`) that EXISTS and passed `/verify-research`. If any
video's research plan is missing, **STOP** and tell the user to run `/workflow-plan <module>` first.
Research is done in the planner, never here. The cards ARE the proof research happened; no cards -> no run.

## The mental model - SEQUENTIAL, one video at a time (build -> review -> next)

**The course app is a SEQUENTIAL CHAIN.** Each video's `before/app` is the previous video's
`after/app`, byte-for-byte. That invariant CANNOT be satisfied by building videos in parallel: a
parallel agent would have to GUESS the intermediate app state, and independent guesses drift (we
proved this - most `before[K]` did not equal `after[K-1]`). So the build is SEQUENTIAL: video K is
built and reviewed before video K+1 starts, and `before/app[K]` is COPIED forward from the
just-built `after/app[K-1]` (deterministic carry, never reconstructed).

This is ONE working tree (or a single feature branch like `build/module-2`), built in
continuity-chain order. No per-video worktrees, no parallel fan-out, no merge step - continuity is
satisfied by construction because each video literally consumes the prior video's output.

Each video writes its own disjoint course folder:
```
module_<N>/video_<K>/before/    (before/app, before/notebooks, before/slides - whichever exist)
module_<N>/video_<K>/after/     (after/app, after/notebooks - whichever exist; no after/slides)
plans/module<N>/video_<K>/diagrams/*.mmd
```

The four grounding inputs for each video: the CARD (sub_folders, app_artifact in/out), the DoD
(this video's V-rows), the RESEARCH plan (cell-by-cell notebook + slides outline + App Delta), and
the built REFERENCE APP (`reference_app/module<N>/` is the app-code source of truth; the prior
module's finished app is video 1's before/app base).

The per-video pipeline, run STRICTLY IN ORDER (v1, v2, ... epilogue):
```
BUILD video K
   before/app[K] = after/app[K-1] carried forward byte-for-byte (v2: the finished prior-module app)
   after/app[K]  = before/app[K] + this video's delta, taken from the reference app by exact name
   notebooks (before bare # None / after filled), slides, diagrams  ->  commit
     (slides: when the card declares `slides`, build before/slides/ via the `/build-slides <N> <K>`
      skill - the Dometrain offline Reveal deck from the card's slides outline; never hand-author HTML)
REVIEW video K  (codex adversarial + continuity audit: before[K] == after[K-1]; delta correct;
   notebook 4-beat + # None discipline; AI-tells clean; only the card's sub_folders built)
   FAIL  ->  repair this video, re-review.  Still FAIL  ->  STOP (do not let drift propagate).
   PASS  ->  advance to video K+1.
```
After ALL videos pass:
```
->  one CODEX AUDIT of the whole merged module  ->  done
```

This whole loop is driven in the FOREGROUND by `/build-module <N>` (this session is the orchestrator;
a sequential for-loop over the videos, build -> commit -> two-gate review -> next). It is NOT a
background `Workflow` script - see "Running the build" below for why that path is deprecated.

Two audit points: (1) per-video self-verify, gating each branch before it merges; (2) module-level
codex audit + a final verify sweep, reviewing the combined whole.

A video builds only the `sub_folders` it declares (a slides-only opening demo builds only
`before/slides/`; a pure Gradio-wiring video builds only `before/app` + `after/app`, no notebooks
or slides). The build touches ONLY those sub-folders and never invents new ones.

## Two modes: MODULE (sequential) and COURSE (modules in parallel)

This runner has two modes. The DEFAULT and inner mode is MODULE mode (everything above): build ONE
module's videos SEQUENTIALLY (build -> review -> next). The higher mode is COURSE mode: build MANY
modules at once, with modules running IN PARALLEL while each module stays sequential inside.

The parallelism granularity is fixed:
- ACROSS MODULES: PARALLEL. One git worktree per MODULE; modules run concurrently. Safe because each
  module writes a disjoint `module_<N>/` dir AND modules are independent once their reference apps
  exist (a module's course build reads only `reference_app/module<N-1>`, `reference_app/module<N>`,
  and its own cards/research/DoD - never another module's course-slice output).
- WITHIN A MODULE: SEQUENTIAL. The video continuity chain (`before/app[K]` == `after/app[K-1]`)
  forbids parallel videos. Each module worktree runs the MODULE-mode sequential loop internally
  (`/build-module N` -> per video `/build-video` sequential, commit-per-video, per-video codex
  review, final DoD-increment reconcile).

COURSE mode is TWO PHASES, in order:
- PHASE 1 (SERIAL, hard precondition): every module's REFERENCE APP must already be built green by
  `/build-reference-app 1 -> 2 -> ... -> M` (a serial chain - each needs the prior reference app).
  COURSE mode REFUSES to start the module-parallel phase if any module's reference app is unbuilt.
- PHASE 2 (PARALLEL across modules): research each module (`/run-research-module N`, independent per
  module) and emit per-module cards (`/workflow-plan N`), then fan out one worktree per module and run
  each module's sequential build concurrently. Fan-in: a single merger unions the disjoint
  `module_<N>/` dirs into the feature branch (trivial union; a real conflict means a module wrote
  outside its dir - STOP).

Runtime isolation per module worktree (mandatory in COURSE mode): each module worktree uses its own
venv, makes NO live launches (import-smoke only) or uses distinct ports, and shares no mutable state -
branch isolation alone is not enough.

THIS COURSE (MedAssist) is being built fully SEQUENTIAL by the author - one module at a time in
MODULE mode. COURSE mode is the enforced model for future course-wide runs; an optional `/build-course`
orchestrator may drive Phase 1 then COURSE-mode Phase 2.

## Flags
- `--only video_K` - run a single video (resume / fix one video).
- `--dry-run` - list the videos, their worktrees, and the files each will own, then STOP. Always do
  this first.
- `--course` (COURSE mode) - given multiple modules (or the whole course), build modules IN PARALLEL,
  one worktree per module, each module sequential internally. Requires every module's reference app
  built first (Phase 1 serial). Without this flag the runner is MODULE mode (one module, sequential).

## Step 0 - Load the plan (always `--dry-run` first)
Read `plans/module_<N>/INDEX.md` and every `plans/module_<N>/tasks/video_<K>.card.yaml`. For each
video confirm: the `research_plan` file exists; `build_command` is `/build-video <K>`; the
`files_owned` are disjoint from every other video (they will be - sanity-check anyway); and
`app_artifact_in` matches the prior video's `app_artifact_out` (the continuity chain). Emit and STOP
if `--dry-run`:
```
Module <N>  (one parallel wave - videos own disjoint files)
  video_1   worktree wf/module_<N>/video_1   owns: module_<N>/video_1/before, module_<N>/video_1/after, plans/module<N>/video_1/diagrams
  video_2   worktree wf/module_<N>/video_2   owns: module_<N>/video_2/before, module_<N>/video_2/after, ...
  ...
  continuity chain: video_1 OUT={medassist_app, ...} -> video_2 IN={medassist_app, ...} -> ...
  overlaps: NONE (disjoint by construction)
```

The plan is loaded by `load_wave.py --json`, which emits `{ "plan": <PLAN>, "problems": [...] }`.
A non-empty `problems` list means UNSAFE TO RUN - do NOT start the swarm; surface the problems and STOP.

## Step 1 - SEQUENTIAL loop: build each video, commit it, review it, then advance
Build directly on the feature branch (e.g. `build/module-2`) in ONE working tree. Loop over the
videos in continuity-chain order. For each video K, run a BUILD step then a REVIEW step; advance to
K+1 only when K passes review.

BUILD step (one agent per video, grounded in the four inputs: card, DoD, research plan, reference app):
1. Read the research plan `plans/module<N>/video_<K>.md`, the card, and this video's DoD section.
2. **Carry forward the app (deterministic):** `before/app[K]` = the just-built `after/app[K-1]`,
   copied byte-for-byte (`cp -R`). For video 2, `before/app` = the finished prior-module app
   (`reference_app/module<N-1>/`). Video 1 is slides-only: no app.
3. **Add this video's delta:** `after/app[K]` = `before/app[K]` plus exactly the files/symbols this
   video adds, taken from the built `reference_app/module<N>/` by exact name (the research plan's App
   Delta says precisely what to add; if a reference file is a later form, slice it back to this
   video's form per the plan). Never hand-invent app code; the reference app is the source of truth.
4. Build the concept notebook: `before/notebooks/` (bare `# None` teaching cells, runnable setup)
   and `after/notebooks/` (every `# None` filled+runnable, cell-for-cell parity). Build CELL BY CELL
   (one cell per NotebookEdit, verify cell-id ordering before each edit, never batch cells). Build
   `before/slides/` (before side only). Fill the plan's diagram placeholders as `.mmd`.
5. Build ONLY the `sub_folders` the card declares; touch ONLY this video's `files_owned`; reference
   repo-root `assets/`, never copy them. No `__pycache__` committed; use the module venv for smoke.
6. **COMMIT this video immediately** (commit-per-video rule): `git add module_<N>/video_<K> ...` then
   `git commit -m "build(m<N> v<K>): <slug>"`. One commit per video.

REVIEW step - TWO GATES, deterministic FIRST (one reviewer per video, after the commit, before advancing):

WHY TWO GATES: the equality / "exactly the declared delta" / "nothing else" rules are NEGATION and
EQUALITY constraints. LLM critics have NEGATION BLINDNESS - they underweight exactly these and
false-negative on drift (this is how earlier slices passed codex while diverging from the reference
app: leaked files, missing tests). So those checks are DETERMINISTIC (Gate 1), and codex is a SECOND
adversarial layer for narrative/teaching only (Gate 2). Codex NEVER owns the equality/scope verdict.

GATE 1 - DETERMINISTIC quality gate (must PASS before Gate 2 runs). Run:
  ~/.venv/ai-global/bin/python3 .claude/skills/workflow-execute/scripts/slice_gate.py \
    <repo> <N> <K> <prevK> --course-dir <course-root> [--ref-snapshot <ref-app-at-K-commit>] \
    --declared-files "<DoD video-K declared files, comma-sep>" \
    --declared-symbols "<DoD video-K app_artifact_out + declared symbols, comma-sep>"
It checks, deterministically:
  - CHECKPOINT: `after/app[K]/medassist` == the reference_app/module<N> snapshot at this video's
    reference commit (byte-for-byte; for the LAST video the whole after/app == the full reference app).
    Pass `--ref-snapshot` (a git-extracted reference tree at the K commit) for exact equality.
  - DELTA-SCOPE (AST): the changed files + added/changed defs/classes (Python `ast`) between
    after[K-1] and after[K] EQUAL the DoD video-K declared set - no undeclared file/symbol (LEAKAGE),
    nothing missing (OMISSION). This catches exactly what codex missed.
  - CONTINUITY: before/app[K] == after/app[K-1] byte-for-byte.
  - TESTS: after/app[K] unit suite green.
A non-empty `problems` array (exit 2) FAILS the video - do NOT run codex, go straight to repair.

GATE 2 - CODEX adversarial review (only if Gate 1 passed): judge the TEACHING layer over the
now-verified code - before notebook bare `# None` + runnable setup + 4-beat arc + diagram per concept
+ lead-in/cue; after notebook every `# None` filled + cell-for-cell parity; Beat 4 references the
`app_artifact_in` by name; slides present; AI-tells clean. Codex judges the committed tree (see the
committed-tree rule below); it does NOT re-judge equality/scope (Gate 1 owns those).

- **Any gate FAIL -> repair this video and re-run BOTH gates.** If still failing, STOP the run (do not
  advance - a broken video corrupts every later video's carry-forward). **Both PASS -> advance to K+1.**

SLICER NOTE: to make CHECKPOINT pass by construction, prefer CARVING after/app[K] from the reference
app via git (extract reference_app/module<N> at video K's commit), not rebuilding it. Rebuilding is
what drifts.

## Step 2 - (folded into Step 1) the sequential carry is the reconcile
There is no separate merge/reconcile step. Because each video's `before/app` is COPIED from the prior
video's `after/app` and each video is reviewed before the next is built, the cross-video continuity
(`before/app[K]` == `after/app[K-1]`, and the app-artifact-name chain) is satisfied by construction
and confirmed per video in the REVIEW step above. There are no worktrees to merge and no union step.

## Step 3 - (no parallel merge) - the run is one branch, built in order
The whole module is built on the single feature branch in video order, one commit per video. Nothing
to combine. If any video fails review after a repair, the run stops at that video with a clean
history up to the last passing video (resume by re-running from the failed video).

## Step 4 - MODULE-LEVEL audit (after ALL videos pass their per-video review)
Once every video has been built, committed, and passed its per-video review:
1. **Codex audit of the whole module.** Run a codex review over the combined module:
   ```bash
   ~/venvs/global/bin/python3 .claude/skills/codex-consult/scripts/run.py --model o3 \
     "Adversarially review the merged Module-<N> videos (git diff <feat-base>..HEAD):
      per video - is every concept taught with a diagram (diagram-first)? Is every teaching code cell
      a bare # None in the before notebook and filled+runnable in the after notebook? Are before and
      after notebooks cell-for-cell identical? Does before/app equal the prior video's after/app
      byte-for-byte, and does each video's Beat 4 reference the prior video's app artifact by exact
      name, so MedAssist grows coherently across the module? Any AI-tells, any leaked solution in a
      before notebook, any broken continuity. Cite file + cell."
   ```
   **Codex-missing policy:** if the `codex` binary is not on PATH, SKIP this step with a loud warning
   ("MODULE CODEX AUDIT SKIPPED - codex not installed") and continue. Do NOT treat a skipped audit as
   a pass - flag it in the final report so it is not mistaken for clean.
   **Truncation guard:** if the combined diff is large (many videos), run the audit per-video plus one
   final continuity-only run over the before/app == prior after/app + Beat-4 chain, and require each
   run to enumerate the files it read.
2. **Final verify sweep.** Re-run the verify (Step 2 checks) across ALL videos on merged feat, to
   catch anything the combine disturbed. Practically nothing should change (disjoint files), but the
   continuity chain (app spine + app-artifact names) is the one cross-video property worth re-checking
   end to end.
3. **Fix loop.** Any RED / codex finding -> rebuild that video in place, re-review, re-audit. Cap the
   loop (max ~3 rounds); if it never dries, STOP and escalate to the human.

4. **FINAL CROSS-VIDEO DoD-INCREMENT RECONCILE (mandatory, end of run).** Walk the whole module in
   order and, for EVERY adjacent pair, diff video K's app against video K-1's and confirm the
   difference is EXACTLY the increment the DoD says video K adds - no more, no less:
   ```bash
   # the app increment video K actually added, vs what the DoD's video-K section says it adds
   diff -rq --exclude=__pycache__ module_<N>/video_<K-1>/after/app  module_<N>/video_<K>/after/app
   ```
   For each K, take the resulting added/changed files and check them against the video-K section of
   `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` (its "What after/app must add" /
   V-rows). Run a codex/reviewer pass that answers: "does the K vs K-1 app diff match the DoD's
   declared increment for video K, exactly?" The whole module is done ONLY when every K-vs-(K-1) diff
   equals its DoD increment AND the final video's after/app equals the built `reference_app/module<N>/`
   app. A diff that adds something the DoD did not list for that video (leakage from a later video),
   or omits something the DoD requires, is a FAIL -> fix that video and re-reconcile. This is the last
   gate: it proves the sequential course slices reproduce, increment by increment, exactly the DoD we
   built the reference app against.

## Step 5 - Resume / re-run
Interrupted? Re-run the sequential workflow with
`Workflow({scriptPath, resumeFromRunId:"<runId>"})` - already-built videos return cached results and
the loop continues from the first unbuilt video (stop a stuck run with `TaskStop` first). Because each
video is its own commit on the feature branch, you can also resume by hand from the last committed
video. Use `--only video_K` to rebuild a single video.

## Step 6 - CLEANUP (after the module audit is green)
No worktrees to remove - the sequential build runs in one working tree on the feature branch. Cleanup
is just: confirm the final DoD-increment reconcile (Step 4 item 4) passed, then leave the feature
branch for the user to review and push. Do not merge to main or push (the user does that).

## Running the build: use /build-module (the background Workflow path is DEPRECATED)
The canonical runner for the module build is now **`/build-module <N>`** - a FOREGROUND, resumable,
git-commit-driven sequential loop that THIS session drives (build video N -> commit -> drift-gate ->
codex audit -> next), in the pre-existing `wf/module_<N>` worktree laid down by `/workflow-plan`.

DO NOT drive the build with a background `Workflow({schema})` JS script (the old
`.claude/workflows/m*-build-sequential.js` / `build-module*-sequential.js` runners). That path is
DEPRECATED and was the cause of every build failure: the per-video build subagent does all the work
but COMPLETES WITHOUT CALLING StructuredOutput, and the Workflow engine treats that as fatal and
ABORTS THE WHOLE RUN (`subagent completed without calling StructuredOutput`) - before any JS can read
the commit from git. Background workflows also die at session boundaries and take no mid-run input.

The reliability principle (validated): the durable record of progress is the GIT COMMIT per video on
`wf/module_<N>`, never a subagent's return value. `/build-module` decides continue/stop from git
state + the `slice_gate.py` JSON on disk, so a skipped structured-output call cannot break the chain,
and any interruption resumes from the last committed video. The sequential carry-forward
(`before[K]` = `after[K-1]`) is exact because each video is built and committed before the next
starts. This skill's per-video pipeline (build -> two-gate review -> advance) is the SPEC that
`/build-module` implements in the foreground; treat `/build-module` as the entry point and the
sections above as the per-video contract it follows.

## Hard rules (course-specific)
1. **No research/reference-app, no run.** Every video card must point to an existing, verified
   `research_plan`, AND the module's reference app (`reference_app/module<N>/`) must be built green.
   Research happens in `/workflow-plan`; the app is built by `/build-reference-app`. This runner only
   slices the course videos from them.
2. **SEQUENTIAL, one video at a time.** Build videos in continuity-chain order (v1, v2, ...,
   epilogue). Video K is built AND reviewed before video K+1 starts. NO parallel fan-out, NO
   per-video worktrees, NO merge step - it is one working tree / one feature branch.
3. **Carry forward, never reconstruct.** `before/app[K]` is COPIED byte-for-byte from the just-built
   `after/app[K-1]` (v2's before is the finished prior-module app). `after/app[K]` = that plus this
   video's delta, taken from the reference app by exact name. Never let an agent guess an intermediate
   app state - that is what drifts.
4. **COMMIT PER VIDEO.** Each video is committed on its own, immediately after it is built and BEFORE
   its review, as `build(m<N> v<K>): <slug>`. One commit per video (a repair pass may add a fixup
   commit). This keeps a clean per-video history, makes the carry-forward auditable, and lets the run
   resume from the last committed video. Never batch multiple videos into one commit.
5. **Build cell by cell.** Build agents build notebooks one cell per NotebookEdit, verify cell-id
   ordering before every edit, run the AI-tells scan, and never batch cells.
6. **TWO-GATE review per video, DETERMINISTIC FIRST.** After each video's build+commit:
   GATE 1 (deterministic, `slice_gate.py`): checkpoint-equality (after[K] == reference-app snapshot at
   K), delta-scope by AST (changed files + added defs/classes == DoD declared set: no leakage, no
   omission), continuity (before[K] == after[K-1]), tests green. GATE 2 (codex adversarial): teaching
   narrative / 4-beat / # None / AI-tells, only if Gate 1 passed. Equality/scope/"nothing else" are
   NEGATION constraints and are NEVER judged by the codex Critic (negation blindness) - Gate 1 owns
   them deterministically. Any gate FAIL -> repair + re-run both; still failing -> STOP. Both PASS ->
   advance.
7. **Codex review skips loudly** if `codex` is missing (fall back to a strong adversarial reviewer);
   a skip is reported, never counted as a silent pass. After all videos pass, run ONE module-level
   codex audit of the whole.
8. **One workflow per module**, driven by one gigantic sequential workflow (a for-loop over the
   videos, not parallel()). The user pushes the feature branch to origin.
9. **FINAL DoD-INCREMENT RECONCILE (end of run, mandatory).** Before the module is done, diff every
   video K's app against video K-1's and confirm the difference equals EXACTLY the increment the DoD
   declares for video K (no leakage from a later video, nothing missing), and that the last video's
   after/app equals the built `reference_app/module<N>/`. Any mismatch is a FAIL -> fix + re-reconcile.
   See Step 4 item 4.
10. **PARALLELISM IS MODULE-LEVEL ONLY (COURSE mode).** Parallelize ACROSS modules (one worktree per
    module), never videos within a module (the continuity chain forbids it). Module-parallel (Phase 2)
    requires all reference apps built first (Phase 1 serial chain) - refuse otherwise. Each module
    worktree runs the MODULE-mode sequential loop internally and gets runtime isolation (own venv, no
    shared port/state). Fan-in is a single merger unioning the disjoint `module_<N>/` dirs.

## Reference files
- The planner: `.claude/skills/workflow-plan/skill.md` (produces this skill's `plans/module_<N>/` input).
- The build command each agent runs: `.claude/commands/build-video.md`.
- The verify checks: `.claude/commands/validate-notebooks.md`, `.claude/commands/verify-research.md`.
- Worktree helper: `.claude/skills/workflow-execute/scripts/worktree.sh` (SCRIPT PORT PENDING - still topic-arged).
- Plan loader: `.claude/skills/workflow-execute/scripts/load_wave.py` (ported this pass).
- GATE 1 deterministic slice checker: `.claude/skills/workflow-execute/scripts/slice_gate.py` (ported +
  proven this pass: checkpoint-equality + AST delta-scope + continuity + tests; stdlib-only). This is
  the negation-blindness fix - it catches drift/leakage/omission the codex Critic misses.
- Notebook/app gate runner: `.claude/skills/workflow-execute/scripts/validate_notebooks.py` (SCRIPT PORT PENDING).
- Codex review: `.claude/skills/codex-consult/scripts/run.py`.
- Named workflow: `.claude/workflows/wave-execute.js` (ported this pass, exists on disk; template pointer: `templates/wave.workflow.js`).
