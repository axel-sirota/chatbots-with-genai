# Plan: enforce the two-phase course orchestration in the skills (future runs)

Last updated: 2026-06-24
Owner: Axel Sirota
Status: drafted, awaiting approval. NOTE: the CURRENT Module 2 build stays fully sequential
(in flight, wf_6dab7dcb-26f) - this plan is for FUTURE course-wide runs, not this one.

## The model Axel specified (verbatim intent)

- /iterative-app-building of ALL modules' videos, WITH HUMAN gates (DoD spine, per module).
- -> /build-reference-app N built SERIALLY for all modules (each needs the prior reference app;
  also research needs the built reference app).
- -> /run-research-module N can be PARALLELIZED (per module, independent once reference apps exist).
- -> /workflow-plan creates cards PER MODULE so modules can be parallelized.
- -> /build-module per module runs SEQUENTIAL internally (video chain), each in its OWN WORKTREE,
  one worktree per MODULE.
- -> /workflow-execute manages the PARALLELIZATION OF MODULES: it runs modules in parallel worktrees,
  each module internally running /build-module SEQUENTIAL, each /build-module running /build-video
  SEQUENTIAL. Then MERGE (fan-in the disjoint module dirs).
- Enforce this in the skills for FUTURE. Axel is doing THIS course fully sequential.

## The dependency truth (validated by /research, 2 cycles)

- Reference apps are a SERIAL chain: /build-reference-app N needs reference_app/module<N-1>.
- Course builds are INDEPENDENT across modules: /build-module N reads only reference_app/module<N-1>,
  reference_app/module<N>, and module N's cards/research/DoD - all present once reference apps exist.
- Within a module, the video chain forbids parallel (before/app[K] == after/app[K-1]).
So: parallel ACROSS modules, sequential WITHIN a module. Two phases.

## The enforced pipeline (the canonical shape to bake in)

```
PHASE 1 - SERIAL (per module, in order 1..M):
  /iterative-app-building N   DoD N (HUMAN GATE: confirm video list, approve DoD)
  /build-reference-app N      build real app N (needs reference_app/module<N-1>; serial chain)

PHASE 2 - PARALLEL ACROSS MODULES (after all reference apps exist):
  per module N, independently (parallelizable):
     /run-research-module N   research every video (drives /workflow-plan N -> cards per module)
  then the course runner:
     /workflow-execute (COURSE mode)  -> one git worktree per MODULE, modules run IN PARALLEL;
        inside each module worktree: /build-module N runs SEQUENTIAL (video by video),
           each video built + reviewed + committed (commit-per-video), carry-forward before[K]=after[K-1],
           then per-module final DoD-increment reconcile.
     fan-in: single merger unions the disjoint module_<N>/ dirs into the feature branch.
```

Granularity of parallelism:
- ACROSS modules: PARALLEL (worktree per module). SAFE (disjoint module_<N>/ dirs; modules
  independent once reference apps built).
- WITHIN a module: SEQUENTIAL (video chain). REQUIRED.
- Runtime isolation per module worktree: own venv, no live Gradio launch / distinct ports,
  import-smoke only, no shared mutable state.

## Skill edits to enforce this (FUTURE; documentation/contract only - no build now)

1. `.claude/skills/workflow-execute/skill.md` - add a COURSE mode:
   - Today it is the per-MODULE sequential runner. Add an explicit higher mode: when given the whole
     course (or multiple modules), it fans out one worktree PER MODULE, runs them in PARALLEL, each
     worktree running /build-module SEQUENTIAL internally, each /build-module running /build-video
     SEQUENTIAL. Then fan-in merge of disjoint module dirs.
   - State the two-phase rule: reference apps serial (Phase 1) is a HARD PRECONDITION before the
     module-parallel Phase 2; refuse module-parallel if any module's reference app is unbuilt.
   - State runtime isolation per module worktree.
   - Keep the per-module sequential model (video chain, commit-per-video, per-video codex review,
     final DoD-increment reconcile) EXACTLY as is - that is the inner loop.

2. `.claude/commands/build-module.md` - clarify it is the SEQUENTIAL inner per-module runner that the
   course runner invokes once per module worktree; it does NOT itself parallelize; /build-video is
   sequential within it.

3. `.claude/commands/run-research-module.md` - note research per module is INDEPENDENT and may run in
   parallel across modules (each needs its DoD + reference app); within a module research follows the
   continuity order. It drives /workflow-plan N to emit per-module cards.

4. `.claude/skills/build-reference-app/skill.md` - note the reference-app builds are the SERIAL chain
   (Phase 1) that must complete before the module-parallel Phase 2; each needs the prior reference app.

5. `.claude/skills/iterative-app-building/skill.md` - note DoDs for all modules are authored first
   (Phase 0/1, human-gated) since /build-reference-app and research are pinned to them.

6. (Optional, future) a new `/build-course` orchestrator command that runs Phase 1 serial then drives
   /workflow-execute in COURSE mode for Phase 2. Could be added later; for now fold COURSE mode into
   /workflow-execute and document the sequence.

7. Docs: update docs/06-WORKFLOW-BUILD.md, docs/10-REFERENCE-APP-MODEL.md, docs/00-OVERVIEW.md,
   docs/07-ENFORCED-RULES.md, docs/diagrams/pipeline.mmd to show the two-phase
   (serial reference apps -> parallel modules, sequential within) model.

## Hard rules to add (enforced)
- PARALLELISM IS MODULE-LEVEL ONLY. Never parallelize videos within a module (continuity chain).
- Reference apps are the serial chain; they are a hard precondition for module-parallel builds.
- One worktree per MODULE in Phase 2; each module internally sequential (video by video).
- Commit-per-video and per-video codex review stay inside the per-module sequential loop.
- Per-module final DoD-increment reconcile (already enforced) runs inside each module worktree;
  the course runner fan-in-merges the disjoint module dirs.
- Runtime isolation per module worktree (own venv, no shared port/state).

## NOT in this pass
- No change to the in-flight Module 2 build (stays sequential; let it finish).
- No actual parallel module run now (Axel is doing this course sequentially).
- /build-course command is optional/future; minimum is documenting COURSE mode in /workflow-execute.

## Verification
- Each edited skill states: parallel across modules, sequential within; reference apps serial first.
- AI-tells clean. No contradiction left implying video-level parallelism is allowed.
- pipeline.mmd shows the two phases.
