---
name: orchestrate-modules
description: ORCHESTRATOR between /workflow-plan and /build-module. For the requested modules it runs each module's build AS A SEQUENTIAL WORKFLOW inside that module's own pre-existing worktree wf/module_<N> - i.e. it launches, per module, the build-module<N>.workflow.js that drives the per-video loop (build video K via /build-video, delegate to /build-slides when the card declares slides, commit, audit video K against its card, advance to K+1 only if it matches, until the last video, then a module audit). Within a module the videos are SEQUENTIAL (before/app[K] == after/app[K-1]); ACROSS modules the per-module workflows are independent (disjoint worktrees) so several can run at once. It does NOT build content itself, does NOT create worktrees, and does NOT re-derive the per-video methodology - it only dispatches the per-module sequential workflows. Usage: /orchestrate-modules <module-list | all> [--parallel N] [--check-only]
argument-hint: "<module-list | all> [--parallel N] [--check-only]"
disable-model-invocation: false
user-invocable: true
---

# orchestrate-modules (the per-module build orchestrator)

The ORCHESTRATOR. It sits between `/workflow-plan` (which produces the per-module cards + the
`wf/module_<N>` worktree + the per-module `TRANSITION.md` and `build-module<N>.workflow.js`) and the
actual per-video building. Its one job: for each requested module, RUN that module's build as a
SEQUENTIAL WORKFLOW inside the module's own worktree. Nothing more.

```
/iterative-app-building N -> /build-reference-app N -> /workflow-plan N -> /orchestrate-modules -> (per-video build loop)
   DoD (spine)                build the real app        cards + worktree    RUN /build-module        build-module<N>.workflow.js
                                                        + TRANSITION.md      per module, as a         drives /build-video +
                                                        + workflow.js        sequential workflow      /build-slides + audit
```

## What it IS and IS NOT

IS:
- A DISPATCHER: per requested module, launch the module's sequential build workflow in its worktree.
- A readiness CHECKER: confirm each module's prerequisites before dispatch (DoD, reference app, cards,
  worktree, and the authored `build-module<N>.workflow.js` + `TRANSITION.md`).
- The keeper of the two-axis rule: SEQUENTIAL within a module, INDEPENDENT (parallel-capable) across.

IS NOT:
- NOT a builder. It writes no course content, slices no app, edits no notebook, builds no slides.
- NOT a worktree creator. `/workflow-plan` lays down `wf/module_<N>`; this skill only CHECKS it.
- NOT a re-derivation of the per-video loop. The loop lives in each module's
  `build-module<N>.workflow.js` (authored from the module's cards + DoD). This skill just runs it.

## The two axes (the rule this orchestrator enforces)

- **WITHIN a module: SEQUENTIAL.** `build-module<N>.workflow.js` builds v1 -> v2 -> ... -> epilogue in
  ONE worktree, commit-per-video, because `before/app[K] == after/app[K-1]` byte-for-byte. The per-video
  step is: build video K (`/build-video K`, delegating to `/build-slides <N> K` when the card declares
  slides) -> commit `build(m<N> K)` -> audit video K against its card (deterministic `slice_gate.py`
  drift gate + a teaching-layer review) -> advance to K+1 only if it matches, else STOP at that video.
- **ACROSS modules: INDEPENDENT.** Each module owns a disjoint `wf/module_<N>`, so the per-module
  workflows share no state. They can run concurrently (each is its own background Workflow run), bounded
  by `--parallel N`. There is no central fan-out of videos - the parallelism is between whole modules.

## The build is a WORKFLOW (why, and the reliability contract)

Each module's build runs as a dynamic Workflow (`build-module<N>.workflow.js`), NOT a foreground loop
and NOT a hand-driven sequence. The workflow is keyed on GIT COMMITS, not on a subagent's return:
- Each video is COMMITTED before its audit, so the commit is the durable checkpoint.
- The per-video `agent()` calls are wrapped so a skipped StructuredOutput (the failure that aborted
  earlier naive runs) resolves to a null result the script tolerates - the run reads git + the gate
  JSON on disk to decide continue/stop, never the agent's terminal call.
- Resume = the last `build(m<N> K)` commit on `wf/module_<N>`; a re-launch continues from K+1 and never
  rebuilds a committed video. A session-boundary death loses at most the in-flight (uncommitted) video.

## Arguments

- `<module-list | all>` - e.g. `1 2 3`, `2-5`, `6.5`, or `all` (every module with a DoD + an authored
  `build-module<N>.workflow.js`).
- `--parallel N` - how many module workflows to run concurrently (default 2-3, bounded by machine +
  rate limits). Each module is its own background Workflow run; this is the across-modules axis.
- `--check-only` - run the readiness matrix and STOP (no dispatch). Always safe to run first.

## Step 1 - Resolve the module list + read context

Resolve the argument to a concrete ordered module list. Read `CLAUDE.md` (artifact model, two-axis
rule) once. For `all`, a module is in-scope iff
`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists AND its
`wf/module_<N>/.claude/workflows/build-module<N>.workflow.js` exists.

## Step 2 - READINESS MATRIX (the core check)

For each module N, verify the prerequisites (the same gates the per-module workflow enforces, run here
up front so the whole batch is vetted before any build starts):

1. **DoD** - `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists.
2. **Reference app built green** - `reference_app/module<N>/medassist/` has real modules AND
   `~/.venv/ai-global/bin/python3 -m pytest reference_app/module<N>/tests/unit -q` passes.
3. **Cards** - `plans/module<N>/tasks/video_<K>.card.yaml` for every video and
   `load_wave.py plans/module<N> --json` returns `problems: []`, `overlaps: {}`, continuity intact:
   ```bash
   ~/.venv/ai-global/bin/python3 .claude/skills/workflow-execute/scripts/load_wave.py plans/module<N> --json
   ```
4. **Worktree** - `wf/module_<N>` is registered (`git worktree list`).
5. **Authored runner** - `wf/module_<N>/.claude/workflows/build-module<N>.workflow.js` AND
   `wf/module_<N>/plans/module<N>/TRANSITION.md` exist (produced upstream). Missing -> the module is
   not dispatchable: author them first (the per-module author step) or run `/workflow-plan <N>`.

Also compute each module's RESUME POINT from git (so the matrix shows real remaining work):
```bash
git -C wf/module_<N> log --oneline main..HEAD --grep '^build(m<N> ' | head -1   # last committed video
```

Render the matrix in chat:
```
Module | DoD | RefApp green | Cards (load_wave) | Worktree | Runner.js | Last built | Action
  1    |  ok |    ok        |  ok (problems [])  |   ok     |   ok      |  v3        | resume at v4
  2    |  ok |    ok        |  ok                |   ok     |   ok      |  -         | start at v1
  7    |  ok |    ok        |  ok                |   ok     | MISSING   |  -         | author build-module7.workflow.js first
```
Any module with a missing prerequisite is NOT dispatchable - name the exact fix. If `--check-only`,
STOP here.

## Step 3 - DISPATCH (run each module's sequential workflow in its worktree)

For the dispatchable modules, present the dispatch plan (which modules, the `--parallel N` shape, each
module's resume point) and get the user's go. Then dispatch by LAUNCHING each module's authored
workflow as a background Workflow run:

```
Workflow({ scriptPath: "<repo>/wf/module_<N>/.claude/workflows/build-module<N>.workflow.js" })
```

- Launch up to `--parallel N` module workflows at once (the across-modules axis). Each runs in its own
  `wf/module_<N>` worktree on its own branch, so they never collide.
- Each module workflow is itself STRICTLY SEQUENTIAL inside (the within-module axis): it builds v1..vN
  in order, commit-per-video, audit-vs-card per video, STOP at the first drift.
- If a module already has build commits, its workflow RESUMES from the last committed video (it does
  not rebuild). To resume a specific prior run, use
  `Workflow({ scriptPath, resumeFromRunId: "<runId>" })`.
- Do NOT re-implement the per-video loop here and do NOT drive `/build-video` directly - the module's
  workflow.js owns that. This skill only launches and tracks.

State plainly which modules launched, their run IDs, and the per-module resume points. When more
modules remain than `--parallel N`, launch the first N and note the queue; launch the next as runs
free up (or hand the user the remaining launch commands).

## Step 4 - Track + roll-up report

Track each module workflow to completion (a Monitor on the `build(m<N> ...)` commits per branch, or the
workflow's own completion notification). On completion, summarize per module: videos built / total, the
last commit on `wf/module_<N>`, per-video gate status (drift + teaching), where it STOPPED if it did,
and whether the module-level audit + DoD-increment reconcile passed. Remind the user: review each
`wf/module_<N>` branch and push it yourself - neither this skill nor the per-module workflow merges to
`main` or pushes.

## Hard rules

1. **Dispatch only.** Never build content; never create worktrees; never re-derive the per-video loop.
   The build is the per-module `build-module<N>.workflow.js`; this skill launches and tracks it.
2. **Refuse to dispatch an unready module.** All prerequisites (incl. the authored workflow.js +
   TRANSITION.md) must be green; otherwise name the fix and skip that module.
3. **Two axes, always.** SEQUENTIAL within a module (the continuity chain forbids parallel videos),
   INDEPENDENT across modules (disjoint worktrees). Never run a module's videos in parallel.
4. **Git-keyed + resumable.** Each module workflow commits per video and resumes from the last commit;
   a skipped StructuredOutput never aborts a run (the script tolerates a null agent result).
5. **The user pushes.** Neither this skill nor any per-module workflow merges to `main` or pushes.
6. **Plain ASCII, zero AI-tells** in everything authored (no em/en dash, no Unicode multiply, no bare
   separators in prose).

## Reference
- The planner that produces cards + the worktree: `.claude/skills/workflow-plan/skill.md`.
- The per-module runner this dispatches: `wf/module_<N>/.claude/workflows/build-module<N>.workflow.js`
  (authored from the module's cards + DoD) and its brief `plans/module<N>/TRANSITION.md`.
- The per-video build command the runner calls: `.claude/commands/build-video.md`.
- The slides skill the build delegates to: `.claude/skills/build-slides/skill.md`.
- The deterministic per-video drift gate the audit runs: `.claude/skills/workflow-execute/scripts/slice_gate.py`.
- The card loader / continuity gate: `.claude/skills/workflow-execute/scripts/load_wave.py`.
- The module-scoped worktree helper (used by /workflow-plan): `.claude/skills/workflow-execute/scripts/worktree.sh up module_<N>`.
