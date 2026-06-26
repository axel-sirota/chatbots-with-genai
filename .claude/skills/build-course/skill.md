---
name: build-course
description: METASKILL that ORGANIZES the whole course build across modules. It does NOT build anything itself and does NOT fan out a background swarm. For the requested modules it verifies each module's prerequisites (DoD, built reference app, cards, and the wf/module_<N> worktree laid down by /workflow-plan), reports a readiness matrix, then dispatches the build as INDEPENDENT /build-module invocations - one per module, each in its own worktree, sequential inside, parallel across modules. The single entry point between card-generation (/workflow-plan) and per-module building (/build-module). Usage: /build-course <module-list | all> [--parallel N] [--check-only]
argument-hint: "<module-list | all> [--parallel N] [--check-only]"
disable-model-invocation: false
user-invocable: true
---

# build-course (the course-build organizer / metaskill)

The ORGANIZER. It sits between `/workflow-plan` (which produces the per-module cards + worktree) and
`/build-module` (which builds one module's videos sequentially). Its job is to make a multi-module
build orderly and drift-proof WITHOUT re-deriving the methodology each time and WITHOUT the
background-workflow failure mode.

```
/iterative-app-building N -> /build-reference-app N -> /workflow-plan N -> /build-course -> /build-module N
   DoD (spine)                build the real app        cards + worktree    ORGANIZE +        build one
                                                        per module          DISPATCH (HERE)   module
```

## What it IS and IS NOT

IS:
- A readiness CHECKER: per requested module, verify the four hard prerequisites are met.
- A DISPATCHER: launch the build as one `/build-module <N>` per module - independent invocations,
  each entering its own pre-existing `wf/module_<N>` worktree.
- The keeper of the two-axis rule: SEQUENTIAL within a module, PARALLEL between modules.

IS NOT:
- NOT a builder. It writes no course content, slices no app, edits no notebook.
- NOT a background `Workflow({schema})` swarm. The build runs as `/build-module` invocations whose
  durable progress is git commits on each `wf/module_<N>` branch. (The bespoke
  `.claude/workflows/build-module*-sequential.js` runners are DEPRECATED - they died on
  `subagent completed without calling StructuredOutput` and at session boundaries.)
- NOT a worktree creator. `/workflow-plan` lays down `wf/module_<N>` at card time; this skill only
  CHECKS it exists (and points the user at `/workflow-plan` if it does not).

## The two axes (the rule this metaskill enforces)

- **WITHIN a module: SEQUENTIAL.** `/build-module N` builds v1 -> v2 -> ... -> epilogue in ONE
  worktree, commit-per-video, because `before/app[K] == after/app[K-1]` byte-for-byte.
- **BETWEEN modules: PARALLEL, emergent.** Each module owns a disjoint `wf/module_<N>`, so separate
  `/build-module` invocations are independent. Parallelism comes from launching several - there is no
  central fan-out.

## Arguments

- `<module-list | all>` - e.g. `1 2 3`, `2-5`, `6.5`, or `all` (every module with a DoD).
- `--parallel N` - advisory cap on how many modules to build concurrently (default: prompt the user;
  practical default 2-3, bounded by machine + rate limits). This skill does not enforce OS-level
  concurrency; it tells the user the exact commands to run in parallel.
- `--check-only` - run the readiness matrix and STOP (no dispatch). Always safe to run first.

## Step 1 - Resolve the module list + read context

Resolve the argument to a concrete ordered module list. Read `CLAUDE.md` (artifact model, two-axis
rule) once. For `all`, a module is in-scope iff
`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists.

## Step 2 - READINESS MATRIX (the core check)

For each module N, verify the FOUR hard prerequisites (the same gates `/build-module` enforces, run
here up front so the whole batch is vetted before any build starts):

1. **DoD** - `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists.
2. **Reference app built green** - `reference_app/module<N>/medassist/` has real modules AND
   `~/.venv/ai-global/bin/python3 -m pytest reference_app/module<N>/tests/unit -q` passes.
3. **Cards** - `plans/module<N>/tasks/video_<K>.card.yaml` exist for every video and
   `load_wave.py plans/module<N> --json` returns `problems: []`, `overlaps: {}`, continuity intact:
   ```bash
   ~/.venv/ai-global/bin/python3 .claude/skills/workflow-execute/scripts/load_wave.py plans/module<N> --json
   ```
4. **Worktree** - `wf/module_<N>` is registered (`git worktree list`) at a clean base.
5. **Clean base (anti-pollution guard)** - `main` carries ZERO real `module_<N>/` code files (the
   base is a bare `.gitkeep` scaffold like `module_1/`). A prior drifted build committed into `main`
   poisons every slice. Check deterministically:
   ```bash
   git ls-tree -r --name-only main -- module_<N>/ | grep -cE '\.(py|ipynb|html)$'   # MUST be 0
   ```
   Non-zero -> NOT dispatchable: the base is polluted; scrub `module_<N>/` on `main` back to scaffold
   (mirror `module_1/`), recreate `wf/module_<N>`, then re-check. (This is the exact failure that made
   an earlier M2 build unbuildable: 629 drifted files sat committed in `main` and every worktree
   inherited them.)

Also compute each module's RESUME POINT from git (so the matrix shows real remaining work):
```bash
git -C wf/module_<N> log --oneline main..HEAD --grep '^build(m<N> ' | head -1   # last committed video
```

Render the matrix in chat:
```
Module | DoD | RefApp green | Cards (load_wave) | Worktree | Base | Last built | Action
  1    |  ok |    ok        |  ok (problems [])  |   ok     | clean|  v3        | resume at v4
  2    |  ok |    ok        |  ok                |   ok     | clean|  v1        | resume at v2
  3    |  ok |    ok        |  ok                | MISSING  |  -   |  -         | run /workflow-plan 3 first
```
Any module with a missing prerequisite (including a POLLUTED base) is NOT dispatchable - name the
exact command that fixes it (`/iterative-app-building N`, `/build-reference-app N`,
`/workflow-plan N`, or scrub `module_<N>/` on main). If `--check-only`, STOP here.

## Step 3 - DISPATCH PLAN (show, get go, then hand off)

For the dispatchable modules, present the exact build plan and the parallelism shape, then get the
user's go. Dispatch is by INDEPENDENT `/build-module` invocations:

- **Sequentially in this session** (simplest, fully visible): run `/build-module N` for each module in
  turn. Each is itself a foreground sequential per-video loop; the next module starts when the prior
  returns. Use this when the user wants one stream they can watch.
- **In parallel across modules** (the speed path): each module is a SEPARATE process in its OWN
  worktree. Because a single Claude session runs one foreground loop at a time, true module-parallel
  means launching each module as its own process, e.g. in separate shells:
  ```bash
  claude -p "/build-module 1"   # shell A, builds wf/module_1
  claude -p "/build-module 2"   # shell B, builds wf/module_2
  ```
  Disjoint worktrees (`wf/module_1` vs `wf/module_2`) guarantee zero collision. Honor `--parallel N`
  as the cap on how many to launch at once. This skill PRINTS these commands for the user to run; it
  does not silently spawn background processes.

State plainly which mode will run and how many modules concurrently. Get the go. Then either invoke
`/build-module N` here (sequential mode) or hand the user the parallel command set.

## Step 4 - Roll-up report

After the dispatched modules complete (or after handing off the parallel set), summarize: per module,
videos built / total, last commit on `wf/module_<N>`, gate status, and whether the module-level codex
audit + DoD-increment reconcile passed. Remind the user: review each `wf/module_<N>` branch and push
it yourself - this skill (and `/build-module`) never merge to `main` or push.

## Hard rules

1. **Organize + dispatch only.** Never build content; never create worktrees; never run a background
   `Workflow` swarm. The build is `/build-module` invocations; progress is git commits.
2. **Refuse to dispatch an unready module.** All four prerequisites must be green; otherwise name the
   fixing command and skip that module.
3. **Two axes, always.** Sequential within a module (continuity), parallel only between modules
   (disjoint worktrees). Never suggest parallel videos within a module.
4. **Resume-aware.** Show each module's last committed video; dispatched builds resume from there,
   never rebuild committed videos.
5. **The user pushes.** Neither this skill nor `/build-module` merges to `main` or pushes to origin.
6. **Plain ASCII, zero AI-tells** in everything authored (no em/en dash, no Unicode multiply, no bare
   separators in prose).

## Reference
- The planner that produces cards + the worktree: `.claude/skills/workflow-plan/skill.md`.
- The per-module builder it dispatches: `.claude/commands/build-module.md`.
- The card loader / continuity gate: `.claude/skills/workflow-execute/scripts/load_wave.py`.
- The module-scoped worktree helper: `.claude/skills/workflow-execute/scripts/worktree.sh up module_<N>`.
- The deterministic per-video drift gate: `.claude/skills/workflow-execute/scripts/slice_gate.py`.
