# MedAssist pipeline - exhaustive handoff (2026-06-25)

Repo: `~/repos/chatbots-with-genai` (Dometrain MedAssist course, NOT SDD/kryla).
Branch: `main` @ `ac5220c`. Working tree clean. Only `main` worktree; zero `wf/*` branches.
**main is ~298 commits ahead of origin - Axel pushes; the agent never pushes/merges to origin.**

This documents EVERYTHING done across the recent sessions: what was built, every workflow authored,
every script/skill modification, the bugs found and fixed, and exactly what remains.

---

## 1. WHERE THE PIPELINE STANDS (the spine -> app -> research -> cards -> build chain)

Per-module pipeline (canonical order):
```
/iterative-app-building N  ->  /build-reference-app N  ->  /run-research-module N  ->  /workflow-plan N  ->  /build-module N
   DoD (spine)                 build the real app          research every video        cards (vs DoD)       slice course videos
```

Status of each phase, per module (all on `main`):

| Module | DoD | Reference app (built+green) | Research plans | Cards | Transitions |
|--------|-----|------------------------------|----------------|-------|-------------|
| 1   | yes | yes | 7  | 7  | 7  |
| 2   | yes | yes | 13 | 13 | 13 |
| 3   | yes | yes | 10 | 10 | 10 |
| 4   | yes | yes | 13 | 13 | 13 |
| 5   | yes | yes | 12 | 12 | 12 |
| 6   | yes | yes | 11 | 11 | 11 |
| 6.5 | yes | yes | 2  | 2  | 2  |
| 7   | yes | yes | 9  | 9  | 9  |
| 8   | yes | yes | 12 | 12 | 12 |

- **Phase 1 (reference apps): COMPLETE.** M1-M8 + M6.5 all built and green (the serial inherit chain).
  M8 was the only genuine from-scratch build this stretch (AWS capstone: Dockerfile, deploy/, full
  terraform/ stack, health.py, smoke tests). M6.5 and M7 were re-verifies.
- **Research: COMPLETE.** 89 per-video plans on main (M3-M8 freshly re-researched this stretch via
  kryla wsk; M1/M2 already existed). All passed /verify-research.
- **Cards: COMPLETE.** 89 task cards + 89 transitions on main. Authored one-Opus-agent-per-video.
- **`load_wave.py` continuity gate: PASSES with 0 problems for every module (2-8).** The cards are
  runner-ready. (The earlier worry about app_artifact in/out coupling drift did NOT materialize as a
  hard gate failure - load_wave reports 0 problems across the board. No reconcile pass needed.)

**NEXT STEP: the build phase has not run.** `/build-module N` (drives `/workflow-execute`) to slice
the course before/after videos FROM the built reference apps. Nothing in `module_<N>/video_<K>/` is
built yet for M2-M8 (only research/cards/reference-apps exist).

---

## 2. THE TWO-PHASE ORCHESTRATION MODEL (decided + documented this stretch)

Two SEPARATE axes of parallelism - do not conflate:

- **Axis 1 - videos within a module: ALWAYS SEQUENTIAL.** The continuity chain
  `before/app[K] == after/app[K-1]` byte-for-byte forbids parallel videos (each would reconstruct
  before/app instead of carrying it forward -> the drift that bit M2). `/build-module` is sequential
  inside; `/build-video` is sequential within it.
- **Axis 2 - whole modules against each other: PARALLEL-SAFE (COURSE mode), but run SEQUENTIALLY for
  this course.** Module worktrees are disjoint (`module_3/...` vs `module_5/...`), and each module's
  start point is the already-built reference app on disk, so modules are independent. Capability
  exists (one worktree per module) but Axel chose sequential module builds because of repeated
  session-stream limits.

Drift defenses (both built this stretch):
1. **Two-gate per-video review** - `slice_gate.py` (deterministic GATE 1) runs FIRST, codex (GATE 2)
   SECOND. The deterministic gate checks checkpoint-equality vs the reference app + delta-scope (AST)
   + continuity + tests. Reason: the LLM critic has NEGATION BLINDNESS - it underweights
   equality/"nothing else" constraints, so it passed drifted slices. Equality/scope = deterministic,
   never the Critic.
2. **Final DoD-increment reconcile** at module end (the "audit vs the app at that point").

---

## 3. EVERY WORKFLOW AUTHORED (`.claude/workflows/`)

Research + cards (this stretch):
- **`research-modules-3-onward.js`** - sequential modules 3,4,5,6,6.5,7,8; batches of 3 within each
  module; every agent uses kryla wsk (tavily->serper, keys from `~/.claude/.env`), NEVER native
  WebSearch/WebFetch; per-video HEAD worktree, /run-research-video + /verify-research, commit on wf
  branch. RAN: 69 agents, 67/69 succeeded; M4 v1/v2 failed (transient API drop) and kept last
  session's valid plans.
- **`research-m4-v1-v2-retry.js`** - retry for the 2 failed M4 videos (both retries also failed on
  the same transient error; the existing M4 v1/v2 plans were already complete + verified, so no
  rework needed).
- **`module-research-swarm.js`** - generic per-module research swarm (batches of 3); defensive
  `args` JSON.parse.
- **`cards-m2-m8-per-video.js`** - the per-video card emitter: ONE Opus subagent per video, batches
  of 5, reads the video research plan + the BUILT reference app code to extract EXACT
  app_artifact_in/out symbols, writes card + transition, commits on its own wf branch. (Two stopped
  runs `wf_cf6de077-bde` / `wf_fb5228bb-ad9` partially landed; superseded by the clean
  `cards-sequential-batch3` run.)
- **`cards-sequential-batch3.js`** - the run that actually completed all cards (modules sequential
  M2-M8, batch-of-3, Opus-authored, commit-per-batch). Produced commits `f42ba5f` (M2),
  `b25f305` (M3-M8), `ac5220c` (M2 symbol normalization).

Build (sequential, two-gate; from earlier in the session):
- **`m2-build-sequential.js`**, **`m3-build-sequential.js`** - per-video build -> GATE 1 slice_gate
  -> GATE 2 codex -> next; commit-per-video; before/app[K] carried byte-for-byte from after/app[K-1];
  final DoD-increment reconcile. Both wired to run slice_gate.py FIRST (deterministic), codex only if
  it passes.
- **`wave-execute.js`**, **`m2-build-swarm.js`** - older wave/swarm runners (the build engine).

---

## 4. EVERY SCRIPT / SKILL MODIFICATION

Scripts in `.claude/skills/workflow-execute/scripts/`:
- **`slice_gate.py`** (NEW this session, the deterministic GATE 1) - stdlib-only. Checks per video K:
  checkpoint-equality (after/app == reference snapshot, or declared-files-vs-HEAD fallback),
  delta_scope (AST: added/changed files+symbols == DoD-declared set), continuity (before[K]==
  after[K-1]), tests (pytest green). Emits JSON {checkpoint_ok, delta_scope_ok, continuity_ok,
  tests_ok, problems, soft_notes}. Exit 0=pass, 2=fail, 3=bad input. RUNTIME_EXCLUDES =
  {__pycache__, .deepeval, .pytest_cache, .ipynb_checkpoints, .DS_Store}. PROVEN: caught the known
  M2 v3 `client.py` leak (delta_scope_ok:false) that codex missed.
- **`worktree.sh`** (FIXED this session, commit `3c690ee`) - two root-cause bugs eliminated:
  (1) NESTING: `ROOT` used `git rev-parse --show-toplevel` which returns the CURRENT worktree on
      cwd-drift -> new worktrees nested inside other worktrees. FIX: resolve ROOT to the FIRST entry
      of `git worktree list --porcelain` (always the main repo).
  (2) STALE BASE: `git worktree add ... HEAD` branched from a possibly-stale HEAD. FIX: branch from
      `main` (resolved to a concrete SHA) + a path-sanity guard that refuses if the worktree did not
      land under `<main>/wf/`.
  Proven end-to-end: `up` from main AND from inside a drifted worktree both land correctly.
- **`load_wave.py`** - the runner's card reader (consumes `plans/module<N>/tasks/*.card.yaml`).
  Passes 0 problems for all modules now.
- **`gen_transition.py`** - transition writer that shells out to load_wave (consumes cards).

Skills modified for the two-gate model:
- **`workflow-execute/skill.md`** - per-video REVIEW step rewritten to TWO GATES (deterministic
  slice_gate FIRST, codex SECOND); hard rule added (equality/scope/negation = deterministic, never
  the Critic); slice_gate.py added to the reference-scripts list as ported.
- **`build-video.md`** + **`build-module.md`** - two-gate acceptance documented; "carve from the
  reference app, do not rebuild" rule.
- Earlier DoD-spine hard gates across `workflow-plan/skill.md`, `run-research-module.md`,
  `build-video.md`, `build-module.md`, `iterative-app-building/skill.md`.
- **`build-reference-app/skill.md`** (NEW earlier this session) - builds the whole real app per
  module against its DoD, sequentially; hard prereq for build-module/build-video.

Docs (`docs/`):
- `06-WORKFLOW-BUILD.md` + `07-ENFORCED-RULES.md` - two-gate model + negation-blindness rationale,
  module-level-parallelism-only rule, the gates table.
- `00,01,02,03,09,10` + `diagrams/pipeline.mmd`, `worktree-swarm.mmd` - the two-phase model, DoD
  spine, reference-app build-then-slice model.

M8 reference app (built this session): `reference_app/module8/` - Dockerfile (ECS, port 7860),
`.dockerignore`, `medassist/health.py`, `deploy/build_and_push.sh`, full `terraform/` stack
(provider/backend with `use_lockfile`, variables, vpc, ecs_cluster, ecs_service, alb, secrets, iam,
monitoring, outputs), `RUNBOOK.md`, `medassist/deploy/prod_probe.py`, `tests/smoke/*`. 28 smoke
pass; 164 inherited unit pass; terraform validate+fmt green. DoD offline V-rows ticked; live-cloud
rows left for on-camera.

---

## 5. WEB RESEARCH ENFORCEMENT (kryla wsk)

ALL web search/fetch in the research workflows uses kryla wsk, NOT native WebSearch/WebFetch:
- CLI: `python -m kryla_shared.wsk_search <query> [n] [--hard]` and `wsk_fetch` (in `~/repos/kryla`).
- Backend ladder: linkup -> tavily -> serper -> ddgs. Keys in `~/.claude/.env`:
  `TAVILY_API_KEY` + `SERPER_API_KEY` both present (verified; tavily picked first).
- The grep for `^TAVILY` earlier falsely missed the key (anchoring); it IS set.

---

## 6. BUGS FOUND + FIXED THIS STRETCH

1. **worktree stale-base + nesting** (worktree.sh) - fixed `3c690ee` (see section 4). Recurred for
   M5 v9 / M8 v6 research (2 of 69) before the fix; recovered by cherry-picking just the plan files.
2. **Card path chaos** - some card agents wrote `plans/module_2/tasks/` (underscore) vs canonical
   `plans/module2/tasks/`; the underscore copies were uncommitted working-tree files only, never
   merged. Canonical cards are what landed on main.
3. **NEGATION BLINDNESS** (the core finding) - the LLM critic passes drifted slices; fixed by the
   deterministic-gate-first two-gate model + slice_gate.py.
4. **DoD prose vs reality drift** - M6.5 DoD says "langfuse v3 / 145 passed" but the built app uses
   v4.11.0 / 141 passed (the code is correct; only the DoD prose is stale). M8 DoD says S3+DynamoDB
   lock but the build uses `use_lockfile` (current best practice, Axel approved).
5. **API connection drops** killed M4 v1/v2 research retries (transient, not logic). Their existing
   plans were already complete + verified.

---

## 7. GIT / CLEANUP STATE

- Branch `main` @ `ac5220c`, working tree clean, single worktree, 0 wf branches.
- ~298 commits ahead of `origin/main`. **Axel pushes** (the agent never pushes or merges to origin).
- Earlier cleanup deleted ~27 stale worktrees + all stale wf branches + the pre-organization
  `build/module-3` branch (superseded drifted M3 slices). `.gitignore` excludes `.worktrees/` + `wf/`.

---

## 8. WHAT REMAINS (the actual next work)

1. **BUILD PHASE - the big one.** `/build-module N` for M2-M8 (drives `/workflow-execute`): slice the
   course `module_<N>/video_<K>/{before,after}/{app,notebooks,slides}` FROM the built reference apps,
   sequentially per video, two-gate per video (slice_gate -> codex), commit-per-video, final
   DoD-increment reconcile. Run modules sequentially (Axel's call, due to stream limits). One worktree
   per module via the FIXED worktree.sh.
2. **Diagrams** - `/build-diagrams` fills each `<!-- DIAGRAM -->` placeholder per video.
3. Optional: update the stale DoD prose lines (M6.5 v3->v4 / 145->141; M8 DynamoDB->use_lockfile).
4. Push to origin (Axel).

Resumable workflow runs (same-session only, now stale): the card runs are DONE - do not resume them.
