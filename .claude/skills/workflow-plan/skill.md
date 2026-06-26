---
name: workflow-plan
description: PLAN one course MODULE for the SEQUENTIAL build. For the given module, runs /run-research-video (+ /verify-research) for EVERY video, emits one task card + one transition prompt per video into plans/module_<N>/, AND lays down the per-module git worktree wf/module_<N> (off main, venv/.env symlinked) as its end state. Research is a HARD precondition; this skill is the only thing that produces the cards /build-module requires. Videos own disjoint files but build SEQUENTIALLY (before/app[K] == after/app[K-1] byte-for-byte forbids per-video parallelism); parallelism is BETWEEN modules (separate /build-module invocations, disjoint worktrees). Two human gates: confirm the video list, then approve the cards. Usage: /workflow-plan <module-number-or-slug>
argument-hint: "<module-number-or-slug>"
disable-model-invocation: false
user-invocable: true
---

# workflow-plan (course module planner)

The PLANNER half. Turns ONE course MODULE into the per-video cards + a per-module worktree that
`/build-module` builds SEQUENTIALLY (one video at a time, commit-per-video). One module per plan dir;
parallelism is BETWEEN modules (separate `/build-module` invocations on disjoint worktrees), never
between videos of the same module.

## Where this sits in the module pipeline

```
  DoD (SPINE)              RESEARCH                AUDIT                 CARDS              BUILD
  /iterative-app-building->/run-research-module -->/verify-research  -->/workflow-plan -->/build-module
  DEFINITION_OF_DONE_N     (worktree per video)    (14 checks/plan)     (YOU ARE HERE)    (/workflow-execute)
                           reads the DoD           continuity reconcile reads the DoD     master merges
```

This skill runs AFTER every video's research plan exists and passed `/verify-research`, and BEFORE
the build swarm. It READS the module's DoD
(`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`) as the authoritative video list +
continuity chain, consumes `plans/module<N>/video_<K>.md`, and emits the cards + transitions the
runner needs. It builds NOTHING. The DoD is the spine: the cards are validated against it. For the full from-scratch walkthrough (Module 2 worked example, the
one-page command sequence, and a step-by-step of what this skill does), see
`docs/09-NEW-MODULE-FROM-SCRATCH.md`. For the build-phase caveat see `docs/06-WORKFLOW-BUILD.md`.

The course structure this assumes:

```
module  ->  many videos  ->  each video has its OWN research plan and its OWN before/after build
```

The course builds ONE application, MedAssist, incrementally. Each video advances the same app: it
ships a full runnable `before/app` (== prior video's `after/app`) and a full runnable `after/app`,
plus the sub-folders it uses ({app, notebooks, slides}).

`$ARGUMENTS` = `<module-number-or-slug>`. The plan lands in `plans/module_<N>/`.

## What this skill does (the contract)

For the named module:
1. Determine the module's video list (from `new_version/plans/MedAssist_Module_*.md` and/or
   `plans/module<N>/INDEX.md`).
   **[HUMAN GATE 1]** show the video list; the user confirms/edits it before any research runs.
2. For EVERY video in the module, run `/run-research-video <K>` then `/verify-research <K>`.
   This produces `plans/module<N>/video_<K>.md` per video. Research is MANDATORY and is the whole
   point of the planner - `/workflow-execute` REFUSES to run if these research plans / cards are
   missing.
3. Emit one **task card** + one **transition prompt** per video so each build agent can work
   independently in its own git worktree.
4. Emit `plans/module_<N>/INDEX.md` summarizing the swarm.
   **[HUMAN GATE 2]** the user approves the cards before hand-off to the runner.

## Why there are no DDL / conflict mechanics here (and why videos are SEQUENTIAL, not parallel)

In a software epic the planner must detect schema collisions because parallel tasks touch shared
files. In THIS course every video owns disjoint files:

```
module_<N>/video_<K>/before/
module_<N>/video_<K>/after/
plans/module<N>/video_<K>/diagrams/
```

No two videos write the same path, so `overlaps` is `{}` (a non-empty `overlaps` means the
disjoint-files invariant was violated) - the cards stay collision-free.

BUT disjoint files do NOT make the videos parallel. The build is SEQUENTIAL within a module because
`before/app[K]` must equal `after/app[K-1]` BYTE-FOR-BYTE: video K's before/app is COPIED from the
just-built video K-1 after/app, so video K cannot start until K-1 is built. A parallel agent would
have to GUESS the intermediate app state, and independent guesses drift (we proved this). So:
- WITHIN a module: videos build SEQUENTIALLY (v1 -> v2 -> ... -> epilogue), in ONE worktree
  `wf/module_<N>`, commit-per-video. The continuity chain is satisfied by construction at BUILD time
  (each video literally consumes the prior video's output), not merely recorded at research time.
- BETWEEN modules: PARALLEL. Each module has its OWN disjoint worktree `wf/module_<N>`, so separate
  `/build-module K` invocations run concurrently with no shared state. That is the only parallelism.

The `app_artifact_in`/`app_artifact_out` recorded on each card is the continuity contract the build
and the deterministic drift gate (`slice_gate.py`) enforce per video; `overlaps: {}` only guarantees
the cards are file-disjoint, never that videos may build in parallel.

## The output contract - `plans/module_<N>/`

```
plans/module_<N>/
  INDEX.md                       # the swarm summary: video list, per-video card+transition, run command
  tasks/video_<K>.card.yaml      # one card per video (the machine contract the runner reads)
  transitions/video_<K>.md       # one transition/context prompt per video (handed to each build agent)
```

(The per-video RESEARCH plans live at `plans/module<N>/video_<K>.md` - the cards point to them. The
per-video diagrams live at `plans/module<N>/video_<K>/diagrams/`.)

## The pipeline

### Step 1 - HARD GATE on the DoD, then determine the module's videos  [HUMAN GATE 1]
FIRST: confirm `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists (6.5 -> dir
`reference_app/module6_5/`). If it does NOT, STOP and say:

> No DoD for module <N>. Run `/iterative-app-building <N>` first. The DoD is the spine; the cards are
> validated against it and cannot be emitted without it.

This is a REFUSAL, not a warning. Read the DoD's by-video summary table - it is AUTHORITATIVE for the
video list (titles, slugs, NO-APP-DELTA flags) and the continuity chain (each video's app delta +
app_artifact in/out). For N>1, read module N-1's DoD rollup (M<N-1>-I) for the inherited symbols; the
first video's `app_artifact_in` must equal that inherited set (DoD-to-DoD inheritance). Cross-check
against `new_version/plans/MedAssist_Module_*.md` and any existing `plans/module<N>/INDEX.md`; if they
disagree with the DoD, the DoD wins, but FLAG the discrepancy.

List the videos (number, slug, title, one-line capability, app_artifact in/out, in continuity-chain
order) and state explicitly that the list MATCHES DoD module <N>. If anything does not match, STOP,
show the diff, and reconcile (fix the DoD via `/iterative-app-building` or correct the derivation)
before continuing. Show the list. The user confirms or edits it. Do NOT run any research until
ratified. Video counts per module are NOT fixed in advance - take the count from the DoD, do not
hardcode it.

### Step 2 - Research every video (MANDATORY)
For each confirmed video, in video order (so the app-artifact continuity chain is well-defined):
1. Invoke `/run-research-video <K>` - this runs the 5 TDD research cycles and writes
   `plans/module<N>/video_<K>.md` (app-delta + slides outline + per-cell concept-notebook plan +
   diagram index + app_artifact in/out).
2. Invoke `/verify-research <K>` - it must PASS. If it fails, fix the plan (or re-run research)
   before moving on. A video with a failing research plan does NOT get a card.

Record, per video, the app artifact carried IN and produced OUT (read it from the video plan's
Context section) so the cards capture the continuity chain.

### Step 3 - Emit one CARD per video
Every video becomes `plans/module_<N>/tasks/video_<K>.card.yaml`. Use the frozen card schema exactly
(field names in this order, no extra fields):
```yaml
id: m<N>-v<K>                                   # stable, format "m<N>-v<K>"
title: "Video <K>: <Title>"
type: video
module: <N>
video: <K>
slug: <video_slug>
research_plan: plans/module<N>/video_<K>.md     # MUST exist + have passed /verify-research
build_command: "/build-video <K>"
files_owned:                                    # disjoint from every other video -> parallel-safe
  - module_<N>/video_<K>/before/
  - module_<N>/video_<K>/after/
  - plans/module<N>/video_<K>/diagrams/
app_artifact_in:  [<names carried in from video K-1's after/app>]   # [] for the first video
app_artifact_out: [<names this video produces in its after/app>]
sub_folders: [<which of app, notebooks, slides EXIST this video>]   # omit any sub-folder not used
```

Filled example:
```yaml
id: m1-v2
title: "Video 2: Semantic search vs keyword search"
type: video
module: 1
video: 2
slug: semantic_search
research_plan: plans/module1/video_2.md
build_command: "/build-video 2"
files_owned:
  - module_1/video_2/before/
  - module_1/video_2/after/
  - plans/module1/video_2/diagrams/
app_artifact_in:  [medassist_app, keyword_retriever]
app_artifact_out: [medassist_app, semantic_retriever]
sub_folders: [app, notebooks, slides]
```

`sub_folders` notes:
- a slides-only opening demo: `sub_folders: [slides]`, `app_artifact_in: []`, `app_artifact_out: []`.
- a pure Gradio-wiring video: `sub_folders: [app]` (no notebooks, no slides built).
The build touches ONLY the sub-folders listed; it never invents new ones.

Cards are a REVIEW ARTIFACT - the user ratifies them at Gate 2.

### Step 4 - Emit one TRANSITION prompt per video
Every video gets `plans/module_<N>/transitions/video_<K>.md` - the self-contained context a build
agent needs to work in its own worktree with no other context:
- The video number, slug, title, and its research plan path (`plans/module<N>/video_<K>.md`)
- The app artifact it carries IN (by exact name) and must produce OUT
- The sub_folders that exist for this video (so the agent builds only those)
- The exact instruction: run `/build-video <K>` in BLANKET-GO mode (autonomous swarm: build straight
  through, no human 5-cell checkpoints), still running validation + the AI-tells scan at every batch
- The files it owns (and that it must touch ONLY those files):
  `module_<N>/video_<K>/before/`, `module_<N>/video_<K>/after/`, `plans/module<N>/video_<K>/diagrams/`
- The self-verify it must pass before reporting done: AI-tells clean; before notebook teaching cells
  are bare `# None` with runnable setup cells; after notebook every `# None` filled + runnable;
  before/after notebooks cell-for-cell parity; `before/app` runs and equals prior video's `after/app`
  byte-for-byte; `after/app` runs; Beat-4 references `app_artifact_in` by exact name

### Step 5 - Emit INDEX.md  [HUMAN GATE 2]
Write `plans/module_<N>/INDEX.md`: the module title, the video list with each card + transition path,
the app-artifact continuity chain across videos (and the `before/app` == prior `after/app`
invariant), a note that videos are built SEQUENTIALLY inside the module (the continuity chain forbids
per-video parallelism; parallelism is BETWEEN modules only), and the run command
(`/build-module <N>`). Show it. The user approves the cards before hand-off.
`plans/module<N>/INDEX.md` is owned and updated by the module orchestrators.

### Step 6 - Lay down the per-module WORKTREE (the end state)  [after Gate 2 approval]
This skill's END STATE is: the cards/transitions/INDEX on disk AND one git worktree per module
already created. `/build-module` NEVER creates worktrees - it ENTERS this pre-existing one. After the
cards are approved, create the module-scoped worktree off `main`:
```bash
bash .claude/skills/workflow-execute/scripts/worktree.sh up module_<N>
```
This creates `wf/module_<N>` (branch `wf/module_<N>`, off a concrete `main` sha), symlinks the venv
(`~/.venv/ai-global`) and keys (`~/.claude/.env`), leaves the tracked `assets/` (no nesting), and
git-excludes the symlinks. It is idempotent (re-running re-ensures the symlinks). The cards live on
`main` and are visible inside the worktree's checkout. Confirm `git worktree list` shows
`wf/module_<N>` at the `main` sha, clean. ONE worktree per module is what makes the build phase
parallel-across-modules: each `/build-module K` enters its own disjoint `wf/module_K`.

## Hand-off to the builder
When `plans/module_<N>/` is ratified, every video's `/verify-research` passed, AND `wf/module_<N>`
exists: hand off to `/build-module <N>` (the foreground, resumable, git-commit-driven sequential
builder). It enters `wf/module_<N>`, reads the cards (research_plan, build_command, files_owned,
app_artifact_in, sub_folders) - it does NOT re-derive them and does NOT re-run research - and builds
the videos sequentially (build -> commit -> drift-gate -> codex audit -> next), resumable from the
last committed video. To build several modules at once, run `/build-module K` and `/build-module K+1`
as separate invocations (each in its own worktree) - that is the only parallelism. The legacy
`/workflow-execute` runner is superseded by `/build-module` for the build; see its skill for the
historical sequential-runner notes.

### load_wave.py - the .plan the runner consumes
`load_wave.py --json` emits exactly `{ "plan": <PLAN>, "problems": [<str>...] }`. A non-empty
`problems` array means UNSAFE TO RUN and the runner must NOT start. `<PLAN>` has EXACTLY these 4 keys
(no schema_tasks/consume_tasks split, no expect_migrations, no dod_tests, no lock_groups, no
ordering_edges):

```
module        int                  the module number <N>
videos        list[video-object]   one per video, in video order (continuity-chain order)
merge_order   list[str]            video ids in the order the master merges (default = video order)
overlaps      object               {} always (videos own disjoint files; non-empty => invariant violated)
```

Each video-object has EXACTLY these 7 keys (mirrors the card 1:1):
```
id                string       "m<N>-v<K>"
slug              string       <video_slug>
research_plan     string       plans/module<N>/video_<K>.md
build_command     string       "/build-video <K>"
files_owned       list[str]    [module_<N>/video_<K>/before/, module_<N>/video_<K>/after/, plans/module<N>/video_<K>/diagrams/]
app_artifact_in   list[str]    names carried in from video K-1
app_artifact_out  list[str]    names this video produces
```

The master cross-video property check: `before/app` of video K == `after/app` of video K-1
byte-for-byte, and video K `app_artifact_in` == video K-1 `app_artifact_out`.

## Hard rules
1. **The DoD is the spine (HARD GATE).** `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`
   must exist before any card is emitted (hard refusal if missing). The card video list, titles,
   NO-APP-DELTA flags, and `app_artifact_in`/`app_artifact_out` are VALIDATED against the DoD; the DoD
   is authoritative for the video list + continuity chain. For N>1 the first video's `app_artifact_in`
   equals module N-1's DoD rollup (M<N-1>-I) inherited symbols. Mismatch -> stop and reconcile.
2. **Two human gates** - confirm the video list (G1), approve the cards (G2).
3. **Research is mandatory and happens HERE.** Every video card points to a
   `plans/module<N>/video_<K>.md` that exists and passed `/verify-research`. No research plan ->
   no card -> the runner refuses the video.
4. **One card + one transition per video.** The transition is self-contained (a swarm agent gets
   only its worktree + its transition).
5. **Videos are disjoint (files) but SEQUENTIAL (build).** Each video owns
   `module_<N>/video_<K>/before/`, `module_<N>/video_<K>/after/`, and
   `plans/module<N>/video_<K>/diagrams/` and nothing else (`overlaps` is `{}` always). But the videos
   build SEQUENTIALLY: `before/app[K]` is copied byte-for-byte from `after/app[K-1]`, so video K
   cannot build until K-1 is done. Continuity is enforced at BUILD time (each video consumes the
   prior's output), not just recorded at research time. Parallelism is BETWEEN modules only (separate
   `/build-module` invocations on disjoint `wf/module_<N>` worktrees).
6. **One workflow per module.** Do not mix videos from different modules in one plan dir.
7. **The epilogue is ONE video per module** (`module_<N>/epilogue/` with before/ on OpenAI and
   after/ on Bedrock). If the module has an epilogue, it gets its own card + transition like any
   other video; no E1/E2/E3 split.

## Reference
- THE SPINE: `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` (the authoritative
  by-video DoD this skill validates the cards against). Authored by `/iterative-app-building <N>`.
- The runner: `.claude/skills/workflow-execute/skill.md` (consumes this skill's `plans/module_<N>/` output).
- The per-video research command: `/run-research-video` (`.claude/commands/run-research-video.md`).
- The module research orchestrator: `/run-research-module` (drives this skill).
- The per-video research gate: `/verify-research` (`.claude/commands/verify-research.md`).
- The per-video build command: `/build-video` (`.claude/commands/build-video.md`).
- The module build orchestrator: `/build-module` (drives `/workflow-execute`).
- `load_wave.py` (ported this pass) emits the `.plan` shape above that the runner consumes.
- `gen_transition.py` (SCRIPT PORT PENDING) - the transition-emitter helper is not yet ported; emit
  the per-video transitions by hand until it lands.
