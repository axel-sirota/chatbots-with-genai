# 06 - Workflow: BUILD (runbook)

> SUPERSEDED. This build runbook (per-video swarm driven by research plans) is replaced by the
> reference_app model: build the real app per-module against a Definition of Done, sequentially, then
> slice the course videos from it. See [10-REFERENCE-APP-MODEL.md](10-REFERENCE-APP-MODEL.md). This
> doc is kept for history and for the worktree/merge mechanics it shares with research.

> CAVEAT - READ FIRST. The BUILD phase has NOT been run end to end yet. The machinery exists
> (`/workflow-plan`, `/build-module`, `/workflow-execute`, `/build-video`, `/build-diagrams`,
> `load_wave.py`), and it reuses the same proven worktree mechanic as research. But some build
> commands and skills may still reference the older topic/Colab-pair model rather than the
> module/video before/after model (the root `CLAUDE.md` flags this adaptation as in progress). Expect
> a one-time shakeout the first time you build a module, exactly like research needed. Treat
> `CLAUDE.md` as authoritative on the model and confirm command behavior against it. Build ONE video
> first to validate before trusting the whole-module swarm.

Status: UNPROVEN. Risk: medium-high on first run. Owner: orchestrator, plus a human at GATE 2.

## Step 0 - The DoD is the spine (HARD GATE, all build steps)

Every build step is pinned to `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` (6.5 ->
dir `module6_5/`). `/workflow-plan`, `/build-module`, and `/build-video` each REFUSE to run if the DoD
is missing (run `/iterative-app-building <N>` first), validate their video list + app_artifact in/out
against it, and treat its per-video V-rows as the build acceptance criteria. For N>1 the inherited
symbols come from module N-1's DoD rollup (M<N-1>-I). This is the spine: see
[10-REFERENCE-APP-MODEL.md](10-REFERENCE-APP-MODEL.md).

## Step 0b - Build the reference app FIRST (hard prereq for the swarm)

`/build-reference-app <N>` builds the REAL `reference_app/module<N>/` app sequentially against the DoD
(the whole app up to that module's point, NOT sliced by video). It is a HARD PREREQUISITE for the
whole build swarm below: `/workflow-plan`, `/build-module`, and `/build-video` all SLICE the course
before/after videos FROM this built app and REFUSE to run if it is not built green. The built app is
the single source of truth - the course videos are checkpoints carved from it, never re-invented from
research plans. Run it after `/iterative-app-building <N>` (the DoD) and before Step 1.

## Step 1 - Cards (HUMAN GATE 2): `/workflow-plan <module>`

Reads the verified per-video plans, validates them against the module DoD (the authoritative video
list + continuity chain), and emits, per video:

- a task card `plans/module<N>/tasks/video_<K>.card.yaml` (frozen schema: id, title, type, module,
  video, slug, research_plan, build_command, files_owned, app_artifact_in, app_artifact_out,
  sub_folders),
- a transition prompt (the self-contained brief the build agent receives).

The card-approval gate lives here. The invariant `/workflow-plan` enforces: each video owns disjoint
`files_owned`, so `overlaps` is `{}`, and the continuity chain holds.

A card's `files_owned` is normally:

```
files_owned:
  - module_<N>/video_<K>/before/
  - module_<N>/video_<K>/after/
  - plans/module<N>/video_<K>/diagrams/
```

## Step 2 - Validate the wave: `load_wave.py`

`load_wave.py --json` reads the cards and returns `{ "plan": <PLAN>, "problems": [...] }`. PLAN has
`module`, `videos`, `merge_order`, `overlaps`. A non-empty `problems` array (for example, overlapping
`files_owned`, a missing `research_plan`, or a malformed card) means UNSAFE: the build must NOT start.
Exit code 0 = safe, 2 = unsafe, 3 = bad input.

This is the hard gate before the swarm. `overlaps` must be `{}`.

## Step 3 - Build the swarm: `/build-module <N>` -> `/workflow-execute`

`/build-module` validates the wave, shows the plan for approval, then drives `/workflow-execute`. Per
video, in `merge_order`:

1. Worktree up (same `worktree.sh` mechanic, HEAD-based, in-repo at `wf/module_<N>/video_<K>`).
2. Hand the agent its transition prompt (files_owned, sub_folders, app_artifact_in/out).
3. The agent runs `/build-video <K>` in blanket-go mode:
   - create only the declared sub_folders,
   - build `before/app` (copy prior `after/app` byte for byte with `cp -R`, never retype),
   - build `after/app` (copy before/app, apply the app delta with Write/Edit; it must import and
     smoke-run, and contain the `app_artifact_out` names),
   - build `before/notebooks` (one cell per NotebookEdit; teaching cells bare `# None`; setup cells
     runnable; save-state at 10-cell boundaries),
   - build `after/notebooks` (copy before to after, fill every `# None`, cell-for-cell identical),
   - build `before/slides` if declared.
4. The agent self-verifies and commits on its `wf` branch. It does NOT merge. Self-verify INCLUDES
   the DoD check: every V-row in this video's DoD section is satisfied (files/symbols added, named
   unit test green with externals mocked), and the app delta matches the DoD exactly.
5. The master (orchestrator) is the SOLE merger, into the feature branch (never `main` directly).
   Disjoint files make merges clean; a real conflict means the disjoint invariant was violated -
   STOP.

Blanket-go skips the human 5-cell approval pause but still builds cell by cell, still runs the
AI-tells scan, and still saves state at 10-cell boundaries. It never batches cells.

## Step 3b - Per-video acceptance: TWO GATES, deterministic FIRST

Every video is accepted only when BOTH gates pass, in order. This is the negation-blindness fix: an
LLM Critic underweights EQUALITY and "nothing else" constraints, so it passed drifted slices (after/app
that did not match the reference app, deltas with leaked files or missing tests). Those constraints are
now checked deterministically.

```
   build + commit video K
          |
          v
  +-------------------+   FAIL (problems != [])   +----------+
  | GATE 1            | ------------------------> |  repair  |---+
  | DETERMINISTIC     |                           +----------+   |
  | slice_gate.py     | <-------------------------------- re-run-+
  |  checkpoint ==    |
  |  delta-scope (AST)|   PASS
  |  continuity ==    | ----------+
  |  tests green      |           |
  +-------------------+           v
                          +-------------------+   FAIL   +----------+
                          | GATE 2            | -------> |  repair  |--> re-run BOTH gates
                          | CODEX adversarial |          +----------+
                          |  teaching/4-beat  |
                          |  # None / AI-tells|   PASS
                          +-------------------+ ----> advance to K+1
```

- GATE 1 (`.claude/skills/workflow-execute/scripts/slice_gate.py`, stdlib-only, deterministic):
  - checkpoint-equality: `after/app[K]` == the `reference_app/module<N>` snapshot at this video's
    reference commit (the LAST video's `after/app` == the whole reference app);
  - delta-scope (Python `ast`): changed files + added/changed defs/classes between after[K-1] and
    after[K] EQUAL the DoD video-K declared file/symbol set - no undeclared file/symbol (LEAKAGE),
    nothing missing (OMISSION);
  - continuity: `before/app[K]` == `after/app[K-1]` byte-for-byte;
  - tests: after/app[K] unit suite green.
  A non-empty `problems` array FAILS the video; codex does NOT run - go straight to repair.
- GATE 2 (codex adversarial, only if Gate 1 passed): teaching narrative, 4-beat arc, bare `# None`
  discipline, slides, AI-tells. Codex NEVER owns the equality/scope verdict - those are NEGATION
  constraints and belong to Gate 1.

CARVE, do not rebuild: slice `after/app[K]` from the reference app via git (extract
`reference_app/module<N>` at video K's commit), so checkpoint-equality holds by construction.
Rebuilding from the plan is what drifts.

## Step 4 - Diagrams: `/build-diagrams`

Fills each `<!-- DIAGRAM: ... -->` placeholder into a Mermaid `.mmd` at
`plans/module<N>/video_<K>/diagrams/<slug>.mmd`, one at a time. Every concept gets a diagram.

## Step 5 - Module reconcile + audit

- Reconcile: `before/app[K]` == `after/app[K-1]` byte for byte for all K;
  `app_artifact_in[K]` == `app_artifact_out[K-1]`; shared assets stay in `assets/`, not copied into
  any `after/app`; the epilogue is before=OpenAI / after=Bedrock.
- Adversarial module audit over the merged feature branch: diagram-first, 4-beat arcs intact, before
  notebooks bare `# None`, after notebooks filled and runnable, app continuity, AI-tells clean,
  branding and stack correct. Fix, re-reconcile, re-audit until PASS.

## Output

- `module_<N>/video_<K>/before+after` for every video, full and runnable.
- `module_<N>/epilogue/before+after`.
- Rendered diagrams.
- `INDEX.md` with the build column checked.
- A feature branch with the merged, reconciled, audited module (the user pushes it).

## First-build recommendation

Because this phase is unproven, build ONE video (`/build-video <K>` on a single worktree) and
validate it fully before running `/build-module` across all videos. Apply the same lessons from
[08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md): commit preconditions first, HEAD-based worktrees,
batch to respect the rate limit, agents never delete.
