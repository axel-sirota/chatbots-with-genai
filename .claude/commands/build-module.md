---
description: MODULE ORCHESTRATOR - run the parallel per-video build swarm for a whole module
---

Build the whole module: $ARGUMENTS

**CRITICAL INSTRUCTIONS - READ CAREFULLY BEFORE STARTING**

`/build-module` is a **MODULE ORCHESTRATOR**. It is the user-facing entry point to BUILD an
entire course module - every video in it - as a SEQUENTIAL build (NOT a parallel swarm). It is NOT a
thin alias and it does NOT reimplement per-video building.

It EXECUTES the module workflow by DRIVING `/workflow-execute <module>` in MODULE mode: a SEQUENTIAL
loop over the videos in continuity order - build video K, COMMIT it (commit-per-video), codex-review
+ audit it, and only on PASS advance to video K+1. `before/app[K]` is carried forward byte-for-byte
from `after/app[K-1]` (never reconstructed - that is why videos are sequential, not parallel). Each
video runs `/build-video <K>` (also sequential internally: cell by cell). One working tree / one
feature branch; no per-video worktrees, no merge step - continuity holds by construction. After all
videos pass, a module-level codex audit + the final DoD-increment reconcile.

`/build-module` is the SEQUENTIAL INNER runner for ONE module. PARALLELISM is MODULE-LEVEL ONLY: the
COURSE-mode runner (`/workflow-execute --course`) fans out one worktree per MODULE and runs many
`/build-module` instances in parallel, each sequential inside (see workflow-execute COURSE mode).
`/build-module` itself never parallelizes; `/build-video` is sequential within it.

This orchestrator owns ONLY the module-level execute loop: confirm the plan, kick off
`/workflow-execute`, reconcile + audit the merged result, and keep `plans/module<N>/INDEX.md`
status current. Everything inside one video - the 4-beat arc, bare `# None` live-fill, before/after
app + concept notebook + before/slides, the 5-cell / cell_id discipline - belongs to
`/build-video` and is described there. Do not duplicate that logic here.

## Where this sits in the pipeline

```
/run-research-module <module>   PLAN  -> drives /workflow-plan: research every video,
                                         emit plans/module_<N>/ cards + transitions + INDEX.md
/build-module        <module>   BUILD -> drives /workflow-execute: parallel worktree-per-video
                                         build -> verify -> merge -> reconcile -> audit  (YOU ARE HERE)
```

`/run-research-module` (the planner orchestrator) is a HARD precondition. `/build-module` consumes
the `plans/module_<N>/` directory it produced (the per-video cards + transition prompts + INDEX.md).
Do NOT build a module whose research cards do not exist and have not passed `/verify-research`.

## HARD PREREQUISITE: the reference app must be BUILT first

`/build-reference-app <N>` is a HARD PREREQUISITE. `/build-module` SLICES the course before/after
videos FROM the built `reference_app/module<N>/` app - it does NOT invent each video's app from the
research plan. Before doing anything, confirm the reference app is built and green:

```bash
ls reference_app/module<N>/medassist/ 2>/dev/null    # must contain real modules, not just __init__.py
reference_app/module<N>/.venv/bin/python3 -m pytest reference_app/module<N>/tests/unit -q  # must pass
```

If the reference app is NOT built (skeleton only, or tests not green), STOP and say:

> Module <N> reference app is not built. Run `/build-reference-app <N>` first (after
> `/iterative-app-building <N>` writes the DoD). `/build-module` slices the course videos FROM the
> built app; it cannot run without it.

This is a REFUSAL, not a warning. Each course video's `before/app` and `after/app` are CHECKPOINTS of
the built reference app (the app after videos 1..K-1 and 1..K), carved from it - the built app is the
single source of truth, never re-invented.

## What kind of course this is

MedAssist is recorded on camera. One app, built incrementally module by module, video by video.
The instructor reads the notebook and fills code live in Colab. Notebooks are a recording scaffold,
NOT a self-guided student lab. (Full teaching model: CLAUDE.md. Per-video build mechanics:
`/build-video`.) This orchestrator does not change any of that; it only coordinates the swarm.

## Command Arguments

ONE argument: the **module number or slug** (e.g., `1` or `retrieval`).
Example: `/build-module 1`

The environment is always **Google Colab / local laptop**; the per-module epilogue migrates to AWS
Bedrock. Do not ask.

---

## Pre-Work: MANDATORY Reading & Confirmation

### Step 1: Read context (DO THIS FIRST)

1. **CLAUDE.md** - the authoritative artifact model (module -> video, before/after, app spine,
   shared assets), teaching philosophy, AI-tells rule.
2. **reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md** - THE SPINE (MANDATORY). The
   by-video Definition of Done; its per-video V-rows are the acceptance criteria each `/build-video`
   must satisfy, and its module rollup (M<N>-A..) is the module's done definition. If this file does
   NOT exist, STOP and refuse:

   > No DoD for module <N>. Run `/iterative-app-building <N>` first. The DoD is the spine; the build
   > is pinned to it and cannot run without it.

   (6.5 -> dir `reference_app/module6_5/`.) This is a hard refusal, not a warning.
3. **plans/module<N>/INDEX.md** - the per-module status index (owned + updated by the orchestrators).
   This is the source of truth for which videos exist and their build status.
4. **plans/module<N>/** cards + transitions - the per-video task cards
   (`plans/module<N>/tasks/video_<K>.card.yaml`) and transition prompts produced by
   `/run-research-module`. Confirm each card's `research_plan` (`plans/module<N>/video_<K>.md`)
   exists and the video passed `/verify-research`.
5. **plans/CORE_TECHNOLOGIES_AND_DECISIONS.md** - pinned versions, OpenAI/LiteLLM model id, stack.

### Step 2: Load + validate the wave plan

Run the load step that emits the module plan the runner consumes:

```
.claude/skills/workflow-execute/scripts/load_wave.py --json   # ported this pass (NOT deferred)
```

It emits exactly `{ "plan": <PLAN>, "problems": [<str>...] }`. The `<PLAN>` has EXACTLY four keys:
`module`, `videos`, `merge_order`, `overlaps`. Each video-object mirrors its card 1:1
(`id`, `slug`, `research_plan`, `build_command`, `files_owned`, `app_artifact_in`,
`app_artifact_out`).

Hard gate: **if `problems` is non-empty, it is UNSAFE TO RUN - do NOT start the swarm.** Surface
the problems and stop. `overlaps` MUST be `{}` (videos own disjoint files); a non-empty `overlaps`
is an invariant violation - stop. Also confirm the continuity chain: for each video K,
`app_artifact_in` == video K-1 `app_artifact_out`.

### Step 3: SHOW ME THE PLAN, then confirm

**IN CHAT, SHOW ME:**
1. Module number/slug and title.
2. The ordered video list (continuity-chain order): for each video its `id`, `slug`,
   `sub_folders` it will build, `app_artifact_in` -> `app_artifact_out`.
3. `merge_order` (default = video order) and confirmation that `overlaps` is `{}`.
4. Any `problems` from the load step (must be empty to proceed).

**DO NOT PROCEED until I approve.** (Blanket-go for the whole module is fine once approved; the
per-video agents then run in blanket-go too.)

---

## Execute: DRIVE /workflow-execute (do not reimplement)

Once the plan is approved, hand the module to the runner:

```
/workflow-execute <module>
```

`/workflow-execute` is the parallel build swarm engine. As the module orchestrator you own the
loop around it and the reconcile/audit afterwards. What it does, per video, in `merge_order`:

1. **Worktree up** - one git worktree per video; the worktree IS the isolation. Branch name ==
   worktree path:
   ```
   .claude/skills/workflow-execute/scripts/worktree.sh up video_<K> module_<N>   # SCRIPT PORT PENDING
   ```
   Worktree naming: `wf/module_<N>/video_<K>` (e.g. `wf/module_1/video_1`,
   `wf/module_1/video_2`). The epilogue video uses `wf/module_<N>/epilogue`.

2. **Transition file** - write the per-video context/transition prompt (from the card) into the
   worktree so the video agent has its scope: `files_owned`, `sub_folders`, `app_artifact_in/out`,
   `research_plan`.

3. **Build the video** - the video agent runs `/build-video <K>` in **blanket-go** mode. This
   builds ONLY the `sub_folders` that exist for that video (before/after app, concept notebook
   unsolved+solved cell-for-cell, before/slides) following the 4-beat arc, bare `# None`,
   5-cell / cell_id discipline. `/build-module` does NOT build cells itself.
   (before/slides, when present, is produced by the `/build-slides` skill - the Dometrain offline
   Reveal deck - which `/build-video` delegates to; slides are never hand-authored HTML.)

4. **Per-video verify + audit - TWO GATES, deterministic FIRST.** Each video is accepted only when
   BOTH pass: GATE 1 = the deterministic `slice_gate.py` (checkpoint-equality after[K] == reference-app
   snapshot at K; delta-scope by AST == DoD declared set, no leakage/omission; continuity before[K] ==
   after[K-1]; tests green), then GATE 2 = the codex adversarial review of the teaching layer
   (`/validate-notebooks`: bare `# None`, runnable setup, 4 beats, diagram placeholder, lead-in + cue,
   Beat-4 by name; after notebook every `# None` filled + parity; AI-tells; cell-order). Equality and
   "exactly the declared delta / nothing else" are NEGATION constraints - Gate 1 owns them
   deterministically; codex never decides them (negation blindness). Gate 1 FAIL -> repair, do NOT run
   codex.

5. **Master merges** - YOU (the workflow master / sole merger) merge the finished video branch into
   the **feature branch** (never `main`), in `merge_order`, with an is-ancestor post-condition.
   Because each video owns DISJOINT `files_owned`, merges are conflict-free by construction.

6. **Worktree down** - after merge:
   ```
   .claude/skills/workflow-execute/scripts/worktree.sh down video_<K>   # SCRIPT PORT PENDING (removes worktree + branch)
   ```

---

## Reconcile (module orchestrator owns this)

After all videos in the module are merged, reconcile the cross-video invariants the per-video
agents could not see in isolation:

- **App continuity, byte-for-byte**: for every K, `module_<N>/video_<K>/before/app/` ==
  `module_<N>/video_<K-1>/after/app/`. Video 1 `before/app` is the module's starting app (or empty
  per its card `app_artifact_in: []`).
- **Artifact chain**: video K `app_artifact_in` == video K-1 `app_artifact_out` (matches the card
  and the load-wave plan).
- **Shared assets**: datasets/corpora are referenced from repo-root `assets/`, NOT copied into any
  `after/app/` (the one exception to full-copy). Confirm no video duplicated them.
- **Epilogue**: if the module has one, `module_<N>/epilogue/` has before (OpenAI) + after (Bedrock);
  no video_E1/E2/E3 split.

```
.claude/skills/workflow-execute/scripts/migration_reconcile.py   # SCRIPT PORT PENDING (continuity/app-spine reconcile)
```

If reconcile finds a gap (a before/app that does not match the prior after/app, or a broken
artifact chain), STOP and report it - do not paper over it.

---

## Audit the merged module (codex)

After reconcile passes, run the adversarial audit over the whole merged module on the feature
branch (the same audit `/workflow-execute` runs for a finished wave):

- `/codex-consult` / `/codex-adversarial` over the merged module: every concept diagram-first,
  4-beat arc intact, bare `# None` in before notebooks, after notebooks filled + runnable,
  before/after app continuity, AI-tells clean (plain ASCII, no em/en dash, no Unicode
  multiplication sign, no bare `---`), branding/stack correct.

Fix anything the audit raises (re-running the relevant `/build-video` in its worktree if needed),
then re-reconcile and re-audit.

---

## Update plans/module<N>/INDEX.md (orchestrator-owned)

`/build-module` OWNS and updates `plans/module<N>/INDEX.md`. As each video merges, mark its build
status; on completion of the module, record the merged feature branch and audit verdict. INDEX.md
is the per-module status index (it replaces the old global `plans/TOPICS.md`); keep it current so
`/run-research-module` and `/build-module` share a single source of truth.

---

## Workflow Summary

1. Read context: CLAUDE.md, INDEX.md, the per-video cards + transitions, CORE_TECHNOLOGIES.
2. Load + validate the wave plan (`load_wave.py --json`); `problems` empty, `overlaps` {},
   continuity chain intact - else STOP.
3. Show me the plan (videos, sub_folders, artifact chain, merge_order); get approval.
4. Drive `/workflow-execute <module>`: per video in merge_order - worktree up -> transition ->
   `/build-video` (blanket-go) -> `/validate-notebooks` + AI-tells -> master merges into feature
   branch -> worktree down.
5. Reconcile cross-video invariants (before/app == prior after/app; artifact chain; shared assets).
6. Codex audit the merged module; fix + re-verify.
7. Update `plans/module<N>/INDEX.md` status.

---

## Checklist (before marking the module done)

- [ ] Research precondition met: every video has `plans/module<N>/video_<K>.md` and passed
      `/verify-research`
- [ ] Load-wave plan validated: `problems` empty, `overlaps` == {}, artifact chain intact
- [ ] Plan shown in chat and approved
- [ ] Every video built via `/build-video` in its own worktree `wf/module_<N>/video_<K>`
- [ ] Each video built ONLY its `sub_folders` (no invented sub-folders)
- [ ] Each video passed `/validate-notebooks` + AI-tells scan
- [ ] Master merged all videos into the FEATURE branch (never main) in `merge_order`,
      is-ancestor post-condition held
- [ ] Reconcile: `before/app` of video K == `after/app` of video K-1, byte-for-byte, all K
- [ ] Reconcile: `app_artifact_in`(K) == `app_artifact_out`(K-1), all K
- [ ] Shared assets referenced from repo-root `assets/`, not copied into any `after/app/`
- [ ] Epilogue (if any) present: before (OpenAI) + after (Bedrock), no E1/E2/E3 split
- [ ] Codex audit of the merged module passed (4-beat, diagram-first, `# None` discipline,
      AI-tells clean, branding/stack correct)
- [ ] `plans/module<N>/INDEX.md` status updated

---

## Deferred scripts (SCRIPT PORT PENDING)

These are referenced by the runner but are being ported from the old topic/week model; do not
assume they run as-is yet:

- `.claude/skills/workflow-execute/scripts/worktree.sh` - worktree up/down (SCRIPT PORT PENDING)
- `.claude/skills/workflow-execute/scripts/migration_reconcile.py` - continuity / app-spine
  reconcile (SCRIPT PORT PENDING)
- `gen_transition.py` - per-video transition-prompt generation (SCRIPT PORT PENDING)
- `validate_notebooks.py` - the scripted half of `/validate-notebooks`; markdown/manual checks are
  authoritative until it is ported (SCRIPT PORT PENDING)

`load_wave.py` and `wave-execute.js` are ported this pass and are NOT deferred.

---

## Notebook Edit Protocol (applies inside /build-video, noted here for completeness)

Per-video notebook editing follows the canonical procedure in
`~/.claude/NOTEBOOK_EDIT_PROTOCOL.md` (normalize cell ids, pick mechanism by size, locate by id +
content assertion, control insert position, read back + assert, run structural + static gates). The
module orchestrator does not edit cells directly; `/build-video` does.
