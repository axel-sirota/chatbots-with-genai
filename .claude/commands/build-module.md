---
description: MODULE BUILDER - foreground, resumable, git-commit-driven sequential build of one module's videos in its pre-existing worktree
---

Build the whole module: $ARGUMENTS

**CRITICAL: READ THIS FIRST - HOW THIS SKILL RUNS**

`/build-module K` builds ONE course module, ALL its videos, as a **foreground, sequential,
resumable loop driven by THIS session** (the main thread is the orchestrator). It is NOT a
background `Workflow` script and it does NOT delegate to one. The bespoke background
`Workflow({schema})` runners (`.claude/workflows/build-module*-sequential.js`) are DEPRECATED and
must NOT be used: they died every time on `subagent completed without calling StructuredOutput` and
at session boundaries. The durable record of progress is the **git commits on `wf/module_<N>`**,
never a subagent's return value.

The loop, per video N, in continuity order:

```
build video N   (slice before/after from reference_app/module_<N>, STRICTLY the card's app_artifact diff)
  -> COMMIT video N            (build(m<N> v<N>): <slug>  - the durable checkpoint)
  -> GATE 1 drift-vs-card      (slice_gate.py: checkpoint-equality, delta-scope AST, continuity, tests)
  -> GATE 2 codex audit        (teaching layer vs card + DoD V-rows; only if Gate 1 passed)
  -> advance to N+1            (only when BOTH gates pass; else repair in place, re-gate; still fail -> STOP)
```

Continue/stop is decided from **git state + the gate JSON on disk**, NEVER from a subagent's
StructuredOutput. Each video is committed BEFORE its audit, so nothing built is ever lost and the
run resumes from the last committed video.

## Parallelism: between modules, never within

- **Within a module: SEQUENTIAL.** `before/app[N] == after/app[N-1]` byte-for-byte forbids parallel
  videos (a parallel agent would have to guess the intermediate app state, which drifts).
- **Between modules: PARALLEL, and EMERGENT.** Run `/build-module K` and `/build-module K+1` as
  SEPARATE invocations. Each enters its OWN pre-existing `wf/module_<N>` worktree (disjoint paths +
  branches), so they run concurrently with zero shared state. There is NO orchestrator that fans
  modules out - independent invocations ARE the parallelism. (To run a module in the background as a
  whole separate process, use `claude -p "/build-module K"` in another shell.)

## Where this sits in the pipeline

```
/iterative-app-building N -> /build-reference-app N -> /workflow-plan N -> /build-module N
  DoD (spine)                 build the real app        cards + WORKTREE     THIS skill
                                                        (wf/module_<N> laid
                                                         down at plan time)
```

`/workflow-plan N` is a HARD precondition and it does TWO things now: emits the per-video cards +
transitions into `plans/module<N>/`, AND lays down the per-module worktree `wf/module_<N>` (off
`main`, cards on disk inside it, venv/.env symlinked). `/build-module` ENTERS that pre-existing
worktree; it NEVER creates worktrees itself.

## HARD PREREQUISITES (refuse if any is missing)

1. **The DoD** - `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` (6.5 -> dir
   `reference_app/module6_5/`). Missing -> refuse: run `/iterative-app-building <N>` first.
2. **The built reference app** - `reference_app/module<N>/medassist/` has real modules and
   `~/.venv/ai-global/bin/python3 -m pytest reference_app/module<N>/tests/unit -q` is green. Missing
   -> refuse: run `/build-reference-app <N>` first. Each course video's before/after app is a
   CHECKPOINT sliced from this built app - never re-invented.
3. **The cards** - `plans/module<N>/tasks/video_<K>.card.yaml` for every video, each pointing to a
   `research_plan` that passed `/verify-research`. Missing -> refuse: run `/workflow-plan <N>` first.
4. **The worktree** - `wf/module_<N>` exists and is registered (`git worktree list`). Missing ->
   refuse: run `/workflow-plan <N>` first (it lays the worktree down). As a recovery, you MAY create
   it with `bash .claude/skills/workflow-execute/scripts/worktree.sh up module_<N>`, but the
   canonical owner of worktree creation is `/workflow-plan`.
5. **CLEAN BASE (the anti-pollution guard) - the base must be a bare scaffold.** Before building,
   the worktree's `module_<N>/` must contain ONLY `.gitkeep` scaffold files (zero real
   `.py`/`.ipynb`/`.html`), EXCEPT the legitimate per-video build commits this run already made. A
   prior drifted build that was committed into `main` (or baked into the worktree base) poisons every
   slice: the build layers onto stale content and the audit keeps catching drift that resets cannot
   clear. Check it deterministically:
   ```bash
   # real (non-scaffold) files present in the worktree base that are NOT from this run's build commits
   git -C wf/module_<N> ls-tree -r --name-only main -- module_<N>/ | grep -E '\.(py|ipynb|html)$' | head
   ```
   If `main` (the base) carries ANY real `module_<N>/` code files, STOP and refuse:
   > Module <N> base is POLLUTED: `main` carries <count> real files under `module_<N>/` (a prior
   > drifted build committed into main). Scrub it back to a bare `.gitkeep` scaffold first (mirror
   > `module_1/`), recreate `wf/module_<N>`, then rebuild. Do NOT build onto a polluted base.
   Module 1 is the reference for a clean base: `module_1/` on `main` is pure `.gitkeep` scaffold (0
   real files). Every module's base must look like that before its build begins.

All five are REFUSALS, not warnings.

## Command Arguments

ONE argument: the **module number or slug** (e.g. `1`, `6.5`, `retrieval`). The environment is
always Google Colab / local laptop; the per-module epilogue migrates to AWS Bedrock. Do not ask.

---

## Step 0 - Read context + confirm prerequisites

1. **CLAUDE.md** - the artifact model (module -> video, before/after, app spine, shared assets),
   teaching philosophy, AI-tells rule.
2. **The DoD** - `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`. THE SPINE. Read the
   by-video summary table and each video's V-rows (the per-video file/symbol delta that drives Gate 1).
3. **The cards** - every `plans/module<N>/tasks/video_<K>.card.yaml` (id, slug, sub_folders,
   app_artifact_in/out, research_plan). Validate against `load_wave.py`:
   ```bash
   ~/.venv/ai-global/bin/python3 .claude/skills/workflow-execute/scripts/load_wave.py plans/module<N> --json
   ```
   `problems` MUST be `[]` and `overlaps` MUST be `{}`; the continuity chain
   (`app_artifact_in[K] == app_artifact_out[K-1]`) MUST hold. Else STOP.
4. **plans/module<N>/INDEX.md** - the per-module status index (this skill OWNS its `build` column).
   On a RESUME, treat this column as untrusted until verified against `git log` + on-disk
   `after/app` + passing tests (see docs/11 lesson 8) - do not skip straight to trusting `[x]`.
5. Confirm the worktree exists (prereq 4). Use `~/.venv/ai-global/bin/python3` throughout (this repo
   has NO per-module `.venv`; the worktree's `.venv` symlink points at the global venv).
6. **docs/11-BUILD-LESSONS-LEARNED.md** - the build-phase scar tissue (slice_gate CLI usage,
   notebook-corruption checks, card-vs-DoD scope conflicts). Read it before building; it is updated
   whenever a new build-phase issue is found.

## Step 1 - RESUME DETECTION (git is the source of truth)

Find the last committed video on the module branch, so a re-invoke continues instead of rebuilding:
```bash
git -C wf/module_<N> log --oneline main..HEAD --grep '^build(m<N> ' | head
```
The highest committed video K determines the start point: **resume at K+1**. If there are no build
commits, start at video 1. NEVER rebuild a video that already has a clean commit + passing gates
(re-running it would only re-slice identical content). Show the user: "resuming module <N> from
video <K+1> (videos 1..<K> already committed)".

## Step 2 - SHOW THE PLAN, then build (foreground, sequential)

Show, in chat: the module + title; the ordered video list (id, slug, sub_folders, in -> out); the
resume point; confirmation that `load_wave` problems are empty. Get a go (blanket-go for the whole
module is fine). Then loop, IN THIS SESSION, over videos from the resume point to the epilogue.

For each video N (work inside `wf/module_<N>` with absolute paths / `git -C wf/module_<N>`):

### 2a. BUILD video N
- **Carry forward (deterministic):** `before/app[N]` = the just-built `after/app[N-1]`, copied
  byte-for-byte (`cp -R`). For video 1 of module N>1, `before/app` = the finished prior-module app.
  A slides-only video (sub_folders has no `app`) has NO before/app and NO after/app at all.
- **Add this video's delta:** `after/app[N]` = `before/app[N]` plus EXACTLY the files/symbols this
  video adds, sliced from the built `reference_app/module<N>/` by exact name (the card's
  `app_artifact_in -> app_artifact_out` diff + the DoD video-N V-rows say precisely what to add). NO
  symbol from a LATER video. Never hand-invent app code; the reference app is the source of truth.
- Build ONLY the card's `sub_folders`. Run `/build-video <N>` for the per-video mechanics (4-beat
  arc, bare `# None` before-notebook / filled after-notebook cell-for-cell, the 5-cell discipline).
  **Slides MANDATORY-DELEGATED:** if `slides` is in sub_folders, `/build-video` MUST build
  `before/slides/` via the `/build-slides <N> <K>` skill (offline Dometrain Reveal deck, vendored
  Reveal + embedded diagram PNGs, NO CDN, NO live mermaid). Never hand-author deck HTML. There is
  never an `after/slides`.
- Clean runtime junk before committing: remove any `__pycache__`, `.pytest_cache`, `.deepeval`,
  `.ipynb_checkpoints` under `module_<N>/<vdir>/`. Reference repo-root `assets/`, never copy it.

### 2b. COMMIT video N (the durable checkpoint - BEFORE the audit)
```bash
git -C wf/module_<N> add -A module_<N>/<vdir>/ plans/module<N>/<vdir>/
git -C wf/module_<N> commit -m "build(m<N> <N>): <slug> - slice before/after from reference app (cards-strict)"
```
One commit per video. Commit-per-video is what makes the run resumable and lossless: even if the
session dies right after, the video is banked and Step 1 resumes from N+1.

### 2c. GATE 1 - deterministic drift-vs-card (run FIRST; equality/scope are NEVER judged by an LLM)
```bash
~/.venv/ai-global/bin/python3 .claude/skills/workflow-execute/scripts/slice_gate.py \
  wf/module_<N> <N> <N> <prevN> \
  --declared-files "<DoD video-N files, comma-sep>" \
  --declared-symbols "<DoD video-N added symbols, comma-sep>" \
  --venv ~/.venv/ai-global/bin/python3 2>&1 | cat
echo "GATE1_EXIT=${PIPESTATUS[0]}"
```
- **Drive the declared set from the DoD's per-video V-rows** (the real files/symbols), NOT the card's
  coarse `app_artifact_out` label - that mismatch caused false leakage flags.
- `--venv` MUST be the interpreter (`.../bin/python3`), NEVER the `.venv` dir.
- For video 1 / slides-only or first-app-video genesis: `prevN`=0; a slides-only predecessor makes
  continuity vacuous (the gate emits a genesis soft-note, not a failure). slides-only videos have no
  app delta to score.
- PASS = exit 0 AND `problems == []` (soft_notes are not failures). FAIL -> the slice drifted from
  the card: REPAIR in place (remove leaked later-video symbols; add omitted declared ones; fix
  before/app byte-equality), `git commit --amend` or a fixup commit, re-run Gate 1. Do NOT run Gate 2
  until Gate 1 passes. Do NOT loosen the card.

### 2d. GATE 2 - codex teaching-layer audit (ONLY if Gate 1 passed)
Adversarially review THIS video's teaching layer vs its card + DoD V-rows (use `/codex-consult` or
`/codex-adversarial`; if `codex` is not on PATH, fall back to a strong adversarial read and say so
loudly - a skip is reported, never a silent pass):
- before notebook: bare `# None` teaching cells + runnable setup + 4-beat arc + diagram placeholder
  + markdown lead-in + on-camera cue + Beat-4 references `app_artifact_in` by exact name; after
  notebook: every `# None` filled + runnable, cell-for-cell parity (skip if no notebooks this video).
- slides (if present): the offline Dometrain deck from `/build-slides` (vendored, PNG diagrams, no
  CDN); diagram-first.
- AI-tells clean: plain ASCII, no em/en dash, no Unicode multiply, no bare `---` separators.
FAIL -> fix the teaching layer, re-run Gate 2. Both gates green -> advance to N+1.

### 2e. STOP rule
If a video cannot pass BOTH gates after repair, STOP the run at that video. The history up to the
last passing video is clean and committed; the user fixes and re-invokes `/build-module <N>` (Step 1
resumes from the failed video). A broken video must never advance - it corrupts every later carry.

## Step 3 - MODULE-LEVEL audit (after every video passes)

Once all videos are built, committed, and per-video green:
1. **One codex audit of the whole module** (the combined `git diff main..HEAD` on `wf/module_<N>`):
   diagram-first per concept; 4-beat arc; bare `# None` before / filled after; before/app == prior
   after/app byte-for-byte; Beat-4 chains app artifacts by exact name; AI-tells clean; branding/stack
   correct. Codex-missing -> skip loudly, never count as pass.
2. **FINAL DoD-INCREMENT RECONCILE (mandatory).** For every adjacent pair, diff video N's app vs
   video N-1's and confirm the difference is EXACTLY the increment the DoD's video-N section declares
   - no leakage from a later video, nothing missing:
   ```bash
   diff -rq --exclude=__pycache__ module_<N>/<vdir N-1>/after/app  module_<N>/<vdir N>/after/app
   ```
   and confirm the LAST video's after/app equals the built `reference_app/module<N>/` app. Any
   mismatch -> fix that video, re-reconcile. This proves the sequential course slices reproduce,
   increment by increment, exactly the DoD the reference app was built against.

## Step 4 - Update INDEX + report

Flip each video's `build` column to `[x]` in `plans/module<N>/INDEX.md` as it passes; on completion
record the module branch (`wf/module_<N>`) and the audit verdict. Report: videos built, gate
results, the branch the user reviews and pushes. **Never merge to `main` or push - the user does that.**

---

## Hard rules

1. **Foreground, this session drives the loop.** No background `Workflow({schema})` runner. Progress
   is the git commits on `wf/module_<N>`; continue/stop comes from git + gate JSON on disk, never a
   subagent's StructuredOutput. (This is the fix for the 5x `subagent completed without calling
   StructuredOutput` deaths.)
2. **No prereq, no run.** Refuse without DoD, built reference app, cards, AND the `wf/module_<N>`
   worktree (created by `/workflow-plan`).
3. **Resumable from git.** Detect the last `build(m<N> ...)` commit; resume from the next video; never
   rebuild a committed video.
4. **SEQUENTIAL within a module; carry forward, never reconstruct.** `before/app[N]` is copied
   byte-for-byte from `after/app[N-1]`. Parallelism is BETWEEN modules only (separate invocations,
   disjoint worktrees).
5. **COMMIT PER VIDEO, before the audit.** One commit per video as `build(m<N> v<N>): <slug>`. Repairs
   add a fixup/amend. Never batch videos into one commit.
6. **TWO-GATE per video, DETERMINISTIC FIRST.** Gate 1 `slice_gate.py` (driven by the DoD per-video
   file/symbol delta, `--venv` = the interpreter), then Gate 2 codex teaching review. Equality/scope/
   "nothing else" are NEGATION constraints - Gate 1 owns them, codex NEVER does (negation blindness).
7. **Slides via `/build-slides` only** (vendored offline Dometrain deck); slides-only videos have NO
   before/app or after/app.
8. **Build cell by cell** inside `/build-video` (one cell per NotebookEdit, verify cell-id order,
   never batch cells).
9. **The user pushes.** This skill never merges to `main` or pushes to origin.

## Reference
- The per-video build mechanics: `.claude/commands/build-video.md`.
- The deterministic drift gate: `.claude/skills/workflow-execute/scripts/slice_gate.py`.
- The card loader / continuity check: `.claude/skills/workflow-execute/scripts/load_wave.py`.
- The worktree helper (module scope): `.claude/skills/workflow-execute/scripts/worktree.sh up module_<N>`.
- The planner that lays down cards + worktree: `.claude/skills/workflow-plan/skill.md`.
- The organizer across modules: `.claude/skills/build-course/skill.md` (the metaskill).
- The slides skill: `.claude/skills/build-slides/skill.md`.
