# Plan: make the module build SEQUENTIAL (one gigantic workflow, build -> review -> next)

Last updated: 2026-06-24
Owner: Axel Sirota
Status: drafted, awaiting approval

## The problem (why the parallel swarm was wrong)

The reference app is built as a SEQUENTIAL chain (each video's delta committed on top of the last).
The course before/after slices therefore form a sequential chain too: before/app[K] == after/app[K-1].
Building videos as a PARALLEL swarm forced each agent to GUESS the intermediate app state
independently, which drifted (verified: most before[K] != after[K-1], e.g. the litellm delta landed
in both v5 and v6). Parallel slicing cannot satisfy a sequential invariant.

## The fix (Axel's words)

"redo from zero, modify the skill to build sequentially all videos, in one gigantic workflow.
each video is build -> review by codex and audit, then next video, based on reference cards and dod
and research and reference app of last module."

So: ONE workflow, sequential, per video: BUILD -> CODEX REVIEW + AUDIT -> (pass) -> next video.
Each video carries forward the prior video's after/app as its before/app, byte-for-byte.

## The sequential build model (per video K, in order v1..v12, epilogue)

Inputs for each video (the four grounding sources):
1. CARD: plans/module_2/tasks/video_<K>.card.yaml (sub_folders, app_artifact in/out, build_command)
2. DoD: reference_app/module2/plans/DEFINITION_OF_DONE_module2.md (this video's section + V-rows)
3. RESEARCH: plans/module2/video_<K>.md (cell-by-cell notebook, slides outline, App Delta, diagrams)
4. REFERENCE APP: reference_app/module2/ (this module's built app = app-code source of truth) and
   reference_app/module1/ (prior module's finished app = the starting point for v1 before/app)

Per-video steps:
- BUILD:
  - before/app[K] = after/app[K-1] carried forward BYTE-FOR-BYTE (for v2, that is the finished
    Module 1 app; for v1 there is no app delta). This is the sequential carry - NOT a re-slice.
  - after/app[K] = before/app[K] + this video's app delta, taken from the reference app by exact
    name (the DoD/research App Delta says exactly what to add).
  - notebooks: before (bare # None teaching cells, runnable setup) + after (filled, cell-for-cell
    parity) from the research plan's cell-by-cell content.
  - slides: before/slides HTML deck from the research plan's slides outline.
  - diagrams: fill the research plan's <!-- DIAGRAM --> placeholders as .mmd.
  - NO __pycache__ committed. Use ~/.venv/ai-global/bin/python3 (3.12) for import smoke.
- REVIEW (codex) + AUDIT: adversarial check of THIS video before moving on:
  - before/app[K] == after/app[K-1] byte-for-byte (the sequential invariant);
  - after/app[K] = before + exactly this video's delta (by exact name), imports clean;
  - before notebook bare # None + runnable setup + 4-beat arc + diagram per concept + lead-in/cue;
  - after notebook every # None filled + runnable + cell-for-cell parity;
  - AI-tells clean; only the card's sub_folders built.
  - If the review FAILS, fix this video and re-review BEFORE the next video. Do not proceed on a fail.

## How to implement: modify the skill + drive it with ONE workflow

Two parts:

### Part A - rewrite the build skill to SEQUENTIAL
`.claude/skills/workflow-execute/skill.md` (the runner) is currently a parallel worktree swarm.
Rewrite its execution model to SEQUENTIAL:
- Process videos in merge_order, ONE at a time.
- Each video: BUILD in place (carry prior after/app forward), then CODEX REVIEW + AUDIT, then only
  on pass move to the next. No parallel fan-out. No per-video worktrees (sequential build is in one
  working tree / one branch).
- State the sequential carry invariant (before[K] = after[K-1]) as the core mechanic.
- Keep the DoD + card + research + reference-app grounding as the four inputs.
Also update `.claude/commands/build-module.md` to describe driving this sequential runner (not a
swarm), and reflect it in docs (06-WORKFLOW-BUILD, 10-REFERENCE-APP-MODEL, pipeline.mmd).

### Part B - the gigantic sequential workflow (the actual run)
A single Workflow script `.claude/workflows/m2-build-sequential.js`:
- A for-loop over the 13 videos IN ORDER (not parallel()).
- Step 1 of each iteration: a BUILD agent for video K (self-contained prompt: the 4 inputs, the
  carry-forward rule, build only the card's sub_folders, no pycache, 3.12 venv for smoke). It writes
  module_2/video_<K>/{before,after}/... and commits.
- Step 2 of each iteration: a CODEX REVIEW + AUDIT agent (or /codex-adversarial) for video K that
  checks the invariants above and returns pass/fail + findings.
- If review fails: one repair pass (BUILD agent again with the findings), then re-review. If still
  failing, STOP the workflow and report (do not silently continue).
- The carry-forward: before/app[K] is produced by copying the just-built after/app[K-1] from the
  previous iteration's output (so the chain is exact). v1 (slides-only) and v2 (before = M1) are the
  base cases.
- Build on main (or a feature branch build/module-2) in ONE working tree, since it is sequential -
  no worktrees, no merge step, continuity is satisfied by construction.

## Decisions to confirm with Axel
1. Build on main directly, or on a feature branch build/module-2? (sequential, so either is clean)
2. Codex review per video via /codex-adversarial (the repo's codex skill) - confirm codex is wired
   and available, else fall back to a strong adversarial Claude reviewer agent.
3. Keep the swarm's already-built notebooks/slides as a starting point, or rebuild each video's
   notebook+slides fresh in the sequential pass? (Apps must be re-done; notebooks/slides could be
   reused, but a clean sequential rebuild is simpler to reason about.)

## NOT in this pass
- No change to research, cards, DoD, or the reference app (all correct and intact).
- No parallel building anywhere in the module build.

## Verification
- After the run: for every K, before/app[K] == after/app[K-1] byte-for-byte (the check that failed
  before now passes by construction).
- Each video passed its codex review before the next started.
- AI-tells clean; only card sub_folders built; no pycache committed.
