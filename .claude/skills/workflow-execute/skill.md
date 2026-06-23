---
name: workflow-execute
description: EXECUTE one course MODULE's plan (the plans/module_<N>/ directory produced by /workflow-plan) as a parallel swarm of video builds. One git worktree per video; each agent runs /build-video in blanket-go mode then self-verifies (AI-tells clean, before notebook teaching cells bare # None, after notebook filled+runnable, cell-for-cell parity, before/app == prior after/app, Beat-4 app-artifact continuity). Videos own disjoint files so the combine is a trivial union with no conflicts. After all videos merge - one codex audit of the whole module, then run verify again across all videos. HARD GATE: refuses to run if research/cards are missing (research happens in /workflow-plan). This is the RUNNER half; /workflow-plan is the PLANNER. Usage: /workflow-execute <plans/module_N dir> [--only video_K] [--dry-run]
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

## The mental model - one worktree per VIDEO, master is the merger

**One git worktree per video. The worktree IS the isolation.** All videos in a module fan out in
parallel. Unlike a software epic, the videos here write DISJOINT files:

```
module_<N>/video_<K>/before/    (before/app, before/notebooks, before/slides - whichever exist)
module_<N>/video_<K>/after/     (after/app, after/notebooks - whichever exist; no after/slides)
plans/module<N>/video_<K>/diagrams/*.mmd
```

No two videos touch the same path, so the combine step is a trivial UNION - there are no merge
conflicts to resolve. The worktree is still used (clean isolation, easy resume, clean per-video
diffs), but merging back is mechanical.

The per-video pipeline (all videos of the module run this concurrently):
```
create worktree  ->  hand the agent its transition prompt  ->  agent runs /build-video
   (blanket-go)  ->  agent SELF-VERIFIES the built artifacts  ->  MASTER merges the (disjoint) video folder into feat
```
After ALL videos are merged into feat:
```
->  CODEX AUDIT of the whole module  ->  run the VERIFY again across all videos  ->  done
```

Two audit points: (1) per-video self-verify, gating each branch before it merges; (2) module-level
codex audit + a final verify sweep, reviewing the combined whole.

A video builds only the `sub_folders` it declares (a slides-only opening demo builds only
`before/slides/`; a pure Gradio-wiring video builds only `before/app` + `after/app`, no notebooks
or slides). The build touches ONLY those sub-folders and never invents new ones.

## Flags
- `--only video_K` - run a single video (resume / fix one video).
- `--dry-run` - list the videos, their worktrees, and the files each will own, then STOP. Always do
  this first.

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

## Step 1 - Create worktrees + hand over the transition (one per video)
For each video, create its worktree off the feature branch HEAD and give the agent its transition
prompt (already written by `/workflow-plan` at `plans/module_<N>/transitions/video_<K>.md`):
```bash
.claude/skills/workflow-execute/scripts/worktree.sh up video_<K> module_<N>
```
SCRIPT PORT PENDING: worktree.sh still takes topic-style args - the intended call above uses
`video_<K> module_<N>`; port the helper before relying on it as-is.

The transition prompt is the agent's entire brief (it is self-contained - the agent gets only its
worktree + its transition). It instructs the agent to, IN ITS OWN WORKTREE:

1. Read its research plan `plans/module<N>/video_<K>.md`.
2. Run `/build-video <K>` in **BLANKET-GO mode** - this is an autonomous swarm agent, so it does NOT
   pause for the human 5-cell approval checkpoints; it builds straight through. It STILL runs the
   per-batch validation and the AI-tells scan at every 5-cell boundary, and STILL invokes
   `/save-state` at every 10-cell boundary. **It STILL builds CELL BY CELL - exactly one cell per
   NotebookEdit, verifying the cell-id ordering before every single NotebookEdit.** Blanket-go skips
   ONLY the human-approval pause; it does NOT relax the one-cell-at-a-time or cell-id-ordering
   discipline, and it never batches cells.
3. Build ONLY the `sub_folders` this video declares: the `before/app` and `after/app` (full runnable
   MedAssist copies), the concept notebook(s) in `before/notebooks/` (unsolved, bare `# None`) and
   `after/notebooks/` (the same notebook cell-for-cell, every `# None` filled+runnable), and the
   `before/slides/` HTML deck (before side only, no after/slides). A video omits sub-folders it does
   not use.
4. Touch ONLY its `files_owned`. Never edit another video's files or any shared file. The repo-root
   `assets/` datasets/corpora are referenced, not copied - never modify shared assets.
5. SELF-VERIFY before reporting done (Step 2 checks, run inside the worktree).
6. Commit on its branch and report green/red + branch + files-changed (use a structured schema).
   The agent does NOT merge and does NOT push - the master merges.

The agent does NOT ask the human anything and does NOT pause - everything it needs is in the
transition + the research plan (which already went through `/run-research-video` -> `/verify-research`
at plan time).

## Step 2 - Per-video SELF-VERIFY (before merge)
As each build agent reports done, confirm its built artifacts against its worktree branch (this is
the notebook + app equivalent of the per-task verifier; the checks come from `/validate-notebooks`
and `/verify-research`):
- Before notebook: every teaching code cell is a bare `# None` and genuinely blank (no leaked
  solution); setup cells (pip/imports/key load) fully runnable.
- After notebook: every teaching cell filled and runnable; no `# None` left in teaching cells.
- Pair: before and after notebooks are cell-for-cell identical (same count, types, markdown, order).
- App: `before/app` and `after/app` import + smoke-run; **`before/app` == prior video's `after/app`,
  byte-for-byte** (the cross-video reconcile property).
- Every concept has all 4 beats and a diagram placeholder.
- Beat 4 references the `app_artifact_in` carried from video K-1 by exact name.
- AI-tells scan: clean (no em/en dash, no Unicode multiplication, no bare `---`).
If RED -> bounce back to the build agent (same worktree) to fix, then re-verify. Only a green branch
proceeds to merge.

SCRIPT PORT PENDING: `validate_notebooks.py` (the app/notebook gate runner) is not yet ported to the
before/after + app-spine model; run the `/validate-notebooks` command checks manually until it lands.

## Step 3 - MASTER combines into feat (trivial union, no conflicts)
You (the master) are the sole merger. Because videos own disjoint files, each merge is a clean
fast-forward/union - there are no conflicts to resolve. Merge each video's branch into the feature
(integration) branch the moment its self-verify passes (incremental, not batched), in `merge_order`:
```bash
git checkout <feat-branch>
git merge --no-ff wf/module_<N>/video_<K>
```
If git ever reports a conflict here, something violated the disjoint-files invariant (two videos
wrote the same path) - STOP and investigate the plan rather than force-resolving. Never let agents
merge; never push (the user pushes to origin).

The master reconciles TWO cross-video properties as it merges in order:
1. **`before/app` of video K == `after/app` of video K-1, byte-for-byte** - the app spine is
   continuous; each video starts from exactly where the prior one ended.
2. **app-artifact-name continuity**: video K's `app_artifact_in` == video K-1's `app_artifact_out`
   (the named-artifact chain the Beat-4 references rely on).
A break in either is a continuity violation - STOP and reconcile before continuing the merge.

## Step 4 - MODULE-LEVEL codex audit + final verify (after ALL videos merged)
Once every video is merged into feat:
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
3. **Fix loop.** Any RED / codex finding -> spawn a fix-agent in that video's worktree, re-verify,
   re-merge, re-audit. Cap the loop (max ~3 rounds); if it never dries, STOP and escalate to the human.

## Step 5 - Resume / re-run
Interrupted? Re-run `/workflow-execute plans/module_<N>` - already-merged videos are detected by their
merge commit and skipped. Use `--only video_K` to rebuild a single video. If you drove the swarm via
the named `wave-execute.js` workflow, resume with `Workflow({scriptPath, resumeFromRunId:"<runId>"})`
(cached agents return instantly; stop a stuck run with `TaskStop` first).

## Step 6 - CLEANUP (after the module audit is green)
```bash
.claude/skills/workflow-execute/scripts/worktree.sh down video_<K>     # removes worktree + branch
```
SCRIPT PORT PENDING: worktree.sh `down` still takes topic-style args; the intended call above passes
`video_<K>`. Port before relying on it.

## Running the swarm via the named workflow (optional but preferred)
There is a canonical runnable workflow at `.claude/workflows/wave-execute.js` (build -> verify ->
merge -> audit) - ported this pass, it exists on disk. Drive it by name with the plan as `args`
rather than hand-authoring a per-module script. For a tiny module (<=2 videos) foreground Agent calls
are fine. Never background standalone build agents - the 600s watchdog kills them; the Workflow engine
path avoids it and is resumable.

## Hard rules (course-specific)
1. **No research, no run.** Every video card must point to an existing, verified `research_plan`.
   Research happens in `/workflow-plan`, never here.
2. **One worktree per video; videos own disjoint files.** The combine is a union - a real git conflict
   means the disjoint invariant was violated; STOP, do not force-resolve.
3. **Single merger.** Exactly one merger (the master), into the integration (feature) branch, never
   main. Build agents never merge or push. The user pushes feat to origin.
4. **Blanket-go inside the swarm.** Swarm build agents skip the human 5-cell approval pause but STILL
   run per-batch validation, the AI-tells scan, and /save-state at 10-cell boundaries. They STILL
   build cell by cell (one cell per NotebookEdit) and verify cell-id ordering before every edit -
   blanket-go never relaxes that; it never batches cells.
5. **Two audit points.** Per-video self-verify gates each branch before merge; the module-level codex
   audit + final verify sweep reviews the combined whole, the app spine (before/app == prior
   after/app), and the Beat-4 app-artifact continuity chain.
6. **Codex audit skips gracefully** if `codex` is missing, but the skip is reported loudly - never
   counted as a pass.
7. **One workflow per module.** Do not mix videos from different modules in one run.
8. **600s watchdog** is background-only - run hand-spawned build agents foreground, or use the
   Workflow engine.

## Reference files
- The planner: `.claude/skills/workflow-plan/skill.md` (produces this skill's `plans/module_<N>/` input).
- The build command each agent runs: `.claude/commands/build-video.md`.
- The verify checks: `.claude/commands/validate-notebooks.md`, `.claude/commands/verify-research.md`.
- Worktree helper: `.claude/skills/workflow-execute/scripts/worktree.sh` (SCRIPT PORT PENDING - still topic-arged).
- Plan loader: `.claude/skills/workflow-execute/scripts/load_wave.py` (ported this pass).
- Notebook/app gate runner: `.claude/skills/workflow-execute/scripts/validate_notebooks.py` (SCRIPT PORT PENDING).
- Codex review: `.claude/skills/codex-consult/scripts/run.py`.
- Named workflow: `.claude/workflows/wave-execute.js` (ported this pass, exists on disk; template pointer: `templates/wave.workflow.js`).
