---
name: workflow-execute
description: EXECUTE one course MODULE's plan (the plans/module_<N>/ directory produced by /workflow-plan) as a parallel swarm of topic notebook builds. One git worktree per topic; each agent runs /build-topic-notebook in blanket-go mode then self-verifies (AI-tells clean, exercise teaching cells bare # None, solution filled+runnable, cell-for-cell parity, Beat-4 continuity). Topics own disjoint files so the combine is a trivial union with no conflicts. After all topics merge - one codex audit of the whole module, then run verify again across all topics. HARD GATE: refuses to run if research/cards are missing (research happens in /workflow-plan). This is the RUNNER half; /workflow-plan is the PLANNER. Usage: /workflow-execute <plans/module_N dir> [--only topic_N] [--dry-run]
argument-hint: "<plans/module_N | INDEX.md> [--only topic_N] [--dry-run]"
disable-model-invocation: false
user-invocable: true
---

# workflow-execute (course module runner)

The execution half of the workflow pair. **`/workflow-plan` is the PLANNER** - it produces the
`plans/module_<N>/` directory (one `.card.yaml` + one transition prompt per topic) that THIS skill
consumes. One workflow per module.

The course structure:

```
module  ->  many topics  ->  each topic has its OWN research plan and its OWN notebook build
```

`$ARGUMENTS` = `<plans/module_<N> dir | INDEX.md> [flags]`.

## HARD GATE: no execution without research
The first thing this skill does is confirm the plan dir exists and that EVERY topic card points to a
`research_plan` (`plans/topic_<N>_<slug>.md`) that EXISTS and passed `/verify-research`. If any topic's
research plan is missing, **STOP** and tell the user to run `/workflow-plan <module>` first. Research
is done in the planner, never here. The cards ARE the proof research happened; no cards -> no run.

## The mental model - one worktree per TOPIC, master is the merger

**One git worktree per topic. The worktree IS the isolation.** All topics in a module fan out in
parallel. Unlike a software epic, the topics here write DISJOINT files:

```
plans/topic_<N>_<slug>/diagrams/*.mmd
exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb
solutions/topic_<N>_<slug>/topic_<N>_<slug>.ipynb
```

No two topics touch the same path, so the combine step is a trivial UNION - there are no merge
conflicts to resolve. The worktree is still used (clean isolation, easy resume, clean per-topic
diffs), but merging back is mechanical.

The per-topic pipeline (all topics of the module run this concurrently):
```
create worktree  ->  hand the agent its transition prompt  ->  agent runs /build-topic-notebook
   (blanket-go)  ->  agent SELF-VERIFIES the notebook pair  ->  MASTER merges the (disjoint) files into feat
```
After ALL topics are merged into feat:
```
->  CODEX AUDIT of the whole module  ->  run the notebook VERIFY again across all topics  ->  done
```

Two audit points: (1) per-topic self-verify, gating each branch before it merges; (2) module-level
codex audit + a final verify sweep, reviewing the combined whole.

## Flags
- `--only topic_N` - run a single topic (resume / fix one topic).
- `--dry-run` - list the topics, their worktrees, and the files each will own, then STOP. Always do
  this first.

## Step 0 - Load the plan (always `--dry-run` first)
Read `plans/module_<N>/INDEX.md` and every `plans/module_<N>/tasks/topic_<N>.card.yaml`. For each
topic confirm: the `research_plan` file exists; `build_command` is `/build-topic-notebook <N>`; the
`files_owned` are disjoint from every other topic (they will be - sanity-check anyway); and
`chatbot_artifact_in` matches the prior topic's `chatbot_artifact_out` (the continuity chain). Emit
and STOP if `--dry-run`:
```
Module <N>  (one parallel wave - topics own disjoint files)
  topic_1   worktree wf/module_<N>/topic_1   owns: exercises/topic_1_*, solutions/topic_1_*, plans/topic_1_*/diagrams
  topic_2   worktree wf/module_<N>/topic_2   owns: exercises/topic_2_*, ...
  ...
  continuity chain: topic_1 OUT={chatbot, ...} -> topic_2 IN={chatbot, ...} -> ...
  overlaps: NONE (disjoint by construction)
```

## Step 1 - Create worktrees + hand over the transition (one per topic)
For each topic, create its worktree off the feature branch HEAD and give the agent its transition
prompt (already written by `/workflow-plan` at `plans/module_<N>/transitions/topic_<N>.md`):
```bash
.claude/skills/workflow-execute/scripts/worktree.sh up topic_<N> module_<N>
```
The transition prompt is the agent's entire brief (it is self-contained - the agent gets only its
worktree + its transition). It instructs the agent to, IN ITS OWN WORKTREE:

1. Read its research plan `plans/topic_<N>_<slug>.md`.
2. Run `/build-topic-notebook <N>` in **BLANKET-GO mode** - this is an autonomous swarm agent, so it
   does NOT pause for the human 5-cell approval checkpoints; it builds straight through. It STILL runs
   the per-batch validation and the AI-tells scan at every 5-cell boundary, and STILL invokes
   `/save-state` at every 10-cell boundary. **It STILL builds CELL BY CELL - exactly one cell per
   NotebookEdit, verifying the cell-id ordering before every single NotebookEdit.** Blanket-go skips
   ONLY the human-approval pause; it does NOT relax the one-cell-at-a-time or cell-id-ordering
   discipline, and it never batches cells.
3. Build the EXERCISE notebook, then the SOLUTION notebook (cell-for-cell identical, `# None` filled).
4. Touch ONLY its `files_owned`. Never edit another topic's files or any shared file.
5. SELF-VERIFY before reporting done (Step 2 checks, run inside the worktree).
6. Commit on its branch and report green/red + branch + files-changed (use a structured schema).
   The agent does NOT merge and does NOT push - the master merges.

The agent does NOT ask the human anything and does NOT pause - everything it needs is in the
transition + the research plan (which already went through `/run-research-topic` -> `/verify-research`
at plan time).

## Step 2 - Per-topic SELF-VERIFY (before merge)
As each build agent reports done, confirm its notebook pair against its worktree branch (this is the
notebook equivalent of the per-task verifier; the checks come from `/validate-notebooks` and
`/verify-research`):
- Exercise: every teaching code cell is a bare `# None` and genuinely blank (no leaked solution);
  setup cells fully runnable.
- Solution: every teaching cell filled and runnable; no `# None` left in teaching cells.
- Pair: exercise and solution are cell-for-cell identical (same count, types, markdown, order).
- Every concept has all 4 beats and a diagram placeholder.
- Beat 4 references `chatbot_artifact_in` by exact name.
- AI-tells scan: clean (no em/en dash, no Unicode multiplication, no bare `---`).
If RED -> bounce back to the build agent (same worktree) to fix, then re-verify. Only a green branch
proceeds to merge.

## Step 3 - MASTER combines into feat (trivial union, no conflicts)
You (the master) are the sole merger. Because topics own disjoint files, each merge is a clean
fast-forward/union - there are no conflicts to resolve. Merge each topic's branch into the feature
branch the moment its self-verify passes (incremental, not batched):
```bash
git checkout <feat-branch>
git merge --no-ff wf/module_<N>/topic_<N>
```
If git ever reports a conflict here, something violated the disjoint-files invariant (two topics wrote
the same path) - STOP and investigate the plan rather than force-resolving. Never let agents merge;
never push (the user pushes to origin).

## Step 4 - MODULE-LEVEL codex audit + final verify (after ALL topics merged)
Once every topic is merged into feat:
1. **Codex audit of the whole module.** Run a codex review over the combined module:
   ```bash
   ~/venvs/global/bin/python3 .claude/skills/codex-consult/scripts/run.py --model o3 \
     "Adversarially review the merged Module-<N> notebooks (git diff <feat-base>..HEAD):
      per topic - is every concept taught with a diagram (diagram-first)? Is every teaching code cell
      a bare # None in the exercise and filled+runnable in the solution? Are exercise and solution
      cell-for-cell identical? Does each topic's Beat 4 reference the prior topic's chatbot artifact by
      exact name, so the medical chatbot grows coherently across the module? Any AI-tells, any leaked
      solution in an exercise, any broken continuity. Cite file + cell."
   ```
   **Codex-missing policy:** if the `codex` binary is not on PATH, SKIP this step with a loud warning
   ("MODULE CODEX AUDIT SKIPPED - codex not installed") and continue. Do NOT treat a skipped audit as
   a pass - flag it in the final report so it is not mistaken for clean.
   **Truncation guard:** if the combined diff is large (many topics), run the audit per-topic plus one
   final continuity-only run over the Beat-4 chain, and require each run to enumerate the files it read.
2. **Final verify sweep.** Re-run the notebook verify (Step 2 checks) across ALL topics on merged feat,
   to catch anything the combine disturbed. Practically nothing should change (disjoint files), but the
   continuity chain is the one cross-topic property worth re-checking end to end.
3. **Fix loop.** Any RED / codex finding -> spawn a fix-agent in that topic's worktree, re-verify,
   re-merge, re-audit. Cap the loop (max ~3 rounds); if it never dries, STOP and escalate to the human.

## Step 5 - Resume / re-run
Interrupted? Re-run `/workflow-execute plans/module_<N>` - already-merged topics are detected by their
merge commit and skipped. Use `--only topic_N` to rebuild a single topic. If you drove the swarm via
the named `wave-execute.js` workflow, resume with `Workflow({scriptPath, resumeFromRunId:"<runId>"})`
(cached agents return instantly; stop a stuck run with `TaskStop` first).

## Step 6 - CLEANUP (after the module audit is green)
```bash
.claude/skills/workflow-execute/scripts/worktree.sh down topic_<N>     # removes worktree + branch
```

## Running the swarm via the named workflow (optional but preferred)
There is a canonical runnable workflow at `.claude/workflows/wave-execute.js` (build -> verify ->
merge -> audit). Drive it by name with the plan as `args` rather than hand-authoring a per-module
script. For a tiny module (<=2 topics) foreground Agent calls are fine. Never background standalone
build agents - the 600s watchdog kills them; the Workflow engine path avoids it and is resumable.

## Hard rules (course-specific)
1. **No research, no run.** Every topic card must point to an existing, verified `research_plan`.
   Research happens in `/workflow-plan`, never here.
2. **One worktree per topic; topics own disjoint files.** The combine is a union - a real git conflict
   means the disjoint invariant was violated; STOP, do not force-resolve.
3. **Single merger.** Exactly one merger (the master), into the FEATURE branch, never main. Build
   agents never merge or push. The user pushes feat to origin.
4. **Blanket-go inside the swarm.** Swarm build agents skip the human 5-cell approval pause but STILL
   run per-batch validation, the AI-tells scan, and /save-state at 10-cell boundaries. They STILL
   build cell by cell (one cell per NotebookEdit) and verify cell-id ordering before every edit -
   blanket-go never relaxes that; it never batches cells.
5. **Two audit points.** Per-topic self-verify gates each branch before merge; the module-level codex
   audit + final verify sweep reviews the combined whole and the Beat-4 continuity chain.
6. **Codex audit skips gracefully** if `codex` is missing, but the skip is reported loudly - never
   counted as a pass.
7. **One workflow per module.** Do not mix topics from different modules in one run.
8. **600s watchdog** is background-only - run hand-spawned build agents foreground, or use the
   Workflow engine.

## Reference files
- The planner: `.claude/skills/workflow-plan/skill.md` (produces this skill's `plans/module_<N>/` input).
- The build command each agent runs: `.claude/commands/build-topic-notebook.md`.
- The notebook verify checks: `.claude/commands/validate-notebooks.md`, `.claude/commands/verify-research.md`.
- Worktree helper: `.claude/skills/workflow-execute/scripts/worktree.sh`.
- Plan loader: `.claude/skills/workflow-execute/scripts/load_wave.py`.
- Codex review: `.claude/skills/codex-consult/scripts/run.py`.
- Named workflow: `.claude/workflows/wave-execute.js` (template pointer: `templates/wave.workflow.js`).
