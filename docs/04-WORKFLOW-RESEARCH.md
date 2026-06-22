# 04 - Workflow: RESEARCH (runbook)

Status: PROVEN end to end on Module 1, 2026-06-22 (all 7 plans researched, verified, merged,
indexed).

Risk: medium (spawns many agents, each doing web research). Duration: tens of minutes for a 7-video
module. Owner: orchestrator (you), with a human at the two gates.

See `diagrams/worktree-swarm.mmd`.

## Preconditions (HARD - check all before firing)

1. Manifest `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` exists AND is committed on `main`.
   `/run-research-video` and `/verify-research` both hard-stop without it. Worktrees are checkouts of
   committed `main` HEAD, so an uncommitted manifest is invisible to them.
2. Engine commands committed on `main`: `run-research-video`, `run-research-module`,
   `verify-research` (and `build-video`, `build-module` for later). Same reason: worktrees inherit
   only committed HEAD.
3. Corpus present under `assets/medical_textbooks/` (gitignored).
4. Clean git: only `main`, no stray `wf/` worktrees or branches. Check with `git worktree list` and
   `git branch`.
5. The `/research` skill resolves (it is a global command at `~/.claude/commands/research.md`, so it
   is visible regardless of worktree).

If any precondition fails, fix it FIRST and commit, then fire. Do not fire 7 agents into a setup
that cannot succeed (we did, twice; see [08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md)).

## The mechanic (why worktrees, and which kind)

One git worktree per video. The worktree IS the isolation. Each video writes only its own
`plans/module<N>/video_<K>.md`, so the writes are disjoint and the combine is a conflict-free union.

Create worktrees with the repo's helper, NOT the built-in Workflow `isolation: "worktree"` flag. The
helper branches from current HEAD; the built-in flag branched from a stale base in our runs and put
agents on old pre-MedAssist content. The helper's key line
(`.claude/skills/workflow-execute/scripts/worktree.sh`, line 56):

```
git worktree add "$WT" -b "$BR" HEAD
```

The `HEAD` argument is the fix: the worktree always branches from current HEAD, which has the
committed manifest and engines. The helper also symlinks `.venv`, `.env`, and `assets` into the
worktree (git-excluded) so the corpus is reachable. `worktree.sh down` does a GUARDED teardown: it
refuses to lose uncommitted or unmerged work and snapshots a recoverable bundle first.

This is the same `worktree.sh` mechanic used in the ticket-ocr and telegram_flights repos.

## Steps

1. HUMAN GATE 1: confirm the video list (see [03-HOW-A-MODULE-IS-MADE.md](03-HOW-A-MODULE-IS-MADE.md)).
2. Fire the research workflow (Workflow tool). For each video, the agent:
   - creates its worktree: `worktree.sh up video_<K> module_<N>` (if a stale branch exists, run
     `worktree.sh down video_<K> --force` first, then `up` again),
   - `cd` into `wf/module_<N>/video_<K>`,
   - verifies it is on the right base (`ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` succeeds and
     `ls module_1/` shows the video folders); if not, STOP and report - do not proceed on a wrong
     base,
   - runs `/run-research-video <K>` (5 research cycles, each invoking `/research`; prints the
     PRE-WRITE SELF-CHECK all-YES; writes `plans/module<N>/video_<K>.md`),
   - runs `/verify-research <K>`; if it FAILS, re-run `/run-research-video` with the feedback and
     re-verify (cap a few attempts),
   - commits `plans/module<N>/video_<K>.md` on its `wf/module_<N>/video_<K>` branch. Does NOT push,
     does NOT merge, does NOT delete anything.
3. BATCH to respect the rate limit. Fire in batches of about 3 (each agent runs 5 research cycles;
   all-at-once trips the Claude Max limit). For a 7-video module: `[1,2,3]`, then `[4,5,6]`, then
   `[epilogue]`.
4. Merge (orchestrator is the SOLE merger). After the agents finish, bring each branch's single plan
   file to `main`. Disjoint paths make this conflict-free. The simplest form:
   `git checkout wf/module_<N>/video_<K> -- plans/module<N>/video_<K>.md`, then stage and commit all
   seven at once.
5. Tear down: `worktree.sh down video_<K>` for each (guarded). Confirm only `main` remains.
6. Hand to AUDIT (see [05-WORKFLOW-AUDIT.md](05-WORKFLOW-AUDIT.md)).

## Output

- `plans/module<N>/video_<K>.md` for every video, on `main`.
- (Audit then writes `plans/module<N>/INDEX.md`.)

## The non-negotiable for this phase

RESEARCH and PLAN never delete. Agents create files and commit them. They never run `rm`/`rm -rf`,
never touch paths outside their worktree, and use absolute worktree paths (shell `cd` does not
persist between Bash calls, so a bare relative path can resolve to `$HOME`). This rule exists because
an agent once ran `rm -rf ~/plans` and destroyed unrelated files. See
[08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md).
