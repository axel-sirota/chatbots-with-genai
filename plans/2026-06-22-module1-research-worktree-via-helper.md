# Plan: Module 1 research re-run, worktrees via worktree.sh helper (not the built-in flag)

Date: 2026-06-22
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Supersedes the worktree mechanism in: module1-research-rerun.js (v1) and module1-research-rerun-v2.js (v2).

## Why the last two runs failed
- v1 used the built-in Workflow `isolation: "worktree"` flag. That flag cut each worktree from a
  STALE base (d6a4a3b "tets", the old pre-MedAssist tree) instead of current main. v2's agent landed
  on old ecs-deployment/ content with no manifest. Plus a Claude Max rate limit (7 agents at once).
- v2 dropped worktrees entirely (ran on main, batched 3). Axel wants worktrees back to avoid any
  merge/dedup risk between agents.

## The working pattern (verified in ticket-ocr + telegram_flights)
Both repos isolate parallel agents with a shell helper, NOT the built-in flag:
  `.claude/skills/workflow-execute/scripts/worktree.sh` -> `git worktree add "$WT" -b "$BR" HEAD`
The `HEAD` argument is the fix: it always branches from CURRENT HEAD (3d25e18, which has the manifest
+ engines), never a stale default. ticket-ocr and telegram_flights ship the IDENTICAL worktree.sh.

This repo ALREADY has its own adapted copy (purpose-built for the video model):
- worktree dir: <repo>/wf/module_1/video_<K>  (in-repo)
- branch: wf/module_1/video_<K>
- `up`  : git worktree add ... HEAD ; symlinks .venv/.env/assets in (git-excluded) so the corpus is reachable
- `down`: GUARDED teardown (refuses to lose unmerged work; snapshots a bundle)

## Decision locked (Axel, this turn)
Agents run in WORKTREES, created via worktree.sh (HEAD-based), NOT the built-in isolation flag.

## Validated facts (this turn, per pre-planning protocol)
1. ticket-ocr worktree.sh line 42 = telegram_flights line 42 = `git worktree add "$WT" -b "$BR" HEAD` (IDENTICAL).
2. Local chatbots-with-genai worktree.sh line 56 = same `... HEAD` mechanic, adapted to <repo>/wf/module_<N>/video_<K>.
3. Built-in `isolation:"worktree"` cut from stale d6a4a3b (confirmed by run-1 v2 agent's report: old tree, no manifest).
4. Current HEAD 3d25e18 has: CORE_TECHNOLOGIES_AND_DECISIONS.md, the 5 engine commands, assets scaffold. Correct base.
5. Rate limit: 7 simultaneous research agents (5 /research cycles each) hit Claude Max. Mitigation: batches of 3.

## Execution (sequential tool calls; Workflow tool spawns the parallel agents)
HEAD is already correct (3d25e18) and the repo is clean (only main, no plans/module1/, no wf/). So:

### Phase 3 (retry, worktree-via-helper)
Workflow script (new: module1-research-rerun-v3.js):
- VIDEOS = the 7 confirmed (v1..v6 + epilogue), each writes ONLY plans/module1/video_<K>.md.
- For EACH video agent, the agent itself (as its FIRST step) runs:
    bash .claude/skills/workflow-execute/scripts/worktree.sh up video_<K> module_1
  then `cd` into <repo>/wf/module_1/video_<K>, and runs /run-research-video <K> + /verify-research <K>
  THERE (the worktree inherits HEAD = 3d25e18, so the manifest + engines + /research are all present;
  /research is a global command so it resolves regardless).
  The agent writes plans/module1/video_<K>.md INSIDE its worktree, commits on wf/module_1/video_<K>,
  does NOT push, does NOT merge.
- Batches of 3 (rate limit): [v1,v2,v3] -> [v4,v5,v6] -> [epilogue]. parallel() barrier per batch.
- NO built-in isolation flag anywhere.

### Phase 3b (merge - the master merges, serial)
After all 7 agents finish, I (the orchestrator, sequentially) merge each wf/module_1/video_<K>
branch's single file back to main. Because each branch touched a DISJOINT path
(plans/module1/video_<K>.md), the merges are conflict-free by construction (this is the dedup/merge
safety Axel wants - one file per branch, no two branches touch the same path).
  for K in 1 2 3 4 5 6 epilogue: git checkout main; git merge --no-ff wf/module_1/video_<K> (or just
  `git checkout wf/module_1/video_<K> -- plans/module1/video_<K>.md` then commit, simpler + no merge commit).
Then worktree.sh down video_<K> for each (guarded teardown).

### Phase 3c (reconcile)
1 reconcile agent on main: read all 7 plans/module1/video_<K>.md, check the continuity chain in
order, sub_folders, AI-tells, corpus refs. Report ALL-GREEN or NEEDS-FIX. Read-only.

### Phase 4 (index)
I write plans/module1/INDEX.md: research+verified [x] per video; card+build [ ].

## Continuity chain to verify (reconcile)
v1 [] -> v2 [medassist_script] -> v3 [medassist_app] -> v4 [medassist_app+memory+sysprompt]
-> v5 [medassist_app, web_search] -> v6 [medassist_app, web_search, file_search] -> epilogue [same on Bedrock].

## NOT in this pass
- No cards/transitions (that is /workflow-plan, GATE 2). No app/notebook/slides built. Corpus never committed.

## Verification at end
- All 7 plans on main; each PASSED /verify-research; continuity chain holds; AI-tells clean.
- git worktree list = only main (all video worktrees torn down via worktree.sh down).
- plans/module1/INDEX.md written. No module_1/ artifacts, no cards.

## Risk note
Even batched at 3, each agent runs 5 /research cycles, so a batch could still brush the rate limit.
If a batch trips, fall back to fully sequential (one video at a time) - slow but certain.
