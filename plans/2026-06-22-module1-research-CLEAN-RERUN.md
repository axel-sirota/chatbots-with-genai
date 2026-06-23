# Plan: Clean teardown + fresh re-run of Module 1 research workflow

Date: 2026-06-22
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Decision (Axel, this turn): "Re-run whole workflow clean" + "clean up all so we run from 0".
Authoritative model: repo CLAUDE.md (module -> video; before/after x app/notebooks/slides).
Prior plan being superseded: plans/2026-06-21-module1-research-workflow.md (stalled mid-flight).

## Why we are doing this
The Phase A research workflow stalled in a corrupt state:
- The "research(...)" commits on main (26818bb, e28cb47, 78b304b, 00e4d3d) committed plan files at
  their WORKTREE paths (wf/module_1/research_video_*/plans/module1/...), NOT at the real
  plans/module1/ path. So plans/module1/ on main is empty, yet main has misleading research commits.
- 00e4d3d ALSO deleted four legacy command files (build-topic-notebook.md, build-week-notebook.md,
  run-research-topic.md, run_research_week.md) as a side effect. Those are the retired week/topic
  toolkit; their deletion is fine and intended (toolkit retarget), so we KEEP that deletion.
- Worktrees 1, 3, epilogue are not on isolated branches (share main HEAD); v4/v5/v6 are on branches.
- v2 was never researched.

A clean re-run regenerates all 7 plans, so none of the scattered plan content needs preserving.

## Current-state inventory (verified 2026-06-22)
- Registered worktrees (git worktree list): research_video_4, _5, _6 (branched).
- On-disk worktree dirs NOT registered: research_video_1, _3, _epilogue (stale, on main HEAD).
- Branches to remove: wf/module_1/research_video_4, _5, _6 (and _epilogue if it exists as a branch).
- Uncommitted plan files in working tree: plans/module1/video_1.md (untracked).
- main is ahead of origin/main by 6 commits, four of which are the bad research commits.

## GATE - what "clean up all" covers (NEED AXEL SIGN-OFF before any destructive step)
Decision A - the four bad research commits on main (26818bb, e28cb47, 78b304b, 00e4d3d):
  Option A1 (RECOMMENDED): leave them in history, just remove the stray committed worktree files in
    a new commit. Non-destructive to history. Safe because main is already pushed-divergent anyway.
  Option A2: git reset --hard back to e0cbe3a (the wip snapshot before the research commits),
    dropping all four. DESTRUCTIVE to local history. Only if Axel explicitly says reset.
  -> DEFAULT TO A1 unless Axel says "reset".

Decision B - keep the legacy command deletion from 00e4d3d? Yes (intended toolkit retarget). No action.

## Teardown steps (after GATE sign-off)
1. Remove registered worktrees:
   git worktree remove --force wf/module_1/research_video_4
   git worktree remove --force wf/module_1/research_video_5
   git worktree remove --force wf/module_1/research_video_6
2. Remove stale on-disk worktree dirs (not registered): research_video_1, _3, _epilogue.
   Use: git worktree remove --force <path> if it complains; else rm -rf the dir AFTER confirming it
   contains only regenerable plan files (verified: only plans/module1/*.md + a video_1/ subdir).
3. git worktree prune (clean .git/worktrees registry).
4. Delete the per-video branches:
   git branch -D wf/module_1/research_video_4 wf/module_1/research_video_5 wf/module_1/research_video_6
   (and wf/module_1/research_video_epilogue if present).
5. Remove the scattered committed worktree files on main (A1 path): one commit that deletes
   wf/module_1/research_video_*/ tracked files. Keep wf/ dir empty or remove it entirely.
6. Remove the uncommitted plans/module1/ working-tree content so plans/module1/ starts empty.
7. Verify clean: git worktree list shows only main; git branch shows only main; plans/module1/ empty
   or absent; wf/ empty or absent; git status clean (or only the intended teardown commit staged).

## Re-run steps (fresh Phase A, after teardown verified)
Re-execute the workflow per the (superseded) workflow plan's intent, but clean:
- GATE 1 video list is ALREADY confirmed (carried over from prior turn): 6 videos + epilogue,
  v2 = first-call-automation (merges source V2+V3), v4 adds a concept notebook. No re-confirm needed
  unless Axel wants to change it.
- Phase A: Workflow tool, one git worktree per video (v1..v6 + epilogue = 7 agents). Each agent:
  runs /run-research-video <K>, then /verify-research <K>, re-running until PASS, injecting the
  "very descriptive" requirement (slide-by-slide content; cell-by-cell notebook; exact app in/out).
  Writes ONLY plans/module1/video_<K>.md (disjoint paths -> parallel-safe).
- Phase B: 1 reconcile agent. Pull every plans/module1/video_<K>.md, check continuity chain
  (video K app_artifact_in == video K-1 app_artifact_out, in order), AI-tells scan, report drift.
- After workflow: I write plans/module1/INDEX.md (orchestrator owns it): research+verified [x],
  card+build [ ].

## Workflow authorization note
The global rule bans PARALLEL TOOL CALLS in one block, NOT parallel agents. The Workflow tool and
one-worktree-per-video agents are explicitly ALLOWED. Axel authorized "Re-run whole workflow clean"
this turn, which clears use of the Workflow tool for this re-run.

## NOT in this pass
- No cards/transitions (that is /workflow-plan <module>, GATE 2 - later).
- No notebooks/apps/slides built (that is /build-module / /build-video).
- No terraform, no supabase, no destroy of any .tfstate.

## Verification at end
- git worktree list: only main. git branch: only main (+ origin tracking).
- plans/module1/video_1.md .. video_6.md + video_epilogue.md all exist on main working tree and
  PASSED /verify-research.
- Continuity chain holds across all 7.
- plans/module1/INDEX.md written: research+verified [x], card+build [ ].
- AI-tells clean (plain ASCII, no em/en dash, no unicode x, no bare ---) in every plan.
- No module_1/ artifact created; no cards created.
