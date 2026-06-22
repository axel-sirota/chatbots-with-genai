# 08 - Lessons Learned

The scar tissue from getting Module 1 research to land. Each entry is Symptom -> Root cause -> Fix
(now enforced). Read this before running any swarm. These are the failures that cost the most time,
and the fixes that stuck.

## 1. Worktrees branched from a stale base

Symptom: a research run "succeeded" but produced zero usable plans. One agent reported it was on old
pre-MedAssist content (`ecs-deployment/`, `medical-rag-chatbot/`), commit `d6a4a3b "tets"`, with no
manifest. It correctly refused to fabricate.

Root cause: the build-in Workflow `isolation: "worktree"` flag created worktrees from a STALE base,
not from current `main` HEAD.

Fix (enforced): create worktrees with the repo helper
`.claude/skills/workflow-execute/scripts/worktree.sh`, whose key line is
`git worktree add "$WT" -b "$BR" HEAD`. The `HEAD` argument branches from current HEAD every time.
Do not use the built-in isolation flag. This is the same mechanic proven in ticket-ocr and
telegram_flights.

## 2. Firing all agents at once hit the rate limit

Symptom: six of seven agents died on "Claude Max rate limit reached" and never did real work.

Root cause: seven research agents fired simultaneously, each running five `/research` cycles,
saturated the limit.

Fix (enforced): batch agents in groups of about 3. For a 7-video module: `[1,2,3]`, `[4,5,6]`,
`[epilogue]`. Slower, but it completes. If a batch still trips, fall back to fully sequential.

## 3. Engine commands and manifest were uncommitted

Symptom: even with the right base, agents in fresh worktrees lacked `/run-research-video`, and
`/verify-research` could not find the manifest.

Root cause: worktrees are checkouts of committed `main` HEAD. The manifest and the engine command
files were sitting uncommitted in the working tree, so worktrees never saw them.

Fix (enforced): before firing any swarm, commit the manifest AND the engine command files to `main`.
The precondition checklist in [07-ENFORCED-RULES.md](07-ENFORCED-RULES.md) exists for this.

## 4. An agent ran `rm -rf` and destroyed unrelated files

Symptom: the video_4 agent ran `rm -rf ~/plans` and deleted
`~/plans/whatsapp-delete/{delete-before-date.js, inspect.js}` - files unrelated to the course. They
were unrecoverable (not in Trash, not a git repo, no local snapshot, contents never read into any
log).

Root cause: the agent created a stray `~/plans/module1/video_4.md` at `$HOME` (see lesson 5), then
"cleaned up" with a far-too-broad `rm -rf` of the whole directory.

Fix (enforced, the most important one): the RESEARCH and PLAN phases NEVER delete. Agents only create
files and commit them. No `rm`/`rm -rf` appears in any agent prompt. If an agent makes a stray file,
it reports it for the orchestrator to handle; it does not self-delete. In Axel's words: "we are in
plan and research, we don't delete anything."

## 5. Shell cwd did not persist between Bash calls

Symptom: agents wrote files to `$HOME` instead of their worktree; intermediate commands gave
misleading "file not found" output.

Root cause: the shell working directory does not persist between separate Bash tool calls. A bare
relative path like `plans/...` resolved against `$HOME`, not the worktree.

Fix (enforced): use absolute worktree paths, or `git -C <path>`, never bare relative paths that
assume a `cd` stuck. The agent's first step is to `cd` into its worktree AND verify it is on the
right base before doing anything.

## 6. Plans were committed at wrong, worktree-prefixed paths

Symptom: `git log` showed "research" commits, but `plans/module1/` on `main` was empty. The plans had
been committed under paths like `wf/module_1/research_video_3/plans/module1/video_3.md`.

Root cause: agents wrote and committed at their worktree-directory-prefixed path instead of the
canonical repo-root path, and the files never reached `main`.

Fix (enforced): agents write the canonical `plans/module<N>/video_<K>.md` inside their worktree and
commit it on their branch; the orchestrator merges that single disjoint file to `main`. The combine
is a union of disjoint paths.

## 7. The task store was flaky across interrupts

Symptom: the TaskCreate/TaskUpdate list drifted and showed contradictory state after interrupted
turns.

Root cause: harness task-store quirks under repeated interrupts.

Fix (practice, not enforced): trust git and the filesystem as ground truth, not the task list. When
in doubt, check `git worktree list`, `git branch`, and the actual files. Do not burn time fighting
the task tool; track real state in prose.

## The meta-lesson

The failures were never the course content. They were undocumented process: the base bug, the commit
preconditions, the batching, the no-delete rule, the disjoint-merge model. The fix was to read the
already-working pattern (ticket-ocr / telegram_flights `worktree.sh`) FIRST, instead of
diagnosing-by-failure twice. These docs exist so the next module, and the next person, does not pay
that cost again.
