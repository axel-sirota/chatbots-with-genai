# 07 - Enforced Rules

The non-negotiables that govern the whole pipeline, plus the gates table. These come from the engine
commands, the root `CLAUDE.md`, and the lessons in [08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md).

## The non-negotiables

1. Manifest first. Every engine command reads `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` before any
   work and hard-stops if it is missing. It must be committed on `main` so worktrees inherit it.
2. Five research cycles, each invoking `/research`. A cycle without a real `/research` invocation
   does not count. Raw WebSearch/WebFetch or "I already know this" do not satisfy it.
3. PRE-WRITE SELF-CHECK all-YES before any plan is written. Any NO means fix first, do not write.
4. Bare `# None` only for teaching cells. Never `# YOUR CODE`, never a signature stub, never numbered
   micro-steps, never tiers. Setup cells are always fully runnable in both notebooks.
5. Four-beat arc per concept: problem, diagram, isolated-demo `# None`, app-build `# None`.
6. Diagram-first. Every concept gets a diagram before any code; diagrams are the primary teaching
   device.
7. Byte-for-byte app copy. `before/app` of K equals `after/app` of K-1; copy with `cp -R`, never
   retype. Corpora are the only shared-not-copied exception (`assets/`).
8. Disjoint `files_owned`. Each video owns its own folders; `overlaps` must be `{}`. A real merge
   conflict means the invariant was violated - STOP, do not force-resolve.
9. One merger. The orchestrator (master) is the sole merger. Agents create and commit on their own
   branch; they never merge and never push.
10. RESEARCH and PLAN never delete. Agents only create and commit. No `rm`/`rm -rf` in agent prompts,
    no writes outside the worktree, absolute worktree paths only.
11. HEAD-based worktrees. Create them with `worktree.sh` (`git worktree add ... HEAD`), not the
    built-in isolation flag, so every worktree branches from the correct, current base.
12. Batch to respect the rate limit. Fire research/build agents in batches of about 3, not all at
    once.
13. AI-tells zero tolerance. Plain ASCII in all authored content: no em dashes, no en dashes, no
    Unicode multiplication sign, no bare `---` separators. Emojis in headers are fine.
14. No skipped gates. Every gate below must be honored.
15. Sequential tool calls. One tool call per response block (a house rule). Parallelism is between
    agents, never batched tool calls in one block.

## The gates table

| Gate | Where / command | What it blocks | How to clear it |
|------|-----------------|----------------|-----------------|
| Manifest exists | every engine command | all work | run `/init-course`, commit the manifest |
| Video list confirmed | `/run-research-module` (HUMAN GATE 1) | research starts | confirm the derived list |
| Research complete | `/run-research-video` | writing the plan | 5 cycles done, each with `/research`, self-check all-YES |
| Plan verified | `/verify-research` | the plan reaching build | PASS all 14 checks; re-research on FAIL |
| Continuity holds | reconcile (audit) | indexing as done | chain in == prior out across all videos |
| AI-tells clean | scan (audit) | indexing as done | plain ASCII everywhere |
| Cards approved | `/workflow-plan` (HUMAN GATE 2) | build starts | approve the per-video cards |
| Wave safe | `load_wave.py` | the swarm starting | `problems` empty, `overlaps` == {} |
| Per-video build valid | `/build-video` self-verify | merging that video | before/after app + notebook checks pass |
| Module reconciled | reconcile (build) | calling the module done | byte-for-byte spine + artifact chain hold |
| Module audited | adversarial audit | calling the module done | diagram-first, 4-beat, `# None`, AI-tells, branding |

## Preconditions before any swarm (the checklist that prevents wasted runs)

- Manifest committed on `main`.
- Engine commands committed on `main`.
- Corpus present under `assets/`.
- Clean git: only `main`, no stray `wf/` worktrees or branches.
- The `/research` skill resolves globally.

If any is false, fix and commit FIRST. Firing a swarm into a broken setup wastes a full run (we did
it twice; see [08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md)).
