# 07 - Enforced Rules

The non-negotiables that govern the whole pipeline, plus the gates table. These come from the engine
commands, the root `CLAUDE.md`, and the lessons in [08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md).

## The non-negotiables

1. The DoD is the spine. `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` is written
   FIRST (by `/iterative-app-building N`). Research (`/run-research-module`), cards (`/workflow-plan`),
   and build (`/build-module`, `/build-video`) each READ it as a HARD GATE: they refuse to run if it
   is missing, validate their video list + app_artifact in/out against it (mismatch stops to
   reconcile), and treat its per-video V-rows as the build acceptance criteria. For N>1 the inherited
   symbols come from module N-1's DoD rollup (M<N-1>-I), so Module N builds on top of Module N-1.
2. Build the reference app before slicing. `/build-reference-app N` builds the REAL
   `reference_app/module<N>/` app sequentially against the DoD (the whole app up to that module, NOT
   sliced by video). It is a HARD PREREQUISITE for `/workflow-plan`, `/build-module`, and
   `/build-video`, which SLICE the course before/after videos FROM the built app and refuse to run if
   it is not built green. The built app is the single source of truth; course videos are checkpoints
   carved from it, never re-invented. `/build-reference-app` itself refuses without the DoD (so the
   order is `/iterative-app-building N` -> `/build-reference-app N` -> slice).
3. Manifest first. Every engine command reads `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` before any
   work and hard-stops if it is missing. It must be committed on `main` so worktrees inherit it.
4. Five research cycles, each invoking `/research`. A cycle without a real `/research` invocation
   does not count. Raw WebSearch/WebFetch or "I already know this" do not satisfy it.
5. PRE-WRITE SELF-CHECK all-YES before any plan is written. Any NO means fix first, do not write.
6. Bare `# None` only for teaching cells. Never `# YOUR CODE`, never a signature stub, never numbered
   micro-steps, never tiers. Setup cells are always fully runnable in both notebooks.
7. Four-beat arc per concept: problem, diagram, isolated-demo `# None`, app-build `# None`.
8. Diagram-first. Every concept gets a diagram before any code; diagrams are the primary teaching
   device.
9. Byte-for-byte app copy. `before/app` of K equals `after/app` of K-1; copy with `cp -R`, never
   retype. Corpora are the only shared-not-copied exception (`assets/`).
10. Disjoint `files_owned`. Each video owns its own folders; `overlaps` must be `{}`. A real merge
    conflict means the invariant was violated - STOP, do not force-resolve.
11. One merger. The orchestrator (master) is the sole merger. Agents create and commit on their own
    branch; they never merge and never push.
12. RESEARCH and PLAN never delete. Agents only create and commit. No `rm`/`rm -rf` in agent prompts,
    no writes outside the worktree, absolute worktree paths only.
13. HEAD-based worktrees. Create them with `worktree.sh` (`git worktree add ... HEAD`), not the
    built-in isolation flag, so every worktree branches from the correct, current base.
14. Batch to respect the rate limit. Fire research/build agents in batches of about 3, not all at
    once.
15. AI-tells zero tolerance. Plain ASCII in all authored content: no em dashes, no en dashes, no
    Unicode multiplication sign, no bare `---` separators. Emojis in headers are fine.
16. No skipped gates. Every gate below must be honored.
17. Sequential tool calls. One tool call per response block (a house rule). Parallelism is between
    agents, never batched tool calls in one block.
18. Build parallelism is MODULE-LEVEL ONLY. Videos within a module build SEQUENTIALLY (the continuity
    chain before/app[K] == after/app[K-1] forbids parallel videos). Modules build in PARALLEL (one
    worktree per module, each sequential inside) ONLY in COURSE mode, and ONLY after every reference
    app is built (the serial Phase 1 chain). The reference-app chain itself is serial. See
    docs/10-REFERENCE-APP-MODEL.md and the workflow-execute two-mode model.
19. Two-gate per-video acceptance, DETERMINISTIC FIRST. A video is accepted only when GATE 1
    (deterministic `slice_gate.py`: checkpoint-equality, delta-scope AST, continuity, tests) passes AND
    THEN GATE 2 (codex adversarial narrative) passes. Gate 1 runs first; if it fails, codex does not
    run. Equality / "exactly the declared delta" / "nothing else" are NEGATION constraints: the LLM
    Critic has NEGATION BLINDNESS (it underweights them and passed drifted slices), so these are ALWAYS
    checked deterministically and NEVER decided by codex. Prefer carving slices from the reference app
    via git so checkpoint-equality holds by construction. See docs/06-WORKFLOW-BUILD.md Step 3b.

## The gates table

| Gate | Where / command | What it blocks | How to clear it |
|------|-----------------|----------------|-----------------|
| DoD exists (the spine) | `/run-research-module`, `/build-reference-app`, `/workflow-plan`, `/build-module`, `/build-video` | research, reference-app build, cards, and slice | run `/iterative-app-building N` to write the DoD |
| Reference app built | `/build-reference-app` (DoD gate) then `/workflow-plan`, `/build-module`, `/build-video` (built gate) | slicing the course videos | run `/build-reference-app N` to build the real app green |
| Manifest exists | every engine command | all work | run `/init-course`, commit the manifest |
| Video list matches DoD | `/run-research-module` (HUMAN GATE 1) | research starts | confirm the list; it must match the DoD (mismatch -> reconcile) |
| Research complete | `/run-research-video` | writing the plan | 5 cycles done, each with `/research`, self-check all-YES |
| Plan verified | `/verify-research` | the plan reaching build | PASS all 14 checks; re-research on FAIL |
| Continuity holds | reconcile (audit) | indexing as done | chain in == prior out across all videos |
| AI-tells clean | scan (audit) | indexing as done | plain ASCII everywhere |
| Cards approved | `/workflow-plan` (HUMAN GATE 2) | build starts | approve the per-video cards |
| Wave safe | `load_wave.py` | the swarm starting | `problems` empty, `overlaps` == {} |
| Per-video GATE 1 (deterministic) | `slice_gate.py` | running codex + advancing to K+1 | checkpoint-equality (after[K] == reference snapshot at K), delta-scope AST (== DoD declared set, no leakage/omission), continuity (before[K] == after[K-1]), tests green - `problems` empty |
| Per-video GATE 2 (codex) | codex adversarial review | advancing to K+1 | teaching narrative / 4-beat / `# None` / slides / AI-tells; runs ONLY after Gate 1 passed; never judges equality/scope |
| Module reconciled | reconcile (build) | calling the module done | byte-for-byte spine + artifact chain hold |
| Module audited | adversarial audit | calling the module done | diagram-first, 4-beat, `# None`, AI-tells, branding |

## Preconditions before any swarm (the checklist that prevents wasted runs)

- DoD exists at `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` (the spine).
- Reference app built green at `reference_app/module<N>/` (required before any course slice).
- Manifest committed on `main`.
- Engine commands committed on `main`.
- Corpus present under `assets/`.
- Clean git: only `main`, no stray `wf/` worktrees or branches.
- The `/research` skill resolves globally.

If any is false, fix and commit FIRST. Firing a swarm into a broken setup wastes a full run (we did
it twice; see [08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md)).
