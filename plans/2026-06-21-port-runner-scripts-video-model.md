# Plan: Port the deferred runner scripts to the video model (make /build-module runnable)

Date: 2026-06-21
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Status: ARCHITECTURE - to execute via ONE foreground subagent after Axel's go.
Authoritative model: this repo's CLAUDE.md + the already-ported wave-execute.js and load_wave.py
(those two are the FROZEN contract this pass must match; do NOT change them).

## Why
The retarget pass ported wave-execute.js + load_wave.py to the video model, but left the execution
helper scripts topic/SDD-shaped (flagged SCRIPT PORT PENDING). /run-research-module 1 runs today;
/build-module 1 is wired but trips at runtime because wave-execute.js calls worktree.sh with video
args it does not understand. This pass ports the helpers so the build swarm runs clean end to end.

## The frozen contract (do NOT change - match it)
- wave-execute.js calls (line ~89): `.claude/skills/workflow-execute/scripts/worktree.sh up video_<k> module_<N>`
  and branches are `wf/module_<N>/video_<K>`. Worktree path is the sibling `<repo>-video_<k>` dir
  (git worktree add), per the runner's `const wt`.
- load_wave.py emits { module, videos[], merge_order[], overlaps{} }, each video =
  { id, slug, research_plan, build_command, files_owned, app_artifact_in, app_artifact_out }.
- This is a VIDEO COURSE: NO Postgres, NO Redis, NO S3, NO alembic, NO kryla markers, NO branch_guard,
  NO Test Constitution DB layers. Strip ALL of that. The isolation unit is the git worktree itself.

## Scripts (3) - exact target each

### 1. worktree.sh  (THE blocker - port first)
OLD (ticket-ocr): `up <agentslug> <plan-slug> [--ui]`; derives ticket_ocr_test_<slug> Postgres DB,
Redis DB index, S3 bucket prefix; writes .env.worktree with those exports; copies kryla
dod-read-<slug>.done marker; teardown guarded by Test-Constitution dirtiness + feat/ merge check.
NEW (video):
- Usage: `worktree.sh up video_<K> module_<N> [--ui]`  (match wave-execute.js call exactly),
  plus `down video_<K> [--force]`, `path video_<K>`. DROP the `testdb` subcommand entirely.
- branch = `wf/module_<N>/video_<K>`; worktree dir = sibling `<repo>-video_<K>` via `git worktree add`.
- KEEP: symlink .venv and .env from ROOT into the worktree (the course app + notebooks need the venv
  and the OpenAI/serper keys); add .venv/.env to the worktree git exclude; `--ui` is a no-op or
  dropped (no web-next here - if kept, make it harmless).
- DROP: TEST_DB_NAME/Postgres, REDIS_DB_INDEX, S3 bucket prefix, .env.worktree generation of those,
  kryla marker copy, ALLOW_DIRECT_MAIN/branch_guard notes.
- KEEP teardown SAFETY: refuse `down` if the worktree has uncommitted changes (minus .venv/.env);
  if branch not merged into the integration branch, snapshot a `git bundle` to .worktree-snapshots/
  before any deletion; never delete unmerged work without --force. (This is the global no-destroy
  ethos - preserve it.) Infer the integration branch from the BR prefix the runner uses.
- assets/: the shared corpus lives at repo-root assets/ and is referenced, not copied. Symlink
  assets/ into the worktree too (read-only ref) so a video's app/notebook can find it. (If simpler
  and safe, leave assets referenced by absolute repo path - but a symlink keeps the worktree runnable
  standalone, matching the CLAUDE.md full-copy-runnable intent. Pick the simplest correct option and
  note which.)

### 2. gen_transition.py  (writes the per-video agent brief)
OLD: hardcoded ROOT, a literal TASKS dict of ticket-ocr wave-0 slugs, extracts task blocks from
docs/mvp/first_test/<section>/plan.md, SDD/kryla/TDD/Test-Constitution rules.
NEW (video):
- Input is the load_wave.py plan (read the SAME cards: plans/module<N>/tasks/video_<K>.card.yaml,
  or accept the load_wave --json output). NO hardcoded task dict, NO hardcoded ROOT (derive from
  `git rev-parse --show-toplevel`).
- For each video, write TRANSITION.md into its worktree (`<repo>-video_<K>`) containing: the video
  id/slug, the branch, the pointer to its research plan (plans/module<N>/video_<K>.md) and its card,
  the build command (/build-video <K>), the files_owned, the app_artifact_in/out continuity note
  (before/app == prior video after/app), and the VIDEO hard rules: build ONLY the sub-folders that
  exist for this video; this is a recorded course (notebooks are a recording scaffold, bare # None
  live-fill; setup cells runnable); commit on this branch, do NOT push, do NOT merge (master merges);
  no SDD/kryla, no human approval pauses; AI-tells clean (plain ASCII).
- Replace ALL Test-Constitution / red-green-TDD / pytest-DB language with the video DoD: before/after
  app present + runnable, before/after notebooks unsolved/solved correct, before/slides if the card
  lists slides, AI-tells clean.

### 3. migration_reconcile.py  (RETIRE - do not port)
Pure alembic migration head reconciliation. A video course has no database and no migrations.
ACTION: do NOT port. Either delete it, or replace its body with a clear stub that exits 0 and prints
"migration_reconcile is not used in the video model (no database); retained as a no-op." Confirm
NOTHING references it: grep wave-execute.js, load_wave.py, the skills, the commands. The retarget
already removed migration logic from wave-execute.js, so this should be unreferenced. Remove any
lingering mention in workflow-execute/skill.md if present (flag, do not silently rewrite prose).

## validate_notebooks.py - OUT OF SCOPE this pass (still deferred)
422-line topic/exercise-solution validator. The markdown /validate-notebooks command is authoritative
for the video model meanwhile (already retargeted + flagged). Porting the .py is a separate later pass.
This plan does NOT touch it. Leave the SCRIPT PORT PENDING flag in place.

## Execution (ONE foreground subagent)
- General-purpose agent, foreground (not background). It reads the 3 sources + the frozen
  wave-execute.js + load_wave.py + CLAUDE.md, then writes worktree.sh, gen_transition.py, and
  retires migration_reconcile.py.
- Sequential within the agent. The agent MUST NOT touch wave-execute.js or load_wave.py (frozen).
- The agent reports: what each script now does, the exact `up`/`down`/`path` signature of worktree.sh,
  and a grep proof that migration_reconcile is unreferenced.

## Verification at end of this pass
- `bash -n worktree.sh` parses; `worktree.sh up video_1 module_1` dry-logic matches wave-execute.js
  call (branch wf/module_1/video_1, sibling worktree dir, .venv/.env/assets symlinks).
- No ticket_ocr / Postgres / Redis / S3 / alembic / kryla / TEST_DB / branch_guard strings remain in
  worktree.sh or gen_transition.py.
- `.venv/bin/python3 -m py_compile gen_transition.py` passes; it derives ROOT dynamically and reads
  the video cards (no hardcoded TASKS dict, no docs/mvp path).
- migration_reconcile.py is a no-op/removed and unreferenced anywhere (grep proof).
- AI-tells: any authored strings the scripts EMIT (TRANSITION.md text) are plain ASCII.
- The two frozen files (wave-execute.js, load_wave.py) are byte-unchanged.

## Out of scope (explicit)
- No change to wave-execute.js or load_wave.py (frozen contract).
- No validate_notebooks.py port. No audit.md/audit-notebook.md/build-diagrams.md.
- No course content. No commit (Axel reviews the diff and commits).
