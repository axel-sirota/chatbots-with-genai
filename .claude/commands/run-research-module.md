---
description: MODULE ORCHESTRATOR. User-facing entry to research a WHOLE module. Drives /run-research-video (+ /verify-research) for every video, then /workflow-plan <module> to emit the per-video cards + transitions into plans/module<N>/, and owns plans/module<N>/INDEX.md as the status index.
---

Research module: $ARGUMENTS

This is the **MODULE ORCHESTRATOR** and the **user-facing entry point** to research a whole module
of the MedAssist course. It does NOT reimplement per-video research. It DRIVES the per-video research
engine: for every video in the module it runs `/run-research-video` then gates it with
`/verify-research`, and once all videos pass it DRIVES `/workflow-plan <module>` to create the
Claude workflow (the per-video cards + transition prompts written into `plans/module<N>/`). It owns
the module-level loop and writes/updates `plans/module<N>/INDEX.md` as the module status index.

In this course the canonical unit is **module -> video**. The app (MedAssist) is built incrementally
across the videos of a module. This orchestrator's job is to get EVERY video in the module researched,
verified, and turned into the parallel-safe build cards that `/build-module` (the build orchestrator)
later consumes.

**This command does NOT create any notebooks, apps, or slides.** It produces per-video research plans
(by delegation), the per-video cards + transitions (by delegating to `/workflow-plan`), and the
module `INDEX.md`. Building artifacts is `/build-module` / `/build-video`.

**Web research is MANDATORY inside the delegated per-video research.** The `/research` skill is used
by `/run-research-video`, not re-run here. This orchestrator does not duplicate the searches; it
ensures every video has been through them.

NOTE (renamed from `run_research_week.md`). The old week alias is retired. There is no week unit
anymore: a module groups several videos, and per-video research is delegated, not reimplemented here.

==================================================================

## Command Arguments

```
/run-research-module <module-number-or-slug>
```

Examples: `/run-research-module 1`  or  `/run-research-module retrieval`

If a slug is given, resolve it to the module number from the course design under
`new_version/plans/MedAssist_Module_*.md`.

==================================================================

## What this orchestrator owns vs delegates

OWNS (this command does it directly):
- Reading the course design for the module and deriving the ordered video list.
- The module-level loop over videos.
- Two human gates (see below).
- Writing/updating `plans/module<N>/INDEX.md` (the per-module status index).
- The final handoff to `/build-module`.

DELEGATES (this command never reimplements these):
- Per-video research -> `/run-research-video <K>` (emits `plans/module<N>/video_<K>.md`:
  5 TDD research cycles, diagram-first, app-delta + slides outline + per-cell concept-notebook
  plan, `app_artifact_in`/`app_artifact_out`).
- Per-video research gate -> `/verify-research <K>` (the plan must PASS before that video is
  considered researched).
- Card + transition creation -> `/workflow-plan <module>` (emits the per-video `.card.yaml` cards
  and transition prompts into `plans/module<N>/`, in continuity-chain order; this is also where the
  card approval gate lives).

==================================================================

## Two Human Gates (kept in spirit)

1. **Confirm the video list.** Before any research runs, I show you the ordered list of videos I
   derived for this module (id, slug, the app artifact each carries in/out, and which of
   {app, notebooks, slides} each video uses). You confirm or correct it. I do NOT start per-video
   research until you confirm.

2. **Approve the cards.** After all videos are researched and verified, the card creation is
   delegated to `/workflow-plan <module>`, which presents the per-video cards for your approval
   before they are finalized into `plans/module<N>/`. I hand control to that gate rather than
   approving cards myself.

**DO NOT proceed past a gate without explicit confirmation.**

==================================================================

## Pre-Work: MANDATORY Reading

1. `CLAUDE.md` - the artifact model (module -> video, before/after, app spine), teaching philosophy,
   stack, no-AI-tells.
2. `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` - THE SPINE. This module's
   by-video Definition of Done is authoritative for the video list (titles, slugs, which videos have
   NO APP DELTA) and the continuity chain (each video's app delta + inherited symbols). Research is
   PINNED to it. For N>1 also read `reference_app/module<N-1>/plans/DEFINITION_OF_DONE_module<N-1>.md`
   and take its rollup item M<N-1>-I + per-video deltas as the inherited symbols Module N starts from
   (DoD-to-DoD inheritance; the built app is not required to exist yet). For 6.5 the dir is
   `reference_app/module6_5/`.
3. `new_version/plans/MedAssist_Module_<N>.md` - the source design for THIS module (the video
   sequence, the concept each video teaches, the app slice each video adds).
4. `plans/module<N>/` - any existing per-video plans, the module overview, and `INDEX.md` if present.
5. `.claude/commands/run-research-video.md` - the per-video research engine you delegate to.
6. `.claude/commands/verify-research.md` - the per-video research gate you delegate to.
7. The workflow-plan engine for this repo (the `/workflow-plan` skill) - the card + transition
   creator you delegate to.
8. `.claude/commands/build-module.md` - the downstream consumer of the cards you cause to be created.

==================================================================

## Process

### Step 0 - HARD GATE: the DoD must exist, then derive the video list from it
FIRST: confirm `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists (6.5 -> dir
`reference_app/module6_5/`). If it does NOT, STOP and say:

> No DoD for module <N>. Run `/iterative-app-building <N>` first. The DoD is the spine; research is
> pinned to it and cannot run without it.

This is a REFUSAL, not a warning. The DoD is the source of truth for the video list.

Then read the DoD's by-video summary table and derive the ordered video list in continuity-chain
order. For each video record: `id` (`m<N>-v<K>`), `slug`, the concept/title it teaches (verbatim from
the DoD), `app_artifact_in`, `app_artifact_out`, and `sub_folders` (which of {app, notebooks, slides}
it uses; a NO-APP-DELTA / slide-only video uses only the sub-folders the DoD declares). Video counts
per module are NOT fixed in advance; take the count from the DoD, do NOT hardcode it. Cross-check the
DoD against `new_version/plans/MedAssist_Module_<N>.md`; if they disagree, the DoD wins, but FLAG the
discrepancy. The continuity property the chain must satisfy: video K `app_artifact_in` == video K-1
`app_artifact_out`. For N>1, the FIRST video's `app_artifact_in` must equal the inherited-symbol set
read from module N-1's DoD rollup (M<N-1>-I). If the module has a Bedrock epilogue, include it as the
single `module_<N>/epilogue/` video (before=OpenAI, after=Bedrock); no E1/E2/E3 split.

### GATE 1 - Confirm the video list (matched against the DoD)
Show the derived list AND state explicitly that it matches DoD module <N> (same videos, titles,
no-app-delta flags, and app_artifact in/out). If anything does NOT match the DoD, STOP, show the
diff, and reconcile (fix the DoD via `/iterative-app-building` or correct the derivation) before any
research runs. Wait for your confirmation or corrections. Do not proceed until confirmed.

### Step 1 - Research every video (delegate, in order)
Loop over the confirmed video list in continuity-chain order. For each video K:

```
VIDEO RESEARCH TRACKER (module <N>)
[_] m<N>-v1  <slug>   /run-research-video: NO   /verify-research: NO
[_] m<N>-v2  <slug>   /run-research-video: NO   /verify-research: NO
...
```

For each video K:
1. Run `/run-research-video <K>`. It emits `plans/module<N>/video_<K>.md` (per-video build plan).
2. Run `/verify-research <K>` on that plan. It must PASS (app-delta + slides + 4-beat + diagram
   index + Beat-4 `app_artifact` continuity + AI-tells + stack + branding).
3. If it fails, re-run `/run-research-video <K>` with the gate's feedback until it PASSES. Mark the
   row `[x]` only when BOTH delegate steps show YES.

Research is ordered (not parallel) so each video's `app_artifact_in` can be checked against the
prior video's confirmed `app_artifact_out`.

### Step 2 - Create the workflow (delegate to /workflow-plan)
(For a full from-scratch walkthrough of this whole orchestrator, with the one-page command sequence
and a Module 2 worked example, see `docs/09-NEW-MODULE-FROM-SCRATCH.md`.)

Once EVERY row is `[x]` (researched + verified), DRIVE `/workflow-plan <module>`. That engine:
- reads the verified per-video plans,
- emits one `.card.yaml` card per video into `plans/module<N>/tasks/video_<K>.card.yaml`
  (frozen card schema: id, title, type, module, video, slug, research_plan, build_command,
  files_owned, app_artifact_in, app_artifact_out, sub_folders),
- emits one transition prompt per video,
- and runs the card-approval human gate (GATE 2 lives there).

The cross-video invariant `/workflow-plan` checks (and which this orchestrator relies on): each
video owns disjoint `files_owned` (parallel-safe, `overlaps` must be `{}`), and the continuity chain
holds (video K `before/app` == video K-1 `after/app` byte-for-byte; video K `app_artifact_in` ==
video K-1 `app_artifact_out`).

SCRIPT PORT PENDING: the wave loader `load_wave.py --json` (emits `{ "plan": <PLAN>, "problems": [] }`
with PLAN keys module/videos/merge_order/overlaps) is invoked from inside `/workflow-plan`; a
non-empty `problems` array means UNSAFE and the build runner must NOT start.

==================================================================

## Update plans/module<N>/INDEX.md (this orchestrator OWNS it)

After each video passes its gate, update `plans/module<N>/INDEX.md` (create it if missing). It is
the per-module status index this orchestrator owns. One row per video:

```
# Module <N>: <Title> - INDEX

| id      | slug              | research plan                  | research | verified | card  | build |
|---------|-------------------|--------------------------------|----------|----------|-------|-------|
| m<N>-v1 | <slug>            | plans/module<N>/video_1.md     | [x]      | [x]      | [ ]   | [ ]   |
| m<N>-v2 | <slug>            | plans/module<N>/video_2.md     | [x]      | [x]      | [ ]   | [ ]   |
```

Set `research`/`verified` as each video clears its gate. Set `card` to `[x]` after `/workflow-plan`
finalizes that video's card. Leave `build` for `/build-module` to flip. Use Edit on an existing
INDEX.md, Write only to create it.

(Replaces the old global `plans/TOPICS.md` status index; status is now per-module and owned here.)

==================================================================

## HARD GATE: Pre-Handoff Self-Check

```
PRE-HANDOFF SELF-CHECK (module <N>)
-----------------------------------
DoD module <N> exists + video list matches it:       YES / NO
Module resolved + video list confirmed (GATE 1):     YES / NO
Every video has plans/module<N>/video_<K>.md:        YES / NO
Every video PASSED /verify-research:                 YES / NO
Continuity chain holds (in == prior out, in order):  YES / NO
/workflow-plan <module> run + cards approved (GATE 2):YES / NO
Every card files_owned disjoint (overlaps == {}):    YES / NO
plans/module<N>/INDEX.md written + up to date:       YES / NO
No .ipynb / app / slides artifacts created here:      YES / NO
AI-tells scan passed (plain ASCII, no em/en dashes): YES / NO
```

All YES -> hand off. Any NO -> fix first.

==================================================================

## Non-Negotiables

1. This is the MODULE ORCHESTRATOR: it drives the per-video engines, it does not reimplement them.
2. THE DoD IS THE SPINE. `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` must exist
   before research runs (hard refusal if missing); the video list and app_artifact in/out are PINNED
   to it; for N>1 the inherited symbols come from module N-1's DoD rollup (M<N-1>-I), DoD-to-DoD.
   RESEARCH IS INDEPENDENT PER MODULE: each module's research needs only its DoD + its built
   reference app, so in a course-wide run modules may be researched IN PARALLEL (Phase 2). Within a
   module, research still runs in continuity-chain order. It drives `/workflow-plan N` to emit cards
   PER MODULE so the module builds can be parallelized by the COURSE-mode runner.
3. Per-video research is delegated to `/run-research-video`; the per-video gate to `/verify-research`.
4. Card + transition creation is delegated to `/workflow-plan <module>` (card approval gate lives there).
5. Video counts per module are NOT hardcoded; derive them from the DoD.
6. Research runs in continuity-chain order so `app_artifact_in`/`app_artifact_out` can be checked.
7. Two human gates honored: confirm the video list (GATE 1), approve the cards (GATE 2, delegated).
8. This orchestrator OWNS `plans/module<N>/INDEX.md`; it does NOT touch `plans/TOPICS.md` (retired).
9. No notebooks, apps, or slides are created here. Only research plans (delegated), cards
   (delegated), and the module INDEX.
10. Cards must be parallel-safe: disjoint `files_owned`, `overlaps == {}`.
11. ZERO AI-TELLS in everything authored: no em dashes, no en dashes, no Unicode multiplication,
    no bare `---` separators. Plain ASCII. Emojis in headers are fine.

==================================================================

## Handoff

End with:

> Module <N> researched. Every video has a verified plan in `plans/module<N>/`, the per-video cards
> are approved (via `/workflow-plan`), and `plans/module<N>/INDEX.md` is updated.
>
> Next step: run `/build-module <N>` to build the whole module as a parallel video-build swarm
> (one worktree per video: build -> verify -> merge -> audit).

Do not offer to run `/build-module` yourself.

==================================================================

## Notebook Edit Protocol (awareness)

This orchestrator does not edit notebook cells. If any delegated step it drives ends up editing
notebook cells, that step follows the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`:
normalize cell ids, size-gate the mechanism, locate cells by id + content, read back and assert
after every edit, and run the structural + static code gates. Blind bulk index-based rewrites are
forbidden.
