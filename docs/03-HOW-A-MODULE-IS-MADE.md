# 03 - How a Module Is Made

> SUPERSEDED (build half): the build phase described below (research plans drive per-video builds) is
> replaced by the reference_app model. The app is now built per-module against a Definition of Done,
> then the course videos are sliced from it. See [10-REFERENCE-APP-MODEL.md](10-REFERENCE-APP-MODEL.md).
> The RESEARCH and AUDIT phases below are still valid for producing plans as reference material.

The end-to-end lifecycle of one module, start to finish. Module 1 is the worked example because we
just ran it; where the build phase is concerned, read the caveat in
[06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md).

See `diagrams/pipeline.mmd` for the whole flow on one page.

## Step 0 - Inputs exist (the DoD is the spine)

Confirm the six inputs from [00-OVERVIEW.md](00-OVERVIEW.md):

1. DoD (spine) `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` exists. Research,
   workflow-plan, and build all read it as a HARD GATE and refuse to run without it. Written by
   `/iterative-app-building N` (for N>1 it inherits module N-1's DoD rollup, DoD-to-DoD).
2. Source design `new_version/plans/MedAssist_Module_<N>.md` exists.
3. Manifest `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` exists AND is committed on `main`.
4. Corpus present under `assets/medical_textbooks/` (gitignored).
5. Scaffold `module_<N>/video_<K>/...` exists.
6. The engine commands are committed on `main` (worktrees inherit only committed HEAD).

If the DoD does not exist, run `/iterative-app-building N` first. If the manifest does not exist, run
`/init-course` first; every engine command hard-stops without these. These are not optional
bookkeeping; they are preconditions.

## Step 1 - Confirm the video list (HUMAN GATE 1, matched against the DoD)

Derive the ordered video list from the DoD (authoritative) and confirm it. The DoD's by-video summary
table is the source of truth for the video list, titles, NO-APP-DELTA flags, and the continuity chain;
cross-check the source design and flag any disagreement (the DoD wins). Video counts per module are
NOT fixed in advance; take them from the DoD. For each video record: id (`m<N>-v<K>`), slug, the
concept it teaches, `app_artifact_in`, `app_artifact_out`, and which of `{app, notebooks, slides}` it
uses. The list must MATCH the DoD; a mismatch stops the phase to reconcile.

Module 1's confirmed list:

| id  | slug                  | sub_folders            |
|-----|-----------------------|------------------------|
| v1  | finished-demo         | slides                 |
| v2  | first-call-automation | app, notebooks, slides |
| v3  | gradio-chat           | app, notebooks         |
| v4  | simple-memory         | app, notebooks         |
| v5  | web-search-serper     | app, notebooks, slides |
| v6  | file-search           | app, notebooks, slides |
| ep  | bedrock-same-calls    | app, notebooks, slides |

(Module 1 merged source V2 first-call and V3 automation into one video v2, and merged the source's
E1/E2/E3 epilogue into one epilogue video. Those are design decisions made at this gate.)

## Step 2 - RESEARCH the module

Run the research workflow (the proven runbook in
[04-WORKFLOW-RESEARCH.md](04-WORKFLOW-RESEARCH.md)). In short: one git worktree per video (created
with `worktree.sh`, HEAD-based), agents in batches to respect the rate limit, each running
`/run-research-video <K>` then `/verify-research <K>` until PASS, committing
`plans/module<N>/video_<K>.md` on its own `wf` branch. The orchestrator then merges the disjoint
plan files back to `main`.

What "good" research produces, per video: a Context section, an App Delta (before and after, with
`app_artifact_in`/`out` by exact name), a Slides Outline (or "No slides this video"), Deliverables,
a Session Timing table, the CONCEPT NOTEBOOK cell by cell, a VERIFICATION CHECKLIST, and a RESEARCH
VALIDATED block with sources. See an existing plan such as `plans/module1/video_2.md` for the shape.

## Step 3 - AUDIT the module

Gate the research (the runbook in [05-WORKFLOW-AUDIT.md](05-WORKFLOW-AUDIT.md)):

- Each plan PASSED `/verify-research` (14 checks).
- The continuity chain holds across all videos, in order (video K in == video K-1 out).
- AI-tells scan clean across every plan.
- Optionally, adversarial reads with `/audit` / `/audit-notebook`.

Then write `plans/module<N>/INDEX.md`: research and verified columns checked, card and build columns
left for later. Module 1's chain, verified:

```
v1 []  ->  v2 medassist_script  ->  v3 medassist_app  ->  v4 +memory+sysprompt
   ->  v5 +web_search  ->  v6 +file_search  ->  ep same on Bedrock
```

## Step 4 - Create cards (HUMAN GATE 2)

Run `/workflow-plan <module>`. It reads the verified plans and emits one task card per video
(`plans/module<N>/tasks/video_<K>.card.yaml`) plus a transition prompt per video. The card schema is
frozen: id, title, type, module, video, slug, research_plan, build_command, files_owned,
app_artifact_in, app_artifact_out, sub_folders. The card-approval gate lives here.

The cross-video invariant `/workflow-plan` enforces: each video owns disjoint `files_owned`
(`overlaps` must be `{}`), and the continuity chain holds.

## Step 5 - BUILD the module

Run `/build-module <N>` (the runbook in [06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md), with its
caveat). It validates the wave (`load_wave.py`, overlaps must be empty), then drives
`/workflow-execute`: one worktree per video, each agent runs `/build-video <K>` in blanket-go mode
and self-verifies, the master is the sole merger into the feature branch. Then `/build-diagrams`
fills the `.mmd` files, and the module gets a reconcile and an adversarial audit.

## Step 6 - The module is done

`module_<N>/video_<K>/before+after` are full and runnable, the continuity spine holds byte for byte,
diagrams are rendered, AI-tells are clean, and `INDEX.md` shows every column checked.
