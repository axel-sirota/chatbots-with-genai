# 09 - Build a New Module From Scratch (worked runbook)

This is the copy-paste runbook for taking a brand-new module (Module 2 is the running example) from
nothing to a fully built set of videos. It is the concrete, command-by-command version of
[03-HOW-A-MODULE-IS-MADE.md](03-HOW-A-MODULE-IS-MADE.md), with the exact mechanics we proved on
Module 1 baked in.

The build half is still UNPROVEN end to end; read the caveat in
[06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md) before Step 6.

## The whole pipeline on one screen (ASCII)

```
  SOURCE DESIGN                         new_version/plans/MedAssist_Module_2.md   (already exists)
       |
       v
  [0] DoD (THE SPINE)       /iterative-app-building 2  -> reference_app/module2/plans/DEFINITION_OF_DONE_module2.md
       |                   inherits module 1 DoD rollup (M1-I) by exact name; HUMAN GATE: approve DoD
       v
  [0b] PRECONDITIONS        DoD exists + manifest committed + engines committed + corpus + scaffold + clean git
       |
       v
  [1] CONFIRM VIDEO LIST    -------- HUMAN GATE 1 -------- (you ratify the videos; must MATCH the DoD)
       |
       v
  [2] RESEARCH             one worktree per video (worktree.sh, HEAD-based), batches of 3
       |                   each agent: /run-research-video K  ->  /verify-research K  (loop to PASS)
       |                   reads the DoD; commit plans/module2/video_K.md on its wf branch
       v
  [3] MERGE + AUDIT         orchestrator merges disjoint plan files to main
       |                   continuity chain holds (K in == K-1 out) + AI-tells clean
       |                   write plans/module2/INDEX.md (research [x] verified [x])
       v
  [4] CARDS                 /workflow-plan 2   -------- HUMAN GATE 2 -------- (you approve cards)
       |                   validates cards against the DoD; emits tasks/*.card.yaml + transitions/*.md
       v
  [5] BUILD                 /build-module 2  ->  /workflow-execute (worktree per video, blanket-go
       |                   /build-video K checks this video's DoD V-rows; master merges to feature branch)
       v
  [6] DIAGRAMS + AUDIT     /build-diagrams 2, reconcile, adversarial module audit
       |
       v
  DONE                      module_2/video_K/before+after full + runnable, spine byte-identical
```

Phase [0] writes the DoD spine (done for all 9 modules). Phases [1]-[3] are the PROVEN research half.
Phase [4] is the planner. Phases [5]-[6] are the build half (UNPROVEN; expect a shakeout). Every
phase from [1] on is pinned to the DoD as a hard gate.

## Step 0 - Preconditions (do not skip)

These are the exact things that, when missing, caused the Module 1 failures (see
[08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md)). All six must be true before any agent runs:

```
[ ] DoD exists (the spine)          ls reference_app/module2/plans/DEFINITION_OF_DONE_module2.md
[ ] manifest committed on main      ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md   (and git-tracked)
[ ] engines committed on main       run-research-video, verify-research, build-video, etc. tracked
[ ] corpus present                  assets/medical_textbooks/  (gitignored; only needed for RAG videos)
[ ] git is clean                    only main; no leftover wf/ worktrees or wf/module_* branches
[ ] source design exists            new_version/plans/MedAssist_Module_2.md
```

If the DoD is missing, run `/iterative-app-building 2` first (it inherits Module 1's DoD rollup). The
DoD is the spine; research, workflow-plan, and build all refuse to run without it.

Why "committed on main" matters: every research worktree is a fresh checkout of committed `main`
HEAD. Anything sitting uncommitted in your working tree is INVISIBLE to the agents. For Module 1
this was already done in commit `e6c4adc` (manifest) and `3d25e18` (engines), so for Module 2 the
manifest and engines are already in place; you only need to confirm git is clean.

If the manifest were missing you would run `/init-course` first. For Module 2 it already exists.

## Step 1 - Confirm the video list (HUMAN GATE 1)

```
/run-research-module 2
```

The orchestrator reads `new_version/plans/MedAssist_Module_2.md`, derives the ordered video list,
and shows it for your confirmation. Do not let research start until you ratify it. Video counts are
NOT fixed in advance; derive them from the source design. At this gate you also make merge/split
decisions (Module 1 merged source V2+V3 into one video, and merged E1/E2/E3 into one epilogue).

Record, per video: id (`m2-v<K>`), slug, the concept, `app_artifact_in`, `app_artifact_out`, and
which of `{app, notebooks, slides}` it uses.

IMPORTANT continuity seam: Module 2 video 1's `app_artifact_in` must equal Module 1's final
`app_artifact_out`. Module 1 ended at the Bedrock epilogue, but the main OpenAI track ended at v6
(`medassist_app, web_search, file_search`). Decide at GATE 1 which state Module 2 builds on and
record it, so the chain is unbroken across the module boundary.

## Step 2 - Research every video (PROVEN runbook)

This is the runbook in [04-WORKFLOW-RESEARCH.md](04-WORKFLOW-RESEARCH.md). The mechanics that
matter, ASCII:

```
  main (HEAD has manifest + engines)
    |
    |  for each video K, the agent FIRST runs:
    |    bash .claude/skills/workflow-execute/scripts/worktree.sh up video_K module_2
    |    (this does: git worktree add "$WT" -b "$BR" HEAD  -> CORRECT base, every time)
    |
    +--> wf/module_2/video_1   agent: /run-research-video 1 -> /verify-research 1 (loop to PASS)
    +--> wf/module_2/video_2   agent: /run-research-video 2 -> /verify-research 2 (loop to PASS)
    +--> wf/module_2/video_3   ...                                  (BATCH of 3 at a time)
              |
              |  each commits ONLY plans/module2/video_K.md on its own wf branch
              v
        orchestrator merges each disjoint plan file back to main (conflict-free by construction)
```

Two hard rules from the scar tissue:

- Use `worktree.sh up` (HEAD-based), NOT the built-in `isolation: "worktree"` Workflow flag. The
  built-in flag branched from a stale base and produced garbage worktrees. See Lesson 1 in
  [08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md).
- Batch agents (3 at a time) to stay under the rate limit. Firing all videos at once rate-limited
  the whole run. See Lesson 2.
- Research and plan NEVER delete. Agents only create and commit. No `rm` in any agent prompt; use
  absolute worktree paths. See Lesson 4 (an agent once ran `rm -rf ~/plans` and destroyed unrelated
  files).

## Step 3 - Merge plans + audit (the gates)

Runbook: [05-WORKFLOW-AUDIT.md](05-WORKFLOW-AUDIT.md). After all video agents finish:

```
[ ] every plans/module2/video_K.md is on main
[ ] every plan PASSED /verify-research (14 checks)
[ ] continuity chain holds in order: video K app_artifact_in == video K-1 app_artifact_out
[ ] AI-tells clean across all plans (no em/en dash, no unicode x, no bare --- in prose)
[ ] tear down worktrees: worktree.sh down video_K  (guarded; refuses to lose unmerged work)
```

Then write `plans/module2/INDEX.md` with research and verified columns checked, card and build
columns left for later.

## Step 4 - Cards: what /workflow-plan does (HUMAN GATE 2)

```
/workflow-plan 2
```

`/workflow-plan` is the PLANNER half of the pipeline. It does NOT build anything. Its single job is
to turn the verified research plans into the machine contract the build runner consumes. Concretely:

```
  INPUT                                          OUTPUT (plans/module_2/)
  -----                                          ------------------------
  the confirmed video list           --G1-->     (re-confirm the list if not already)
  plans/module2/video_K.md (verified) --------->  tasks/video_K.card.yaml      (one card per video)
                                      --------->  transitions/video_K.md        (one prompt per video)
                                      --------->  INDEX.md                       (swarm summary + run cmd)
                                      --G2-->     you approve the cards
```

What a card IS (the frozen schema, exact field order, no extra fields):

```yaml
id: m2-v<K>                                   # stable id "m<N>-v<K>"
title: "Video <K>: <Title>"
type: video
module: 2
video: <K>
slug: <video_slug>
research_plan: plans/module2/video_<K>.md     # MUST exist + have passed /verify-research
build_command: "/build-video <K>"
files_owned:                                  # disjoint from every other video -> parallel-safe
  - module_2/video_<K>/before/
  - module_2/video_<K>/after/
  - plans/module2/video_<K>/diagrams/
app_artifact_in:  [<names carried in from video K-1>]   # [] for the first video
app_artifact_out: [<names this video produces>]
sub_folders: [<which of app, notebooks, slides this video uses>]
```

The key invariant `/workflow-plan` enforces: every video owns DISJOINT `files_owned`, so the build
swarm is a fully parallel fan-out and the merge is a trivial union. `load_wave.py` validates this and
emits `overlaps: {}` when it holds; a non-empty `overlaps` means the disjoint-files invariant was
violated and the runner must NOT start.

Why no database / schema-collision machinery (unlike a software epic): in this course each video
writes only its own `module_2/video_K/before+after` and `plans/module2/video_K/diagrams/`. No two
videos touch the same path, so there is nothing to deconflict. Continuity is encoded in the plans
(`app_artifact_in`/`out`), satisfied at RESEARCH time, so the builds still run in parallel from the
same base.

The transition prompt (`transitions/video_K.md`) is the SELF-CONTAINED brief a build agent gets in
its worktree: video number, slug, title, its research-plan path, the artifact it carries in and must
produce out, the sub_folders that exist, the instruction to run `/build-video K` in blanket-go mode,
the files it owns (and must touch only those), and the self-verify checklist it must pass.

Hand-off contract: when `plans/module_2/` is ratified AND every video's `/verify-research` passed,
the runner is invoked as `/workflow-execute plans/module_2`. It reads the cards; it does NOT
re-derive them and it does NOT re-run research.

## Step 5 - Build the module (UNPROVEN; see caveat)

```
/build-module 2
```

Runbook: [06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md). It validates the wave (`load_wave.py`,
`overlaps` must be `{}`), then drives `/workflow-execute`: one worktree per video, each agent runs
`/build-video K` in blanket-go mode and self-verifies, and the master is the SOLE merger into the
feature branch (build agents never merge or push). The disjoint-files invariant makes the merge
conflict-free by construction.

## Step 6 - Diagrams + module audit

```
/build-diagrams 2
```

Fills each `<!-- DIAGRAM: -->` placeholder as a Mermaid `.mmd` under
`plans/module2/video_K/diagrams/`, one at a time. Then the module gets a reconcile (continuity spine
byte-for-byte across videos) and an adversarial audit (4-beat per concept, diagram-first, bare
`# None` in before notebooks, filled + runnable in after, AI-tells clean). Fix any finding by
re-running that one video in its worktree, then re-reconcile and re-audit.

## The one-page command sequence (copy-paste order)

```
# preconditions: confirm clean git, DoD + manifest + engines committed on main
/iterative-app-building 2       # SPINE: write reference_app/module2/plans/DEFINITION_OF_DONE_module2.md
                                #   (inherits module 1 DoD rollup; approve the DoD)
/run-research-module 2          # GATE 1 (confirm videos, must match DoD) -> research + verify every video
                                #   reads the DoD; one worktree per video via worktree.sh, batches of 3
                                # -> merge plans to main -> write plans/module2/INDEX.md
/workflow-plan 2                # GATE 2 (approve cards) -> validates cards vs DoD -> tasks/*.card.yaml + transitions/*.md
/build-module 2                 # build swarm -> /workflow-execute -> /build-video checks DoD V-rows -> master merges
/build-diagrams 2               # fill the .mmd diagrams
                                # -> module reconcile + adversarial audit -> done
```

`/run-research-module` already DRIVES `/workflow-plan` internally once all videos pass, so in
practice GATE 2 may appear inside that one command rather than as a separate invocation. Running
`/workflow-plan 2` standalone is the explicit way to (re)generate or review the cards.
