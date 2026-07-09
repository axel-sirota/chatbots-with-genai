# MedAssist Course Production Docs

These docs describe the PROCESS for producing the MedAssist course: how a module goes from a
high-level source design to finished before/after artifacts. The per-module Definition of Done is the
SPINE: it is written first and every downstream phase is pinned to it (a hard gate - each phase
refuses to run if the DoD is missing).

```
DoD (SPINE)             BUILD APP             CARDS            SLICE
/iterative-app-building -> /build-reference-app -> /workflow-plan -> /build-module + /build-video
DEFINITION_OF_DONE_N       the real app per DoD    reads the DoD     slice videos FROM the built app
```

(Research and audit enrich the DoD and are pinned to it; run them around the DoD as needed. The hard
chain: DoD exists -> reference app built green -> course videos sliced from it.)

This is the operational handbook. It is not the course content itself (that lives in `plans/` and
`module_<N>/`). Read these when you are about to research, audit, or build a module, or when you
want to understand why the pipeline is shaped the way it is.

## Read order

0. [HOWTO.md](HOWTO.md) - START HERE if you are about to build the NEXT module. The practical,
   current-state guide: the exact command sequence, what to check after every video, the lessons
   most likely to bite again, and every relevant file path. The rest of this read order is the
   full theoretical handbook underneath it.
1. [00-OVERVIEW.md](00-OVERVIEW.md) - the big picture: one app, built incrementally, the DoD spine.
2. [01-REPO-STRUCTURE.md](01-REPO-STRUCTURE.md) - the structure of the repo for recording: every
   canonical path and the rules that govern it.
3. [02-SKELETON-STRATEGY.md](02-SKELETON-STRATEGY.md) - our skeleton strategy: scaffold-first,
   the 4-beat teaching skeleton, the bare `# None` cell, the plan as the skeleton of the build.
4. [03-HOW-A-MODULE-IS-MADE.md](03-HOW-A-MODULE-IS-MADE.md) - the end-to-end lifecycle of one
   module, with Module 1 as the worked example.
5. [04-WORKFLOW-RESEARCH.md](04-WORKFLOW-RESEARCH.md) - runbook for the research phase (PROVEN).
6. [05-WORKFLOW-AUDIT.md](05-WORKFLOW-AUDIT.md) - runbook for the audit phase (the gates).
7. [06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md) - runbook for the build phase (UNPROVEN, read the
   caveat).
8. [07-ENFORCED-RULES.md](07-ENFORCED-RULES.md) - the non-negotiables and the gates table.
9. [08-LESSONS-LEARNED.md](08-LESSONS-LEARNED.md) - the scar tissue: every failure we hit and the
   fix that stuck. Read this before running any swarm.
10. [09-NEW-MODULE-FROM-SCRATCH.md](09-NEW-MODULE-FROM-SCRATCH.md) - the copy-paste runbook for
    taking a brand-new module (Module 2 worked example) from nothing to built, with the
    `/workflow-plan` deep-dive and the one-page command sequence.
11. [10-REFERENCE-APP-MODEL.md](10-REFERENCE-APP-MODEL.md) - CURRENT build model and the DoD-spine
    pipeline: the per-module Definition of Done is written first, research / workflow-plan / build all
    read it as a hard gate, then the real app is built sequentially and the course videos are sliced
    from it. Supersedes the build half of docs 03 and 06.
12. [11-BUILD-LESSONS-LEARNED.md](11-BUILD-LESSONS-LEARNED.md) - build-phase scar tissue: slice_gate
    CLI gotchas, notebook-corruption detection, card-vs-DoD scope conflicts, build-order rules. Read
    this before running `/build-module` or `/build-video`.

## Diagrams

Diagram-first is a house rule. The three diagrams under `diagrams/` carry the core ideas; the prose
references them.

- `diagrams/pipeline.mmd` - the research -> audit -> build flow.
- `diagrams/artifact-model.mmd` - the module/video/before/after tree.
- `diagrams/worktree-swarm.mmd` - one worktree per video, fan out, serial merge.

## Status at a glance

- RESEARCH phase: proven end to end on Module 1 (2026-06-22) and Module 2. All plans researched,
  verified, merged, indexed for both modules.
- AUDIT phase: the per-plan gate (`/verify-research`) and the continuity reconcile are proven; the
  adversarial `/audit` reads are available but optional.
- BUILD phase: proven end to end on Module 1 (7 units) and Module 2 (13 units, including two
  epilogue-style videos with NO reference-app commit to carve from at all - see
  [11-BUILD-LESSONS-LEARNED.md](11-BUILD-LESSONS-LEARNED.md) lessons 17-18). No longer "unproven" -
  the caveat in [06-WORKFLOW-BUILD.md](06-WORKFLOW-BUILD.md) and
  [09-NEW-MODULE-FROM-SCRATCH.md](09-NEW-MODULE-FROM-SCRATCH.md) predates Module 2 and is stale.
  Start the next module from [HOWTO.md](HOWTO.md), the current-state practical guide.
