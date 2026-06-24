# Plan: Enforce the DoD as the spine across the whole pipeline

Last updated: 2026-06-24
Owner: Axel Sirota
Status: approved by Axel (hard gate, DoD-to-DoD inheritance, enforce in skills - especially build)

## The intent (Axel's words)

"we did dod, then we did research in module 1, then audit, and now workflow 1 perfect but enforce
research reads on dod and workflow also. that way for module 2 which is new it will build on top."
Plus: "enforce skills", "specially the build one".

So: the DoD (`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`) is the SPINE. Every
downstream phase must READ it and be PINNED to it. For Module 2 (new), this means research and
workflow-plan and build all anchor to DoD(2), which itself inherits Module 1's finished symbols.

## The canonical pipeline (after this change)

```
/iterative-app-building N   ->  writes DoD N (the spine)
   /run-research-module N    ->  HARD GATE: DoD N must exist; research READS it, anchors each video
   /audit                    ->  gate
   /workflow-plan N          ->  HARD GATE: DoD N must exist; cards READ it, validate continuity
   /build-module N           ->  HARD GATE: DoD N must exist; each /build-video checks its V-rows
```

## Decisions (from AskUserQuestion)

1. ENFORCEMENT = HARD GATE. The DoD MUST exist before research / workflow-plan / build run; they
   REFUSE if it is missing. The video list and the app_artifact in/out must MATCH the DoD; a
   mismatch STOPS the phase to reconcile, it does not silently proceed.
2. INHERITANCE = PRIOR MODULE'S DoD ROLLUP. Module N reads module N-1's DoD "inherited symbols"
   (the M<N>-I rollup + the per-video app deltas) by EXACT NAME. DoD-to-DoD chain; the built app is
   NOT required to exist yet.

## Files to edit (4 engine files + 2 docs)

1. `.claude/commands/run-research-module.md`
   - Add DoD as MANDATORY reading (Pre-Work) and a HARD precondition (Step 0 guard).
   - GATE 1: the derived video list must MATCH DoD N's by-video summary table (titles + slug +
     no-app-delta flags + app_artifact in/out). Mismatch -> stop, show the diff, reconcile.
   - For Module N>1: read module N-1's DoD rollup for inherited symbols; the first video's
     app_artifact_in must equal the inherited set.
   - Add a line to the PRE-HANDOFF SELF-CHECK: "DoD N exists + video list matches DoD: YES/NO".
   - Add a Non-Negotiable: research is pinned to the DoD.

2. `.claude/skills/workflow-plan/skill.md`
   - Update the pipeline diagram to show the DoD spine and that this skill READS it.
   - Step 1: HARD GATE - DoD N must exist; the card video list + app_artifact in/out must MATCH the
     DoD; mismatch -> stop. Read module N-1 DoD rollup for the inherited-symbol chain.
   - Add a Hard Rule: cards are validated against the DoD (the DoD is authoritative for the video
     list + continuity chain).

3. `.claude/commands/build-module.md`
   - HARD GATE: DoD N must exist before any build; the module is "done" only when its DoD rollup
     (M<N>-A..) is satisfiable. State that /build-video checks the per-video V-rows.

4. `.claude/commands/build-video.md`  (THE BUILD ONE - emphasis)
   - Add a GUARD (next to the manifest guard): read DoD N and locate THIS video's section.
   - The build must satisfy THIS video's V-rows (files/symbols added, unit test) and reference the
     inherited symbols (app_artifact_in) by EXACT name from the DoD.
   - Self-verify includes: every V-row for this video is satisfied; before/app == prior after/app;
     after/app contains exactly this video's DoD delta; AI-tells clean.

5. `docs/10-REFERENCE-APP-MODEL.md` - document the DoD-spine pipeline + the hard-gate rule.

6. `docs/06-WORKFLOW-BUILD.md` - note the DoD V-row check inside the build runbook.

## Hard rules while editing
- Sequential tool calls only. One Write/Edit per block.
- Zero AI-tells: plain ASCII, no em/en dash, no Unicode x, no bare --- in prose.
- Edit existing files surgically; do not rewrite whole files.
- Ground every "DoD path" claim in the real filename: DEFINITION_OF_DONE_module<N>.md, dir
  reference_app/module<N>/ (and module6_5 for 6.5).

## Verification
- Grep each edited file for "DEFINITION_OF_DONE" to confirm the DoD reference landed.
- Grep edited files for AI-tells -> clean.
- Re-read the run-research-module + workflow-plan + build-video guards to confirm the hard gate
  reads as a refusal, not a warning.

## NOT in this pass
- No new module DoDs (all 9 exist).
- No build of any app code.
- No change to the cards already emitted for Module 1 (they already match the DoD).
