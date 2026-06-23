# Plan: the /iterative-app-building skill (DoD-only, project skill, plan-first)

Date: 2026-06-23
Target repo: /Users/axelsirota/repos/chatbots-with-genai

## Context

We settled a build model this session: there is ONE canonical app (reference_app/), built per
module in its own dir (module1/, module2/, ...). Each module has a BY-VIDEO Definition of Done:
every video states the code it adds + checklist V-rows, then a per-module rollup. Module N inherits
module N-1's finished app (Gradio live throughout) and grows the brain behind the same UI. The
course before/after materials are SLICED from the built app later, not invented up front.

Right now that DoD is written by hand each module (module1, module2 done). Axel wants a skill that
turns a module OUTLINE into the by-video DoD on the same rails as docs/, so research/audit/build all
agree because they start from one agreed DoD. The skill runs BEFORE the research workflow.

## Decisions locked (Axel, this turn)
- Scope: DoD ONLY. The skill takes an outline and produces the by-video DoD. It does NOT build the
  app and does NOT slice course videos (those stay separate steps/skills).
- Location: PROJECT skill - `.claude/skills/iterative-app-building/skill.md` in this repo (it is
  wired to this repo's docs/, reference_app/, and DOD_TEMPLATE.md).
- Proceed: plan first (this doc), then author the skill after approval.

## What the skill IS
`/iterative-app-building <outline.md | module-number>` - an INTERACTIVE skill that reads a module
outline and writes `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` in the locked
by-video shape, grounded in docs/ and the prior module's DoD. One human gate: approve the DoD.

It is the front door: outline -> agreed by-video DoD. After it, the existing per-video research /
build / slice steps operate against a DoD that already encodes the reference-app model.

## What the skill READS (grounding, not invention)
1. The OUTLINE: `new_version/plans/MedAssist_Module_<N>.md` (or a passed outline.md) - the video list
   + what each teaches.
2. `docs/10-REFERENCE-APP-MODEL.md` - the per-module DoD -> build -> slice model (authoritative).
3. `docs/02-SKELETON-STRATEGY.md`, `docs/01-REPO-STRUCTURE.md` - the before/after skeleton + paths.
4. `reference_app/DOD_TEMPLATE.md` - the exact by-video DoD template to fill.
5. The PRIOR module's DoD `reference_app/module<N-1>/plans/DEFINITION_OF_DONE_module<N-1>.md` - to
   get the inherited app's exact symbols (so this module references them by name, M<N>-I).
6. `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - the pinned stack + corpus decision.

## The PROCESS the skill runs (interactive)
Step 0 - GUARD: confirm the outline exists and the prior module's DoD exists (or N==1). If the prior
   module's app is not built yet, WARN (the DoD can still be written; build order is enforced later).
Step 1 - Derive the video list from the outline (id, slug, title, the capability each adds), in
   order. Show it. [GATE - confirm the video list.]
Step 2 - For EACH new library this module introduces, web-validate its CURRENT API (pre-planning
   protocol) - never write framework patterns from memory. Record the validated call shape + source.
Step 3 - Map each video to its app delta: the exact files/symbols it adds to medassist/, referencing
   prior-module symbols by exact name. v1 (or any slide-only video) = NO APP DELTA.
Step 4 - Fill the DOD_TEMPLATE into `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`:
   header + preconditions, architecture (package layout NEW vs inherited, flow, validated stack),
   the BY-VIDEO sections with checklist V-rows, the summary table (video | title | functionality |
   files/functions), the per-module rollup (M<N>-A..I), the optional epilogue, "not in this pass".
Step 5 - GRADIO-THROUGHOUT + build-then-slice invariants stated (from docs/). AI-tells scan clean.
Step 6 - Show the DoD. [GATE - Axel approves the DoD.] (Axel gave standing approval for module DoDs,
   but the skill still PRESENTS it; approval is a real gate, not skipped.)

## What the skill OUTPUTS
- `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` (the by-video DoD). Nothing else.
- It does NOT scaffold the package, build code, or create course before/after folders.

## Non-negotiables baked into the skill
- DoD is BY VIDEO (each video = code delta + V-rows) + a summary table with the video TITLE column.
- Checklist-only enforcement (human boxes + a unit test per slice; no dod-gate, no markers).
- Module N inherits module N-1's app; references prior symbols by exact name; Gradio live throughout.
- Web-validate every new library's API before writing its V-rows.
- Plain ASCII, zero AI-tells.
- Sequential build order is the downstream rule; the skill only writes the DoD.

## Authoring details (when approved)
- File: `.claude/skills/iterative-app-building/skill.md` with frontmatter
  (name: iterative-app-building, description: ..., argument-hint: "<module-number | outline.md>",
  user-invocable: true).
- Mirrors the structure of the existing workflow-plan skill.md style (sections: what it does, what
  it reads, the gated process, output contract, non-negotiables, reference files).
- Reference files section points at docs/10, docs/02, docs/01, DOD_TEMPLATE.md, the prior-module DoD.

## NOT in this pass
- Not building the skill yet (this is the plan).
- Not building Module 1 app code, not writing Module 3 DoD (Module 3 will be the FIRST real use of
  this skill once it exists).
- No change to the build/slice steps - DoD-only scope.

## Verification (after the skill is authored)
- `.claude/skills/iterative-app-building/skill.md` exists, valid frontmatter, plain ASCII.
- A dry read-through against Module 2 (already hand-written) shows the skill WOULD have produced the
  same shape (the template + the two existing DoDs are the fixtures it must match).
- Reference paths in the skill resolve (docs/10, DOD_TEMPLATE.md, prior-module DoD).
