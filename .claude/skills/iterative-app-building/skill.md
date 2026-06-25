---
name: iterative-app-building
description: Turn a module OUTLINE into the by-video Definition of Done for that module's slice of the reference app. Reads new_version/plans/MedAssist_Module_<N>.md (or a passed outline), the docs/ reference-app model, the prior module's DoD, and DOD_TEMPLATE.md, then writes reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md in the locked by-video shape (each video states the code it adds + checklist V-rows, a summary table with the video title column, a per-module rollup, an optional epilogue). Interactive: confirm the video list, then approve the DoD. It is the FRONT DOOR before research/build - DoD only. It does NOT build app code and does NOT slice course before/after folders. Usage: /iterative-app-building <module-number | outline.md>
argument-hint: "<module-number | path/to/outline.md>"
disable-model-invocation: false
user-invocable: true
---

# iterative-app-building (research + outline -> by-video DoD)

Turns a module's RESEARCH (and outline) into the by-video Definition of Done for that module, so
research, audit, and build all run on the same rails: they start from one agreed DoD that already
encodes the reference-app model. One DoD per module.

## Where this sits in the pipeline (canonical order)

```
/iterative-app-building N  ->  /build-reference-app N  ->  /workflow-plan N  ->  /build-module N
   DoD (spine, THIS skill)     build the real app          cards (vs DoD)        slice course videos
```

THIS skill is the FRONT DOOR: it writes the DoD (the spine). It is a HARD PREREQUISITE for the next
phase, `/build-reference-app N`, which builds the real `reference_app/module<N>/` app against this DoD
sequentially. After the app is built green, `/workflow-plan` + `/build-module` slice the course
before/after videos FROM it. (Research, `/run-research-module N`, enriches the DoD and is also pinned
to it; when present it is the richest input - see Step 0.)

This skill runs AFTER research and audit, and BEFORE /workflow-plan. Its primary input is the
per-video research at `plans/module<N>/video_<K>.md` (produced by /run-research-module). It folds
that validated research into the DoD. If the research is absent it FALLS BACK to the outline plus a
focused per-video web-validation pass, and WARNS that it fell back (run /run-research-module N for
the deeper version).

`$ARGUMENTS` = `<module-number | path/to/outline.md>`. The DoD lands at
`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`.

## What this skill is (and is NOT)

IS: an interactive skill that reads a module outline and writes the by-video DoD, grounded in
`docs/`, the prior module's DoD, and `reference_app/DOD_TEMPLATE.md`. Two human gates: confirm the
video list, approve the DoD.

IS NOT: it does NOT build app code, does NOT scaffold the package, and does NOT create the course
`before/after` folders. Those are separate downstream steps. This skill produces ONE markdown file:
the DoD. (The build-then-slice model is described in `docs/10-REFERENCE-APP-MODEL.md`.)

## The build model this skill serves (read first)

There is ONE canonical app, `reference_app/`, built per module in its own dir
(`reference_app/module1/`, `reference_app/module2/`, ...). Each module's DoD is BY VIDEO: every video
states the code it adds to the `medassist` package plus its checklist V-rows, then a per-module
rollup. Module N inherits module N-1's finished app and grows the brain behind the SAME Gradio UI
(Gradio is live from Module 1 to the end; the window is never removed or rebuilt). The course
`before/after` materials are SLICED from the built app later, not invented up front.

## What this skill READS (grounding, never invention)

1. The OUTLINE: `new_version/plans/MedAssist_Module_<N>.md` (or the passed `outline.md`) - the video
   list and what each video teaches/adds.
2. `docs/10-REFERENCE-APP-MODEL.md` - the per-module DoD -> build -> slice model (authoritative).
3. `docs/02-SKELETON-STRATEGY.md` and `docs/01-REPO-STRUCTURE.md` - the before/after skeleton + paths.
4. `reference_app/DOD_TEMPLATE.md` - the exact by-video DoD template this skill fills.
5. The PRIOR module's DoD `reference_app/module<N-1>/plans/DEFINITION_OF_DONE_module<N-1>.md` - to read
   the inherited app's exact symbols, so this module references them by name (rollup item M<N>-I).
6. `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - the pinned stack + corpus decision.
7. PRIMARY INPUT - the per-video RESEARCH at `plans/module<N>/video_<K>.md` (produced by
   /run-research-module). When present, this is the richest source: validated library specifics,
   felt-pain framing, exact artifacts, cited sources. Fold it into the DoD. When ABSENT, fall back to
   the outline + a focused per-video web-validation pass (Step 2), and WARN that you fell back.

## The process (interactive, gated)

### Step 0 - GUARD + locate research
Resolve the module number `<N>` from the argument. Confirm the outline exists. Confirm the prior
module's DoD exists (or `N == 1`). If the prior module's APP is not built yet, WARN that the build
order is Module N-1 then Module N - the DoD may still be written now; build order is enforced later,
not here.

LOCATE RESEARCH: check for `plans/module<N>/video_<K>.md`. If present, this module is RESEARCH-BACKED:
read every research plan and use it as the primary source for the DoD (the canonical pipeline is
/run-research-module -> /audit -> THIS skill, so research normally exists). If absent, this module is
FALLBACK mode: state clearly "no research found for module <N>, falling back to outline + focused
per-video web-validation (run /run-research-module <N> for the deeper version)", and proceed from the
outline. Read all the grounding files above before proceeding.

### Step 1 - Derive the video list  [HUMAN GATE 1]
From the outline, list the videos in order: `id` (`m<N>-v<K>`), `slug`, `title` (the teaching beat,
verbatim from the outline so the instructor recognizes it), the one-line capability each video adds,
and which are slide-only (NO APP DELTA). Show the list. The user confirms or edits it. Do NOT write
the DoD until the list is ratified. Video counts per module are NOT fixed in advance - do not
hardcode them.

### Step 2 - Get the validated facts (research-backed OR fallback)

RESEARCH-BACKED mode (research found in Step 0): pull the validated library specifics, exact
artifacts, felt-pain framing, and cited sources straight from `plans/module<N>/video_<K>.md` into the
DoD (Stack section + per-video deltas). Only run a fresh web search for a NEW library that the
research did not already validate. The research is the source of truth; do not re-derive thinner
content from the outline when richer research exists.

FALLBACK mode (no research): for each NEW library this module introduces (LangGraph, LiteLLM, mem0,
FAISS, PEFT, Langfuse, Pinecone/Haystack, DeepEval, boto3/Bedrock), run a FOCUSED per-video web
search to confirm its CURRENT call shape - never write a framework pattern from memory. Record the
validated import/call shape + source URL. This per-video focused research pass is what enriches a
fallback DoD beyond the bare outline.

Either way: libraries already validated in a prior module's DoD can be reused as-is; re-confirm
anything whose version may have moved. The result fills the DoD's "Stack (web-validated, this slice)"
section.

### Step 3 - Map each video to its app delta
For each video, state the exact files/symbols it adds to `medassist/`, referencing prior-module
symbols by exact name (so the inheritance chain is explicit). A slide-only video has NO APP DELTA and
is recorded as such. Each app-delta video gets 2-4 objective, testable V-rows (a file/symbol exists,
or a named unit test passes with externals mocked).

### Step 4 - Fill the template
Copy `reference_app/DOD_TEMPLATE.md` into
`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` and fill every `<...>`:
- Header + Status/Owner/date + the PRECONDITION (extends module N-1, starts as a copy of its app).
- Section 1 What we are building (problem-first), Scope IN (tied to videos) + Scope OUT (deferred).
- Section 2 Architecture: package layout marking NEW vs inherited, the end-state flow, and the
  web-validated Stack from Step 2.
- Section 3 the BY-VIDEO sections (each: what it adds as code + V-rows), preceded by the
  GRADIO-IS-LIVE-THROUGHOUT note and a SUMMARY TABLE with columns:
  `video | title (teaching beat) | functionality added | files / functions`.
- Section 4 the per-module rollup (M<N>-A .. M<N>-I), including "began as a copy of finished module
  N-1; prior symbols referenced by exact name, not reimplemented" and "prior-module capabilities
  still work (nothing regressed)".
- Section 5 the build-then-slice note. Section 6 the optional epilogue (Bedrock variant). Section 7
  "Not in this pass".

### Step 5 - Invariants + AI-tells
State the GRADIO-throughout and build-then-slice invariants (from `docs/`). Run an AI-tells scan over
the DoD: no em dash, no en dash, no Unicode multiplication sign, no bare `---` separators in prose.

### Step 6 - Present the DoD  [HUMAN GATE 2]
Show the finished DoD (at least the summary table + the rollup). The user approves it. This is a real
gate even if the user has given standing approval for module DoDs - the skill always PRESENTS before
it is considered final.

## Output contract
- Writes EXACTLY ONE file: `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`.
- Does NOT scaffold the `medassist` package, does NOT build code, does NOT create course
  `module_<N>/video_<K>/before|after` folders.

## Non-negotiables
1. DoD is BY VIDEO: each video = its code delta + checklist V-rows. Plus a summary table that
   includes the video TITLE column (so the instructor recognizes the teaching beat).
2. Checklist-only enforcement: human-checkable boxes + one unit test per slice. No dod-gate script,
   no markers.
3. Module N inherits module N-1's app; references prior symbols by EXACT name; Gradio is live
   throughout (never removed or rebuilt).
4. Web-validate every NEW library's current API before writing its V-rows. No framework patterns
   from memory.
5. Slide-only videos are recorded as NO APP DELTA, not omitted.
6. The epilogue is ONE optional section (the Bedrock variant), separate from the main done-criteria.
7. Plain ASCII, zero AI-tells (no em/en dash, no Unicode multiplication sign, no bare separators).
8. DoD ONLY. This skill never builds the app or slices course videos.
9. DoDs come FIRST, human-gated, per module. In a course-wide run the DoDs for all modules are
   authored up front (each gated: confirm video list, approve DoD), because /build-reference-app and
   /run-research-module are both pinned to the DoD. The reference apps then build SERIALLY, and only
   after that do module course-builds run in parallel (COURSE mode). See
   `.claude/skills/workflow-execute/skill.md` (two modes) for the full two-phase pipeline.

## Reference files
- The build model: `docs/10-REFERENCE-APP-MODEL.md`.
- The before/after skeleton + paths: `docs/02-SKELETON-STRATEGY.md`, `docs/01-REPO-STRUCTURE.md`.
- The template this skill fills: `reference_app/DOD_TEMPLATE.md`.
- The fixtures it must match in shape: `reference_app/module1/plans/DEFINITION_OF_DONE_module1.md`,
  `reference_app/module2/plans/DEFINITION_OF_DONE_module2.md` (the two hand-written DoDs).
- The stack/corpus manifest: `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`.
- THE NEXT PHASE (NOT run by this skill): `/build-reference-app N`
  (`.claude/skills/build-reference-app/skill.md`) builds the real `reference_app/module<N>/` app
  against the DoD this skill writes. This DoD is its hard prerequisite.
- Downstream (NOT run by this skill): `/workflow-plan`, `/build-module`, `/build-video` slice the
  course before/after materials FROM the built app.
