# Plan: new skill /build-reference-app {module} + wire it into the pipeline

Last updated: 2026-06-24
Owner: Axel Sirota
Status: drafted, awaiting Axel approval

## The ask (Axel, verbatim across messages)

- "we need a new skill after dod that is /build-reference-app {module} that creates the app up to that
  point (not separating by videos just the app as it is defined in dod of that module)"
- "and add it to pipeline is a hard requisite for /build-module and /build-video and is read by them"
- "and requires first /iterative-app-building to have run"

## What the skill IS

/build-reference-app N builds the REAL app at reference_app/module<N>/ sequentially against its DoD
(`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`). It builds the WHOLE app up to that
module's point as ONE coherent codebase - NOT sliced by video. This is the "build" half of the
build-then-slice model in docs/10. It fills the gap that currently makes /build-module wrong (today
/build-module would slice course videos from research plans with no real app to carve from).

It is sequential (video-ordered deltas applied to one growing package), not a parallel swarm. Each
DoD V-row is the acceptance criterion; each slice gets its unit test; tests run green before the next.

## What the skill is NOT

- NOT the course slicer. It does not create module_<N>/video_<K>/before|after. That is /build-module
  + /build-video, which run AFTER this and read the built app.
- NOT a DoD writer. The DoD must already exist (/iterative-app-building N first).
- NOT a parallel worktree swarm.

## The pipeline after this change (the new spine -> app -> slice chain)

```
/iterative-app-building N   ->  /build-reference-app N   ->  /workflow-plan N  ->  /build-module N
   DoD (spine)                  build real app per DoD       cards (vs DoD)        slice course videos
   HARD PREREQ for ---------->  (reads DoD; refuses          HARD PREREQ for --->  (read the built app;
   build-reference-app          if DoD missing)              build-module/video    refuse if app unbuilt)
```

Three hard gates now:
1. /build-reference-app N REFUSES if the DoD is missing (requires /iterative-app-building first).
2. /build-module N and /build-video N REFUSE if reference_app/module<N>/ is not built green
   (requires /build-reference-app first), and they READ the built app as the source to slice.

## Decisions baked in (web-validated 2026-06-24)

- OpenAI SDK 2.x: `from openai import OpenAI`; `client.chat.completions.create(model="gpt-4o-mini",
  messages=...)`. Confirmed current. (github.com/openai/openai-python, platform.openai.com)
- Gradio: `gr.ChatInterface(respond, type="messages")` or Blocks; `respond(message, history)`;
  `demo.launch()` only under `__main__`. Confirmed current. (gradio.app docs)
- FAISS: IndexFlatIP + faiss.normalize_L2 for cosine; sentence-transformers all-MiniLM-L6-v2 (384d).
  Stable, no churn. (matches DoD V6.1)
- Python via .venv/bin/python3; each module gets its own venv at reference_app/module<N>/.venv.
- Add any installed package to reference_app/module<N>/requirements.txt (and/or pyproject deps).

## Files to CREATE
1. `.claude/skills/build-reference-app/skill.md` - the new skill (frontmatter matching the other
   skills: name, description, argument-hint, disable-model-invocation:false, user-invocable:true).

## Files to EDIT (wire into pipeline - hard gates both directions)
2. `.claude/skills/iterative-app-building/skill.md` - add a "next step" pointer: after the DoD is
   approved, run /build-reference-app N (it is the next phase; it reads this DoD).
3. `.claude/commands/build-module.md` - add a HARD GATE: reference_app/module<N>/ must be built and
   green (its module rollup satisfiable) before slicing; build-module READS the built app. Refuse if
   not built -> run /build-reference-app N first.
4. `.claude/commands/build-video.md` - same HARD GATE: refuse if reference_app/module<N>/ not built;
   the video's before/after app is SLICED from the built reference app (the real source of truth),
   not invented from the research plan.
5. `docs/10-REFERENCE-APP-MODEL.md` - insert /build-reference-app as the explicit build step between
   DoD and slice; update the canonical pipeline block.
6. `docs/06-WORKFLOW-BUILD.md` - add Step 0b: build the reference app first (hard prereq for the
   swarm); the swarm slices from it.
7. `docs/07-ENFORCED-RULES.md` - new non-negotiable + gates-table rows: reference app built before
   any course slice; DoD before reference-app build.
8. `docs/00-OVERVIEW.md` + `docs/README.md` - pipeline phrasing includes the build-reference-app step.
9. `docs/diagrams/pipeline.mmd` - add the build-reference-app node between DoD and the slice/BUILD
   phase; the BUILD phase reads the built app.

## The skill's own process (what /build-reference-app N does)

Step 0 - HARD GATE: DoD exists. Confirm reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md
  (6.5 -> module6_5). If missing, REFUSE: "Run /iterative-app-building N first." Read the full DoD.

Step 1 - Inherit. For N>1: reference_app/module<N>/ starts as a copy of the FINISHED
  reference_app/module<N-1>/ app (cp -R the medassist package + tests + pyproject), then grows. For
  N==1 it starts from the existing skeleton. Confirm module N-1 is built green first (hard prereq for
  N>1); if not, REFUSE: "Build module N-1 reference app first."

Step 2 - Environment. Create/refresh reference_app/module<N>/.venv via .venv/bin/python3 -m venv (or
  the module's own venv); install pinned deps from pyproject/requirements; add any new package to
  requirements.txt.

Step 3 - Build sequentially in DoD video order. For each video section with an app delta (skip
  NO-APP-DELTA videos): write the exact files/symbols the DoD names, reference inherited symbols by
  exact name, write the unit test the V-row names (externals mocked), run
  .venv/bin/python3 -m pytest the new test, confirm green, then the next video. NO video slicing -
  one growing package.

Step 4 - Module-wide gates. Run the DoD's module-wide V-rows (VM.*) and rollup (M<N>-A..): import
  clean, full pytest green, app runs, corpus referenced not copied, no live external calls in units,
  AI-tells clean. Tick the DoD boxes.

Step 5 - Report. Show what was built (files + passing tests per video), the rollup status, and the
  next step (/workflow-plan N then /build-module N to slice the course videos from this built app).

Optional epilogue: build the optional epilogue variant only if asked (it is OPTIONAL in the DoD).

Gates: HUMAN GATE before starting the build (show the build order derived from the DoD), and report
at the end. Sequential build, sequential tool calls.

## Non-negotiables in the skill
1. DoD is the spine; refuse without it (requires /iterative-app-building first).
2. For N>1, start as a copy of the finished module N-1 app; reference prior symbols by exact name,
   never reimplement; refuse if module N-1 not built green.
3. Sequential build in DoD video order; each slice tested green before the next.
4. Build the WHOLE app, NOT sliced by video. No module_<N>/video_<K>/ folders created here.
5. Manual run check: the Gradio app actually launches and answers a turn (matching the DoD's
   "app runs" rollup item). DeepEval where a later module's DoD says so (M3/M5).
6. .venv/bin/python3 always; add installed packages to requirements.txt.
7. Plain ASCII, zero AI-tells.
8. Web-validate any NEW library's current API before writing code against it (no patterns from
   memory) - the DoD already records validated patterns; re-confirm anything that may have moved.

## Verification of THIS change
- find .claude/skills/build-reference-app/skill.md exists with correct frontmatter.
- grep build-reference-app across build-module.md, build-video.md, docs/* -> present as a hard prereq.
- grep "iterative-app-building" in build-reference-app skill -> the DoD prereq is stated.
- AI-tells scan clean on every edited/created file.
- pipeline.mmd shows DoD -> build-reference-app -> slice, valid Mermaid.

## NOT in this pass
- Do NOT actually build Module 1's app yet (that is running the skill; this pass only AUTHORS the
  skill + wires the pipeline). Running /build-reference-app 1 is the next step after approval.
- No course video slicing.
- No new module DoDs.

## Sources (web-validated 2026-06-24)
- OpenAI Python SDK: github.com/openai/openai-python ; platform.openai.com/docs/models/gpt-4o-mini
- Gradio ChatInterface / messages format / Blocks: gradio.app/docs, gradio.app/guides
- FAISS cosine via IndexFlatIP + normalize_L2: matches DoD V6.1 (stable, established)
