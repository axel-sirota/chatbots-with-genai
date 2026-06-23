# MedAssist Module N app - Definition of Done  (TEMPLATE)

Copy this to `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` and fill it in for the
module. It is the by-video DoD model: each video states what it adds to the app as code plus its
checklist V-rows, then a per-module rollup. Enforcement is CHECKLIST ONLY (human-checkable boxes +
a unit test per slice; no dod-gate script, no markers).

Replace every `<...>` placeholder. Keep it plain ASCII (no em/en dash, no Unicode multiplication
sign, no bare separators in prose). Validate any new library's current API by web search before
writing its V-rows (pre-planning protocol) - do not write framework patterns from memory.

---

```
# MedAssist Module N app - Definition of Done

Status: Planning
Owner: Axel Sirota
Last updated: <YYYY-MM-DD>

This document is the single source of truth for the MODULE <N> SLICE of the MedAssist app, organized
BY VIDEO. Each video section states what it adds to the app as code and the checklist items (V-rows)
that make it done. Enforcement is CHECKLIST ONLY.

PRECONDITION: this DoD extends the Module <N-1> app and references its symbols by exact name. Module
<N>'s app dir starts as a copy of the finished Module <N-1> app, then grows. Build order is
Module <N-1> then Module <N>; the DoD can be written before the build.

## 1. What we are building (Module <N> slice)

<one paragraph: where the prior module left the app, and what capability this module adds, problem-
first. Then:>

Scope IN (Module <N>), each tied to a video below:
- <bullet per capability, naming the package/module it lands in>

Scope OUT (later modules):
- <what is explicitly deferred, and to which module>

## 2. Architecture (Module <N> slice)

### 2.1 Package layout (Module <N-1> package PLUS this module's additions)
<the medassist/ tree, marking NEW vs unchanged-from-prior modules>

### 2.2 Flow (end state)
<an ASCII flow of a request through the module-<N> app>

### 2.3 Stack (web-validated, this slice)
<each new library with its CURRENT validated API call shape + the source you verified it against>

## 3. Definition of Done (Module <N>) - BY VIDEO

<For each video K:>

### Video K - <slug>  (adds: <one line>)

<what it adds to the app as code, by exact file/symbol name, referencing prior-module symbols>

- [ ] V<K>.1  <objective, testable assertion: a file/symbol exists, or a named test passes>
- [ ] V<K>.2  <...>
- [ ] V<K>.3  test (<what is mocked>): <the behavior the test proves>

<A slides-only concept video has NO app delta - record it as:>
### Video K - <slug>  (NO APP DELTA)
- [ ] V<K>.0  No app delta. before/app == after/app. No code, no test.

## 4. Module-level Definition of Done (Module <N> rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module <N> app:

- [ ] M<N>-A  every per-video V-row is satisfied.
- [ ] M<N>-B  `python -c "import medassist"` succeeds with no side effects.
- [ ] M<N>-C  `pytest reference_app/module<N>/tests/unit -q` is all green.
- [ ] M<N>-D  <the module's headline capability holds end to end>.
- [ ] M<N>-E  prior-module capabilities still work (nothing regressed).
- [ ] M<N>-F  shared corpora/datasets referenced from `assets/`, never copied into the app.
- [ ] M<N>-G  no live external calls in the unit test layer (all providers mocked).
- [ ] M<N>-H  AI-tells clean across the Module <N> source + this DoD.
- [ ] M<N>-I  Module <N>'s app dir began as a copy of the finished Module <N-1> app; prior symbols
       referenced by exact name, not reimplemented.

## 5. How this becomes the course videos (later step)

Build this one Module <N> app sequentially against the per-video deltas. Then the workflow carves
each course video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as
checkpoints; the last video's after/app equals the finished Module <N> app. Notebooks and slides are
derived from these checkpoints, not built here.

## 6. Epilogue - <slug>  (SEPARATE, OPTIONAL: the AWS variant)

<the Bedrock variant for this module, optional, distinct from the main-track done-criteria>

- [ ] VE.1  <...>

## 7. Not in this pass

- No Module <N> app code built yet (sequential build follows DoD approval and Module <N-1> green).
- No course notebooks/slides (sliced from the finished app later).
```
