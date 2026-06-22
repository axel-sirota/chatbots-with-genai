---
description: Research one video and produce a per-video build plan at plans/module<N>/video_<K>.md that /build-video can consume directly
---

Research and plan video: $ARGUMENTS

## GUARD: Read Course Manifest First

Before doing anything else, check for `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`:

```bash
ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md 2>/dev/null
```

If the file does NOT exist, stop immediately and say:

> `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` not found. Run `/init-course` first to record the course decisions. Every command requires this file before proceeding.

If it exists, read the full file and keep its contents in mind throughout this command.

---

This command is the **natural precursor to `/build-video`**. Its only job is to produce a per-video plan file at `plans/module<N>/video_<K>.md` so that `/build-video <K>` can build the video's before/after app, concept notebook, and slides cell by cell from it.

**This command does NOT create any notebooks, app code, or slides.** It produces markdown only.

**Web research is MANDATORY. Use the `/research` skill for all web searches in this command.**

## Course methodology this plan must encode

This is a Dometrain course (MedAssist) recorded on camera. The course builds ONE application
incrementally across modules; each video advances the same app. The instructor presents concept
slides, explains the concept in a notebook (filling code live in Colab), then builds the next slice
of the app live. Every concept follows the 4-beat arc, and every teaching code cell in the concept
notebook is a bare `# None` the instructor fills live (the after/notebooks copy holds the filled
reference).

The 4 beats, every concept:
1. Problem - markdown + narration cue; optional runnable naive code only if the pain is worth showing live.
2. Diagram - the PRIMARY teaching device; `<!-- DIAGRAM: -->` placeholder, every concept.
3. Lab simple = ISOLATED DEMO - a small standalone `# None` example of the concept in isolation.
4. Lab complex = THE APP BUILD - a `# None` cell (or the app-code delta) that ALWAYS advances
   MedAssist and references the prior video's app artifact by EXACT name.

Stack: local laptop + Google Colab (Bedrock only in the epilogue/deploy work). LLM is OpenAI
(model id from the manifest), via LiteLLM from Module 2 on. Libraries: Hugging Face transformers +
datasets, PyTorch, pandas, PEFT, LangGraph, FAISS (later Pinecone/Haystack and Bedrock for the
managed knowledge base). UI is Gradio throughout. The project is MedAssist, a medical-knowledge
chatbot built cumulatively across videos.

### The before/after model this plan describes

Each `module_<N>/video_<K>/` has two sides, and a video omits any sub-folder it does not use:

- `before/app/`       = the MedAssist code up to (NOT including) this video. A FULL runnable copy,
  byte-identical to the previous video's `after/app/`.
- `before/notebooks/` = the concept notebook(s) UNSOLVED: teaching cells are bare `# None`; setup
  cells (pip install, imports, key load) are fully runnable.
- `before/slides/`    = the HTML concept deck for this video (BEFORE side only; slides are presented,
  not filled in, so there is no after/slides).
- `after/app/`        = the MedAssist code AFTER this video's work. A FULL runnable copy.
- `after/notebooks/`  = the SAME notebook(s) cell-for-cell, every `# None` filled and runnable.

Your plan must describe BOTH the app delta (what before/app already has vs what after/app must add)
AND the per-cell concept-notebook content. Datasets/corpora are NOT copied per video; they live once
at repo-root `assets/` and are referenced.

## FAILURE DEFINITION

This command has exactly two outcomes: COMPLETE SUCCESS or COMPLETE FAILURE. There is no partial credit.

**COMPLETE SUCCESS** = all of the following are true:
- All 5 research cycles completed and visible in chat
- Each cycle invoked the `/research` skill (Skill tool, skill="research")
- PRE-WRITE SELF-CHECK printed in chat with all YES answers
- Plan file written to `plans/module<N>/video_<K>.md` with all required sections
- `plans/module<N>/INDEX.md` updated

**COMPLETE FAILURE** = any of the following happened:
- Fewer than 5 research cycles completed
- Any cycle skipped the `/research` skill invocation
- PRE-WRITE SELF-CHECK not printed, or any field was NO when Write was called
- Plan file not written (command ended without producing the file)
- Plan file written with stub/placeholder content instead of real cells

If this command ends in COMPLETE FAILURE, the correct response is: report what failed,
and restart from the beginning. Do not patch a partial result.

---

## Command Arguments

```
/run-research-video <video_number>
```

Example: `/run-research-video 4`

(The module number is the active module set by the orchestrator `/run-research-module`. When run
standalone, ask which module if it is not obvious from context.)

After you invoke this command, I will ASK you three questions before doing any work:

1. **Main focuses / things to consider** - what to emphasize, go lighter on, or student confusion from prior videos to address.
2. **Confirmation of prior-video continuity** - I will state which app artifact (variables, functions, indexes, app modules) carries over from the prior video and ask you to confirm, so Beat 4 builds on the SAME objects.
3. **Any medical-domain context** - clinical-accuracy constraints, the medical dataset, disclaimers, or domain scenarios to highlight.

**DO NOT proceed to research until I have all three answers.**

---

## Output Contract (NON-NEGOTIABLE)

1. **One file only**: `plans/module<N>/video_<K>.md` (always under `plans/module<N>/`, never anywhere else).
2. **Structure** (every section required):
   - `# Module N Video K: <Title> - Build Plan`
   - `## Context`
   - `## App Delta`
   - `## Slides Outline`
   - `## Deliverables`
   - `## Session Timing (~20-40 min recording)` table
   - `# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)`
   - Each cell: `## Cell N - Markdown/Code: Description` with full content in fenced block
   - `# VERIFICATION CHECKLIST`
   - `# RESEARCH VALIDATED (Month Year)`
3. **No `.ipynb` files, no app code, no slides HTML.** No Write calls except to `plans/module<N>/video_<K>.md`.
4. **Plan must be directly executable by `/build-video`** - every cell and the app delta have enough detail the builder does not need to invent content.

### Writing the Plan File in Batches

**If the plan file will exceed ~150 lines, write it in sections:**
1. First Write call: header through `## Session Timing` table
2. Subsequent Write calls: append cell-by-cell content in chunks of ~50 lines each (use Edit to append, not overwrite)
3. Final Write/Edit call: append VERIFICATION CHECKLIST and RESEARCH VALIDATED block

This prevents large single Write calls that can get truncated.

---

## Pre-Work: MANDATORY Reading

Before any research, read:

1. `CLAUDE.md` - teaching philosophy, the before/after artifact model, tone, environment
2. `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - pinned versions, OpenAI model id, Colab setup, canonical patterns, the medical dataset
3. `plans/DEFINITION_OF_DONE.md` - checklist the plan must satisfy before being handed to /build-video
4. `new_version/plans/MedAssist_Module_<N>.md` - the source design for this module; extract this video's concepts and objectives
5. `.claude/commands/build-video.md` - the consumer of your plan
6. If this is not the first video: read the prior video's `module_<N>/video_<K-1>/after/notebooks/*.ipynb`
   AND inspect `module_<N>/video_<K-1>/after/app/` - list the exact app artifact names (variables,
   functions, indexes, app modules) the learner already has, so Beat 4 / the app delta continues them.
   (Do NOT read any old `exercises/` or `solutions/` tree - continuity is read from the prior video's
   after/ side.)

---

## MANDATORY CYCLE TRACKER

At the start of research, post this tracker in chat and update it after completing each cycle. You MUST NOT write the plan file until all 5 boxes are checked:

```
CYCLE TRACKER
[_] Cycle 1 - Outline Alignment and App-Continuity              /research invoked: NO
[_] Cycle 2 - Colab Environment and Dependencies                /research invoked: NO
[_] Cycle 3 - Pedagogical Structure (4-Beat Arc)               /research invoked: NO
[_] Cycle 4 - Isolated-Demo vs App-Build Calibration           /research invoked: NO
[_] Cycle 5 - Final Integration, Timing, Take-Homes            /research invoked: NO
```

After each cycle, update BOTH the `[_]` checkbox AND change `NO` to `YES` on the `/research invoked` field.
A cycle is NOT complete if `/research invoked` still says NO. There are no exceptions.

**HARD STOP before writing any file**: Check the tracker.
- If any cycle shows `[_]` (not checked): STOP. Complete that cycle fully before proceeding.
- If any cycle shows `/research invoked: NO`: STOP. That cycle must be redone with a real `/research` skill call.
- Only when all 5 show `[x]` AND all 5 show `/research invoked: YES` may you write the plan file.
- Writing the plan with any unchecked cycle or any missing `/research` invocation is a complete failure.
  The correct response to discovering this mid-run is to go back and complete the missing cycles,
  not to write a partial plan.

---

## Process: 5 TDD-Style Research Cycles

**All cycles visible in chat.** Do not skip, summarize, or collapse any cycle. After each cycle completes, update the CYCLE TRACKER above.

**MANDATORY: Every single cycle MUST invoke the `/research` skill.** This is not optional.
- Do NOT use WebSearch directly. Do NOT use WebFetch directly.
- Do NOT summarize what you "already know" instead of searching.
- The `/research` skill is the ONLY acceptable source of web-validated facts in this command.
- If you complete a cycle without invoking `/research`, that cycle does not count. Redo it.

---

### Cycle 1 - Outline Alignment and App-Continuity

**Goal**: Lock what we teach and what the app already does.

- Parse this video's concepts from `new_version/plans/MedAssist_Module_<N>.md`
- Inspect the prior video's `after/app/` and `after/notebooks/`; list every named app artifact
  (variables, functions, indexes, app modules, the app object itself) the project already has
- Propose the bridging approach: which app objects Beat 4 / the app delta extends this video, which are new
- LLM: OpenAI (model id from the manifest, via LiteLLM from Module 2 on; do not hardcode a specific
  id in the plan unless the manifest pins one)

**Invoke `/research`**: "What are current best practices for [this video's core concept] with the OpenAI Python SDK / LiteLLM and the Hugging Face / PyTorch / LangGraph / FAISS stack as of the current year?"

**Refutation**: Does any proposed name collide with the existing app artifact? Are we re-implementing something the app already has?

---

### Cycle 2 - Colab Environment and Dependencies

**Goal**: Lock a working install cell, verify all external resources.

- Lock the full `!pip install -q` line with the packages this video needs, pinned to current
  stable versions (transformers, datasets, torch, pandas, peft, langgraph, faiss-cpu, openai,
  litellm - whichever apply). Bedrock SDK (boto3) only in the epilogue/deploy work.
- Verify the medical dataset URL / Hugging Face dataset id loads (referenced from repo-root `assets/`)
- Confirm library import paths against current docs (openai, litellm, langgraph, faiss, peft APIs
  change - verify exact import syntax)
- Credential pattern: `getpass.getpass()` for the OpenAI key. Colab-specific notes (e.g. restart
  after a conflicting install) captured here.
- numpy compatibility: if a pin is needed for the torch/HF stack on Colab, confirm it by research
  rather than asserting it blindly.

**Invoke `/research`**: "What is the current stable version of [library] and is import path [path] still correct on Google Colab? Any known Colab install conflicts for this stack?"

**Refutation**: Are any import paths deprecated? Does the install order matter on Colab?

---

### Cycle 3 - Pedagogical Structure (the 4-Beat Arc for EVERY concept)

**Goal**: Design the 4-beat arc for each concept.

For EACH concept (2-4 per video), plan these cells in order:

**Beat 1 - Problem**
- Markdown cell: section header + "here's what breaks without this" setup paragraph (first person)
  + an HTML-comment narration cue (`<!-- on camera: ... -->`)
- OPTIONAL code cell: a fully runnable naive/broken example, only if the pain is worth showing
  live (this is NOT a `# None` - it runs and produces the bad output)

**Beat 2 - Diagram (the primary teaching device)**
- Markdown cell containing EXACTLY this line:
  `<!-- DIAGRAM: <description of what the diagram shows> -->`
- Followed by 1-2 sentences saying what the diagram will illustrate
- The file will live at `plans/module<N>/video_<K>/diagrams/<slug>.mmd` - reference it as:
  `[View diagram](diagrams/<slug>.mmd)` (link, not embed)
- Name the diagram file slug in the plan so `/build-diagrams` can find it
- Every concept gets a diagram. This is where the concept is taught visually.

**Beat 3 - Lab simple = isolated demo**
- Markdown cell: lead-in ("isolated demo of <concept>") + HTML-comment narration cue
- Code cell: a small standalone example, teaching lines as bare `# None`. NOT the app.

**Beat 4 - Lab complex = the app build**
- Markdown cell: lead-in ("now we add this to MedAssist, using <prior artifact name>")
  + HTML-comment narration cue
- Code cell: bare `# None` teaching lines that advance MedAssist and REFERENCE the prior app
  artifact by exact name (this beat corresponds to the App Delta the after/app realizes)

Every concept has all four beats. Build toward ONE app capability added this video.

In the plan file, for each diagram placeholder also record:
```
- Diagram slug: `<slug>.mmd`
- Diagram path: `plans/module<N>/video_<K>/diagrams/<slug>.mmd`
- Description: <what it shows>
```
This is what `/build-diagrams` reads.

**Invoke `/research`**: "What are common gotchas when [doing this concept] with [library], and what is the clearest diagram to explain it?"

**Refutation**: Is every teaching code cell a bare `# None` (no leaked solution, no `# YOUR CODE`,
no numbered micro-steps that give away the answer)? Does each diagram description have enough
detail for `/build-diagrams` to produce it without guessing? Is Beat 3 genuinely isolated and Beat 4
genuinely the app build?

---

### Cycle 4 - Isolated-Demo vs App-Build Calibration

**Goal**: Make sure Beat 3 and Beat 4 are correctly differentiated and the app advances.

- Beat 3 (isolated demo): a minimal standalone illustration of the concept. Confirm it does NOT
  depend on the MedAssist app and is small enough to fill live in a couple of minutes.
- Beat 4 (app build): confirm it advances MedAssist and names the prior app artifact by exact
  variable/function/module name. State the artifact carried IN and the artifact this video produces
  OUT (these become `app_artifact_in` / `app_artifact_out` on the video card).
- For the `after/notebooks/` copy, note what the filled version of each `# None` cell will contain
  (the instructor's on-camera reference) so the builder can fill it correctly and runnably.
- For `after/app/`, note the concrete code delta over `before/app/` that realizes this capability.

**Invoke `/research`**: "What production concerns or edge cases in [this concept] matter for a real chatbot, worth a take-home note?"

**Refutation**: Is Beat 4 truly building the app, or is it just a second isolated demo? Does it
reference the prior artifact by exact name? Does the App Delta match Beat 4?

---

### Cycle 5 - Final Integration, Timing, Take-Homes

**Goal**: Verify everything fits, write sources and checklist.

- Verify the recording timing is reasonable for one video (~20-40 min of filled content)
- Wrap-up cell names the app capability built this video and bridges to the next
- Lock the slides outline (BEFORE side concept deck) if this video has slides
- Produce RESEARCH VALIDATED block: every source URL + specific fact extracted
- Produce VERIFICATION CHECKLIST for this video

**Invoke `/research`**: "What are the most important production best practices for [this video's concept] worth mentioning in take-homes?"

**Refutation**: Any unsourced claims? Any un-verified library versions or dataset URLs?

---

## HARD GATE: Pre-Write Self-Check (MANDATORY before any Write call)

Before calling Write to create the plan file, you MUST print this self-check in chat
and verify every line passes. If any line fails, do NOT write the file - go back and fix it.

```
PRE-WRITE SELF-CHECK
--------------------
Cycle tracker all 5 checked [x]:               YES / NO
All 5 /research invocations confirmed:         YES / NO
Plan file path is plans/module<N>/video_<K>.md: YES / NO
No .ipynb / app / slides files created:        YES / NO
App Delta section present (before vs after):    YES / NO
Slides Outline section present (or N/A noted):  YES / NO
Every concept has all 4 beats:                 YES / NO
Every teaching code cell is bare # None:       YES / NO
Beat 4 references prior app artifact:          YES / NO
app_artifact in/out stated:                    YES / NO
RESEARCH VALIDATED block has URLs:             YES / NO
VERIFICATION CHECKLIST present:                YES / NO
All cells have full content (not stubs):       YES / NO
AI-tells scan passed (no em/en dashes):        YES / NO
```

If every answer is YES: proceed to Write.
If any answer is NO: this is a FAILURE. Fix the failing items, re-run the missing cycles,
and re-check before attempting Write again. Do not write a partial plan.

---

## Plan File Structure

```markdown
# Module <N> Video <K>: <Title> - Build Plan

## Context

<What MedAssist already does - concrete app artifact names carried in>

<The key insight the learner leaves with>

**Coordination with Video <K-1>**: <one paragraph - which app artifact carries in; before/app == prior after/app>
**Coordination with Video <K+1>**: <one paragraph - what this video hands forward>

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI (model id per manifest, via LiteLLM from Module 2 on)
- **Library choices**: <transformers/datasets/torch/pandas/peft/langgraph/faiss/litellm as needed, pinned>
- **Dataset / source choices**: <medical dataset id or URL, referenced from repo-root assets/>
- **App artifact**: carried IN = <names>; produced OUT = <names>
- **Diagram index**: <one entry per concept>

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- <concrete modules / functions / objects present at the start of this video>

What `after/app/` must add this video:
- <the concrete code delta: new module(s), functions, wiring, that realize this video's capability>
- <name the prior artifact each new piece builds on, by exact name>

(A pure app-wiring video lives entirely in this section: sub_folders = [app], no notebooks/slides.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept:
- Slide 1: <title / hook>
- Slide 2: <the problem felt>
- Slide 3: <the concept + which diagram>
- Slide N: <bridge into the build>

(If this video has no slides - e.g. a pure app-wiring video - write: "No slides this video.")

## Deliverables

- **Before notebook (unsolved)**: `module_<N>/video_<K>/before/notebooks/<slug>.ipynb`
- **After notebook (solved)**:    `module_<N>/video_<K>/after/notebooks/<slug>.ipynb`
- **Before app (full copy)**:     `module_<N>/video_<K>/before/app/`  (== prior video after/app)
- **After app (full copy)**:      `module_<N>/video_<K>/after/app/`
- **Before slides (HTML deck)**:  `module_<N>/video_<K>/before/slides/`  (omit if no slides)

(Omit any deliverable whose sub-folder this video does not use.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: <Concept> | 12 min | Problem + Diagram + 2 live-fill cells |
| Section 2: App build (after/app delta) | 8 min | Live app code |
| **Total** | **~XX min** | |

---

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
<full content>
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
<content>
```

## Cell 2 - Code: Installs

```python
<actual pip install line for this video's stack>
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
<imports + client + getpass for the key>
```

<continue for every cell - mark each teaching cell as bare # None>

---

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] Colab setup: install + imports + client + getpass, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder
- [ ] Every teaching code cell is a bare `# None` (no leaked solution)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (or "No slides this video" noted)
- [ ] All dataset URLs / dataset ids verified working (referenced from assets/)
- [ ] All library versions pinned to web-verified current stable
- [ ] Recording timing reasonable for one video
- [ ] Bridges to next video in wrap-up

---

# RESEARCH VALIDATED (Month Year)

1. <Source URL> - <specific fact extracted>
2. <Source URL> - <specific fact extracted>
```

---

## Non-Negotiables (Violating Any = Complete Failure, Start Over)

1. Path is always `plans/module<N>/video_<K>.md` - never anywhere else
2. No `.ipynb`, app code, or slides HTML created (markdown plan only)
3. Every concept has all 4 beats: problem, diagram, isolated-demo `# None`, app-build `# None`
4. Every teaching code cell is a bare `# None` - never `# YOUR CODE`, never a leaked solution,
   never a function-signature-only stub, never tiers
5. Every concept has a diagram placeholder (diagrams are the primary teaching device)
6. Beat 3 is an isolated demo; Beat 4 advances MedAssist and references the prior app artifact by
   exact name; the App Delta section matches Beat 4 and the after/app additions
7. Setup cells (install, imports, client, dataset load) are fully runnable
8. All dataset URLs / dataset ids verified before finalizing (referenced from repo-root assets/)
9. Prior-video continuity confirmed by inspecting the actual prior video after/notebooks + after/app
   (never an old exercises/ or solutions/ tree)
10. App Delta + Slides Outline sections present (slides marked N/A only for a no-slides video)
11. All 5 cycles completed and visible in chat. CYCLE TRACKER must show [x] for all 5
    AND /research invoked: YES for all 5 before any Write call.
    Partial completion = failure. Missing /research invocation = failure.
    The correct recovery is to go back and complete missing cycles, not skip ahead.
12. EVERY CYCLE MUST INVOKE THE /research SKILL. No exceptions. No substitutions.
    - Raw WebSearch calls do not count.
    - Raw WebFetch calls do not count.
    - "I already know this" does not count.
    - Only a Skill tool call with skill="research" satisfies this requirement.
    A cycle completed without /research is not a completed cycle.
13. The PRE-WRITE SELF-CHECK must be printed in chat and must show all YES before Write.
    If any field is NO, do not write. Fix it first.
14. ZERO AI-TELLS IN THE PLAN FILE: no em dashes, no en dashes, no Unicode multiplication,
    no bare `---` separators inside authored prose, no emoji outside headers - plain ASCII only.
    Run a final pass before Write.

---

## Update plans/module<N>/INDEX.md

After writing the plan file, update `plans/module<N>/INDEX.md`:

1. Read `plans/module<N>/INDEX.md`
2. Find the entry for this video (search for `## Video <K>`)
3. Change `- **Status**: not_started` to `- **Status**: planned`
4. Mark the first manifest checkbox as done: change `- [ ] Run` to `- [x] Run` for the research step

Use Edit (not Write) to make this targeted change - do not rewrite the whole file.
(The module orchestrator `/run-research-module` owns INDEX.md; this command only flips the one row.)

---

## Handoff

Once the plan file and INDEX.md are updated, end with:

> Plan written to `plans/module<N>/video_<K>.md`. INDEX.md updated: status -> planned.
>
> Next step: run `/build-video <K>` to generate the before/after app, concept notebook, and slides from this plan, 5 cells at a time with approval between batches.

Do not offer to run `/build-video` yourself.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
