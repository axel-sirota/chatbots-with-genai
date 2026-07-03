---
description: Build one MedAssist video - before/after app, concept notebook (unsolved + solved), before slides - 5 cells at a time with approval checkpoints
---

Build artifacts for video: $ARGUMENTS

## GUARD: Read Course Manifest First

Before doing anything else, check for `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`:

```bash
ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md 2>/dev/null
```

If the file does NOT exist, stop immediately and say:

> `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` not found. Run `/init-course` first to record the course decisions. Every command requires this file before proceeding.

If it exists, read the full file. Use it to inform: the MedAssist app project woven through Beat 4, the running medical dataset, the OpenAI model id, the API key source, and any clinical-accuracy constraints.

---

## GUARD: Read the module DoD (THE SPINE) and locate THIS video's section

This video belongs to a module. Resolve the module number `<N>` (from the card / research plan path
`plans/module<N>/video_<K>.md`). Confirm the module DoD exists:

```bash
ls reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md 2>/dev/null   # 6.5 -> module6_5
```

If it does NOT exist, STOP and say:

> No DoD for module <N>. Run `/iterative-app-building <N>` first. The DoD is the spine; the build is
> pinned to it and cannot run without it.

This is a REFUSAL, not a warning. If it exists, read the full DoD and locate THIS video's section.
The build MUST:
- add exactly the files/symbols THIS video's DoD section names (its app delta), no more, no less;
- satisfy every V-row for this video (each "file exists" / "named unit test passes with externals
  mocked" item) - the V-rows are the acceptance criteria for the build;
- reference the inherited symbols (the video's `app_artifact_in`) by EXACT name from the DoD - never
  reimplement a prior video's or prior module's symbol;
- leave `before/app` byte-for-byte equal to the prior video's `after/app`, and make `after/app`
  contain exactly this video's DoD delta on top of it.

The DoD is authoritative over any looser reading of the research plan: if they disagree, follow the
DoD and flag it.

---

## GUARD: the reference app must be BUILT (slice from it, do not invent)

`/build-reference-app <N>` is a HARD PREREQUISITE. This video's `before/app` and `after/app` are
CHECKPOINTS sliced from the built `reference_app/module<N>/` app (the app after videos 1..K-1 and
1..K) - they are NOT invented from the research plan. Confirm the reference app is built and green:

```bash
ls reference_app/module<N>/medassist/ 2>/dev/null    # real modules, not just __init__.py
reference_app/module<N>/.venv/bin/python3 -m pytest reference_app/module<N>/tests/unit -q  # passes
```

If the reference app is NOT built, STOP and say:

> Module <N> reference app is not built. Run `/build-reference-app <N>` first (after
> `/iterative-app-building <N>` writes the DoD). This video's app is sliced FROM the built reference
> app; it cannot be built without it.

This is a REFUSAL, not a warning. Build the `before/app` and `after/app` by CARVING the reference
app's state at this video's checkpoint (copy the relevant package state), not by retyping from the
plan. The built reference app is the single source of truth for the app code.

CARVE, do not rebuild: prefer copying the reference app's package state for this checkpoint (cp -R /
git-extract of `reference_app/module<N>` at the video-K reference commit) over re-deriving the code.
Rebuilding is what drifts; carving makes the deterministic checkpoint-equality gate (below) pass by
construction.

## ACCEPTANCE: TWO GATES, deterministic FIRST

A video is DONE only when BOTH gates pass, in order:

- GATE 1 - DETERMINISTIC (`slice_gate.py`, the hard quality gate): checkpoint-equality (after/app[K]
  == the reference-app snapshot at this video; the LAST video's after/app == the whole reference app),
  delta-scope by AST (changed files + added defs/classes == the DoD video-K declared set: no leakage,
  no omission), continuity (before/app[K] == after/app[K-1] byte-for-byte), tests green. Run:
  `~/.venv/ai-global/bin/python3 .claude/skills/workflow-execute/scripts/slice_gate.py <repo> <N> <K>
  <prevK> --course-dir <root> --declared-files "<DoD files>" --declared-symbols "<DoD symbols>"`.
  A non-empty `problems` array FAILS the video - repair, do NOT run Gate 2.
- GATE 2 - CODEX adversarial (only if Gate 1 passed): teaching narrative, 4-beat arc, bare `# None`
  discipline, slides, AI-tells. Codex NEVER judges equality/scope ("nothing else" / "must equal" are
  NEGATION constraints - LLMs are blind to them; Gate 1 owns them deterministically).

---

**CRITICAL INSTRUCTIONS - READ CAREFULLY BEFORE STARTING**

## What kind of course this is

This is a Dometrain course RECORDED on camera. The instructor reads the notebook aloud while
filling code live in Colab. The notebooks are a recording scaffold, NOT a self-guided student
lab. That means:

- Every teaching code cell ships as a bare `# None` that the instructor fills live on camera.
- There are NO prefilled demos, NO lab tiers, NO stretch labs, NO student safety-net cells.
- The AFTER notebook is the instructor's on-camera fill reference (read it to fill correctly
  while recording), and it is cell-for-cell identical to the BEFORE notebook except the `# None`
  teaching cells are filled in.
- Diagrams are the PRIMARY explanatory device. Diagram-first, every concept.

## Command Arguments

Default (BUILD) mode takes ONE argument: the video number (e.g., `2`).
Example: `/build-video 2`

REWORK mode takes the video number plus two flags:
`/build-video <K> --base-from <existing-notebook.ipynb> --design-doc plans/refactor/<doc>.md`

The environment is always **Google Colab** for the notebooks in this course (the deploy chapters
and per-module epilogues use AWS Bedrock). Do not ask.

## Sub-folders: build ONLY the ones that exist for this video

Every video owns two sides, `before/` and `after/`, but a video uses only a subset of
`{app, notebooks, slides}`. The video's task card / research plan names the `sub_folders` that
exist for this video. You build ONLY those sub-folders and you NEVER invent a sub-folder a video
does not declare.

- `sub_folders: [slides]`            - a slide-only opening demo. Build `before/slides/` only.
- `sub_folders: [app]`               - a pure Gradio-wiring video. Build `before/app/` + `after/app/`,
  no notebooks, no slides.
- `sub_folders: [app, notebooks, slides]` - a full concept video. Build all three on the sides
  that apply (slides are BEFORE-only; app and notebooks have before and after).

There is no `after/slides/` ever - slides are presented, not filled in, so they have no after copy.

---

## REWORK MODE (when --base-from and --design-doc are present)

If BOTH `--base-from` and `--design-doc` are passed, you are NOT building from
scratch. You are applying a reviewed design doc to an EXISTING notebook.

### What changes vs default mode

- DO NOT create an empty notebook skeleton.
- DO NOT read `plans/module<N>/video_<K>.md` (the research plan). Read the
  `--design-doc` file instead - it is a cell-by-cell rework spec under
  `plans/refactor/`.
- The BEFORE notebook is the `--base-from` path (under `before/notebooks/`). The AFTER twin is the
  matching path under `after/notebooks/` (the design doc names it explicitly).

### Rework procedure

1. Read the `--design-doc` file FULLY. It lists cell-by-cell actions:
   KEEP / EDIT / NEW / DELETE / MERGE, with quoted OLD text and NEW text.
2. Copy the base notebook to the target `before/notebooks/` path if not already there;
   copy the AFTER twin to the target `after/notebooks/` path.
3. Apply the design doc's actions to the COPY, in order:
   - EDIT: match the doc's quoted OLD text exactly, replace with NEW text.
   - NEW: insert the new cell at the position the doc specifies.
   - DELETE / MERGE: per the doc.
   - KEEP: leave the cell untouched.
4. For NEW cells, the 4-beat arc, the `# None` rule, the narration-cue convention,
   the AI-tells rule, and the `<!-- DIAGRAM: -->` placeholder convention below ALL still apply.
5. Apply the doc's AFTER-notebook instructions to the `after/notebooks/` copy
   (the matching teaching cell filled in and runnable).

### What is UNCHANGED in rework mode

- The 5-edits-per-batch approval checkpoints (count an EDIT/NEW/DELETE as one).
- Validation between batches.
- `/save-state` at every 10-cell boundary.
- The cell_id verification snippet before EVERY NotebookEdit.
- The AI-tells scan and final pair validation.

Then skip to "Notebook Structure" only for the rules that govern NEW cells;
ignore the empty-skeleton / from-scratch build steps.

---

## Pre-Work: MANDATORY Reading

### Step 1: Read All Context Files (DO THIS FIRST)

**YOU MUST READ THESE FILES BEFORE DOING ANYTHING:**

1. **CLAUDE.md** - Teaching philosophy, artifact model, notebook structure, tone, environment, critical rules
2. **plans/CORE_TECHNOLOGIES_AND_DECISIONS.md** - pinned versions, OpenAI model id, Colab setup, canonical patterns, the medical dataset
3. **reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md** (THE SPINE, MANDATORY) - the
   by-video Definition of Done. Locate THIS video's section: its app delta and V-rows are the
   acceptance criteria this build must satisfy exactly. (6.5 -> dir `reference_app/module6_5/`.)
4. **initial_docs/outline.pdf** (already in context from research phase, or re-read)
5. **plans/module<N>/video_<K>.md** - The per-video build plan produced by `/run-research-video`
6. If video K > 1: read the prior video's `after/notebooks/` AND `after/app/`:
   - `module_<N>/video_<K-1>/after/notebooks/*.ipynb` - confirm the exact names of the
     MedAssist artifact (variables/functions) so Beat 4 continues the SAME project objects
   - `module_<N>/video_<K-1>/after/app/` - this IS the byte-for-byte source for THIS video's
     `before/app/`, and it tells you the exact app artifact names carried IN (`app_artifact_in`)
7. **docs/11-BUILD-LESSONS-LEARNED.md** - build-phase gotchas: run `ast.parse()` on every notebook
   code cell after any NotebookEdit pass (not just `nbformat.validate()` - it misses double-escaped
   `source` corruption), treat card `app_artifact_in`/`app_artifact_out` names as interface promises
   only (verify behavior against the real diff), and how to handle a DoD-vs-research-plan scope
   conflict if one comes up.

### Step 2: Show Plan Summary Before Building

**IN CHAT, SHOW ME:**
1. Video title and learning objectives
2. The `sub_folders` this video builds (which of app / notebooks / slides exist)
3. List of concepts (2-4), each with its 4 beats (problem / diagram / isolated demo / app build)
4. Total estimated cell count (for the notebook, if this video has one)
5. The app artifact carried IN from the prior video, by exact name (`app_artifact_in`), and the
   app artifact this video produces OUT (`app_artifact_out`)
6. Any continuity bridges from the prior video

**DO NOT PROCEED until I approve this summary.**

---

## Core Teaching Principles

### 1. The 4-Beat Arc for Every Concept
Every concept in the notebook follows exactly this sequence:

**Beat 1 - Problem (Markdown, optional naive code)**
A markdown problem statement in first person ("here is what breaks without this") plus an
HTML-comment narration cue for the instructor. A naive/broken runnable code cell is OPTIONAL -
include one only when the pain is worth showing live on camera. If included, it is fully
runnable (not a `# None`) and produces the bad/broken output that motivates the concept.

**Beat 2 - Diagram (Markdown) - THE PRIMARY TEACHING DEVICE**
This is where the concept is actually taught, visually. Insert this exact comment so
`/build-diagrams` can find and fill it later:
```
<!-- DIAGRAM: describe what this diagram should show -->
```
Followed by 1-2 sentences explaining what the diagram illustrates. Every concept gets a diagram.

**Beat 3 - Isolated demo (Code, `# None`)**
A small, standalone live-fill example of the concept in ISOLATION - not the app. The teaching
lines are bare `# None`. Preceded by a "what we are about to build" markdown lead-in and an
HTML-comment narration cue. The instructor fills this live on camera.

**Beat 4 - Project build = THE MedAssist APP (Code, `# None`)**
A live-fill cell, less guided than Beat 3, that ALWAYS advances the MedAssist app project. It
MUST reference the app artifact from the prior video by its EXACT variable/function name (true
running-project continuity - the `app_artifact_in` name). Bare `# None` teaching lines, preceded
by a markdown lead-in and HTML-comment narration cue.

### 2. The `# None` rule (live-fill cells)
- Teaching code cells ship as bare `# None` - maximum blank canvas. No `# YOUR CODE`, no numbered
  micro-steps that give away the answer, no function-signature-only stubs, no tiers.
- A short markdown lead-in above each `# None` cell says what we are about to build.
- An HTML-comment narration cue (`<!-- on camera: ... -->`) gives the instructor the line to say
  and the thing to type. Invisible in rendered Colab.

### 3. Setup is ALWAYS fully runnable
- Setup cells (pip install, imports, dataset load, API key via getpass) are fully written and
  runnable in BOTH the before and the after notebook. The instructor runs setup, then jumps
  straight to teaching. ONLY conceptual/teaching code is `# None`.

### 4. Tone - First Person and Friendly
- First person throughout: "I'm going to show you...", "Let's see what happens if..."
- Encouraging and warm. Emojis welcome in markdown headers. No jargon without explaining it.

### 5. Public/Provided Data Only
- Hugging Face `datasets`, public URLs, or the medical dataset named in the manifest. Datasets and
  corpora live ONCE at repo-root `assets/` and are referenced, not copied into the app.
- Never hardcode API keys - always `getpass.getpass()` for the OpenAI key.

---

## Notebook Structure

(Applies only when this video declares `notebooks` in its `sub_folders`.)

### Header (Cells 0-4) - all fully runnable
- **Cell 0 (Markdown)**: Video title with emoji, learning objectives, which MedAssist
  component this video builds
- **Cell 1 (Markdown)**: "Section 0: Environment Setup (Colab)"
- **Cell 2 (Code)**: `!pip install -q ...` with the stack pinned (Hugging Face transformers +
  datasets, torch, pandas, peft, langgraph, faiss-cpu, openai - whichever this video needs)
- **Cell 3 (Code)**: All imports + OpenAI client + API key via `getpass`. (Bedrock client only
  in the deploy videos / epilogues.)
- **Cell 4 (Markdown)**: "What are we building today?" - names the MedAssist component, shows a
  before/after teaser

### Per Concept (repeat 2-4 times) - the 4 beats
1. **Markdown**: Beat 1 problem intro (first person) + HTML-comment narration cue. (Optional
   runnable naive code cell next, only if showing the pain live.)
2. **Markdown**: Beat 2 diagram cell - the `<!-- DIAGRAM: ... -->` comment PLUS a link to the
   diagram file:
   ```
   <!-- DIAGRAM: description from plan -->
   [View diagram: diagram title](../../../../plans/module<N>/video_<K>/diagrams/<slug>.mmd)
   > Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.
   ```
   Then 1-2 sentences on what the diagram shows.
3. **Markdown**: Beat 3 lead-in ("isolated demo of <concept>") + HTML-comment narration cue.
4. **Code**: Beat 3 isolated-demo cell - bare `# None` teaching lines.
5. **Markdown**: Beat 4 lead-in ("now we add this to MedAssist, using <prior app artifact
   name>") + HTML-comment narration cue.
6. **Code**: Beat 4 app-build cell - bare `# None` teaching lines that reference the prior
   app artifact by exact name (`app_artifact_in`).

**Diagram placeholder rule**: The diagram lives at
`plans/module<N>/video_<K>/diagrams/<slug>.mmd`. The link is written RELATIVE to the notebook in
`module_<N>/video_<K>/before/notebooks/`, which is four levels deep from the repo root, so the
relative link is `../../../../plans/module<N>/video_<K>/diagrams/<slug>.mmd`. The `<slug>` must
match exactly the slug recorded in the plan's diagram index. The file does not exist yet - that is
expected. `/build-diagrams` creates it. Do not skip the link or use a different path.

### Closing
- **Markdown**: Key takeaways, what MedAssist can now do, what comes next, optional homework

---

## App build (before/app and after/app)

(Applies only when this video declares `app` in its `sub_folders`.)

The app is REAL code, built with the **normal Write/Edit tools** - it is not a notebook. The
5-cell / cell_id / NotebookEdit protocol below applies to **NOTEBOOKS ONLY**. App files (`.py`,
config, Gradio entrypoint, etc.) are authored and edited with normal Write/Edit. Do not run the
cell-id snippet on app files; do not NotebookEdit app files.

### before/app = a FULL runnable copy of the prior state
- `module_<N>/video_<K>/before/app/` is a FULL, self-contained, runnable copy of MedAssist UP TO
  (not including) this video's work.
- It MUST equal the prior video's `after/app/` BYTE-FOR-BYTE. For video K > 1, produce it by
  copying the prior after/app wholesale:
  `cp -R module_<N>/video_<K-1>/after/app/. module_<N>/video_<K>/before/app/`
  (For the first video of the module that has an app, before/app starts from the module's agreed
  baseline; `app_artifact_in` is `[]`.)
- Do NOT hand-retype it; copy it. The byte-for-byte equality is a validation gate.
- EXCEPTION (the one copy exception): datasets/corpora are NOT copied - they live once at repo-root
  `assets/` and the app references them. Code is always copied; data is shared.

### after/app = the advanced state this video produces
- `module_<N>/video_<K>/after/app/` is a FULL, self-contained, runnable copy of MedAssist AFTER
  this video's work (the "solution" state of the app at the end of the video).
- Produce it by copying before/app, then applying THIS video's app delta with Write/Edit so the
  app now contains the new artifact(s) named in `app_artifact_out`.
- after/app must import and smoke-run. The new `app_artifact_out` names must exist in it by the
  exact names the plan declares (Beat 4 of the next video will reference them as its
  `app_artifact_in`).

### Continuity (the chain the master also checks)
- before/app (video K) == after/app (video K-1), byte-for-byte.
- `app_artifact_in` (video K) == `app_artifact_out` (video K-1).
Keep these true; they are the cross-video invariants the validator enforces.

---

## Slides build (before/slides)

(Applies only when this video declares `slides` in its `sub_folders` - i.e. a theoretical/concept
video, or a slide-only opening demo.)

- **DELEGATE to `/build-slides <N> <K>`.** Do NOT hand-author the deck HTML. The `/build-slides`
  skill builds the Dometrain-themed, offline Reveal.js concept deck (vendored Reveal, embedded
  diagram PNGs, the five brand layouts) into `before/slides/`. This fires automatically for any
  video that declares `slides`.
- Build `before/slides/` only - slides are BEFORE-only; there is NEVER an `after/slides/`.
- Slides are teaching material the instructor presents, not something the learner fills in - so
  there are no `# None` placeholders in slides.
- Diagrams in slides are pre-rendered to PNG by the skill (via mmdc); they are NOT live mermaid
  (live mermaid clips node labels). Diagram `.mmd` sources follow the repo convention at
  `plans/module<N>/video_<K>/diagrams/<slug>.mmd` (built by `/build-diagrams`).
- Same AI-tells rule applies to all slide text: plain ASCII, no em/en dashes, no bare `---`
  separators, no Unicode multiplication sign. Emojis in headers are fine.
- See `.claude/skills/build-slides/skill.md` for the outline JSON shape and the build/verify steps.

---

## CRITICAL: 5-Cell Approval Checkpoints - MANDATORY (NOTEBOOKS ONLY)

**YOU MUST NEVER ADD MORE THAN 5 NOTEBOOK CELLS WITHOUT EXPLICIT USER APPROVAL**

This applies to building notebooks. App files and slides use normal Write/Edit and are not
governed by the 5-cell rhythm (but they still get a review pause when you finish each side).

### Process (DO NOT DEVIATE):

1. Add exactly 5 cells (or fewer for the final batch)
2. STOP IMMEDIATELY
3. Run validation (see `/validate-notebooks` for the checks; the markdown checks are
   authoritative until the validator script is ported into this repo)
4. **UNCONDITIONAL /save-state rule**: whenever the notebook cell count crosses a multiple of 10
   (reaches 10, 20, 30, ...), invoke the `/save-state` skill immediately. This fires regardless
   of whether the user said "go until the end", "continue", or anything else. It is NOT optional
   and is NOT skipped in continuous mode. Context compaction can happen at any time; save-state
   ensures a new session can resume from exactly where the build was interrupted.
5. Ask user: "I have added cells X-Y. How does it look? Should I continue?"
   If the user previously gave blanket "go until end" approval, skip this question and continue -
   but step 4 still fires unconditionally at every 10-cell boundary.
6. After approval (or under blanket approval): add ONLY the next 5 cells, then return to step 1.

### Forbidden:
- Adding 6+ cells in a single batch without approval (blanket "go" covers subsequent batches)
- Skipping validation between batches
- Skipping /save-state at 10-cell boundaries for any reason, including "go until end" mode

### Notebook Write Pattern - ALWAYS one cell at a time (MANDATORY, never relaxed)

Build the notebook CELL BY CELL: exactly ONE cell per NotebookEdit call. NEVER write multiple cells
in one tool call, NEVER write the whole notebook at once - not for any cell, not even short ones.
- One cell per NotebookEdit, always. This prevents JSON truncation and keeps ordering verifiable.
- Before EVERY NotebookEdit, run the cell-id ordering check below to confirm the insertion position.
- This cell-by-cell + cell-id discipline is NOT relaxed by anything: not by blanket "go until end"
  approval, and NOT by autonomous swarm / blanket-go mode in `/workflow-execute`. Swarm mode skips
  ONLY the human 5-cell approval pause - it still adds cells one at a time and verifies the cell-id
  ordering before every single NotebookEdit. There is no fast path that batches cells.
- This protocol governs NOTEBOOKS ONLY. App code and slides are authored with normal Write/Edit.

---

## Cell Order: ALWAYS Use cell_id (NOTEBOOKS ONLY)

**After the first cell, ALWAYS pass `cell_id` to NotebookEdit.**

### MANDATORY: Verify Cell ID Before ANY NotebookEdit call

Before EVERY NotebookEdit (replace, insert, OR delete), run this python snippet to confirm
the cell_id is at the expected position. This prevents editing the wrong cell or deleting
unintended content:

```bash
.venv/bin/python3 -c "
import json
with open('PATH_TO_NOTEBOOK') as f:
    nb = json.load(f)
for i, c in enumerate(nb['cells']):
    print(i, c.get('id','?'), c['cell_type'], repr(''.join(c['source'])[:60]))
"
```

Check the output, confirm the target cell_id is where you expect it, THEN make the edit.
Never skip this step - it is the only way to be certain you are not deleting or overwriting
the wrong cell.

Workflow:
1. Create empty notebook with Write tool (minimal JSON skeleton)
2. Add Cell 0 with `edit_mode="insert"` - no `cell_id` needed
3. Before adding Cell 1: run python snippet to confirm Cell 0's id
4. Add Cell 1 with `cell_id="<id-of-cell-0>"` - insert after Cell 0
5. Before each subsequent cell: run python snippet to verify position
6. Continue chaining `cell_id` for every subsequent cell

**Never assume cells append to the end automatically. Always chain cell_id.**

### Empty Notebook JSON Skeleton:
```json
{
 "nbformat": 4,
 "nbformat_minor": 5,
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.11.0"
  }
 },
 "cells": []
}
```

---

## Markdown Rendering

Markdown cells use raw strings - no escaping needed:
```python
new_source = """# Video 2: Semantic search for MedAssist

## Learning Objectives

By the end of this section you will:
- Embed medical documents with the stack we use
- Retrieve grounded context for a patient question

```python
# Example inline code block
response = client.chat.completions.create(...)
```
"""
```

Never escape markdown characters. Never double-backslash headers.

---

## BEFORE vs AFTER Notebooks (cell-for-cell identical)

The before and after notebooks are the SAME notebook structurally: same markdown, same diagrams,
same cell order, same cell count. The ONLY difference is the teaching code cells.

### BEFORE Notebook (`before/notebooks/`)
A Beat 3 / Beat 4 teaching cell looks like this - bare `# None`, with a lead-in markdown cell
above it and a narration cue:

```python
# Beat 4 - add retrieval to MedAssist (uses `medical_index` from video 1)
# <!-- on camera: explain we are wiring the retriever into the existing MedAssist app loop -->
# None
```

There are NO student safety-net cells. The instructor fills the cell live; there is no
partial-run fallback.

### AFTER Notebook (`after/notebooks/`)
- Built AFTER the before notebook is fully complete and approved.
- Copy: `cp module_<N>/video_<K>/before/notebooks/<name>.ipynb module_<N>/video_<K>/after/notebooks/<name>.ipynb`
- Walk through each `# None` teaching cell and replace the `# None` with the complete, RUNNABLE
  implementation. This filled cell is the instructor's on-camera reference - it must be correct
  and runnable so reading it produces working code.
- Keep EVERY other cell identical to the before notebook (same markdown, same diagrams, same order,
  same count). Do not add or remove cells in the after notebook. Cell-for-cell parity is what lets
  the instructor read the after notebook and fill the before notebook correctly while recording.
- Add brief explanation comments in the filled code: what it does, why this approach.
- Same 5-cell approval rhythm as the before notebook.

---

## Workflow Summary

1. Read all context files (incl. prior video after/notebooks + after/app for artifact names)
2. Show plan summary (incl. `sub_folders` and `app_artifact_in`/`app_artifact_out`) - wait for approval
3. Create only the sub-folders this video declares, e.g.:
   `module_<N>/video_<K>/before/{app,notebooks,slides}` and `module_<N>/video_<K>/after/{app,notebooks}`
   (omit any sub-folder not in `sub_folders`; never an `after/slides/`)
4. If this video has `app`:
   - Produce `before/app/` = prior `after/app/` BYTE-FOR-BYTE (copy with `cp -R`, never retype)
   - Produce `after/app/` by copying before/app then applying this video's app delta with
     normal Write/Edit so it contains the `app_artifact_out` names; import + smoke-run it
5. If this video has `notebooks`:
   - Create empty notebook skeleton with Write tool
   - Build the BEFORE notebook: add 5 cells, run validation, /save-state at every 10-cell boundary,
     show user and ask for approval, repeat until complete
   - Build the AFTER notebook AFTER the before notebook is fully approved: copy before -> after,
     replace each `# None` with the filled, runnable implementation 5 cells at a time with approval
     checkpoints, keeping every non-teaching cell identical (never add or remove cells)
6. If this video has `slides`:
   - Build `before/slides/` HTML deck with normal Write/Edit (BEFORE-only; no after/slides)
7. Final validation:
   - App check: `before/app` == prior `after/app` byte-for-byte; after/app imports + smoke-runs;
     `app_artifact_out` names present
   - Notebook pair check: before and after have identical structure; before `# None` teaching cells
     are blank; after teaching cells are filled and runnable
   - Both notebooks run top-to-bottom without errors (after fully; before setup cells at least)
   - File sizes reasonable (notebooks under 500 KB each)

---

## Checklist (complete before marking done)

- [ ] DoD SPINE: every V-row in THIS video's section of
      `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md` is satisfied (each file/symbol
      added; each named unit test passes with externals mocked); the app delta matches the DoD
      exactly - no extra files, no missing files
- [ ] DoD SPINE: inherited symbols (`app_artifact_in`) referenced by EXACT name from the DoD, not
      reimplemented
- [ ] Built ONLY the `sub_folders` this video declares; invented no new sub-folder; no after/slides
- [ ] (app) before/app == prior after/app byte-for-byte; after/app imports + smoke-runs
- [ ] (app) `app_artifact_out` names exist in after/app by exact name; `app_artifact_in` consumed
- [ ] (app) datasets/corpora referenced from repo-root assets/, NOT copied into the app
- [ ] Video title has emoji, learning objectives clear
- [ ] Colab setup: install cell + imports + OpenAI client + getpass for the API key, all runnable
- [ ] Every concept has all 4 beats: problem, diagram, isolated-demo `# None`, app-build `# None`
- [ ] Beat 2 diagram placeholder `<!-- DIAGRAM: ... -->` present for EVERY concept
- [ ] Beat 3 is an ISOLATED demo (not the app)
- [ ] Beat 4 advances MedAssist AND references the prior app artifact by exact name (`app_artifact_in`)
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers)
- [ ] Each `# None` cell has a markdown lead-in and an HTML-comment narration cue
- [ ] Setup cells are fully runnable in both notebooks
- [ ] First person tone throughout
- [ ] AFTER notebook: every `# None` replaced with filled, runnable code
- [ ] BEFORE and AFTER notebooks are cell-for-cell identical (same count, types, markdown, order)
- [ ] Wrap-up cell connects MedAssist to the next video
- [ ] (slides) before/slides HTML deck built; no `# None` in slides
- [ ] AI-tells scan passed (no em dashes, no en dashes, no bare `---` separators, no Unicode multiplication)
- [ ] Pair validation passes

---

## Update plans/module<N>/INDEX.md on Completion

The module INDEX is owned/updated by the module orchestrators (`/run-research-module`,
`/build-module`). When you build a single video standalone:

When BOTH before and after artifacts (for every sub-folder this video declares) are fully built
and validated:

1. Read `plans/module<N>/INDEX.md`
2. Find the entry for this video
3. Update status: `- **Status**: in_progress` -> `- **Status**: done`
4. Mark the build manifest checkboxes as done (`[ ]` -> `[x]`)

When starting the build (before completion):
- Set status to `in_progress`

Use Edit (not Write) - do not rewrite the whole file, only the targeted lines.

---

## Notebook Edit Protocol (MANDATORY)

This skill edits Jupyter notebook cells. Before any cell edit, insert, or
delete, you MUST follow the canonical procedure in
`~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`. In short:

- Normalize cell ids first (`nbformat.normalize`) so every cell has an id.
- Pick the mechanism by size: `NotebookEdit` only if the notebook fits the
  Read limit (~25k tokens); otherwise a targeted, audited in-place JSON edit.
- Locate every cell by id AND by asserting its current content.
- Control insert position explicitly - never trust append/insert order.
- After every edit: read back from disk and assert the cell content.
- Run the structural gate (`nbformat.validate`) and the static code gate
  (`ast.parse` + `pyflakes` on all code cells concatenated in order). Note: a bare `# None`
  teaching cell is valid Python (just a comment) and will pass `ast.parse`.

Blind bulk scripts that rewrite cells by index are forbidden. Read the full
protocol file before editing. This protocol governs NOTEBOOKS ONLY; app code and slides use
normal Write/Edit.

---

## Validator note (SCRIPT PORT PENDING)

Any reference to `validate_notebooks.py` is topic-pathed from the previous course model and has
NOT been ported to the module/video before/after layout. SCRIPT PORT PENDING. Until it is ported,
the markdown checks in `/validate-notebooks` are authoritative for gating a build.
