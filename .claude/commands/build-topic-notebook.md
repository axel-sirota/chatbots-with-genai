---
description: Build exercise and solution notebooks for a specific topic, 5 cells at a time with approval checkpoints
---

Build notebooks for topic: $ARGUMENTS

## GUARD: Read Course Manifest First

Before doing anything else, check for `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`:

```bash
ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md 2>/dev/null
```

If the file does NOT exist, stop immediately and say:

> `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` not found. Run `/init-course` first to record the course decisions. Every command requires this file before proceeding.

If it exists, read the full file. Use it to inform: the medical-chatbot project woven through Beat 4, the running medical dataset, the OpenAI model id, the API key source, and any clinical-accuracy constraints.

---

**CRITICAL INSTRUCTIONS - READ CAREFULLY BEFORE STARTING**

## What kind of course this is

This is a Dometrain course RECORDED on camera. The instructor reads the notebook aloud while
filling code live in Colab. The notebooks are a recording scaffold, NOT a self-guided student
lab. That means:

- Every teaching code cell ships as a bare `# None` that the instructor fills live on camera.
- There are NO prefilled demos, NO lab tiers, NO stretch labs, NO student safety-net cells.
- The SOLUTION notebook is the instructor's on-camera fill reference (read it to fill correctly
  while recording), and it is cell-for-cell identical to the exercise except the `# None`
  teaching cells are filled in.
- Diagrams are the PRIMARY explanatory device. Diagram-first, every concept.

## Command Arguments

Default (BUILD) mode takes ONE argument: the topic number (e.g., `4`).
Example: `/build-topic-notebook 4`

REWORK mode takes the topic number plus two flags:
`/build-topic-notebook <N> --base-from <existing-notebook.ipynb> --design-doc plans/refactor/<doc>.md`

The environment is always **Google Colab** for this course (the deploy chapters at the very
end use AWS Bedrock). Do not ask.

---

## REWORK MODE (when --base-from and --design-doc are present)

If BOTH `--base-from` and `--design-doc` are passed, you are NOT building from
scratch. You are applying a reviewed design doc to an EXISTING notebook.

### What changes vs default mode

- DO NOT create an empty notebook skeleton.
- DO NOT read `plans/topic_<N>_<slug>.md` (the research plan). Read the
  `--design-doc` file instead - it is a cell-by-cell rework spec under
  `plans/refactor/`.
- The Exercises notebook is the `--base-from` path. The Solutions twin is the
  same relative path under `solutions/` (the design doc names it explicitly).

### Rework procedure

1. Read the `--design-doc` file FULLY. It lists cell-by-cell actions:
   KEEP / EDIT / NEW / DELETE / MERGE, with quoted OLD text and NEW text.
2. Copy the base notebook to the target exercises path if not already there;
   copy the Solutions twin to the target solutions path.
3. Apply the design doc's actions to the COPY, in order:
   - EDIT: match the doc's quoted OLD text exactly, replace with NEW text.
   - NEW: insert the new cell at the position the doc specifies.
   - DELETE / MERGE: per the doc.
   - KEEP: leave the cell untouched.
4. For NEW cells, the 4-beat arc, the `# None` rule, the narration-cue convention,
   the AI-tells rule, and the `<!-- DIAGRAM: -->` placeholder convention below ALL still apply.
5. Apply the doc's "Solutions twin" instructions to the Solutions copy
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

1. **CLAUDE.md** - Teaching philosophy, notebook structure, tone, environment, critical rules
2. **plans/CORE_TECHNOLOGIES_AND_DECISIONS.md** - pinned versions, OpenAI model id, Colab setup, canonical patterns, the medical dataset
3. **plans/DEFINITION_OF_DONE.md** (if present) - the checklist this build must satisfy
4. **initial_docs/outline.pdf** (already in context from research phase, or re-read)
5. **plans/topic_<N>_<slug>.md** - The cell-by-cell plan produced by `/run-research-topic`
6. If topic N > 1: `exercises/topic_<N-1>_*/topic_<N-1>_*.ipynb` - confirm the exact names of the
   chatbot artifact (variables/functions) so Beat 4 continues the SAME project objects

### Step 2: Show Plan Summary Before Building

**IN CHAT, SHOW ME:**
1. Topic title and learning objectives
2. List of concepts (2-4), each with its 4 beats (problem / diagram / isolated demo / chatbot build)
3. Total estimated cell count
4. The chatbot artifact carried in from the prior topic, by exact name, and what Beat 4 adds to it
5. Any continuity bridges from the prior topic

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

**Beat 3 - Lab simple = ISOLATED DEMO (Code, `# None`)**
A small, standalone live-fill example of the concept in ISOLATION - not the project. The teaching
lines are bare `# None`. Preceded by a "what we are about to build" markdown lead-in and an
HTML-comment narration cue. The instructor fills this live on camera.

**Beat 4 - Lab complex = THE CHATBOT (Code, `# None`)**
A live-fill cell, less guided than Beat 3, that ALWAYS advances the medical-knowledge chatbot
project. It MUST reference the chatbot artifact from prior topics by its EXACT variable/function
name (true running-project continuity). Bare `# None` teaching lines, preceded by a markdown
lead-in and HTML-comment narration cue.

### 2. The `# None` rule (live-fill cells)
- Teaching code cells ship as bare `# None` - maximum blank canvas. No `# YOUR CODE`, no numbered
  micro-steps that give away the answer, no function-signature-only stubs, no tiers.
- A short markdown lead-in above each `# None` cell says what we are about to build.
- An HTML-comment narration cue (`<!-- on camera: ... -->`) gives the instructor the line to say
  and the thing to type. Invisible in rendered Colab.

### 3. Setup is ALWAYS fully runnable
- Setup cells (pip install, imports, dataset load, API key via getpass) are fully written and
  runnable in BOTH the exercise and the solution. The instructor runs setup, then jumps straight
  to teaching. ONLY conceptual/teaching code is `# None`.

### 4. Tone - First Person and Friendly
- First person throughout: "I'm going to show you...", "Let's see what happens if..."
- Encouraging and warm. Emojis welcome in markdown headers. No jargon without explaining it.

### 5. Public/Provided Data Only
- Hugging Face `datasets`, public URLs, or the medical dataset named in the manifest.
- Never hardcode API keys - always `getpass.getpass()` for the OpenAI key.

---

## Notebook Structure

### Header (Cells 0-4) - all fully runnable
- **Cell 0 (Markdown)**: Topic title with emoji, learning objectives, which medical-chatbot
  component this topic builds
- **Cell 1 (Markdown)**: "Section 0: Environment Setup (Colab)"
- **Cell 2 (Code)**: `!pip install -q ...` with the stack pinned (Hugging Face transformers +
  datasets, torch, pandas, peft, langgraph, faiss-cpu, openai - whichever this topic needs)
- **Cell 3 (Code)**: All imports + OpenAI client + API key via `getpass`. (Bedrock client only
  in the deploy topics.)
- **Cell 4 (Markdown)**: "What are we building today?" - names the chatbot component, shows a
  before/after teaser

### Per Concept (repeat 2-4 times) - the 4 beats
1. **Markdown**: Beat 1 problem intro (first person) + HTML-comment narration cue. (Optional
   runnable naive code cell next, only if showing the pain live.)
2. **Markdown**: Beat 2 diagram cell - the `<!-- DIAGRAM: ... -->` comment PLUS a link to the
   diagram file:
   ```
   <!-- DIAGRAM: description from plan -->
   [View diagram: diagram title](../../plans/topic_<N>_<slug>/diagrams/<slug>.mmd)
   > Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.
   ```
   Then 1-2 sentences on what the diagram shows.
3. **Markdown**: Beat 3 lead-in ("isolated demo of <concept>") + HTML-comment narration cue.
4. **Code**: Beat 3 isolated-demo cell - bare `# None` teaching lines.
5. **Markdown**: Beat 4 lead-in ("now we add this to our medical chatbot, using <prior artifact
   name>") + HTML-comment narration cue.
6. **Code**: Beat 4 chatbot-build cell - bare `# None` teaching lines that reference the prior
   chatbot artifact by exact name.

**Diagram placeholder rule**: The link path `../../plans/topic_<N>_<slug>/diagrams/<slug>.mmd`
must match exactly the slug recorded in the plan's diagram index. The file does not exist yet -
that is expected. `/build-diagrams` creates it. Do not skip the link or use a different path.

### Closing
- **Markdown**: Key takeaways, what the chatbot can now do, what comes next, optional homework

---

## CRITICAL: 5-Cell Approval Checkpoints - MANDATORY

**YOU MUST NEVER ADD MORE THAN 5 CELLS WITHOUT EXPLICIT USER APPROVAL**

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

---

## Cell Order: ALWAYS Use cell_id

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
new_source = """# Topic 4: Retrieval for the Medical Chatbot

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

## Exercise vs Solution Notebooks (cell-for-cell identical)

The exercise and solution are the SAME notebook structurally: same markdown, same diagrams,
same cell order, same cell count. The ONLY difference is the teaching code cells.

### Exercise Notebook
A Beat 3 / Beat 4 teaching cell looks like this - bare `# None`, with a lead-in markdown cell
above it and a narration cue:

```python
# Beat 4 - add retrieval to our medical chatbot (uses `medical_index` from Topic 3)
# <!-- on camera: explain we are wiring the retriever into the existing chatbot loop -->
# None
```

There are NO student safety-net cells. The instructor fills the cell live; there is no
partial-run fallback.

### Solution Notebook
- Built AFTER the exercise is fully complete and approved.
- Copy: `cp exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb solutions/topic_<N>_<slug>/topic_<N>_<slug>.ipynb`
- Walk through each `# None` teaching cell and replace the `# None` with the complete, RUNNABLE
  implementation. This filled cell is the instructor's on-camera reference - it must be correct
  and runnable so reading it produces working code.
- Keep EVERY other cell identical to the exercise (same markdown, same diagrams, same order,
  same count). Do not add or remove cells in the solution. Cell-for-cell parity is what lets the
  instructor read the solution and fill the exercise correctly while recording.
- Add brief explanation comments in the filled code: what it does, why this approach.
- Same 5-cell approval rhythm as the exercise.

---

## Workflow Summary

1. Read all context files
2. Show plan summary - wait for approval
3. Create directories: `exercises/topic_<N>_<slug>/` and `solutions/topic_<N>_<slug>/`
4. Create empty notebook skeleton with Write tool
5. Build EXERCISE notebook:
   - Add 5 cells
   - Run validation
   - After every 10 cells: invoke /save-state before asking for approval
   - Show user and ask for approval
   - Repeat until complete
6. Build SOLUTION notebook AFTER exercise is fully approved:
   - Copy exercise to solutions/
   - Replace each `# None` with the filled, runnable implementation, 5 cells at a time, with
     approval checkpoints
   - Keep every non-teaching cell identical - never add or remove cells
7. Final validation:
   - Pair check: exercise and solution have identical structure; exercise `# None` teaching
     cells are blank; solution teaching cells are filled and runnable
   - Both notebooks run top-to-bottom without errors (solution fully; exercise setup cells at least)
   - File sizes reasonable (under 500 KB each)

---

## Checklist (complete before marking done)

- [ ] Topic title has emoji, learning objectives clear
- [ ] Colab setup: install cell + imports + OpenAI client + getpass for the API key, all runnable
- [ ] Every concept has all 4 beats: problem, diagram, isolated-demo `# None`, chatbot `# None`
- [ ] Beat 2 diagram placeholder `<!-- DIAGRAM: ... -->` present for EVERY concept
- [ ] Beat 3 is an ISOLATED demo (not the project)
- [ ] Beat 4 advances the medical chatbot AND references the prior chatbot artifact by exact name
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers)
- [ ] Each `# None` cell has a markdown lead-in and an HTML-comment narration cue
- [ ] Setup cells are fully runnable in both notebooks
- [ ] First person tone throughout
- [ ] Solution notebook: every `# None` replaced with filled, runnable code
- [ ] Exercise and solution are cell-for-cell identical (same count, types, markdown, order)
- [ ] Wrap-up cell connects the chatbot to the next topic
- [ ] AI-tells scan passed (no em dashes, no en dashes, no bare `---` separators, no Unicode multiplication)
- [ ] Pair validation passes

---

## Update plans/TOPICS.md on Completion

When BOTH exercise and solution notebooks are fully built and validated:

1. Read `plans/TOPICS.md`
2. Find the entry for this topic
3. Update status: `- **Status**: in_progress` -> `- **Status**: done`
4. Mark the build and solution manifest checkboxes as done (`[ ]` -> `[x]`)

When starting the exercise build (before solution):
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
protocol file before editing.
