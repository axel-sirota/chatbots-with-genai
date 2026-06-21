---
description: Build exercise and solution notebooks for a specific week
---

Build notebooks for week: $ARGUMENTS

**CRITICAL INSTRUCTIONS - READ CAREFULLY BEFORE STARTING**

This is the WEEK-scoped variant of `/build-topic-notebook`. It follows the SAME recorded-course
methodology - see `/build-topic-notebook` for the canonical description. The only difference is
scope: a "week" groups several concepts. Everything else (4-beat arc, bare `# None` live-fill
cells, diagram-first, exercise/solution cell-for-cell identical, the medical-chatbot project,
Colab + OpenAI stack) is identical.

## What kind of course this is

Recorded on camera. The instructor reads the notebook and fills code live in Colab. Notebooks are
a recording scaffold, NOT a self-guided student lab:

- Every teaching code cell ships as a bare `# None` the instructor fills live.
- NO prefilled demos, NO lab tiers, NO stretch labs, NO student safety-net cells.
- The solution notebook is the instructor's filled on-camera reference, cell-for-cell identical
  to the exercise.
- Diagrams are the primary explanatory device. Diagram-first, every concept.

## Command Arguments

This command takes ONE argument: the **week number** (e.g., `2`).
Example: `/build-week-notebook 2`

The environment is always **Google Colab** (deploy chapters at the end use AWS Bedrock). Do not ask.

---

## Pre-Work: MANDATORY Reading & Planning

### Step 1: Read All Context Files (DO THIS FIRST)

1. **CLAUDE.md** - teaching philosophy, notebook structure, tone
2. **plans/CORE_TECHNOLOGIES_AND_DECISIONS.md** - pinned versions, OpenAI model id, Colab setup, the medical dataset
3. **initial_docs/outline** - week content, concepts, objectives
4. The prior week's exercise + solution notebooks - confirm the exact names of the chatbot
   artifact (variables/functions/indexes) so this week's Beat 4 cells continue the SAME project

### Step 2: Extract Week Information from Outline

For the requested week, extract:
- Week title and theme
- What the chatbot already does coming in (prerequisites)
- The concepts this week teaches
- The chatbot capability this week adds (the main outcome)
- Optional async deep-dives

### Step 3: Plan the Notebook Structure

**IN CHAT, SHOW ME YOUR PLAN:**
1. Week title and learning objectives
2. The chatbot capability this week builds (and the prior artifact it extends, by exact name)
3. The list of concepts, each with its 4 beats (problem / diagram / isolated-demo `# None` / chatbot `# None`)
4. Estimated cell count
5. Continuity bridge from the prior week

**DO NOT PROCEED until I approve this plan.**

---

## Core Teaching Principles

### 1. The 4-Beat Arc for Every Concept
- **Beat 1 - Problem**: markdown problem statement (first person) + HTML-comment narration cue.
  Optional runnable naive code cell, only if the pain is worth showing live.
- **Beat 2 - Diagram (primary teaching device)**: `<!-- DIAGRAM: ... -->` placeholder + 1-2
  sentences. Every concept gets a diagram.
- **Beat 3 - Lab simple = isolated demo**: a small standalone `# None` live-fill example of the
  concept in isolation. NOT the project.
- **Beat 4 - Lab complex = the chatbot**: a `# None` live-fill cell, less guided, that ALWAYS
  advances the medical-knowledge chatbot and references the prior chatbot artifact by exact name.

### 2. The `# None` rule
- Teaching code cells ship as bare `# None`. No `# YOUR CODE`, no leaked steps, no tiers, no stubs.
- Each `# None` cell has a markdown lead-in ("what we are about to build") and an HTML-comment
  narration cue (`<!-- on camera: ... -->`).

### 3. Setup is always fully runnable
- Install, imports, OpenAI client + getpass, dataset load are complete and runnable in BOTH
  notebooks. Only conceptual/teaching code is `# None`.

### 4. Tone: friendly, first person, professional. No external-company branding.

### 5. Public/provided data only
- Hugging Face `datasets`, public URLs, or the medical dataset named in the manifest.

---

## Notebook Structure Template

### Header Section (all runnable)
1. **Cell 0 (Markdown)**: Week title, learning objectives, which chatbot capability this builds
2. **Cell 1 (Markdown)**: "Section 0: Environment Setup (Colab)"
3. **Cell 2 (Code)**: `!pip install -q ...` for this week's stack (transformers, datasets, torch,
   pandas, peft, langgraph, faiss-cpu, openai - whichever apply)
4. **Cell 3 (Code)**: Imports + OpenAI client + API key via `getpass` + (if GPU work) device setup
5. **Cell 4 (Markdown)**: "What are we building this week?" - names the chatbot capability

### For Each Concept (2-4 per week) - the 4 beats
1. **Markdown**: Beat 1 problem + narration cue (optional runnable naive code next)
2. **Markdown**: Beat 2 diagram cell with `<!-- DIAGRAM: ... -->` and the `[View diagram](../../plans/week_<N>_<slug>/diagrams/<slug>.mmd)` link
3. **Markdown**: Beat 3 lead-in + narration cue
4. **Code**: Beat 3 isolated-demo `# None`
5. **Markdown**: Beat 4 lead-in (names the prior chatbot artifact) + narration cue
6. **Code**: Beat 4 chatbot-build `# None`

### Closing Section
1. **Markdown**: Key takeaways, what the chatbot can now do, next week, optional homework

---

## CRITICAL: Incremental Building - MANDATORY APPROVAL CHECKPOINTS

**YOU MUST NEVER ADD MORE THAN 5 CELLS WITHOUT EXPLICIT USER APPROVAL**

1. Add maximum 5 cells
2. STOP IMMEDIATELY
3. Run validation (see `/validate-notebooks`; markdown checks authoritative until the script is ported)
4. **UNCONDITIONAL /save-state at every 10-cell boundary** (fires even under "go until end")
5. Ask: "I've added cells X-Y. How does it look? Should I continue?"
6. After approval (or blanket "go"): add ONLY the next 5 cells, then return to step 1

Forbidden: 6+ cells without approval; skipping validation; skipping /save-state at 10-cell boundaries.

---

## Markdown Rendering

Markdown cells use raw strings - no escaping. Headers, bold, italic, and fenced code blocks work
directly. Never double-backslash headers.

---

## Exercise vs Solution Notebooks (cell-for-cell identical)

### Exercise Notebook
A Beat 3 / Beat 4 teaching cell is a bare `# None` with a markdown lead-in and a narration cue:

```python
# Beat 4 - add this week's capability to our medical chatbot (uses `chatbot` and `medical_index` from prior weeks)
# <!-- on camera: explain how this extends the existing chatbot -->
# None
```

There are NO student safety-net cells.

### Solution Notebook
- Built AFTER the exercise is fully complete and approved.
- `cp exercises/week_<N>_<slug>/week_<N>_<slug>.ipynb solutions/week_<N>_<slug>/week_<N>_<slug>.ipynb`
- Replace each `# None` with the complete, RUNNABLE implementation (the instructor's on-camera
  reference). Add brief explanation comments.
- Keep EVERY other cell identical - same count, types, markdown, diagrams, order. Do not add or
  remove cells. Cell-for-cell parity is what lets the instructor read the solution and fill the
  exercise correctly while recording.
- Same 5-cell approval rhythm.

---

## Pedagogical Flow

All Beat 4 cells across the week build toward the week's main chatbot outcome. Each concept's
Beat 4 extends the chatbot artifact from the prior concept/week by exact name, so the project
grows cumulatively.

---

## Workflow Summary

1. Read all context files
2. Extract week info and show me
3. Plan the structure and get approval
4. Create directories: `exercises/week_<N>_<slug>/` and `solutions/week_<N>_<slug>/`
5. Build EXERCISE notebook incrementally (5 cells, validate, /save-state at 10-cell boundaries, approval)
6. Build SOLUTION notebook AFTER exercise is approved (copy + fill each `# None`, keep cells identical)
7. Final verification: pair check (identical structure; exercise `# None` blank; solution filled
   and runnable); both run top-to-bottom (solution fully); markdown renders; file size reasonable

---

## Checklist (before marking done)

- [ ] Week title and learning objectives clear
- [ ] Colab setup: install + imports + OpenAI client + getpass, all runnable
- [ ] Every concept has all 4 beats: problem, diagram, isolated-demo `# None`, chatbot `# None`
- [ ] Every concept has a `<!-- DIAGRAM: ... -->` placeholder
- [ ] Beat 3 is an isolated demo; Beat 4 advances the chatbot
- [ ] Beat 4 references the prior chatbot artifact by exact name
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers)
- [ ] Each `# None` cell has a markdown lead-in and an HTML-comment narration cue
- [ ] Setup cells fully runnable in both notebooks
- [ ] Solution: every `# None` replaced with filled, runnable code
- [ ] Exercise and solution are cell-for-cell identical
- [ ] Markdown renders correctly
- [ ] AI-tells scan passed (no em/en dashes, no bare `---`, no Unicode multiplication)
- [ ] All Beat 4 cells build toward the week's chatbot outcome
- [ ] File size reasonable

---

## CRITICAL: NotebookEdit Best Practices

ALWAYS insert cells AFTER a specific cell using `cell_id`, never at the top. After the first
cell, every NotebookEdit insert must pass the `cell_id` of the cell to insert after. Before each
edit, print every cell's id + first line to confirm position. Never assume cells append at the end.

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
  (`ast.parse` + `pyflakes` on all code cells concatenated in order). A bare `# None` teaching
  cell is valid Python and passes `ast.parse`.

Blind bulk scripts that rewrite cells by index are forbidden. Read the full
protocol file before editing.
