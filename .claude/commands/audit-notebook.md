# /audit-notebook - Audit a Built Exercise + Solution Notebook Pair

Audits built `.ipynb` notebooks for correctness before recording.
This is a READ-ONLY command - it reports issues, never edits.

## Usage

```
/audit-notebook topic_4_retrieval
/audit-notebook topic_6_finetuning
```

Resolves paths automatically:
- Exercise: `exercises/topic_N_slug/topic_N_slug.ipynb`
- Solution: `solutions/topic_N_slug/topic_N_slug.ipynb`

---

## GUARD: Read Core Decisions First

Before auditing, always read:
- `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`

---

## What this course's notebooks are

Recorded on camera; the instructor reads the notebook and fills code live in Colab. So every teaching
code cell is a bare `# None`, the solution is the filled on-camera reference (cell-for-cell identical
to the exercise), and diagrams are the primary teaching device. The audit enforces that contract.

## Complete Checklist (check every item - read actual cell source, not just structure)

### 1. The 4-Beat Arc (mandatory per concept)
For every concept, read the actual cells and verify, in order:
- **Beat 1 - Problem**: a markdown problem statement + an HTML-comment narration cue. A runnable
  naive/broken code cell is OPTIONAL (only when the pain is shown live; if present it RUNS, it is not a `# None`).
- **Beat 2 - Diagram**: a standalone markdown cell with a `<!-- DIAGRAM: -->` placeholder - the
  primary teaching device, present for EVERY concept.
- **Beat 3 - Lab simple (isolated demo)**: a markdown lead-in + a code cell whose teaching lines are
  bare `# None`; a small standalone example, NOT the project.
- **Beat 4 - Lab complex (the chatbot)**: a markdown lead-in + a code cell whose teaching lines are
  bare `# None`, advancing the medical chatbot and referencing the prior topic's chatbot artifact by
  exact name.

Report concept name + cell IDs for any missing beat or wrong order.

### 2. Diagrams (primary teaching device)
- At least ONE `<!-- DIAGRAM: -->` placeholder per concept (diagram-first)
- Each must be in a **markdown cell** (a `<!-- DIAGRAM:` in a code cell is a bug)
- Each must appear at Beat 2, before the Beat 3/Beat 4 code it supports
- Format: `<!-- DIAGRAM: description -->` followed by `[View diagram](../../plans/topic_N_slug/diagrams/slug.mmd)`
- Verify the referenced `.mmd` file **exists on disk**
- Paths use **full folder names** (e.g. `topic_4_retrieval`, NOT `topic_4`)

### 3. The `# None` rule (exercise notebook)
- Every teaching code cell is a bare `# None` and GENUINELY blank - no leaked solution, no
  `# YOUR CODE`, no numbered micro-steps that give away the answer, no function-signature-only stub,
  no tiers, no stretch labs.
- Each `# None` cell has a markdown lead-in above it and an HTML-comment narration cue.
- There are NO student safety-net cells (this is a recorded course; the instructor fills live).

### 4. Setup cells (both notebooks)
- The install cell, the imports + OpenAI client + getpass cell, and any dataset-load cell are FULLY
  runnable - NOT `# None`. Flag any setup cell that contains a teaching placeholder.

### 5. AI-tells (zero tolerance - run programmatic scan)
Scan every cell source for: em dash (U+2014), en dash (U+2013), Unicode multiplication (U+00D7),
bare `---` separator lines in markdown cells. (Emojis are allowed.)

```python
import json, sys
path = sys.argv[1]
with open(path) as f:
    nb = json.load(f)
hits = []
banned = [(chr(8212),'em dash'), (chr(8211),'en dash'), (chr(215),'unicode mul')]
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell.get('source', []))
    for char, name in banned:
        if char in src:
            line = next((l for l in src.splitlines() if char in l), '')
            hits.append(f'Cell {i} ({cell["cell_type"]}): {name} -> {line.strip()[:80]}')
    if cell['cell_type'] == 'markdown':
        for j, line in enumerate(src.splitlines()):
            if line.strip() == '---':
                hits.append(f'Cell {i} (markdown): bare --- on line {j}')
print('\n'.join(hits) if hits else 'clean')
```

### 6. Beat 4 chatbot continuity
- Every Beat 4 cell (for topic N > 1) references the prior topic's chatbot artifact by exact
  variable/function/index name. Spot-check the setup + Beat 4 cells. Flag any Beat 4 that only says
  "the chatbot" generically without naming the carried-in artifact.

### 7. Notebook header
- No "Day N" references anywhere in the header (Cell 0 / Cell 1). The course is recorded, not a
  scheduled live class.

### 8. Stack alignment
- LLM is OpenAI (model id from the manifest); getpass for the key.
- Libraries from the course stack as needed: Hugging Face transformers + datasets, torch, pandas,
  PEFT, LangGraph, FAISS (boto3/Bedrock only in deploy topics).
- No SageMaker, no `get_execution_role`, no Barclays/Customer-Service references.

### 9. Cell parity (cell-for-cell identical pair)
- Count cells in the exercise and the solution - they must match exactly (same count, same types,
  same order, same markdown). The ONLY difference is the teaching cells: `# None` in the exercise,
  filled in the solution.

### 10. No markdown chain > 4
- Avoid long runs of markdown with no code or diagram between them; a concept should reach its
  diagram and its `# None` cells without a wall of prose.

### 11. Solution cleanliness
- No bare `# None` remaining in any solution teaching cell.
- Solution teaching cells have complete, RUNNABLE implementations with brief explanation comments
  (this is the instructor's on-camera fill reference - reading it must produce working code).

---

## Output Format

```
# Notebook Audit: [topic slug]
Generated: [date]

## Status: PASS / FAIL

### Checks Summary
| Check | Result |
|-------|--------|
| 4-beat arc (per concept) | PASS/FAIL/WARN |
| Diagrams (>=1 per concept, markdown, Beat 2) | PASS/FAIL/WARN |
| Exercise teaching cells bare # None | PASS/FAIL/WARN |
| Setup cells fully runnable | PASS/FAIL/WARN |
| AI-tells | PASS/FAIL/WARN |
| Beat 4 chatbot continuity | PASS/FAIL/WARN |
| Notebook header (no Day N) | PASS/FAIL/WARN |
| Stack alignment (OpenAI/HF/no SageMaker) | PASS/FAIL/WARN |
| Cell parity (ex=N, sol=N) | PASS/FAIL |
| No markdown chain > 4 | PASS/FAIL/WARN |
| Solution clean (no # None, runnable) | PASS/FAIL/WARN |

### Issues to Fix
[Every FAIL and WARN with cell ID and exact fix needed]
```

Save the report to `plans/VERIFY_[TOPIC].md`.

---

## Non-Negotiables
- Read actual cell source - never guess from structure alone
- Run the AI-tells scan programmatically on both notebooks
- Report every failure with the specific cell ID
- Do NOT auto-fix anything - this command is read-only
- NEVER delete a cell - fixing means replace content or insert, never delete

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
