# Validate Notebooks

Run comprehensive validation on exercise and/or solution notebooks.

This course is recorded on camera: every teaching code cell is a bare `# None` the instructor
fills live, and the solution notebook is the filled on-camera reference, cell-for-cell identical
to the exercise. The checks below enforce that contract.

> Note: `validate_notebooks.py` is present at the repo root. Run it directly (see invocations
> below). The markdown checks in this file describe what the script enforces; if a check is not
> yet covered by the script, apply it by reading the notebook JSON.

## What This Command Checks

### Exercise notebooks
- Every teaching code cell is a bare `# None` placeholder and is GENUINELY blank (no working
  solution leaked into the exercise)
- Setup cells (install, imports, OpenAI client + getpass, dataset load) are FULLY runnable, not
  `# None`
- Every concept has all 4 beats: problem, diagram, isolated-demo `# None`, chatbot `# None`
- Every concept has a `<!-- DIAGRAM: -->` placeholder (diagrams are the primary teaching device)
- Each `# None` teaching cell has a markdown lead-in above it and an HTML-comment narration cue
- Beat 4 cells reference the prior chatbot artifact by exact name (for topic N > 1)
- NO leaked solutions, NO `# YOUR CODE`, NO "Tier"/"stretch" language, NO student safety-net cells
- No branding (no Datatrainers, no Pluralsight)
- First-person instructor voice

### Solution notebooks
- Every teaching cell that is `# None` in the exercise is FILLED and runnable in the solution
- No bare `# None` left in any teaching cell
- Solution is cell-for-cell identical to the exercise except the filled teaching cells: same cell
  count, same cell types, same markdown, same diagrams, same order
- Filled cells include brief explanation comments

### Both notebooks
- Cell order is correct (cell IDs chain correctly)
- No AI-tells (em dash, en dash, Unicode multiplication, bare --- separator in markdown)
- Setup uses `getpass` for the OpenAI key (no hardcoded keys)
- Stack alignment: OpenAI as the LLM; HF transformers/datasets, torch, pandas, PEFT, LangGraph,
  FAISS as needed (Bedrock / boto3 only in deploy topics). No SageMaker.

## CRITICAL: Cell Order Verification

Before running any check, verify cell ordering manually by reading the notebook JSON and
confirming each cell's `id` field matches the sequence expected. When using NotebookEdit to
edit an existing cell, ALWAYS fetch the current cell `id` from the notebook first - never assume
an id. Steps:

1. Read the notebook file
2. Print each cell's `id` and its first line of source to confirm order
3. Only then call NotebookEdit with the verified `cell_id`

If cell order looks wrong after an edit, re-read the notebook to confirm actual order before
making further edits.

## What the checks verify (the script enforces these; apply by hand for anything it misses)

Read the notebook JSON and verify:
- Python syntax correctness in all code cells (a bare `# None` is just a comment - valid Python)
- Exercise teaching cells are bare `# None` and blank; setup cells are runnable
- Solution teaching cells are filled and runnable; no `# None` left
- Paired notebooks have matching cell count, types, markdown, and order

## Usage Patterns (intended script interface)

### After each 5-cell batch (during /build-topic-notebook)
```bash
python validate_notebooks.py exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb --type exercise
```

### After completing the exercise notebook
```bash
python validate_notebooks.py exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb --type exercise
```

### After completing the solution notebook
```bash
python validate_notebooks.py solutions/topic_<N>_<slug>/topic_<N>_<slug>.ipynb --type solution
```

### Final pair check
```bash
python validate_notebooks.py --pair \
    exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb \
    solutions/topic_<N>_<slug>/topic_<N>_<slug>.ipynb
```

## AI-Tells Scan (MANDATORY before marking any notebook done)

Run this on every completed notebook to catch forbidden typography in cell source:

```bash
python3 -c "
import json, sys
path = sys.argv[1]
with open(path) as f:
    nb = json.load(f)
hits = []
banned = [(chr(8212), 'em dash'), (chr(8211), 'en dash'), (chr(215), 'unicode multiplication')]
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell.get('source', []))
    for char, name in banned:
        if char in src:
            line = next((l for l in src.splitlines() if char in l), '')
            hits.append(f'Cell {i} ({cell[\"cell_type\"]}): {name} found -> {line.strip()[:80]}')
    if cell['cell_type'] == 'markdown':
        for j, line in enumerate(src.splitlines()):
            if line.strip() == '---':
                hits.append(f'Cell {i} (markdown): bare --- separator on line {j}')
if hits:
    print('AI-TELLS FOUND:')
    for h in hits: print(' ', h)
    sys.exit(1)
else:
    print('AI-tells scan: clean')
" <notebook_path>
```

Replace `<notebook_path>` with the actual path. Run on both exercise and solution notebooks.

**If hits are found**: use `/fixes` to log and correct them before marking the topic done.

Note: emojis are allowed and will NOT be flagged. Only the banned characters above are checked.

## Pass Criteria

- No syntax errors in code cells
- Exercise: every teaching code cell is a bare `# None`; setup cells runnable
- Solution: no `# None` left in teaching cells; every teaching cell filled and runnable
- Pair: cell count, types, markdown, and order match exactly
- Every concept has a diagram placeholder and all 4 beats
- Beat 4 references the prior chatbot artifact by exact name (topic N > 1)
- AI-tells scan: clean

## When to Run

- After every 5-cell batch during /build-topic-notebook (mandatory)
- After completing the full exercise notebook
- After completing the full solution notebook
- Before recording

## See Also

- `validate_notebooks.py` - the validation script at the repo root. Supports `--type exercise`,
  `--type solution`, `--pair EXERCISE SOLUTION`, and `--requirements`. Exits non-zero on failure.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
