# Validate Notebooks

Built-artifact gate for ONE video. Runs comprehensive validation on a video's BEFORE notebook,
AFTER notebook, and the BEFORE/AFTER app, for the MedAssist course (module -> video model).

This course is recorded on camera: every teaching code cell is a bare `# None` the instructor
fills live, and the AFTER notebook is the filled on-camera reference, cell-for-cell identical
to the BEFORE notebook. The checks below enforce that contract.

> SCRIPT PORT PENDING: `validate_notebooks.py` exists at the repo root but is still topic-pathed
> (it expects `exercises/topic_<N>/...` and `solutions/topic_<N>/...`). It has NOT been ported to
> the `module_<N>/video_<K>/{before,after}/notebooks/` layout. Until it is ported, THIS MARKDOWN
> CHECKLIST IS AUTHORITATIVE for the video model: apply the checks by reading the notebook JSON
> directly. The script invocations below show the intended interface after the port.

## What This Command Checks

A video only has `notebooks/` (and/or `slides/`, `app/`) when its card `sub_folders` lists them.
A slides-only opening demo has no notebooks to validate; a pure Gradio-wiring video has app only.
Validate ONLY the sub-folders that exist for this video; never invent sub-folders.

### BEFORE notebook (module_<N>/video_<K>/before/notebooks/)
- Every teaching code cell is a bare `# None` placeholder and is GENUINELY blank (no working
  solution leaked into the BEFORE notebook)
- Setup cells (install, imports, OpenAI client + getpass, dataset load from repo-root `assets/`)
  are FULLY runnable, not `# None`
- Every concept has all 4 beats: problem, diagram, isolated-demo `# None`, project-build `# None`
- Every concept has a `<!-- DIAGRAM: -->` placeholder (diagrams are the primary teaching device)
- Each `# None` teaching cell has a markdown lead-in above it and an HTML-comment narration cue
  (`<!-- on camera: ... -->`)
- Beat 4 cells reference the prior video's app artifact by exact name (the `app_artifact_in` names
  from this video's card; applies for video K > 1)
- NO leaked solutions, NO `# YOUR CODE`, NO "Tier"/"stretch" language, NO student safety-net cells
- No branding (no Datatrainers, no Pluralsight)
- First-person instructor voice

### AFTER notebook (module_<N>/video_<K>/after/notebooks/)
- Every teaching cell that is `# None` in the BEFORE notebook is FILLED and runnable in the AFTER
  notebook
- No bare `# None` left in any teaching cell
- AFTER notebook is cell-for-cell identical to the BEFORE notebook except the filled teaching
  cells: same cell count, same cell types, same markdown, same diagrams, same order
- Filled cells include brief explanation comments

### APP check (module_<N>/video_<K>/before/app/ and after/app/)
- `before/app/` exists and is a full, self-contained, runnable copy: it imports and smoke-runs
- `after/app/` exists and is a full, self-contained, runnable copy: it imports and smoke-runs
- `after/app/` reflects this video's `app_artifact_out` (the artifact names the card declares OUT)
- `before/app/` of video K equals `after/app/` of video K-1, byte-for-byte.
  NOTE: the byte-equality assertion is OWNED and enforced by the workflow-execute engine master
  (the sole merger), which checks before/app of video K == after/app of video K-1 across the
  continuity chain. This command records the expectation and performs the local import/smoke-run;
  it does NOT itself reach into video K-1 to diff bytes.
- Datasets/corpora are referenced from repo-root `assets/`, NOT copied into the app (the one
  exception to the full-copy rule)

### Both notebooks
- Cell order is correct (cell IDs chain correctly)
- No AI-tells (em dash, en dash, Unicode multiplication, bare --- separator in markdown)
- Setup uses `getpass` for the OpenAI key (no hardcoded keys)
- Stack alignment: OpenAI as the LLM (via LiteLLM from Module 2 on); HF transformers/datasets,
  torch, pandas, PEFT, LangGraph, FAISS as needed (Bedrock / boto3 only in epilogue videos). No
  SageMaker in the main track.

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

## What the checks verify (the script enforces these once ported; apply by hand for anything it misses)

Read the notebook JSON and verify:
- Python syntax correctness in all code cells (a bare `# None` is just a comment - valid Python)
- BEFORE notebook teaching cells are bare `# None` and blank; setup cells are runnable
- AFTER notebook teaching cells are filled and runnable; no `# None` left
- Paired notebooks (before/after) have matching cell count, types, markdown, and order

## Usage Patterns (intended script interface, AFTER the port)

SCRIPT PORT PENDING: the invocations below assume `validate_notebooks.py` has been ported to the
module/video before/after paths. Until then, apply the checklist by reading the notebook JSON.

### After each 5-cell batch (during /build-video)
```bash
python validate_notebooks.py module_<N>/video_<K>/before/notebooks/<slug>.ipynb --type before
```

### After completing the BEFORE notebook
```bash
python validate_notebooks.py module_<N>/video_<K>/before/notebooks/<slug>.ipynb --type before
```

### After completing the AFTER notebook
```bash
python validate_notebooks.py module_<N>/video_<K>/after/notebooks/<slug>.ipynb --type after
```

### Final pair check
```bash
python validate_notebooks.py --pair \
    module_<N>/video_<K>/before/notebooks/<slug>.ipynb \
    module_<N>/video_<K>/after/notebooks/<slug>.ipynb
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

Replace `<notebook_path>` with the actual path. Run on both BEFORE and AFTER notebooks.

**If hits are found**: use `/fixes` to log and correct them before marking the video done.

Note: emojis are allowed and will NOT be flagged. Only the banned characters above are checked.

## Pass Criteria

- No syntax errors in code cells
- BEFORE notebook: every teaching code cell is a bare `# None`; setup cells runnable
- AFTER notebook: no `# None` left in teaching cells; every teaching cell filled and runnable
- Pair: cell count, types, markdown, and order match exactly
- Every concept has a diagram placeholder and all 4 beats
- Beat 4 references the prior video's app artifact by exact name (`app_artifact_in`, video K > 1)
- APP: before/app and after/app import and smoke-run; after/app reflects `app_artifact_out`;
  before/app == prior video after/app byte-for-byte (enforced by the engine master)
- AI-tells scan: clean

## When to Run

- After every 5-cell batch during /build-video (mandatory)
- After completing the full BEFORE notebook
- After completing the full AFTER notebook
- After building before/app and after/app (import/smoke-run + continuity expectation)
- Before recording

## See Also

- `validate_notebooks.py` - the validation script at the repo root. SCRIPT PORT PENDING: still
  topic-pathed; once ported it will support `--type before`, `--type after`,
  `--pair BEFORE AFTER`, and `--requirements`, and will exit non-zero on failure.

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
