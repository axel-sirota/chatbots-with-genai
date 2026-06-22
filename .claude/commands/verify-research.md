---
description: Validate a per-video research plan file against all course standards
---

Verify research plan for video: $ARGUMENTS

## GUARD: Read Course Manifest First

Before doing anything else, check for `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`:

```bash
ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md 2>/dev/null
```

If the file does NOT exist, stop immediately and say:

> `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` not found. Run `/init-course` first to record the course decisions. Every command requires this file before proceeding.

If it exists, read the full file and keep its contents in mind throughout this command.

---

## What This Command Checks

Given a module number N and a video number K, locate `plans/module<N>/video_<K>.md` and verify it
is ready to be consumed by `/build-video K`. Every check either passes or fails with a specific
line reference.

The methodology this enforces: 4-beat arc per concept (problem / diagram / isolated-demo
`# None` / project-build `# None`); diagrams are the primary teaching device; every teaching code
cell is a bare `# None`; Beat 4 advances the MedAssist app and references the prior video's app
artifact by exact name; before/app of video K equals after/app of video K-1; setup cells are
fully runnable; stack is Colab + OpenAI + LiteLLM (from Module 2) + HF/torch/pandas/PEFT/LangGraph/
FAISS (Bedrock in the epilogues).

The video also declares an APP-DELTA (what the app gains this video) and a SLIDES outline (the
HTML concept deck on the before side). A video omits any sub-folder it does not use; the plan
declares which of {app, notebooks, slides} exist this video, and the checks apply only to the
declared sub-folders.

---

## Step 1: Locate the Plan File

```bash
ls plans/module<N>/video_<K>.md 2>/dev/null
```

If no file found, stop and say:

> No plan file found for Module N Video K. Run `/run-research-video K` first.

Read the full file.

---

## Step 2: Run All Checks

### Check 1 - File path and slug

- Path must be exactly `plans/module<N>/video_<K>.md` - never elsewhere in the tree
- Slug must be snake_case and match the entry in `plans/module<N>/INDEX.md`
- Read `plans/module<N>/INDEX.md` and confirm the slug matches

### Check 2 - Required sections (all must be present)

- [ ] `# Module N Video K: <Title> - Cell-by-Cell Plan`
- [ ] `## Context`
- [ ] `## Deliverables`
- [ ] `## App Delta` (what the app gains this video; app_artifact in and out)
- [ ] `## Slides Outline` (the before-side HTML concept deck outline) - required only when
      `slides` is a declared sub-folder for this video
- [ ] `## Session Timing`
- [ ] `# CONCEPT NOTEBOOK - Cell-by-Cell Content` - required only when `notebooks` is a declared
      sub-folder for this video
- [ ] `# VERIFICATION CHECKLIST`
- [ ] `# RESEARCH VALIDATED`

The plan must declare its `sub_folders` (which of {app, notebooks, slides} exist this video). A
video omits sub-folders it does not use; do not flag a missing section for a sub-folder the video
legitimately omits.

### Check 3 - Deliverables paths

For each DECLARED sub-folder, the matching paths must appear and use the correct module/video:

- when `notebooks` is declared:
  - `module_<N>/video_<K>/before/notebooks/*.ipynb` (concept notebook, UNSOLVED)
  - `module_<N>/video_<K>/after/notebooks/*.ipynb` (same notebook, SOLVED)
- when `app` is declared:
  - `module_<N>/video_<K>/before/app/` (FULL runnable copy == prior video after/app)
  - `module_<N>/video_<K>/after/app/` (FULL runnable copy after this video work)
- when `slides` is declared:
  - `module_<N>/video_<K>/before/slides/` (HTML concept deck, before side only; no after/slides)

### Check 4 - Cell count, app-delta, and completeness

- When `notebooks` is declared: count cells via `## Cell N - ` headers. Target is 20-25 cells.
  Every cell must have a fenced code block (` ```markdown ` or ` ```python `) with actual
  content - not a placeholder like "add content here" or "TODO". Check that Cell 0 has the video
  title with emoji and learning objectives, Cell 2 has a `!pip install` line for this video's
  stack, and Cell 3 has the OpenAI client + `getpass` for the API key (LiteLLM client from Module
  2 on).
- App-delta presence: the `## App Delta` section must name `app_artifact_in` (carried IN from
  video K-1) and `app_artifact_out` (produced OUT by this video), and describe the concrete app
  change. FAIL if the app-delta is missing or names no concrete artifact. For the first video of
  a module, `app_artifact_in` may be `[]`.

### Check 5 - 4-beat arc for every concept

For each concept section (when `notebooks` is declared), verify all four beats are present:
- Beat 1: a Markdown problem-intro cell (optionally followed by a runnable naive code cell)
- Beat 2: a Markdown cell with `<!-- DIAGRAM: ...-->` placeholder
- Beat 3: a Markdown lead-in + a Code cell that is an ISOLATED demo with bare `# None` teaching lines
- Beat 4: a Markdown lead-in + a Code cell that advances the MedAssist app with bare `# None` teaching lines

### Check 6 - Diagram index (diagrams are the primary teaching device)

In the Context section, every diagram must have all three fields:
- `Diagram slug: <slug>.mmd`
- `Diagram path: plans/module<N>/video_<K>/diagrams/<slug>.mmd`
- `Description: <description>`

Every concept must have a diagram. Every `<!-- DIAGRAM: -->` in the notebook cells must have a
corresponding diagram index entry. Count them and confirm they match, and confirm the count is
at least one per concept.

### Check 7 - Beat 3 / Beat 4 shape

- Beat 3 (isolated demo): teaching lines are bare `# None`; the cell is standalone (does NOT
  depend on the MedAssist app project).
- Beat 4 (app build): teaching lines are bare `# None`; the cell advances the MedAssist app.
- FAIL if any teaching cell uses `# YOUR CODE`, numbered micro-steps that leak the answer, a
  function-signature-only stub, or any "Tier"/"stretch" language. The only allowed teaching
  placeholder is a bare `# None`.

### Check 8 - Beat 4 app continuity (ENFORCED)

- For video K > 1 within a module, every Beat 4 cell must reference the prior video's app artifact
  by exact variable/function/index name (not just "the app" generically).
- The `## App Delta` section must name what is carried IN (`app_artifact_in`) and produced OUT
  (`app_artifact_out`).
- Continuity also covers the app spine: the plan must record that `before/app` of video K equals
  `after/app` of video K-1 (byte-for-byte), and that `app_artifact_in` of video K equals
  `app_artifact_out` of video K-1.
- FAIL with the specific concept if Beat 4 does not name a concrete prior artifact, or if the
  before/app == prior after/app continuity is not recorded in the plan.

### Check 9 - Setup cells fully runnable

- When `notebooks` is declared: Cell 2 (install) and Cell 3 (imports + OpenAI/LiteLLM client +
  getpass) must be complete and runnable, NOT `# None`. Any dataset-load cell in setup is also
  fully runnable.
- FAIL if a setup cell contains a `# None` teaching placeholder.

### Check 10 - AI-tells scan

Run this on the raw plan file content:

```python
with open('plans/moduleN/video_K.md') as f:
    content = f.read()

hits = []
banned = [(chr(8212), 'em dash'), (chr(8211), 'en dash'), (chr(215), 'unicode multiplication')]
for char, name in banned:
    for i, line in enumerate(content.splitlines(), 1):
        if char in line:
            hits.append(f'Line {i} ({name}): {line.strip()[:80]}')

# bare --- separator (not in code fences)
in_fence = False
for i, line in enumerate(content.splitlines(), 1):
    if line.strip().startswith('```'):
        in_fence = not in_fence
    if not in_fence and line.strip() == '---':
        hits.append(f'Line {i}: bare --- separator')

print('AI-tells FOUND:' if hits else 'AI-tells: CLEAN')
for h in hits:
    print(' ', h)
```

Replace `moduleN/video_K` with the actual path.

### Check 11 - Stack alignment

- LLM is OpenAI (model id from the manifest; the plan should not hardcode a different provider),
  routed through LiteLLM from Module 2 on so the provider is swappable.
- Libraries are from the course stack: Hugging Face transformers + datasets, PyTorch, pandas,
  PEFT, LangGraph, FAISS (Bedrock / boto3 only in the epilogues).
- No SageMaker on the main track, no `get_execution_role`, no ml.t3 instances (SageMaker appears
  only in the AWS epilogue / late deployment modules).

### Check 12 - No branding

- No mention of "Datatrainers", "Pluralsight", or any external training company in cell content.

### Check 13 - RESEARCH VALIDATED block

- Must have at least 3 source URLs
- Each entry must have a URL and a specific fact extracted (not just a URL alone)

### Check 14 - INDEX.md status

Read `plans/module<N>/INDEX.md` and confirm:
- Module N Video K status is `planned` or higher
- The research step checkbox is marked `[x]`

---

## Step 3: Report

Print a table:

```
Module N Video K Plan Verification Report
=========================================
File: plans/moduleN/video_K.md

Check                          | Result
-------------------------------|--------
File path and slug             | PASS / FAIL: <reason>
Required sections              | PASS / FAIL: missing <X>
Deliverables paths             | PASS / FAIL
Cell count (target 20-25)      | PASS (22 cells) / FAIL (N cells) / N/A (no notebooks)
App-delta presence             | PASS / FAIL: no concrete artifact named
Cell content completeness      | PASS / FAIL: Cell X has placeholder
4-beat arc                     | PASS / FAIL: Concept Y missing Beat Z
Diagram index (>=1 per concept)| PASS / FAIL: N diagrams indexed, N found in cells
Beat 3/4 shape (bare # None)   | PASS / FAIL: <cell> uses leaked placeholder
Beat 4 app continuity          | PASS / FAIL: Concept Y does not name prior artifact
before/app == prior after/app  | PASS / FAIL: continuity not recorded in plan
Setup cells runnable           | PASS / FAIL: Cell X is # None
AI-tells                       | CLEAN / FAIL: <details>
Stack alignment                | PASS / FAIL
No branding                    | PASS / FAIL
RESEARCH VALIDATED block       | PASS / FAIL
INDEX.md status                | PASS / FAIL
```

Then one of:

> All checks passed. Plan is ready for `/build-video K`.

Or:

> N checks failed. Fix the issues above before running `/build-video K`.
> Use `/fixes` to log and resolve any notebook issues once they are built.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
