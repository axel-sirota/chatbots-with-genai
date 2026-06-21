---
description: Validate a topic research plan file against all course standards
---

Verify research plan for topic: $ARGUMENTS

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

Given a topic number N, locate `plans/topic_<N>_<slug>.md` and verify it is ready to be
consumed by `/build-topic-notebook`. Every check either passes or fails with a specific
line reference.

The methodology this enforces: 4-beat arc per concept (problem / diagram / isolated-demo
`# None` / chatbot `# None`); diagrams are the primary teaching device; every teaching code
cell is a bare `# None`; Beat 4 advances the medical chatbot and references the prior chatbot
artifact by exact name; setup cells are fully runnable; stack is Colab + OpenAI + HF/torch/
pandas/PEFT/LangGraph/FAISS (Bedrock in deploy topics).

---

## Step 1: Locate the Plan File

```bash
ls plans/topic_<N>_*.md 2>/dev/null
```

If no file found, stop and say:

> No plan file found for Topic N. Run `/run-research-topic N` first.

Read the full file.

---

## Step 2: Run All Checks

### Check 1 - File path and slug

- Path must be exactly `plans/topic_<N>_<slug>.md` - never in a subfolder
- Slug must be snake_case and match the entry in `plans/TOPICS.md`
- Read `plans/TOPICS.md` and confirm the slug matches

### Check 2 - Required sections (all must be present)

- [ ] `# Topic N: <Title> - Cell-by-Cell Plan`
- [ ] `## Context`
- [ ] `## Deliverables`
- [ ] `## Session Timing`
- [ ] `# MAIN NOTEBOOK - Cell-by-Cell Content`
- [ ] `# VERIFICATION CHECKLIST`
- [ ] `# RESEARCH VALIDATED`

### Check 3 - Deliverables paths

Both must appear and use the correct slug:
- `exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb`
- `solutions/topic_<N>_<slug>/topic_<N>_<slug>.ipynb`

### Check 4 - Cell count and completeness

- Count cells: `## Cell N - ` headers. Target is 20-25 cells.
- Every cell must have a fenced code block (` ```markdown ` or ` ```python `) with actual
  content - not a placeholder like "add content here" or "TODO"
- Check that Cell 0 has the topic title with emoji and learning objectives
- Check that Cell 2 has a `!pip install` line for this topic's stack
- Check that Cell 3 has the OpenAI client + `getpass` for the API key

### Check 5 - 4-beat arc for every concept

For each concept section, verify all four beats are present:
- Beat 1: a Markdown problem-intro cell (optionally followed by a runnable naive code cell)
- Beat 2: a Markdown cell with `<!-- DIAGRAM: ...-->` placeholder
- Beat 3: a Markdown lead-in + a Code cell that is an ISOLATED demo with bare `# None` teaching lines
- Beat 4: a Markdown lead-in + a Code cell that advances the CHATBOT with bare `# None` teaching lines

### Check 6 - Diagram index (diagrams are the primary teaching device)

In the Context section, every diagram must have all three fields:
- `Diagram slug: <slug>.mmd`
- `Diagram path: plans/topic_<N>_<slug>/diagrams/<slug>.mmd`
- `Description: <description>`

Every concept must have a diagram. Every `<!-- DIAGRAM: -->` in the notebook cells must have a
corresponding diagram index entry. Count them and confirm they match, and confirm the count is
at least one per concept.

### Check 7 - Beat 3 / Beat 4 shape

- Beat 3 (isolated demo): teaching lines are bare `# None`; the cell is standalone (does NOT
  depend on the chatbot project).
- Beat 4 (chatbot build): teaching lines are bare `# None`; the cell advances the medical chatbot.
- FAIL if any teaching cell uses `# YOUR CODE`, numbered micro-steps that leak the answer, a
  function-signature-only stub, or any "Tier"/"stretch" language. The only allowed teaching
  placeholder is a bare `# None`.

### Check 8 - Beat 4 chatbot continuity (ENFORCED)

- For topic N > 1, every Beat 4 cell must reference the prior chatbot artifact by exact
  variable/function/index name (not just "the chatbot" generically).
- The Context "Chatbot artifact" entry must name what is carried IN and produced OUT.
- FAIL with the specific concept if Beat 4 does not name a concrete prior artifact.

### Check 9 - Setup cells fully runnable

- Cell 2 (install) and Cell 3 (imports + OpenAI client + getpass) must be complete and runnable,
  NOT `# None`. Any dataset-load cell in setup is also fully runnable.
- FAIL if a setup cell contains a `# None` teaching placeholder.

### Check 10 - AI-tells scan

Run this on the raw plan file content:

```python
with open('plans/topic_N_slug.md') as f:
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

Replace `N_slug` with the actual filename.

### Check 11 - Stack alignment

- LLM is OpenAI (model id from the manifest; the plan should not hardcode a different provider).
- Libraries are from the course stack: Hugging Face transformers + datasets, PyTorch, pandas,
  PEFT, LangGraph, FAISS (Bedrock / boto3 only in deploy topics).
- No SageMaker, no `get_execution_role`, no ml.t3 instances.

### Check 12 - No branding

- No mention of "Datatrainers", "Pluralsight", or any external training company in cell content.

### Check 13 - RESEARCH VALIDATED block

- Must have at least 3 source URLs
- Each entry must have a URL and a specific fact extracted (not just a URL alone)

### Check 14 - TOPICS.md status

Read `plans/TOPICS.md` and confirm:
- Topic N status is `planned` or higher
- The research step checkbox is marked `[x]`

---

## Step 3: Report

Print a table:

```
Topic N Plan Verification Report
=================================
File: plans/topic_N_slug.md

Check                          | Result
-------------------------------|--------
File path and slug             | PASS / FAIL: <reason>
Required sections              | PASS / FAIL: missing <X>
Deliverables paths             | PASS / FAIL
Cell count (target 20-25)      | PASS (22 cells) / FAIL (N cells)
Cell content completeness      | PASS / FAIL: Cell X has placeholder
4-beat arc                     | PASS / FAIL: Concept Y missing Beat Z
Diagram index (>=1 per concept)| PASS / FAIL: N diagrams indexed, N found in cells
Beat 3/4 shape (bare # None)   | PASS / FAIL: <cell> uses leaked placeholder
Beat 4 chatbot continuity      | PASS / FAIL: Concept Y does not name prior artifact
Setup cells runnable           | PASS / FAIL: Cell X is # None
AI-tells                       | CLEAN / FAIL: <details>
Stack alignment                | PASS / FAIL
No branding                    | PASS / FAIL
RESEARCH VALIDATED block       | PASS / FAIL
TOPICS.md status               | PASS / FAIL
```

Then one of:

> All checks passed. Plan is ready for `/build-topic-notebook N`.

Or:

> N checks failed. Fix the issues above before running `/build-topic-notebook N`.
> Use `/fixes` to log and resolve any notebook issues once they are built.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
