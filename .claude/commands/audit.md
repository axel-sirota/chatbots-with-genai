# /audit - Audit a Topic Research Plan File

Audits a topic research plan (`plans/topic_N_slug.md`) before building notebooks.
This is a READ-ONLY command - it reports issues, never edits. It is the deeper-dive twin of
`/verify-research` (same contract, more adversarial reading of the actual planned cell content).

## Usage

```
/audit plans/topic_4_retrieval.md
/audit plans/topic_6_finetuning.md
```

---

## GUARD: Read Core Decisions First

Before auditing, always read:
- `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`

---

## What this course's plans must encode

Recorded course: the instructor reads the notebook and fills code live in Colab. So the plan must
specify, per concept, the 4-beat arc with bare `# None` teaching cells, a diagram (the primary
teaching device), an isolated Beat 3 demo, and a Beat 4 that advances the medical chatbot using the
prior topic's artifact by exact name. Stack: Colab + OpenAI + HF/torch/pandas/PEFT/LangGraph/FAISS
(Bedrock in deploy topics).

## Complete Checklist (check every item)

### 1. The 4-Beat Arc (mandatory per concept)
For every concept, in order:
- **Beat 1 - Problem**: a markdown problem statement + narration cue. Optional runnable naive code
  (not a `# None`), only if the pain is shown live.
- **Beat 2 - Diagram**: a markdown cell with a `<!-- DIAGRAM: -->` placeholder - must come at Beat 2,
  before the Beat 3/4 code.
- **Beat 3 - Lab simple (isolated demo)**: a markdown lead-in + a code cell with bare `# None`
  teaching lines; standalone, NOT the project.
- **Beat 4 - Lab complex (the chatbot)**: a markdown lead-in + a code cell with bare `# None`
  teaching lines that advance the medical chatbot.
Flag any concept where a beat is missing or out of order.

### 2. Diagrams (primary teaching device)
- At least ONE diagram placeholder per concept (diagram-first)
- Each planned as a **markdown cell** (never inside print() or a code cell)
- Each appears as Beat 2, before the Beat 3 code it supports
- Format: `<!-- DIAGRAM: description -->` + `[View diagram](../../plans/topic_N_slug/diagrams/slug.mmd)`
- The plan's diagram index records slug + path + description for each
- Diagram paths use **full folder names** (e.g. `topic_4_retrieval`, NOT `topic_4`)

### 3. The `# None` rule
- Every teaching code cell in the plan is a bare `# None` - no `# YOUR CODE`, no numbered
  micro-steps that leak the answer, no function-signature-only stub, no tiers, no stretch labs.
- Each `# None` cell has a markdown lead-in and an HTML-comment narration cue planned above it.
- No student safety-net cells (recorded course; the instructor fills live).

### 4. Setup cells fully runnable
- The install cell, the imports + OpenAI client + getpass cell, and any dataset-load cell are FULLY
  specified and runnable - never `# None`.

### 5. AI-tells (zero tolerance)
- No em dashes (U+2014), no en dashes (U+2013), no Unicode multiplication (U+00D7), no bare `---`
  separator lines in any planned markdown cell body. (Emojis allowed.)

### 6. Beat 4 chatbot continuity (ENFORCED)
- Every Beat 4 (for topic N > 1) names the prior topic's chatbot artifact by exact
  variable/function/index name.
- The plan's Context records the chatbot artifact carried IN and produced OUT.
- Flag any Beat 4 that references "the chatbot" generically without naming the carried-in artifact.

### 7. No "Day N"
- No "Day 1/2/3" references in planned header cells. The course is recorded, not a scheduled class.

### 8. Stack alignment
- LLM is OpenAI (model id from the manifest); getpass for the key.
- Libraries from the course stack as needed: HF transformers + datasets, torch, pandas, PEFT,
  LangGraph, FAISS (boto3/Bedrock only in deploy topics).
- No SageMaker, no `get_execution_role`, no Barclays/Customer-Service references.
- All dataset ids/URLs and library versions verified (web-checked) in the plan.

### 9. Cell count and markdown chains
- Estimate total planned cell count (target ~20-25 cells per notebook)
- No more than 4 consecutive markdown cells without a code or diagram cell between them
- The plan must state that exercise and solution have identical cell count (cell-for-cell pair)

### 10. RESEARCH VALIDATED block
- At least 3 source URLs, each with a specific fact extracted (not a bare URL)

---

## Output Format

```
# Audit Report: [topic slug]
Generated: [date]

## Status: PASS / FAIL - [one line summary]

### Checks Summary
| Check | Result |
|-------|--------|
| 4-beat arc (per concept) | PASS/FAIL/WARN |
| Diagrams (>=1 per concept, markdown, Beat 2) | PASS/FAIL/WARN |
| Teaching cells bare # None | PASS/FAIL/WARN |
| Setup cells runnable | PASS/FAIL/WARN |
| AI-tells | PASS/FAIL/WARN |
| Beat 4 chatbot continuity | PASS/FAIL/WARN |
| No Day N | PASS/FAIL/WARN |
| Stack alignment (OpenAI/HF/no SageMaker) | PASS/FAIL/WARN |
| Cell count / markdown chains | PASS/FAIL/WARN |
| RESEARCH VALIDATED block | PASS/FAIL/WARN |

### Issues to Fix
[List every FAIL and WARN with specific section/cell reference and exact fix needed]
```

Save the report to `plans/AUDIT_[TOPIC].md`.

---

## Non-Negotiables
- Never skip a check because a section looks fine at a glance - check everything
- Report every failure with the specific section or line reference
- Do NOT auto-fix anything - this command is read-only
- If a fix is needed, the fix must go through a dedicated fix agent or `/fixes`

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
