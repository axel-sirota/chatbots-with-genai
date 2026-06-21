---
description: Parse the course outline and create plans/TOPICS.md with status tracking for all topics
---

Dissect the course outline into a tracked topic manifest: $ARGUMENTS

## GUARD: Read Course Manifest First

Before doing anything else, check for `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`:

```bash
ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md 2>/dev/null
```

If the file does NOT exist, stop immediately and say:

> `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` not found. Run `/init-course` first to record the course decisions. Every command requires this file before proceeding.

If it exists, read the full file and keep its contents in mind throughout this command.

---

This command reads the course outline, extracts all topics, and writes `plans/TOPICS.md` - the
single source of truth for topic status. Every other command (`/run-research-topic`,
`/build-topic-notebook`, `/fixes`) reads and updates this file.

**This command does NOT create notebooks or plans.** It only produces `plans/TOPICS.md`.

---

## When to Run

- Once at repo initialization (creates the file fresh)
- After the course outline changes (re-runs update the file, preserving existing status)

If `plans/TOPICS.md` already exists, READ IT FIRST and preserve any status that is already
`in_progress` or `done`. Only add new topics or update topics whose status is still `not_started`.

---

## Step 1: Read Context

Read in order:

1. `CLAUDE.md` - course structure, topic naming convention (`topic_NN_slug`)
2. `initial_docs/outline.pdf` - the full outline to parse
3. `plans/TOPICS.md` - if it exists, load current statuses before overwriting

---

## Step 2: Extract Topics

From the outline, extract for EACH topic:

- **Number** - sequential integer (01, 02, ...)
- **Slug** - snake_case short name matching the `topic_NN_slug` convention in CLAUDE.md
- **Title** - full display title
- **Concepts** - bullet list of the sub-concepts from the outline (each becomes a 4-beat arc)
- **Chatbot capability** - what the medical chatbot can do after this topic (Beat 4 output)
- **Learning objectives** - what the viewer can do after this topic
- **Key libraries** - primary Python packages needed

---

## Step 3: Determine Status for Each Topic

For each topic, check the filesystem:

```bash
ls plans/topic_<N>_<slug>.md 2>/dev/null
ls exercises/topic_<N>_<slug>/*.ipynb 2>/dev/null
ls solutions/topic_<N>_<slug>/*.ipynb 2>/dev/null
```

Assign status:

| Condition | Status |
|-----------|--------|
| No plan, no exercise, no solution | `not_started` |
| Plan exists but no exercise notebook | `planned` |
| Exercise notebook exists but no solution | `in_progress` |
| Both exercise and solution exist | `done` |

If `plans/TOPICS.md` already existed and a topic was marked `in_progress` manually, preserve that
status even if the filesystem check would say `planned`.

---

## Step 4: Write plans/TOPICS.md

Write the file. If it will exceed ~100 lines, write in two Edit calls (header + topics 1-5, then
append topics 6-9 and footer) to avoid truncation.

### File format:

```markdown
# Course Topic Manifest
# Let's Build It: Chatbots with Generative AI (medical-knowledge chatbot)
# Last updated: <YYYY-MM-DD>
#
# Status values: not_started | planned | in_progress | done
# Edit the status field manually or let /run-research-topic, /build-topic-notebook, /fixes update it.

---

## Topic 01 - <Title>

- **Status**: not_started
- **Slug**: `topic_01_<slug>`
- **Exercise**: `exercises/topic_01_<slug>/topic_01_<slug>.ipynb`
- **Solution**: `solutions/topic_01_<slug>/topic_01_<slug>.ipynb`
- **Plan**: `plans/topic_01_<slug>.md`

### Concepts (each becomes a 4-beat arc)
- <bullet from outline>
- <bullet from outline>

### Chatbot capability added (Beat 4 output)
- <what the medical chatbot can do after this topic>

### Learning Objectives
- <objective>

### Key Libraries
- openai, anthropic

### Manifest (what needs to happen)
- [ ] Run `/run-research-topic 1` to produce the plan
- [ ] Run `/build-topic-notebook 1` to build exercise notebook
- [ ] Build solution notebook after exercise approved
- [ ] Run `/validate-notebooks --pair ...` final check

---

## Topic 02 - NLP Preprocessing

...

---

## Summary

| # | Topic | Chatbot capability added | Status |
|---|-------|--------------------------|--------|
| 01 | <topic title> | <what the chatbot can do after this topic> | not_started |
| 02 | <topic title> | <capability> | not_started |
| .. | ... | ... | not_started |
```

---

## Step 5: Confirm

After writing, print the summary table to chat and say:

> `plans/TOPICS.md` written with <N> topics.
>
> Next step: run `/start-session` to review status, or `/run-research-topic 1` to begin Topic 1.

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
  (`ast.parse` + `pyflakes` on all code cells concatenated in order).

Blind bulk scripts that rewrite cells by index are forbidden. Read the full
protocol file before editing.
