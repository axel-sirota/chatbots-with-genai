# /save-state

Snapshot the current session into `progress.txt` so a brand-new conversation can resume
with zero context loss.

---

## What This Produces

A single file: `progress.txt` (repo root, gitignored).

The file is written so that `/resume` can read it and immediately understand:
- What was built, in what order, and what state each artifact is in
- What was decided (locked decisions)
- Exactly what to do next, with the specific command to run
- Which files to read for full detail

---

## Process

### Step 1: Read all state sources (in parallel)

Read these files:
- `plans/TOPICS.md` - topic status and manifest checkboxes
- `AUDIT.md` - what was fixed and why
- `TODOS.md` - open issues (if exists)
- `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - locked decisions

Also run:
```bash
ls exercises/topic_*/topic_*.ipynb 2>/dev/null
ls solutions/topic_*/topic_*.ipynb 2>/dev/null
ls plans/topic_*.md 2>/dev/null
ls plans/topic_*/diagrams/*.mmd 2>/dev/null
```

### Step 2: Derive status for every topic

For each topic 01-09, determine:

| Signal | Status label |
|--------|-------------|
| No plan, no exercise, no solution | `not_started` |
| Plan exists, no exercise | `plan_only` |
| Exercise exists, no solution | `exercise_only` |
| Both exist, pair check passes | `done` |
| Both exist, pair check fails or open TODOS | `needs_fix` |

Run the pair check for any topic where both notebooks exist:
```bash
.venv/bin/python3 validate_notebooks.py --pair exercises/topic_NN_.../... solutions/topic_NN_.../.../
```

### Step 3: Identify the single next action

Scan the topic list in order (01 -> 09). The first topic that is not `done` determines
the next action. Map it:

| Status | Next action |
|--------|-------------|
| `not_started` | `/run-research-topic N` |
| `plan_only` | `/build-topic-notebook N` |
| `exercise_only` | Build solution: copy exercise, fill labs |
| `needs_fix` | `/fixes <describe the specific issue>` |

If all topics are `done`: next action is `/build-diagrams` for any topic missing diagrams,
or "all content complete".

### Step 4: Write progress.txt

Write to `progress.txt` in the repo root. Use this exact structure:

```
COURSE: Let's Build It: Chatbots with Generative AI (medical-knowledge chatbot)
SAVED: <YYYY-MM-DD HH:MM>
REPO: /Users/axelsirota/repos/chatbots-with-genai

==============================================================================
TOPIC STATUS
==============================================================================

[done]         Topic 01 - <slug>
               exercise: exercises/topic_01_<slug>/topic_01_<slug>.ipynb (22 cells)
               solution: solutions/topic_01_<slug>/topic_01_<slug>.ipynb (22 cells)
               plan:     plans/topic_01_<slug>.md
               note:     exercise and solution are cell-for-cell identical (22 == 22)

[plan_only]    Topic 02 - <slug>
               plan:     plans/topic_02_<slug>.md
               next:     /build-topic-notebook 2

[not_started]  Topic 03 - <slug>
               next:     /run-research-topic 3

... (one line per topic)

==============================================================================
KNOWN ISSUES / OPEN TODOS
==============================================================================

<contents of TODOS.md open entries, or "none" if all resolved>

==============================================================================
LOCKED DECISIONS (do not re-litigate without Axel)
==============================================================================

- LLM is OpenAI (model id from the manifest).
- Teaching code cells are bare # None (instructor fills live); no safety-net cells.
- Exercise and solution are cell-for-cell identical (# None vs filled). Same cell count.
- Chatbot is built cumulatively: Beat 4 references the prior topic's artifact by exact name.
- Diagrams are the primary teaching device; one per concept.
- No branding: no Datatrainers, Pluralsight, or external logos.
- API keys via getpass + os.environ. Never hardcoded.
- Stack: Colab + HF/torch/pandas/PEFT/LangGraph/FAISS (Bedrock in deploy topics).
- Project: a medical-knowledge chatbot, built cumulatively across topics.
- Pair validator: exercise and solution must have equal cell counts (no safety-net exception).
- Always verify cell_id with python snippet before every NotebookEdit.

==============================================================================
KEY FILES
==============================================================================

plans/CORE_TECHNOLOGIES_AND_DECISIONS.md  - all course decisions
plans/TOPICS.md                           - topic status manifest
AUDIT.md                                  - permanent fix log
TODOS.md                                  - open issues
.claude/commands/                         - all slash commands
exercises/                                - student notebooks
solutions/                                - completed notebooks
plans/topic_NN_slug.md                    - cell-by-cell plan for each topic

==============================================================================
NEXT ACTION
==============================================================================

<ONE specific command or action to run next>
Reason: <one sentence why this is the next step>

==============================================================================
HOW TO RESUME
==============================================================================

1. Open this repo: /Users/axelsirota/repos/chatbots-with-genai
2. Run: /resume
   The /resume command reads this file and tells you exactly where to pick up.
3. If /resume is not available, read this file directly and run the NEXT ACTION above.
```

### Step 5: Add progress.txt to .gitignore if not already there

```bash
grep -q "progress.txt" .gitignore 2>/dev/null || echo "progress.txt" >> .gitignore
```

### Step 6: Confirm

Print to chat:

```
progress.txt written.

Quick summary:
  done:         topic 01
  plan_only:    topic 02
  not_started:  topics 03-09

Next action: /build-topic-notebook 2

Run /resume in any future session to reload this context.
```

---

## Non-Negotiables

- Write actual file paths, not placeholders - every path in progress.txt must be real
- NEXT ACTION must be a single runnable command, not a vague description
- Do not omit any topic from the status table, even if not_started
- progress.txt is human-readable plain text, no markdown formatting, no emoji

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
