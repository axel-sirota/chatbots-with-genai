---
description: Research a week and produce a cell-by-cell plan file at plans/week_N_topic.md that /build-week-notebook can consume directly
---

Research and plan week: $ARGUMENTS

This is the WEEK-scoped alias of `/run-research-topic`. It follows the SAME recorded-course
methodology - see `/run-research-topic` for the canonical, fully-specified process. The only
difference is scope: a "week" groups several concepts. Everything else (5 TDD research cycles,
the 4-beat arc, bare `# None` live-fill cells, diagram-first, the medical-chatbot project with
Beat-4 continuity, Colab + OpenAI + HF/torch/pandas/PEFT/LangGraph/FAISS stack, ASCII-only
no-AI-tells) is identical.

In this course the canonical unit is the TOPIC. Prefer `/run-research-topic`. Use this week alias
only when the outline genuinely groups work by week.

**This command does NOT create any notebooks.** It produces one markdown plan file only.

**Web research is MANDATORY. Use the `/research` skill for all web searches in this command.**

---

## Command Arguments

```
/run_research_week <week_number>
```

Example: `/run_research_week 3`

After you invoke this command, I will ASK you three questions before doing any work:

1. **Main focuses / things to consider** - what to emphasize, go lighter on, or student confusion to address.
2. **Confirmation of prior-week continuity** - I will state which chatbot artifact (variables, functions, indexes) carries over, so Beat 4 builds on the SAME objects.
3. **Any medical-domain context** - clinical-accuracy constraints, the medical dataset, disclaimers.

**DO NOT proceed to research until I have all three answers.**

---

## Output Contract (NON-NEGOTIABLE)

1. **One file only**: `plans/week_<N>_<topic_slug>.md` (always under `plans/`).
2. **Structure** (every section required):
   - `# Week N: <Title> - Cell-by-Cell Plan`
   - `## Context` (what the chatbot already does, key insight, coordination with adjacent weeks, key decisions including the chatbot artifact carried in/out)
   - `## Deliverables` (exercise + solution notebook paths)
   - `## Session Timing` table
   - `# MAIN NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)`
   - Each cell: `## Cell N - Markdown/Code: Description` with full content in a fenced block
   - `# VERIFICATION CHECKLIST`
   - `# RESEARCH VALIDATED (Month Year)`
3. **No `.ipynb` files.** No Write calls except to the one plan file.
4. **Plan must be directly executable by `/build-week-notebook`.**

---

## Pre-Work: MANDATORY Reading

1. `CLAUDE.md` - teaching philosophy, notebook structure, tone
2. `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - pinned versions, OpenAI model id, Colab setup, the medical dataset
3. `plans/DEFINITION_OF_DONE.md` (if present)
4. `initial_docs/outline` - extract this week's section (title, concepts, objectives)
5. `.claude/commands/build-week-notebook.md` - the consumer of your plan
6. The prior week's exercise + solution notebooks - list the exact chatbot artifact names so this
   week's Beat 4 cells continue them

---

## Process: 5 TDD-Style Research Cycles

All cycles visible in chat. Every cycle MUST invoke the `/research` skill (raw WebSearch/WebFetch
do not count; "I already know this" does not count).

```
CYCLE TRACKER
[_] Cycle 1 - Outline Alignment and Chatbot-Project Continuity    /research invoked: NO
[_] Cycle 2 - Colab Environment and Dependencies                  /research invoked: NO
[_] Cycle 3 - Pedagogical Structure (4-Beat Arc)                  /research invoked: NO
[_] Cycle 4 - Isolated-Demo vs Chatbot-Build Calibration         /research invoked: NO
[_] Cycle 5 - Final Integration, Timing, Take-Homes              /research invoked: NO
```

Do not write the plan until all 5 are `[x]` and all 5 show `/research invoked: YES`.

### Cycle 1 - Outline Alignment and Chatbot-Project Continuity
Parse the week's outline section. Open the prior week's notebooks; list every named chatbot
artifact already built. Propose which artifact Beat 4 extends this week. LLM is OpenAI (model id
from the manifest). Invoke `/research` on current best practices for the week's core concept.

### Cycle 2 - Colab Environment and Dependencies
Lock the `!pip install -q` line for this week's stack (transformers, datasets, torch, pandas,
peft, langgraph, faiss-cpu, openai - whichever apply; boto3/Bedrock only in deploy weeks). Verify
the medical dataset loads. Confirm import paths against current docs. getpass for the OpenAI key.
Invoke `/research` on current stable versions and Colab install conflicts.

### Cycle 3 - Pedagogical Structure (the 4-Beat Arc for EVERY concept)
For EACH concept, plan all four beats:
- Beat 1 Problem: markdown + narration cue (optional runnable naive code, not a `# None`)
- Beat 2 Diagram: `<!-- DIAGRAM: ... -->` placeholder + `[View diagram](../../plans/week_<N>_<slug>/diagrams/<slug>.mmd)` link; the primary teaching device, one per concept
- Beat 3 Lab simple = isolated demo: bare `# None` standalone example
- Beat 4 Lab complex = the chatbot: bare `# None` advancing the medical chatbot, referencing the
  prior artifact by exact name
Record each diagram's slug/path/description for `/build-diagrams`. Invoke `/research` on common
gotchas and the clearest diagram for each concept.
Refutation: is every teaching cell a bare `# None` (no leaked solution, no `# YOUR CODE`, no tiers)?

### Cycle 4 - Isolated-Demo vs Chatbot-Build Calibration
Confirm Beat 3 is genuinely isolated (no project dependency) and Beat 4 genuinely advances the
chatbot and names the prior artifact by exact name. Note what the filled solution version of each
`# None` will contain. Invoke `/research` on production edge cases worth a take-home.

### Cycle 5 - Final Integration, Timing, Take-Homes
Verify recording timing is reasonable. Wrap-up names the chatbot capability built and bridges to
next week. Produce RESEARCH VALIDATED (URLs + facts) and the VERIFICATION CHECKLIST. Invoke
`/research` on key production best practices.

---

## HARD GATE: Pre-Write Self-Check

```
PRE-WRITE SELF-CHECK
--------------------
Cycle tracker all 5 checked [x]:          YES / NO
All 5 /research invocations confirmed:    YES / NO
Plan file path is plans/week_N_slug.md:   YES / NO
No .ipynb files created:                  YES / NO
Every concept has all 4 beats:            YES / NO
Every teaching code cell is bare # None:  YES / NO
Beat 4 references prior chatbot artifact:  YES / NO
Every concept has a diagram placeholder:   YES / NO
RESEARCH VALIDATED block has URLs:        YES / NO
VERIFICATION CHECKLIST present:           YES / NO
AI-tells scan passed (no em/en dashes):   YES / NO
```

All YES -> Write. Any NO -> fix first.

---

## Non-Negotiables

1. Path is always `plans/week_<N>_<topic_slug>.md`
2. No `.ipynb` files created
3. Every concept has all 4 beats (problem, diagram, isolated-demo `# None`, chatbot `# None`)
4. Every teaching code cell is a bare `# None` - never `# YOUR CODE`, never a leaked solution, never tiers
5. Every concept has a diagram placeholder (diagrams are the primary teaching device)
6. Beat 3 isolated; Beat 4 advances the chatbot and names the prior artifact by exact name
7. Setup cells (install, imports, OpenAI client, dataset load) are fully runnable
8. All dataset ids/URLs verified
9. Prior-week continuity confirmed by opening the actual prior notebook
10. All 5 cycles visible in chat with `/research` invoked each time
11. ZERO AI-TELLS: no em dashes, no en dashes, no Unicode multiplication, no emoji - plain ASCII

---

## Update plans/TOPICS.md

After writing, update the matching entry in `plans/TOPICS.md`: status -> planned, research checkbox -> [x].
Use Edit, not Write.

---

## Handoff

End with:

> Plan written to `plans/week_<N>_<topic_slug>.md`. TOPICS.md updated: status -> planned.
>
> Next step: run `/build-week-notebook <N>` to generate notebooks from this plan.

Do not offer to run `/build-week-notebook` yourself.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
