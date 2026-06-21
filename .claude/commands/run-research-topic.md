---
description: Research a topic and produce a cell-by-cell plan file at plans/topic_N_slug.md that /build-topic-notebook can consume directly
---

Research and plan topic: $ARGUMENTS

## GUARD: Read Course Manifest First

Before doing anything else, check for `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md`:

```bash
ls plans/CORE_TECHNOLOGIES_AND_DECISIONS.md 2>/dev/null
```

If the file does NOT exist, stop immediately and say:

> `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` not found. Run `/init-course` first to record the course decisions. Every command requires this file before proceeding.

If it exists, read the full file and keep its contents in mind throughout this command.

---

This command is the **natural precursor to `/build-topic-notebook`**. Its only job is to produce a plan file at `plans/topic_N_slug.md` so that `/build-topic-notebook N` can build notebooks cell by cell from it.

**This command does NOT create any notebooks.** It produces markdown only.

**Web research is MANDATORY. Use the `/research` skill for all web searches in this command.**

## Course methodology this plan must encode

This is a Dometrain course recorded on camera. The instructor reads the notebook and fills code
live in Colab. Every concept follows the 4-beat arc, and every teaching code cell is a bare
`# None` the instructor fills live (the solution notebook holds the filled reference).

The 4 beats, every concept:
1. Problem - markdown + narration cue; optional runnable naive code only if the pain is worth showing live.
2. Diagram - the PRIMARY teaching device; `<!-- DIAGRAM: -->` placeholder, every concept.
3. Lab simple = ISOLATED DEMO - a small standalone `# None` example of the concept in isolation.
4. Lab complex = THE CHATBOT - a `# None` cell that ALWAYS advances the medical-knowledge chatbot
   and references the prior topic's chatbot artifact by EXACT name.

Stack: Google Colab (Bedrock only in the deploy chapters). LLM is OpenAI (model id from the
manifest). Libraries: Hugging Face transformers + datasets, PyTorch, pandas, PEFT, LangGraph,
FAISS (later Bedrock for the managed knowledge base). The project is a medical-knowledge chatbot
built cumulatively across topics.

## FAILURE DEFINITION

This command has exactly two outcomes: COMPLETE SUCCESS or COMPLETE FAILURE. There is no partial credit.

**COMPLETE SUCCESS** = all of the following are true:
- All 5 research cycles completed and visible in chat
- Each cycle invoked the `/research` skill (Skill tool, skill="research")
- PRE-WRITE SELF-CHECK printed in chat with all YES answers
- Plan file written to `plans/topic_<N>_<slug>.md` with all required sections
- `plans/TOPICS.md` updated

**COMPLETE FAILURE** = any of the following happened:
- Fewer than 5 research cycles completed
- Any cycle skipped the `/research` skill invocation
- PRE-WRITE SELF-CHECK not printed, or any field was NO when Write was called
- Plan file not written (command ended without producing the file)
- Plan file written with stub/placeholder content instead of real cells

If this command ends in COMPLETE FAILURE, the correct response is: report what failed,
and restart from the beginning. Do not patch a partial result.

---

## Command Arguments

```
/run-research-topic <topic_number>
```

Example: `/run-research-topic 4`

After you invoke this command, I will ASK you three questions before doing any work:

1. **Main focuses / things to consider** - what to emphasize, go lighter on, or student confusion from prior topics to address.
2. **Confirmation of prior-topic continuity** - I will state which chatbot artifact (variables, functions, indexes) carries over from prior topics and ask you to confirm, so Beat 4 builds on the SAME objects.
3. **Any medical-domain context** - clinical-accuracy constraints, the medical dataset, disclaimers, or domain scenarios to highlight.

**DO NOT proceed to research until I have all three answers.**

---

## Output Contract (NON-NEGOTIABLE)

1. **One file only**: `plans/topic_<N>_<topic_slug>.md` (always under `plans/`, never anywhere else).
2. **Structure** (every section required):
   - `# Topic N: <Title> - Cell-by-Cell Plan`
   - `## Context`
   - `## Deliverables`
   - `## Session Timing (~20-40 min recording)` table
   - `# MAIN NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)`
   - Each cell: `## Cell N - Markdown/Code: Description` with full content in fenced block
   - `# VERIFICATION CHECKLIST`
   - `# RESEARCH VALIDATED (Month Year)`
3. **No `.ipynb` files.** No Write calls except to `plans/topic_<N>_<topic_slug>.md`.
4. **Plan must be directly executable by `/build-topic-notebook`** - every cell has enough detail the builder does not need to invent content.

### Writing the Plan File in Batches

**If the plan file will exceed ~150 lines, write it in sections:**
1. First Write call: header through `## Session Timing` table
2. Subsequent Write calls: append cell-by-cell content in chunks of ~50 lines each (use Edit to append, not overwrite)
3. Final Write/Edit call: append VERIFICATION CHECKLIST and RESEARCH VALIDATED block

This prevents large single Write calls that can get truncated.

---

## Pre-Work: MANDATORY Reading

Before any research, read:

1. `CLAUDE.md` - teaching philosophy, notebook structure, tone, environment
2. `plans/CORE_TECHNOLOGIES_AND_DECISIONS.md` - pinned versions, OpenAI model id, Colab setup, canonical patterns, the medical dataset
3. `plans/DEFINITION_OF_DONE.md` - checklist the plan must satisfy before being handed to /build-topic-notebook
4. `initial_docs/outline.pdf` - extract this topic's section (title, concepts, objectives)
5. `.claude/commands/build-topic-notebook.md` - the consumer of your plan
6. If topic N > 1: open `exercises/topic_<N-1>_*/topic_<N-1>_*.ipynb` - list the exact chatbot
   artifact names (variables, functions, indexes) students already have, so Beat 4 continues them

---

## MANDATORY CYCLE TRACKER

At the start of research, post this tracker in chat and update it after completing each cycle. You MUST NOT write the plan file until all 5 boxes are checked:

```
CYCLE TRACKER
[_] Cycle 1 - Outline Alignment and Chatbot-Project Continuity    /research invoked: NO
[_] Cycle 2 - Colab Environment and Dependencies                  /research invoked: NO
[_] Cycle 3 - Pedagogical Structure (4-Beat Arc)                  /research invoked: NO
[_] Cycle 4 - Isolated-Demo vs Chatbot-Build Calibration         /research invoked: NO
[_] Cycle 5 - Final Integration, Timing, Take-Homes              /research invoked: NO
```

After each cycle, update BOTH the `[_]` checkbox AND change `NO` to `YES` on the `/research invoked` field.
A cycle is NOT complete if `/research invoked` still says NO. There are no exceptions.

**HARD STOP before writing any file**: Check the tracker.
- If any cycle shows `[_]` (not checked): STOP. Complete that cycle fully before proceeding.
- If any cycle shows `/research invoked: NO`: STOP. That cycle must be redone with a real `/research` skill call.
- Only when all 5 show `[x]` AND all 5 show `/research invoked: YES` may you write the plan file.
- Writing the plan with any unchecked cycle or any missing `/research` invocation is a complete failure.
  The correct response to discovering this mid-run is to go back and complete the missing cycles,
  not to write a partial plan.

---

## Process: 5 TDD-Style Research Cycles

**All cycles visible in chat.** Do not skip, summarize, or collapse any cycle. After each cycle completes, update the CYCLE TRACKER above.

**MANDATORY: Every single cycle MUST invoke the `/research` skill.** This is not optional.
- Do NOT use WebSearch directly. Do NOT use WebFetch directly.
- Do NOT summarize what you "already know" instead of searching.
- The `/research` skill is the ONLY acceptable source of web-validated facts in this command.
- If you complete a cycle without invoking `/research`, that cycle does not count. Redo it.

---

### Cycle 1 - Outline Alignment and Chatbot-Project Continuity

**Goal**: Lock what we teach and what the chatbot already does.

- Parse this topic's section from `initial_docs/outline.pdf`
- Open the prior topic's notebook; list every named chatbot artifact (variables, functions,
  indexes, the chatbot object itself) the project already has
- Propose the bridging approach: which chatbot objects Beat 4 extends this topic, which are new
- LLM: OpenAI (model id from the manifest; do not hardcode a specific id in the plan unless the
  manifest pins one)

**Invoke `/research`**: "What are current best practices for [this topic's core concept] with the OpenAI Python SDK and the Hugging Face / PyTorch / LangGraph / FAISS stack as of the current year?"

**Refutation**: Does any proposed name collide with the existing chatbot artifact? Are we re-implementing something the chatbot already has?

---

### Cycle 2 - Colab Environment and Dependencies

**Goal**: Lock a working install cell, verify all external resources.

- Lock the full `!pip install -q` line with the packages this topic needs, pinned to current
  stable versions (transformers, datasets, torch, pandas, peft, langgraph, faiss-cpu, openai -
  whichever apply). Bedrock SDK (boto3) only in the deploy topics.
- Verify the medical dataset URL / Hugging Face dataset id loads
- Confirm library import paths against current docs (openai, langgraph, faiss, peft APIs change -
  verify exact import syntax)
- Credential pattern: `getpass.getpass()` for the OpenAI key. Colab-specific notes (e.g. restart
  after a conflicting install) captured here.
- numpy compatibility: if a pin is needed for the torch/HF stack on Colab, confirm it by research
  rather than asserting it blindly.

**Invoke `/research`**: "What is the current stable version of [library] and is import path [path] still correct on Google Colab? Any known Colab install conflicts for this stack?"

**Refutation**: Are any import paths deprecated? Does the install order matter on Colab?

---

### Cycle 3 - Pedagogical Structure (the 4-Beat Arc for EVERY concept)

**Goal**: Design the 4-beat arc for each concept.

For EACH concept (2-4 per topic), plan these cells in order:

**Beat 1 - Problem**
- Markdown cell: section header + "here's what breaks without this" setup paragraph (first person)
  + an HTML-comment narration cue
- OPTIONAL code cell: a fully runnable naive/broken example, only if the pain is worth showing
  live (this is NOT a `# None` - it runs and produces the bad output)

**Beat 2 - Diagram (the primary teaching device)**
- Markdown cell containing EXACTLY this line:
  `<!-- DIAGRAM: <description of what the diagram shows> -->`
- Followed by 1-2 sentences saying what the diagram will illustrate
- The file will live at `plans/topic_<N>_<slug>/diagrams/<slug>.mmd` - reference it as:
  `[View diagram](../../plans/topic_<N>_<slug>/diagrams/<slug>.mmd)` (link, not embed)
- Name the diagram file slug in the plan so `/build-diagrams` can find it
- Every concept gets a diagram. This is where the concept is taught visually.

**Beat 3 - Lab simple = isolated demo**
- Markdown cell: lead-in ("isolated demo of <concept>") + HTML-comment narration cue
- Code cell: a small standalone example, teaching lines as bare `# None`. NOT the project.

**Beat 4 - Lab complex = the chatbot**
- Markdown cell: lead-in ("now we add this to our medical chatbot, using <prior artifact name>")
  + HTML-comment narration cue
- Code cell: bare `# None` teaching lines that advance the chatbot and REFERENCE the prior chatbot
  artifact by exact name

Every concept has all four beats. Build toward ONE chatbot capability added this topic.

In the plan file, for each diagram placeholder also record:
```
- Diagram slug: `<slug>.mmd`
- Diagram path: `plans/topic_<N>_<slug>/diagrams/<slug>.mmd`
- Description: <what it shows>
```
This is what `/build-diagrams` reads.

**Invoke `/research`**: "What are common gotchas when [doing this concept] with [library], and what is the clearest diagram to explain it?"

**Refutation**: Is every teaching code cell a bare `# None` (no leaked solution, no `# YOUR CODE`,
no numbered micro-steps that give away the answer)? Does each diagram description have enough
detail for `/build-diagrams` to produce it without guessing? Is Beat 3 genuinely isolated and Beat 4
genuinely the chatbot?

---

### Cycle 4 - Isolated-Demo vs Chatbot-Build Calibration

**Goal**: Make sure Beat 3 and Beat 4 are correctly differentiated and the project advances.

- Beat 3 (isolated demo): a minimal standalone illustration of the concept. Confirm it does NOT
  depend on the chatbot project and is small enough to fill live in a couple of minutes.
- Beat 4 (chatbot build): confirm it advances the medical chatbot and names the prior chatbot
  artifact by exact variable/function name. State the artifact carried IN and the artifact this
  topic produces OUT.
- For the SOLUTION notebook, note what the filled version of each `# None` cell will contain (the
  instructor's on-camera reference) so the builder can fill it correctly and runnably.

**Invoke `/research`**: "What production concerns or edge cases in [this concept] matter for a real chatbot, worth a take-home note?"

**Refutation**: Is Beat 4 truly building the chatbot, or is it just a second isolated demo? Does it
reference the prior artifact by exact name?

---

### Cycle 5 - Final Integration, Timing, Take-Homes

**Goal**: Verify everything fits, write sources and checklist.

- Verify the recording timing is reasonable for one topic (~20-40 min of filled content)
- Wrap-up cell names the chatbot capability built this topic and bridges to the next
- Lock optional deep-dive notebook outline if applicable
- Produce RESEARCH VALIDATED block: every source URL + specific fact extracted
- Produce VERIFICATION CHECKLIST for this topic

**Invoke `/research`**: "What are the most important production best practices for [this topic] worth mentioning in take-homes?"

**Refutation**: Any unsourced claims? Any un-verified library versions or dataset URLs?

---

## HARD GATE: Pre-Write Self-Check (MANDATORY before any Write call)

Before calling Write to create the plan file, you MUST print this self-check in chat
and verify every line passes. If any line fails, do NOT write the file - go back and fix it.

```
PRE-WRITE SELF-CHECK
--------------------
Cycle tracker all 5 checked [x]:          YES / NO
All 5 /research invocations confirmed:    YES / NO
Plan file path is plans/topic_N_slug.md:  YES / NO
No .ipynb files created:                  YES / NO
Every concept has all 4 beats:            YES / NO
Every teaching code cell is bare # None:  YES / NO
Beat 4 references prior chatbot artifact:  YES / NO
RESEARCH VALIDATED block has URLs:        YES / NO
VERIFICATION CHECKLIST present:           YES / NO
All cells have full content (not stubs):  YES / NO
AI-tells scan passed (no em/en dashes):   YES / NO
```

If every answer is YES: proceed to Write.
If any answer is NO: this is a FAILURE. Fix the failing items, re-run the missing cycles,
and re-check before attempting Write again. Do not write a partial plan.

---

## Plan File Structure

```markdown
# Topic <N>: <Title> - Cell-by-Cell Plan

## Context

<What the chatbot already does - concrete artifact names carried in>

<The key insight students leave with>

**Coordination with Topic <N-1>**: <one paragraph - which chatbot artifact carries in>
**Coordination with Topic <N+1>**: <one paragraph - what this topic hands forward>

**Key decisions:**
- **Environment**: Google Colab (Bedrock only in deploy topics)
- **LLM**: OpenAI (model id per manifest)
- **Library choices**: <transformers/datasets/torch/pandas/peft/langgraph/faiss as needed, pinned>
- **Dataset / source choices**: <medical dataset id or URL>
- **Chatbot artifact**: carried IN = <names>; produced OUT = <names>
- **Diagram index**: <one entry per concept>

## Deliverables

- **Exercise**: `exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb`
- **Solution**: `solutions/topic_<N>_<slug>/topic_<N>_<slug>.ipynb`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: <Concept> | 12 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~XX min** | |

---

# MAIN NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
<full content>
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
<content>
```

## Cell 2 - Code: Installs

```python
<actual pip install line for this topic's stack>
```

## Cell 3 - Code: Imports + OpenAI client + getpass

```python
<imports + OpenAI client + getpass for the key>
```

<continue for every cell - mark each teaching cell as bare # None>

---

# VERIFICATION CHECKLIST

- [ ] Topic title and learning objectives clear
- [ ] Colab setup: install + imports + OpenAI client + getpass, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, chatbot `# None`)
- [ ] Every concept has a diagram placeholder
- [ ] Every teaching code cell is a bare `# None` (no leaked solution)
- [ ] Beat 3 is an isolated demo; Beat 4 advances the chatbot
- [ ] Beat 4 references the prior chatbot artifact by exact name
- [ ] All dataset URLs / dataset ids verified working
- [ ] All library versions pinned to web-verified current stable
- [ ] Recording timing reasonable for one topic
- [ ] Bridges to next topic in wrap-up

---

# RESEARCH VALIDATED (Month Year)

1. <Source URL> - <specific fact extracted>
2. <Source URL> - <specific fact extracted>
```

---

## Non-Negotiables (Violating Any = Complete Failure, Start Over)

1. Path is always `plans/topic_<N>_<topic_slug>.md` - never anywhere else
2. No `.ipynb` files created
3. Every concept has all 4 beats: problem, diagram, isolated-demo `# None`, chatbot `# None`
4. Every teaching code cell is a bare `# None` - never `# YOUR CODE`, never a leaked solution,
   never a function-signature-only stub, never tiers
5. Every concept has a diagram placeholder (diagrams are the primary teaching device)
6. Beat 3 is an isolated demo; Beat 4 advances the medical chatbot and references the prior
   chatbot artifact by exact name
7. Setup cells (install, imports, OpenAI client, dataset load) are fully runnable
8. All dataset URLs / dataset ids verified before finalizing
9. Prior-topic continuity confirmed by opening the actual prior notebook
10. All 5 cycles completed and visible in chat. CYCLE TRACKER must show [x] for all 5
    AND /research invoked: YES for all 5 before any Write call.
    Partial completion = failure. Missing /research invocation = failure.
    The correct recovery is to go back and complete missing cycles, not skip ahead.
11. EVERY CYCLE MUST INVOKE THE /research SKILL. No exceptions. No substitutions.
    - Raw WebSearch calls do not count.
    - Raw WebFetch calls do not count.
    - "I already know this" does not count.
    - Only a Skill tool call with skill="research" satisfies this requirement.
    A cycle completed without /research is not a completed cycle.
12. The PRE-WRITE SELF-CHECK must be printed in chat and must show all YES before Write.
    If any field is NO, do not write. Fix it first.
13. ZERO AI-TELLS IN THE PLAN FILE: no em dashes, no en dashes, no Unicode multiplication,
    no emoji - plain ASCII only. Run a final pass before Write.

---

## Update plans/TOPICS.md

After writing the plan file, update `plans/TOPICS.md`:

1. Read `plans/TOPICS.md`
2. Find the entry for this topic (search for `## Topic <NN>`)
3. Change `- **Status**: not_started` to `- **Status**: planned`
4. Mark the first manifest checkbox as done: change `- [ ] Run` to `- [x] Run` for the research step

Use Edit (not Write) to make this targeted change - do not rewrite the whole file.

---

## Handoff

Once the plan file and TOPICS.md are updated, end with:

> Plan written to `plans/topic_<N>_<topic_slug>.md`. TOPICS.md updated: status -> planned.
>
> Next step: run `/build-topic-notebook <N>` to generate notebooks from this plan, 5 cells at a time with approval between batches.

Do not offer to run `/build-topic-notebook` yourself.

---

## Notebook Edit Protocol (awareness)

If this skill ends up editing notebook cells (not just reading them), follow
the canonical procedure in `~/.claude/NOTEBOOK_EDIT_PROTOCOL.md`: normalize
cell ids, size-gate the mechanism, locate cells by id + content, read back and
assert after every edit, and run the structural + static code gates. Blind
bulk index-based rewrites are forbidden.
