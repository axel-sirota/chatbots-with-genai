---
name: workflow-plan
description: PLAN one course MODULE as a parallelizable swarm of topic builds. For the given module, runs /run-research-topic (+ /verify-research) for EVERY topic, then emits one task card + one transition prompt per topic into a plan/ directory that /workflow-execute consumes. Research is a HARD precondition for execution - this skill is the only thing that produces the cards the runner requires. Topics write to isolated files (exercises/topic_N_*, solutions/topic_N_*, plans/topic_N_*) so they fan out fully parallel with no merge conflicts. Two human gates: confirm the topic list, then approve the cards. Usage: /workflow-plan <module-number-or-slug>
argument-hint: "<module-number-or-slug>"
disable-model-invocation: false
user-invocable: true
---

# workflow-plan (course module planner)

The PLANNER half. Turns ONE course MODULE into a wave/swarm plan that `/workflow-execute` runs as a
parallel fleet of topic builds. One workflow per module.

The course structure this assumes:

```
module  ->  many topics  ->  each topic has its OWN research plan and its OWN notebook build
```

`$ARGUMENTS` = `<module-number-or-slug>`. The plan lands in `plans/module_<N>/`.

## What this skill does (the contract)

For the named module:
1. Determine the module's topic list (from `plans/TOPICS.md` and/or `initial_docs/outline`).
   **[HUMAN GATE 1]** show the topic list; the user confirms/edits it before any research runs.
2. For EVERY topic in the module, run `/run-research-topic <topic>` then `/verify-research <topic>`.
   This produces `plans/topic_<N>_<slug>.md` per topic. Research is MANDATORY and is the whole point
   of the planner - `/workflow-execute` REFUSES to run if these research plans / cards are missing.
3. Emit one **task card** + one **transition prompt** per topic so each build agent can work
   independently in its own git worktree.
4. Emit `plans/module_<N>/INDEX.md` summarizing the swarm.
   **[HUMAN GATE 2]** the user approves the cards before hand-off to the runner.

## Why there are no DDL / conflict mechanics here

In a software epic the planner must detect schema collisions because parallel tasks touch shared
files. In THIS course every topic owns disjoint files:

```
plans/topic_<N>_<slug>.md
plans/topic_<N>_<slug>/diagrams/*.mmd
exercises/topic_<N>_<slug>/topic_<N>_<slug>.ipynb
solutions/topic_<N>_<slug>/topic_<N>_<slug>.ipynb
```

No two topics write the same path, so the combine step is a trivial union and there is NO conflict
analysis to do. Topics are therefore a FULLY PARALLEL fan-out (one wave). The only ordering
constraint is conceptual continuity (Beat 4 of topic N references topic N-1's chatbot artifact by
exact name) - and that is satisfied at RESEARCH time (each topic's plan records the artifact it
carries in and out), NOT at build time, so the builds can still run in parallel from the same base.

## The output contract - `plans/module_<N>/`

```
plans/module_<N>/
  INDEX.md                       # the swarm summary: topic list, per-topic card+transition, run command
  tasks/topic_<N>.card.yaml      # one card per topic (the machine contract the runner reads)
  transitions/topic_<N>.md       # one transition/context prompt per topic (handed to each build agent)
```

(The per-topic RESEARCH plans live at their normal path `plans/topic_<N>_<slug>.md` - the cards point
to them.)

## The pipeline

### Step 1 - Determine the module's topics  [HUMAN GATE 1]
Read `plans/TOPICS.md` and `initial_docs/outline`. List the topics that belong to this module
(number, slug, one-line description, and which chatbot capability each adds). Show the list. The user
confirms or edits it. Do NOT run any research until ratified.

### Step 2 - Research every topic (MANDATORY)
For each confirmed topic, in topic order (so the chatbot-artifact continuity chain is well-defined):
1. Invoke `/run-research-topic <topic-number>` - this runs the 5 TDD research cycles and writes
   `plans/topic_<N>_<slug>.md`.
2. Invoke `/verify-research <topic-number>` - it must PASS. If it fails, fix the plan (or re-run
   research) before moving on. A topic with a failing research plan does NOT get a card.

Record, per topic, the chatbot artifact carried IN and produced OUT (read it from the topic plan's
Context section) so the cards capture the continuity chain.

### Step 3 - Emit one CARD per topic
Every topic becomes `plans/module_<N>/tasks/topic_<N>.card.yaml`:
```yaml
id: m<MODULE>-t<N>                       # stable
title: "Topic <N>: <Title>"
type: notebook
module: <MODULE>
topic: <N>
slug: <topic_slug>
research_plan: plans/topic_<N>_<slug>.md  # MUST exist + have passed /verify-research
build_command: "/build-topic-notebook <N>"
files_owned:                              # disjoint from every other topic -> parallel-safe
  - plans/topic_<N>_<slug>/diagrams/
  - exercises/topic_<N>_<slug>/
  - solutions/topic_<N>_<slug>/
chatbot_artifact_in:  [<names carried in from topic N-1>]
chatbot_artifact_out: [<names this topic produces>]
depends_on: []                            # builds are independent; continuity is encoded in the plan
dod:
  - "exercise + solution notebooks built, cell-for-cell identical except # None vs filled"
  - "every concept has all 4 beats (problem, diagram, isolated # None, chatbot # None)"
  - "every concept has a diagram placeholder; diagrams are the primary teaching device"
  - "Beat 4 references chatbot_artifact_in by exact name"
  - "setup cells fully runnable; teaching cells are bare # None in exercise, filled in solution"
  - "AI-tells scan clean; /verify-research-equivalent notebook checks pass"
```
Cards are a REVIEW ARTIFACT - the user ratifies them at Gate 2.

### Step 4 - Emit one TRANSITION prompt per topic
Every topic gets `plans/module_<N>/transitions/topic_<N>.md` - the self-contained context a build
agent needs to work in its own worktree with no other context:
- The topic number, slug, title, and its research plan path
- The chatbot artifact it carries IN (by exact name) and must produce OUT
- The exact instruction: run `/build-topic-notebook <N>` in BLANKET-GO mode (autonomous swarm:
  build straight through, no human 5-cell checkpoints), still running validation + the AI-tells scan
  at every batch
- The files it owns (and that it must touch ONLY those files)
- The self-verify it must pass before reporting done (AI-tells clean; exercise teaching cells are
  bare `# None`; solution teaching cells filled + runnable; cell-for-cell parity; Beat-4 continuity)

### Step 5 - Emit INDEX.md  [HUMAN GATE 2]
Write `plans/module_<N>/INDEX.md`: the module title, the topic list with each card + transition path,
a note that all topics are one parallel wave (disjoint files), the chatbot-artifact continuity chain
across topics, and the run command (`/workflow-execute plans/module_<N>`). Show it. The user approves
the cards before hand-off.

## Hand-off to the runner
When `plans/module_<N>/` is ratified AND every topic's `/verify-research` passed:
`/workflow-execute plans/module_<N>`. The runner reads the cards (research_plan, build_command,
files_owned, chatbot_artifact_in) - it does NOT re-derive them and it does NOT re-run research.

## Hard rules
1. **Two human gates** - confirm the topic list (G1), approve the cards (G2).
2. **Research is mandatory and happens HERE.** Every topic card points to a `plans/topic_<N>_<slug>.md`
   that exists and passed `/verify-research`. No research plan -> no card -> the runner refuses the topic.
3. **One card + one transition per topic.** The transition is self-contained (a swarm agent gets only
   its worktree + its transition).
4. **Topics are disjoint and parallel.** Do not invent cross-topic file dependencies; continuity is
   encoded in the plans (artifact in/out), satisfied at research time, so builds run in parallel.
5. **One workflow per module.** Do not mix topics from different modules in one plan dir.

## Reference
- The runner: `.claude/skills/workflow-execute/skill.md` (consumes this skill's `plans/module_<N>/` output).
- The per-topic research command: `.claude/commands/run-research-topic.md`.
- The per-topic research gate: `.claude/commands/verify-research.md`.
- The per-topic build command: `.claude/commands/build-topic-notebook.md`.
