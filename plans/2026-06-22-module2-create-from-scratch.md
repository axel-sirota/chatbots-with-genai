# Plan: Create Module 2 from scratch (research -> cards), proven swarm pattern

Date: 2026-06-22
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Source design: new_version/plans/MedAssist_Module_2.md (read, 12 videos + epilogue)
Reuses the verified pattern from: plans/2026-06-22-module1-research-worktree-via-helper.md

## Strategy (one shape, applied where it fits)

    agent does work (research a video, in its own worktree)
        -> gate reviews that work (/verify-research, 14 checks)
            -> orchestrator merges disjoint file to main (serial, conflict-free)
                -> cross-video audit of all on main (reconcile + AI-tells)
                    -> [later half] codex o3 adversarial audit

Per CLAUDE.md house rules: SEQUENTIAL tool calls in my own turns; the PARALLELISM
is the Workflow tool spawning agents (explicitly allowed). Batches of 3 (rate limit).

## PRECONDITION FIX (must clear before Phase A) -- BLOCKER

`git status` is NOT clean. Uncommitted edits exist to the EXACT swarm machinery:
  - .claude/skills/workflow-execute/scripts/worktree.sh
  - .claude/skills/workflow-execute/scripts/load_wave.py
  - .claude/skills/workflow-execute/scripts/gen_transition.py
  - .claude/skills/workflow-execute/scripts/migration_reconcile.py
  - .claude/skills/workflow-execute/skill.md
  - .claude/skills/workflow-plan/skill.md
  - .claude/commands/validate-notebooks.md

Research worktrees branch from COMMITTED HEAD (`git worktree add ... HEAD`), so agents
would inherit the OLD versions of these scripts -- the same stale-base class of bug that
broke runs v1/v2. FIX: review the diff, commit the machinery to main, re-verify HEAD clean.
(Untracked scratch files .claude-precompact.md, STUPID_CLAUDE.txt, ARTIFACTS_AND_INPUTS.md,
.worktree-snapshots/, .claude/workflows/, plans/2026-06-2x-*.md are harmless -- worktree
inherits HEAD so untracked files don't propagate either; leave or gitignore.)

## SCOPE (this session): Phase A -> Phase C, stop at GATE 2

Research half is PROVEN. Build half (Phase D) is unproven and is a SEPARATE session.
End state of this session = every Module 2 video has a verified research plan on main,
cards approved via /workflow-plan, INDEX.md current. Then hand off (do not auto-run build).

## Video list derived from the source design (for GATE 1 confirmation)

13 units (12 videos + 1 epilogue). Continuity chain in app-artifact order:

| id        | slug                    | concept                                  | sub_folders        |
|-----------|-------------------------|------------------------------------------|--------------------|
| m2-v1     | what-is-an-agent        | slide: chatbot vs agent (loop)           | slides             |
| m2-v2     | pure-python-loop        | hand-built reason/act/observe loop       | app,notebooks,slides |
| m2-v3     | web-search-tool         | expose serper as a tool, run in loop     | app,notebooks,slides |
| m2-v4     | second-tool-routing     | file_search as 2nd tool; agent routes    | app,notebooks,slides |
| m2-v5     | langgraph-react         | rebuild loop as LangGraph react agent    | app,notebooks,slides |
| m2-v6     | litellm-swap            | route model calls via LiteLLM            | app,notebooks,slides |
| m2-v7     | mem0-memory             | persistent summarized memory with mem0   | app,notebooks,slides |
| m2-v8     | small-tools             | calculator / datetime / BMI helpers      | app,notebooks,slides |
| m2-v9     | safety-guardrails       | input/output guardrails, refuse-diagnose | app,notebooks,slides |
| m2-v10    | errors-retries-limits   | error handling, backoff, iteration cap   | app,notebooks,slides |
| m2-v11    | observability-tracing   | tracing dashboard for a run              | app,notebooks,slides |
| m2-v12    | gradio-score            | run full agent in Gradio, score vs M1    | app,notebooks      |
| m2-epilogue | bedrock-via-litellm   | point LiteLLM at Claude on Bedrock       | app,notebooks,slides |

Continuity chain to assert (in == prior out):
v1 in[] out[] (slide) -> v2 in[medassist_app from M1] out[+agent_loop]
-> v3 out[+web_search tool] -> v4 out[+file_search tool, routing]
-> v5 out[langgraph react, same tools] -> v6 out[+litellm] -> v7 out[+mem0]
-> v8 out[+small tools] -> v9 out[+guardrails] -> v10 out[+error handling]
-> v11 out[+tracing] -> v12 out[gradio scored] -> epilogue out[same, on Bedrock].
NOTE v2 app_artifact_in is Module 1's final after/app (file_search agent). The reconcile
must check the M1->M2 seam, not just within-module.

## PHASE A -- RESEARCH (/run-research-module 2)

A0. Clear the precondition (commit machinery; verify HEAD clean, worktree list = only main).
A1. (done above) Read source design; derive ordered video list + continuity chain.
A2. GATE 1: confirm the 13-row video list with Axel. Do not start research until confirmed.
A3. Research swarm via Workflow tool, BATCHES OF 3 (rate-limit safe). Each agent, as step 1:
      bash .claude/skills/workflow-execute/scripts/worktree.sh up video_<K> module_2
      cd <repo>/wf/module_2/video_<K>
      /run-research-video <K>     (5 TDD cycles, /research each)
      /verify-research <K>        (must PASS, 14 checks)
      commit plans/module2/video_<K>.md on wf/module_2/video_<K>; NO push, NO merge.
    Agents CREATE ONLY, never delete (Lesson 4). Batches: [v1,v2,v3][v4,v5,v6][v7,v8,v9]
    [v10,v11,v12][epilogue]. parallel() barrier per batch. NO built-in isolation flag.
    Fallback if a batch trips the rate limit: drop to fully sequential.
A4. Orchestrator (me, serial) merges each disjoint plans/module2/video_<K>.md to main via
      git checkout wf/module_2/video_<K> -- plans/module2/video_<K>.md ; commit.
    Then worktree.sh down video_<K> (GUARDED teardown) for each.
A5. Write plans/module2/INDEX.md (research[x] verified[x], card[ ] build[ ]).

## PHASE B -- AUDIT (gates, mostly inside A)

- per-plan /verify-research already gated in A3.
- cross-video reconcile (1 read-only agent on main): continuity chain holds in order,
  K.in == (K-1).out, INCLUDING the M1->M2 seam; sub_folders correct; corpus refs; AI-tells.
- on any break: re-run THAT video only, never fabricate.
- Output: all 13 plans verified + chain proven on main.

## PHASE C -- CARDS (/workflow-plan 2) [GATE 2]

- emits plans/module2/tasks/video_<K>.card.yaml (disjoint files_owned) + transitions/video_<K>.md
- load_wave.py --json must show overlaps == {} and problems == [].
- GATE 2 (lives in /workflow-plan): approve the cards.
- update INDEX card column [x].
- Output: cards + transitions; INDEX research/verified/card all [x], build [ ].

## STOP HERE. Hand off:
> Module 2 researched + carded. Next: /build-module 2 (Phase D, separate session, unproven --
> do ONE /build-video first as the shakeout; build skills may still ref old topic/Colab model).

## NOT in this pass
No app/notebook/slides/diagrams built. No codex build audit. Corpus never committed.

## Verification at end of session
- All 13 plans on main; each PASSED /verify-research; continuity chain holds (incl M1 seam).
- git worktree list = only main (all video worktrees torn down).
- cards present, overlaps=={}, problems==[]; INDEX up to date. AI-tells clean.

## Validated this turn (pre-planning protocol)
1. git-scm: `git worktree add ... HEAD` branches from committed HEAD; uncommitted working-tree
   changes do NOT propagate to the new worktree -> hence the machinery-commit precondition.
2. Local worktree.sh line 56 = `git worktree add "$WT" -b "$BR" HEAD` (HEAD-based, correct).
3. Module 1 INDEX confirms research+verified done, card+build never run (matches the caveat).
4. build-video.md / build-module.md still carry a few colab/topic/week refs -> Phase D shakeout
   expected, which is why Phase D is out of scope this session.
