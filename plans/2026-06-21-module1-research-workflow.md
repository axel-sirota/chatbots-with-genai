# Plan: Research Module 1 (all videos) as a worktree-isolated workflow

Date: 2026-06-21
Target repo: /Users/axelsirota/repos/chatbots-with-genai
Driver: /run-research-module 1 (this orchestrator), executing via the Workflow tool with one git
worktree per video for isolation. Axel authorized the workflow + worktree isolation this turn.
Authoritative model: repo CLAUDE.md (module -> video; before/after x app/notebooks/slides).

## GATE 1 - confirmed video list (Axel, this turn)
- Structure: FOLLOW DISK SCAFFOLD (6 videos + epilogue). video_2 merges source V2 first-call +
  V3 automation. (Axel: "Follow disk scaffold (6+epilogue)".)
- video_4 (memory): ADD A CONCEPT NOTEBOOK (source's diagram-first intent wins over the app-only
  scaffold). (Axel: "Add a concept notebook".) Scaffold gap: module_1/video_4 has no notebooks/
  sub-folder on disk; the research plan specifies the notebook and flags that /build-video 4 must
  create before/notebooks + after/notebooks.
- Execution: WORKFLOW + one git worktree per video. (Axel: "Workflow + worktree per video" and
  "all in a workflow with git worktree isolation".)

## Confirmed videos (continuity chain)
| id     | slug              | sub_folders            | app_artifact_in            | app_artifact_out                  |
|--------|-------------------|------------------------|----------------------------|-----------------------------------|
| m1-v1  | finished-demo     | slides                 | []                         | []                                |
| m1-v2  | first-call-automation | app, notebooks, slides | []                     | [medassist_script]                |
| m1-v3  | gradio-chat       | app, notebooks         | [medassist_script]         | [medassist_app]                   |
| m1-v4  | simple-memory     | app, notebooks         | [medassist_app]            | [medassist_app] (+memory+sysprompt)|
| m1-v5  | web-search-serper | app, notebooks, slides | [medassist_app]            | [medassist_app, web_search]       |
| m1-v6  | file-search       | app, notebooks, slides | [medassist_app, web_search]| [medassist_app, web_search, file_search] |
| epilogue | bedrock-same-calls | app, notebooks, slides | [medassist_app, web_search, file_search] | [same on Bedrock] |

## What each research plan must contain (Axel's "very descriptive" requirement)
Each plans/module1/video_<K>.md is RICHER than the default /run-research-video emits. Per video type:
- SLIDES videos (v1; v2/v5/v6/epilogue slide decks): the actual SLIDE CONTENT, slide by slide
  (title + body text + the Mermaid diagram each slide carries), not just an outline.
- NOTEBOOK videos (v2, v3, v4, v5, v6, epilogue): the concept notebook CELL BY CELL - every markdown
  lead-in, every <!-- on camera: --> cue, every code cell (the bare # None for before, the filled
  runnable code for after), and the <!-- DIAGRAM: --> placeholder per concept. Diagram-first.
- APP videos (v2..v6, epilogue): the EXACT app state in == before/app, the EXACT app state out ==
  after/app (files + what each contains), and a very descriptive "what we do this video" narrative
  of the slice added. Beat-4 continuity: app_artifact_in == prior app_artifact_out.
- DEMO video (v1): the on-camera tour script + the Mermaid roadmap diagram content.

## Execution (workflow, worktree per video)
1. (this session) Write this plan. DONE on save.
2. Workflow phases:
   - Phase A (parallel, one worktree per video): each agent works in its own git worktree
     (wf/module_1/research_video_<K>), runs /run-research-video <K> then /verify-research <K>,
     re-running until verify PASSES, injecting the "very descriptive" requirement above. Writes ONLY
     plans/module1/video_<K>.md (disjoint -> parallel-safe). 7 agents (v1..v6 + epilogue).
   - Phase B (1 agent, reconcile): pull every plans/module1/video_<K>.md back, check the continuity
     chain (video K app_artifact_in == video K-1 app_artifact_out, in order), AI-tells scan, and
     report any drift. Does NOT create cards (that is /workflow-plan, GATE 2, a later step).
3. (this session, after workflow) I write plans/module1/INDEX.md (orchestrator owns it) marking
   research+verified per video; card + build columns left unflipped.

## Worktree isolation note
Research worktrees only WRITE plans/module1/video_<K>.md (disjoint paths). They do NOT touch
module_1/ app/notebook/slide artifacts (that is /build-video, a later pass). So worktree isolation
here is belt-and-suspenders: it satisfies Axel's request and keeps each agent's git state clean, but
the write set is already disjoint by path.

## NOT in this pass
- No cards/transitions (that is /workflow-plan <module>, GATE 2 - a separate step after research).
- No notebooks/apps/slides built (that is /build-module / /build-video).
- The video_4 notebooks/ scaffold folders are NOT created here; flagged for /build-video 4.

## Verification at end of this pass
- plans/module1/video_1.md ... video_6.md + epilogue.md all exist and PASSED /verify-research.
- Continuity chain holds across all 7 (in == prior out).
- plans/module1/INDEX.md written, research+verified columns [x], card+build [ ].
- AI-tells clean (plain ASCII, no em/en dash, no unicode x, no bare ---) in every plan.
- No module_1/ artifact created; no cards created.
