# Transition - Module 6 Video 3: Design the Two-Agent Split

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v3
- slug: design-two-agent-split
- title: Design the Two-Agent Split
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_3.md

## Continuity (app artifacts)
- app_artifact_in:
  - medassist.agents.struggle_probe.deep_probe
  - medassist.agents              (the agents package added in Video 2)
  - medassist.agent.medassist.build_medassist
  - medassist.agent.graph.build_agent
  - medassist.tools.web_search.web_search
  - medassist.rag.remote.remote_retrieve
  - medassist.tools.schemas.tool_spec
  - medassist.observability.trace.trace
  - medassist.agent.budget.budget_guard
  - medassist.app.respond
  - config
  (this equals Video 2 app_artifact_out byte-for-byte; before/app == Video 2 after/app)
- app_artifact_out:
  - medassist.agents.contract.Citation
  - medassist.agents.contract.ResearchRequest
  - medassist.agents.contract.ResearchBrief
  - medassist.agents.contract.ResearchBrief.cited_sources
  (one new file, medassist/agents/contract.py, a SIBLING of agents/struggle_probe.py; nothing
  inherited is touched. The agent, tools, RAG, routing, memory, guardrails, UI, and config are
  unchanged and Gradio keeps running.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_3/before/
- module_6/video_3/after/
- plans/module6/video_3/diagrams/

## What to do
1. Read plans/module6/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 2 after/app byte-for-byte (the agents package with struggle_probe.py and the
   inherited Module 2-5 spine). after/app adds ONE file, medassist/agents/contract.py, defining
   Citation, ResearchRequest, and ResearchBrief (with cited_sources()) as Pydantic v2 BaseModel
   subclasses, matching reference_app/module6/medassist/agents/contract.py. Build the concept
   notebook (before = bare # None teaching cells, after = filled + runnable) and the before/slides
   deck exactly per the plan. This video defines the types only; it does NOT build the researcher
   (video 4) and does NOT wire delegation (video 5/7).

## Self-verify before reporting done
- before/app == Video 2 after/app byte-for-byte (sequential-chain continuity).
- after/app imports + smoke-runs; the new contract.py validates a well-formed ResearchRequest and
  ResearchBrief and rejects a malformed brief with pydantic.ValidationError.
- after/app produces the app_artifact_out by exact name (medassist.agents.contract.Citation,
  ResearchRequest, ResearchBrief, ResearchBrief.cited_sources).
- Beat 4 references the app_artifact_in by exact name: contract.py is a sibling of
  medassist.agents.struggle_probe (the Video 2 felt-pain probe) inside the same medassist.agents
  package, and the new types are exactly what video 4's research(request: ResearchRequest) ->
  ResearchBrief will consume.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (this video uses NO corpus; design/types only).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_3 plans/module6/video_3 && git commit.
