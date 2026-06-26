# Transition - Module 6 Video 4: Build the Researcher Agent in Isolation

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v4
- slug: researcher-in-isolation
- title: Build the Researcher Agent in Isolation
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_4.md

## Continuity (app artifacts)
- app_artifact_in:
  - medassist.agents.contract.Citation
  - medassist.agents.contract.ResearchRequest
  - medassist.agents.contract.ResearchBrief
  - medassist.agents.contract.ResearchBrief.cited_sources
  (this equals Video 3 app_artifact_out byte-for-byte; before/app == Video 3 after/app. The researcher
  ALSO imports these inherited tool/model symbols, which were already in the spine before Video 3:
  web_search and _model_string from medassist.agent.graph, remote_retrieve from medassist.agent.medassist,
  and trace from medassist.observability. They are carried IN as part of the inherited app, not produced
  by Video 3, so they are not repeated in this IN list.)
- app_artifact_out:
  - medassist.agents.researcher.RESEARCHER_PROMPT
  - medassist.agents.researcher.RESEARCHER_TOOLS
  - medassist.agents.researcher.build_researcher
  - medassist.agents.researcher.research
  (one new file, medassist/agents/researcher.py, a SIBLING of agents/contract.py and
  agents/struggle_probe.py. It also defines a module-level helper _citations_from_messages used by
  research(); the four public symbols above are the artifact surface. Nothing inherited is touched: the
  chatbot agent, tools, RAG, routing, memory, guardrails, UI, and config are unchanged and Gradio keeps
  running. This video builds the researcher in ISOLATION; it does NOT wire delegation - that is Video 5.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_4/before/
- module_6/video_4/after/
- plans/module6/video_4/diagrams/

## What to do
1. Read plans/module6/video_4.md fully.
2. Run /build-video 4 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 3 after/app byte-for-byte (the agents package with contract.py and
   struggle_probe.py and the inherited Module 2-5 spine). after/app adds ONE file,
   medassist/agents/researcher.py, defining RESEARCHER_PROMPT, RESEARCHER_TOOLS, build_researcher(),
   the _citations_from_messages() helper, and research(request: ResearchRequest) -> ResearchBrief,
   matching reference_app/module6/medassist/agents/researcher.py. The researcher is its own
   create_react_agent over the inherited web_search + remote_retrieve tools, runs stateless per .invoke,
   and research() parses the run into a typed, cited ResearchBrief. Build the concept notebook
   (before = bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly
   per the plan. This video builds the researcher in isolation only; it does NOT register the chatbot's
   delegate tool (video 5) and does NOT add the delegation policy (video 6).

## Self-verify before reporting done
- before/app == Video 3 after/app byte-for-byte (sequential-chain continuity).
- after/app imports + smoke-runs; researcher.py builds a researcher and research() returns a valid
  ResearchBrief with citations on a fixture run (model + tools mocked, no live call).
- after/app produces the app_artifact_out by exact name (medassist.agents.researcher.RESEARCHER_PROMPT,
  RESEARCHER_TOOLS, build_researcher, research).
- Beat 4 references the app_artifact_in by exact name: research(request: ResearchRequest) -> ResearchBrief
  consumes the Video 3 contract types (ResearchRequest in, ResearchBrief out, Citation in the brief),
  and researcher.py imports web_search and _model_string from medassist.agent.graph, remote_retrieve from
  medassist.agent.medassist, and trace from medassist.observability - all by exact name.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key load) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app (the remote corpus is reached only via the
  inherited remote_retrieve tool; no new dataset load this video).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_6/video_4 plans/module6/video_4 && git commit.
