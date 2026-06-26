# Transition - Module 4 Video 3: Register All the Tools on One Agent

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v3
- slug: register-all-tools
- title: Register All the Tools on One Agent
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_3.md

## Continuity (app artifacts)
- app_artifact_in:  [build_medassist, run_medassist, build_agent, DEFAULT_TOOLS, _format_passages, remote_retrieve, web_search, retrieve, retrieve_local, calculator, now, bmi]
  (== Video 2 after/app: the one entry point build_medassist + run_medassist, app.respond driving them,
  the Module 3 build_agent + DEFAULT_TOOLS + _format_passages, the rag.remote.remote_retrieve store
  function, and the tool functions web_search / retrieve / retrieve_local / calculator / now / bmi)
- app_artifact_out: [remote_retrieve, default_tools, build_medassist]
  (the NEW agent-tool remote_retrieve wrapper over rag.remote.remote_retrieve, the NEW default_tools()
  helper returning the full plain-list tool set, and build_medassist(tools=None, specialists=None)
  extended to register the full set plus optional specialist slots, all in agent/medassist.py)

Note: app_artifact_out reuses the name remote_retrieve for the NEW agent-tool WRAPPER in
agent/medassist.py; the inbound remote_retrieve is the inherited rag.remote.remote_retrieve store
function the wrapper calls. Same name, two layers.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_3/before/
- module_4/video_3/after/
- plans/module4/video_3/diagrams/

## What to do
1. Read plans/module4/video_3.md fully.
2. Run /build-video 3 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 2 after/app byte-for-byte; after/app grows the SAME build_medassist() in
   agent/medassist.py to add the remote_retrieve agent-tool wrapper, the default_tools() helper, and
   the filled build_medassist(tools=None, specialists=None) body that appends specialists only if
   present. For THIS video's slice default_tools() returns the plain inherited tool functions
   (web_search, retrieve, remote_retrieve, retrieve_local, calculator, now, bmi); the structured
   tools.agent_tools set is Video 4's job, not this one. No change to app.py, graph.py, the RAG
   modules, guardrails, memory, config, or the LiteLLM client. Build the concept notebook (before =
   bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the
   plan.

## Self-verify before reporting done
- before/app == Video 2 after/app byte-for-byte.
- after/app runs (imports + smoke-runs); the bot still answers through run_medassist, now reaching
  more tools.
- after/app produces app_artifact_out by exact name: remote_retrieve (the agent-tool wrapper),
  default_tools, and build_medassist(tools=None, specialists=None) registering the full set + slots.
- Beat 4 references app_artifact_in by exact name: build_medassist (Video 2), build_agent and
  _format_passages (Module 3 graph), rag.remote.remote_retrieve, and the tool functions web_search /
  retrieve / retrieve_local / calculator / now / bmi.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, key via getpass,
  stand-in @tool functions) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches, do NOT commit. The orchestrator commits.
- Sequential tool calls only. Never delete or touch files outside the three owned paths; create only.
