# Transition - Module 6 Video 5: Give the Chatbot a Delegate-to-Researcher Tool

You are a build agent for ONE video. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m6-v5
- slug: delegate-to-researcher-tool
- title: Give the Chatbot a Delegate-to-Researcher Tool
- research plan (read it first, it is the cell-by-cell skeleton): plans/module6/video_5.md

## Continuity (app artifacts)
- app_artifact_in:  [medassist.agents.researcher.research, medassist.agents.researcher.build_researcher, medassist.agents.contract.ResearchRequest, medassist.agents.contract.ResearchBrief, medassist.agent.medassist.build_medassist, medassist.agent.medassist.default_tools, medassist.tools.schemas.tool_spec, medassist.observability.trace, config]
  (carried IN == Video 4 after/app: the v4 researcher research + build_researcher, the v3 contract
  types, plus the inherited Module 4/5 spine the chatbot reuses by exact name. before/app of this
  video equals Video 4 after/app byte-for-byte.)
- app_artifact_out: [medassist.agents.medassist.delegate_to_researcher, medassist.agents.medassist.delegate_to_researcher_tool, medassist.agents.medassist.delegate_to_researcher_spec, medassist.agents.medassist.build_chatbot]
  (this video adds ONE new file, medassist/agents/medassist.py, exposing the four symbols above:
  the plain delegate callable, the @tool wrapper the react agent calls, the tool_spec by exact name,
  and build_chatbot = the inherited build_medassist agent with the delegate tool appended.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_6/video_5/before/
- module_6/video_5/after/
- plans/module6/video_5/diagrams/

## What to do
1. Read plans/module6/video_5.md fully.
2. Run /build-video 5 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 4 after/app byte-for-byte; after/app adds medassist/agents/medassist.py with
   delegate_to_researcher + _format_brief + delegate_to_researcher_tool + delegate_to_researcher_spec
   + build_chatbot. In this video the delegate body simply calls research (the v4 researcher); it does
   NOT add the v6 policy gate, the v7 model_dump round-trip, the v8 guard, or the v9 delegate span.
   Build the concept notebook (before = bare # None teaching cells, after = filled + runnable) and the
   before/slides deck exactly per the plan, with the one diagram chatbot-delegates-to-researcher.

## Self-verify before reporting done
- before/app == Video 4 after/app byte-for-byte (the carried-IN app is unchanged).
- after/app imports + smoke-runs; after/app produces the four app_artifact_out symbols by exact name
  in medassist/agents/medassist.py.
- Beat 4 references the app_artifact_in symbols by exact name: delegate_to_researcher calls
  medassist.agents.researcher.research; it builds a medassist.agents.contract.ResearchRequest and
  consumes a medassist.agents.contract.ResearchBrief; delegate_to_researcher_spec calls
  medassist.tools.schemas.tool_spec; build_chatbot calls medassist.agent.medassist.build_medassist
  and default_tools and appends the delegate tool.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, contract, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT commit, push, merge, or switch branches. The orchestrator commits. Leave the files in place.
- Sequential tool calls only. Never touch files outside the three owned paths above; create only.
