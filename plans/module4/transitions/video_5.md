# Transition - Module 4 Video 5: One Coherent System Prompt

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m4-v5
- slug: coherent-system-prompt
- title: One Coherent System Prompt
- research plan (read it first, it is the cell-by-cell skeleton): plans/module4/video_5.md

## Continuity (app artifacts)
- app_artifact_in:
  - medassist.agent.medassist.build_medassist   (the one entry point, from video 2)
  - medassist.agent.medassist.default_tools      (returns the tightened structured tools, from video 4)
  - medassist.tools.agent_tools                  (the structured @tool wrappers, from video 4)
  - medassist.memory.conversation.SYSTEM_PROMPT  (the Module 1 persona fragment, superseded for the agent here)
- app_artifact_out:
  - medassist.agent.system_prompt.PERSONA        (new module; the persona section constant)
  - medassist.agent.system_prompt.SCOPE          (the scope section constant)
  - medassist.agent.system_prompt.TOOL_POLICY    (the tool-policy section constant)
  - medassist.agent.system_prompt.REFUSALS       (the refusals section constant)
  - medassist.agent.system_prompt.SYSTEM_PROMPT  (the assembled brief = "\n\n".join of the four sections)
  - medassist.agent.medassist.build_medassist    (re-wired to pass system_prompt.SYSTEM_PROMPT to build_agent)

before/app of this video equals video 4 after/app byte-for-byte. The OUT adds ONE new module
(agent/system_prompt.py) and changes ONE line of wiring in agent/medassist.py (build_medassist now
passes prompt=SYSTEM_PROMPT). No tool, RAG source, guardrail, signature, app.py, or graph.py change.
The Module 1 memory.conversation.SYSTEM_PROMPT stays in place untouched (still the bare-chatbot
baseline used by the video 12 scorecard); it is superseded only as the agent's steering string.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_4/video_5/before/
- module_4/video_5/after/
- plans/module4/video_5/diagrams/

## What to do
1. Read plans/module4/video_5.md fully.
2. Run /build-video 5 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 4 after/app byte-for-byte; after/app adds medassist/agent/system_prompt.py
   (PERSONA, SCOPE, TOOL_POLICY, REFUSALS, SYSTEM_PROMPT) and re-wires build_medassist() to pass
   SYSTEM_PROMPT to build_agent. Build the concept notebook (before = bare # None teaching cells,
   after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 4 after/app, byte-for-byte (the carried-forward chain; do not re-slice or guess).
- after/app imports and runs: python -c "import medassist" succeeds; build_medassist() passes
  prompt=SYSTEM_PROMPT (equals system_prompt.SYSTEM_PROMPT, differs from memory.conversation.SYSTEM_PROMPT).
- Beat 4 references the prior app artifacts by exact name: build_medassist, default_tools, build_agent,
  and memory.conversation.SYSTEM_PROMPT (the fragment superseded for the agent).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (install, imports, getpass) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_4/video_5 plans/module4/video_5 && git commit.
