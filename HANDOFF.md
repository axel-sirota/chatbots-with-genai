# Session Handoff - MedAssist reference_app + per-module DoDs

Date: 2026-06-23

## The model we settled (authoritative)

- ONE canonical app at `reference_app/`, built PER MODULE in its own dir: `reference_app/module<N>/`.
- Each module has a BY-VIDEO Definition of Done at
  `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`:
  every video states the code it adds to the `medassist` package + checklist V-rows, a summary table
  with a video TITLE column, a per-module rollup, an optional Bedrock epilogue.
- Module N inherits module N-1's finished app and grows the brain behind the SAME Gradio UI.
  Gradio is LIVE THROUGHOUT (Module 1 to the end), and the UI gets prettier/clearer each video.
- Build-then-slice: build the app per module, THEN slice course before/after from it (later).
- Enforcement: CHECKLIST ONLY (human boxes + a unit test per slice). No dod-gate script, no markers.
- TESTING RULE: manual via Gradio is the primary check every app-delta video. EXCEPTION: DeepEval
  videos (RAG eval/tune) are automated measured tests.
- BUILD HAPPENS LATER, in the builder phase of the workflow. We are ONLY writing DoDs now.
  No app code is built yet (medassist is skeleton __init__.py only).

## The skill

`/iterative-app-building <module-number>` (committed `ebda59a`,
`.claude/skills/iterative-app-building/skill.md`): outline -> by-video DoD. DoD ONLY (no build, no
slice). Two gates: confirm video list, approve DoD. Web-validates each NEW library's API.
Reads: the module outline `new_version/plans/MedAssist_Module_<N>.md`, `docs/10-REFERENCE-APP-MODEL.md`,
`docs/02`/`docs/01`, `reference_app/DOD_TEMPLATE.md`, the prior module DoD, the manifest.

## Status of DoDs

- Module 1 DoD: DONE, committed `50b7252`. reference_app/module1/plans/DEFINITION_OF_DONE_module1.md
- Module 2 DoD: DONE, committed `50b7252`. (agent: loop->LangGraph, LiteLLM, mem0, tools, guardrails,
  observability, Gradio scorecard.)
- Module 3 DoD: DONE (RAG: embeddings -> FAISS -> retrieve tool replaces keyword file_search ->
  Pinecone/Haystack remote -> local upload -> compare -> DeepEval eval -> DeepEval tune). Written,
  NOT yet committed. reference_app/module3/plans/DEFINITION_OF_DONE_module3.md (248 lines, clean).
- Module 4 DoD: IN PROGRESS. Video list derived + presented (GATE 1), user said "rewrite it got
  weird format" - need to re-present the Module 4 video list table cleanly, then on confirm write
  the DoD. Module 4 = integration (one coherent agent). NO new libraries. Two flags to keep:
  (1) Module 5 specialists (summarizer/classifier) referenced in v3/v7 but built later -> register
  OPTIONAL specialist tool slots, v7 routing degrades to heuristic if classifier absent.
  (2) manual-Gradio testing throughout; v12 is the big Gradio scorecard.

## Module 4 video list (to re-present cleanly, then write DoD on confirm)

m4-v1 parts-to-system (slide, NO APP DELTA)
m4-v2 one-project-one-agent (consolidate to one agent entry point)
m4-v3 register-all-tools (attach web/local-RAG/remote-RAG/utilities + optional specialist slots)
m4-v4 tool-selection-descriptions (tighten tool name/description/args)
m4-v5 coherent-system-prompt (one structured SYSTEM_PROMPT: persona, scope, tool policy, refusals)
m4-v6 grounding-citation-policy (retrieve-first -> web-fallback -> cite)
m4-v7 routing-retrieval (route local/remote/web; classifier-assisted if present)
m4-v8 memory-rag-pii (mem0 keeps prefs, never stores PII from private files)
m4-v9 guardrails-whole-flow (guardrails wrap integrated agent in/out, every path)
m4-v10 end-to-end-trace (one trace across routing/retrieval/specialists/memory/model)
m4-v11 cost-latency-budget (measure + cap end-to-end cost/latency)
m4-v12 finished-medassist-scored (full probe set vs Module 1 baseline in Gradio)
m4-epilogue whole-medassist-bedrock (model + retrieval inside AWS account; optional)

## Remaining modules to DoD: 4 (in progress), 5, 6, 6.5, 7, 8.

## Inherited symbols by module (reference by EXACT name)
- M1 produces: config.get_settings, llm/client.chat, memory/conversation (SYSTEM_PROMPT,
  new_conversation, add_user, add_assistant), tools/web_search.web_search,
  tools/file_search.file_search, app.respond/demo/main.
- M2 adds: agent/loop.run_loop, tools/schemas.tool_spec, agent/graph.build_agent (LangGraph),
  llm/client.chat upgraded to litellm.completion, memory/mem0_store (remember, recall),
  tools/utilities (calculator, now, bmi), guardrails/policy (check_input, check_output),
  observability/trace.trace.
- M3 adds: rag/embeddings (embed, cosine_sim), rag/faiss_store (build_index, search),
  rag/retrieve.retrieve (REPLACES keyword file_search on the agent), rag/remote (Pinecone+Haystack,
  remote_retrieve), rag/local_upload (index_upload, retrieve_local), rag/compare.compare_sources,
  rag/eval.run_eval (DeepEval), rag/tune.sweep.

## House rules in play
- Sequential tool calls only (no parallel batches in one block).
- Plain ASCII, zero AI-tells (no em/en dash, no Unicode x, no bare --- in prose).
- Plan-first for non-trivial work; per-module DoD has STANDING approval but the skill still presents.
- Never delete in research/plan phase; absolute paths.

## Next action on resume
Re-present the Module 4 video list as a clean table (user said the last one was weird format),
confirm GATE 1, then write reference_app/module4/plans/DEFINITION_OF_DONE_module4.md via the skill
shape. Then commit Module 3 + Module 4 DoDs. Then modules 5, 6, 6.5, 7, 8.
