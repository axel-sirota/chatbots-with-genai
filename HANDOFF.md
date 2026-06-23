# Session Handoff - MedAssist reference_app + per-module DoDs

Last updated: 2026-06-23

## The model (authoritative)

- ONE canonical app at `reference_app/`, built PER MODULE in its own dir `reference_app/module<N>/`.
- Each module has a BY-VIDEO Definition of Done at
  `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`:
  every video states the code it adds to the `medassist` package + checklist V-rows, a summary table
  with a video TITLE column, a per-module rollup (M<N>-A..), an optional Bedrock epilogue.
- Module N inherits module N-1's finished app and grows the brain behind the SAME Gradio UI.
  GRADIO IS LIVE THROUGHOUT (Module 1 to the end); the UI gets prettier/clearer each video.
- Build-then-slice: build the per-module app, THEN slice course before/after from it (builder phase).
- Enforcement: CHECKLIST ONLY (human boxes + a unit test per slice). No dod-gate script, no markers.
- TESTING RULE: manual via Gradio is the primary check every app-delta video. EXCEPTION: DeepEval
  videos (RAG eval/tune in M3, specialist-vs-generalist in M5) are automated measured tests.
- BUILD HAPPENS LATER, in the builder phase of the workflow. We are ONLY writing DoDs now.
  No app code is built yet (medassist is skeleton __init__.py only, module1 dir).

## Canonical pipeline (in the skill + docs/10)

```
/run-research-module N  ->  /audit  ->  /iterative-app-building N  ->  /workflow-plan  ->  build
   per-video research       gate        research+outline -> DoD        cards / waves      builder phase
```

## The skill

`/iterative-app-building <module-number>` (`.claude/skills/iterative-app-building/skill.md`):
outline+research -> by-video DoD. DoD ONLY (no build, no slice). Two gates: confirm video list,
approve DoD. PRIMARY INPUT is per-video research at `plans/module<N>/video_<K>.md` when present; else
FALLBACK to outline + focused per-video web-validation (warns). Web-validates every NEW library.

## Status of DoDs (all committed)

- Module 1: DONE + research-backed (7 real research plans in plans/module1/). commit 50b7252.
- Module 2: DONE + enriched (mem0 Memory API, tool-calling schema). commit d613347.
- Module 3 (RAG): DONE + enriched (sentence-transformers/FAISS, Pinecone+Haystack, DeepEval;
  FIXED DeepEval import path: LLMTestCase is from deepeval.test_case). commit 8d52e82.
- Module 4 (integration): DONE + enriched (no new libs; LangGraph tool-selection via descriptions/
  args_schema; budget uses LiteLLM response_cost/usage/token_counter). commit 8d52e82.
- Module 5 (specialists): DONE + enriched (PEFT LoRA SEQ_2_SEQ_LM + SEQ_CLS, HF trainers, Bedrock
  Custom Model Import vs SageMaker split). commit 8d52e82.
- Module 6 (two agents): DONE + enriched (agent-as-tool invoke, langgraph-supervisor, Pydantic v2
  contract). commit 8d52e82.

NOTE: modules 2-6 are FALLBACK-mode DoDs (no plans/module<N>/ research exists; only module1 has it).
The enrichment pass web-validated their libraries directly into the DoDs.

## Remaining DoDs to write: 6.5 (Langfuse audit), 7 (HF Spaces deploy), 8 (ECS/Terraform deploy).
These introduce NEW libs (Langfuse; HF Spaces SDK; Docker/ECR/ECS/Terraform) so each needs real
web-validation. Can be fanned out as parallel subagents (disjoint files) like m3-m6 were.

## Inherited symbols by module (reference by EXACT name when writing later DoDs)
- M1: config.get_settings, llm/client.chat, memory/conversation (SYSTEM_PROMPT, new_conversation,
  add_user, add_assistant), tools/web_search.web_search, tools/file_search.file_search,
  app.respond/demo/main.
- M2: agent/loop.run_loop, tools/schemas.tool_spec, agent/graph.build_agent (LangGraph via
  create_react_agent), llm/client.chat upgraded to litellm.completion, memory/mem0_store
  (remember/recall), tools/utilities (calculator, now, bmi), guardrails/policy (check_input,
  check_output), observability/trace.trace.
- M3: rag/embeddings (embed, cosine_sim), rag/faiss_store (build_index, search), rag/retrieve.retrieve
  (REPLACES keyword file_search on the agent), rag/remote (Pinecone+Haystack, remote_retrieve),
  rag/local_upload (index_upload, retrieve_local), rag/compare.compare_sources, rag/eval.run_eval
  (DeepEval), rag/tune.sweep.
- M4: agent/medassist.build_medassist (ONE entry point + tool registry with OPTIONAL specialist
  slots), agent/system_prompt.SYSTEM_PROMPT, agent/policy.grounding_policy, agent/routing.route_source,
  memory/pii_filter.safe_to_remember, agent/budget.budget_guard, eval/probes.
- M5: specialists/ (baseline, data_summ, train_summarizer, summarizer, data_clf, train_classifier,
  classifier, compare_eval); fills M4 optional specialist slots (summarize/classify tools).
- M6: agents/ (struggle_probe, contract ResearchRequest/ResearchBrief, researcher build_researcher/
  research, delegate_policy.should_delegate, researcher_guard.guarded_research); chatbot calls
  researcher as a tool; cross-agent trace.

## House rules in play
- Sequential tool calls only (no parallel batches in one block). Parallel AGENTS/subagents ARE OK.
- Plain ASCII, zero AI-tells (no em/en dash, no Unicode x, no bare --- in prose).
- Plan-first for non-trivial work; per-module DoD has STANDING approval but the skill still presents.
- Never delete in research/plan phase; absolute paths.

## Next action on resume
Either: write DoDs for 6.5, 7, 8 (via /iterative-app-building, or parallel subagents), OR stop and
move to the builder phase / workflow-plan when ready. Modules 1-6 are fully DoD'd and validated.
The two superseded plan files and other uncommitted prior work in `git status` are intentional
history; leave them unless asked.
