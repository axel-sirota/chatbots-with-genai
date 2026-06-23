# Session Handoff - MedAssist reference_app + per-module DoDs

Last updated: 2026-06-23

## STATUS: ALL 9 module DoDs DONE (committed)

Every course module has a committed, research-validated, by-video Definition of Done at
`reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`. The DoD phase is COMPLETE.

| Module | DoD file dir            | Validation |
|--------|------------------------|------------|
| 1      | module1/               | research-backed (7 real research plans in plans/module1/) |
| 2      | module2/               | enriched (mem0 Memory API, tool-calling schema) |
| 3      | module3/               | enriched (FAISS/ST, Pinecone+Haystack, DeepEval; FIX: LLMTestCase from deepeval.test_case) |
| 4      | module4/               | enriched (integration; no new libs; LiteLLM response_cost/token_counter for budget) |
| 5      | module5/               | enriched (PEFT LoRA SEQ_2_SEQ_LM + SEQ_CLS, HF trainers, Bedrock import vs SageMaker split) |
| 6      | module6/               | enriched (agent-as-tool invoke, langgraph-supervisor, Pydantic v2 contract) |
| 6.5    | module6_5/             | validated (Langfuse v3: CallbackHandler, @observe, propagate_attributes) - OPTIONAL module |
| 7      | module7/               | validated (HF Spaces: SDK + Docker Space, README frontmatter, Secrets; storage-bucket currency fix) |
| 8      | module8/               | validated (Docker->ECR->ECS/Fargate->ALB, Terraform, Grafana; TF house rules baked in) |

Recent commits: 50b7252 (m1+m2 scaffold/docs), ebda59a (skill), 0551634/01a9bd9/28e7514 (m3-m6),
d613347 (m2 enrich), 8d52e82 (m3-m6 enrich), caf726b (m6.5), 5cb4964 (m7+m8), plus HANDOFF updates.

## The model (authoritative)

- ONE canonical app at `reference_app/`, built PER MODULE in its own dir `reference_app/module<N>/`.
- Each DoD is BY VIDEO: every video states the code it adds to the `medassist` package + checklist
  V-rows, a summary table with a video TITLE column, a per-module rollup (M<N>-A..), optional epilogue.
- Module N inherits module N-1's finished app and grows the brain behind the SAME Gradio UI.
  GRADIO IS LIVE THROUGHOUT (Module 1 to the end); UI gets prettier/clearer each video.
- Build-then-slice: build the per-module app, THEN slice course before/after from it (builder phase).
- Enforcement: CHECKLIST ONLY (human boxes + a unit test per slice). No dod-gate script, no markers.
- TESTING RULE: manual via Gradio is the primary check every app-delta video. EXCEPTION: DeepEval
  videos (RAG eval/tune in M3, specialist-vs-generalist in M5) are automated measured tests.
- BUILD HAPPENS LATER, in the builder phase. We have ONLY written DoDs. No app code built yet
  (medassist is skeleton __init__.py only, in module1 dir).

## Canonical pipeline (in the skill + docs/10)

```
/run-research-module N  ->  /audit  ->  /iterative-app-building N  ->  /workflow-plan  ->  build
   per-video research       gate        research+outline -> DoD        cards / waves      builder phase
```

## The skill

`/iterative-app-building <module-number>` (`.claude/skills/iterative-app-building/skill.md`):
outline+research -> by-video DoD. DoD ONLY. Two gates: confirm video list, approve DoD. PRIMARY INPUT
is per-video research at `plans/module<N>/video_<K>.md` when present; else FALLBACK to outline +
focused per-video web-validation (warns). Web-validates every NEW library. Modules 2-8 were all
FALLBACK mode (only module1 has research).

## Open review item

Modules 7 and 8 DoDs were written single-shot by subagents WITHOUT the interactive GATE 1 video-list
confirmation (user said "do 7 and 8"). They follow the outlines faithfully and are committed, but the
two video lists have not been ratified by the user. Quick after-the-fact review is optional.
- m7 videos: v1 what-a-space-is (slide), v2 prepare-app, v3 create+push, v4 secrets, v5 hardware+
  persistence, v6 multi-user+uploads, v7 docker-space, v8 go-live-scored, + Bedrock-backed Space epilogue.
- m8 videos: v1 moving-parts (slide), v2 dockerize, v3 push-to-ECR, v4 terraform-basics, v5 network+
  cluster, v6 service+task+ALB, v7 secrets+IAM, v8 apply+go-live, v9 grafana, v10 update/rollback/
  teardown, v11 scored+observed, + in-account capstone epilogue (E1/E2/E3).

## Inherited symbols by module (reference by EXACT name)
- M1: config.get_settings, llm/client.chat, memory/conversation (SYSTEM_PROMPT, new_conversation,
  add_user, add_assistant), tools/web_search.web_search, tools/file_search.file_search,
  app.respond/demo/main.
- M2: agent/loop.run_loop, tools/schemas.tool_spec, agent/graph.build_agent (LangGraph
  create_react_agent), llm/client.chat -> litellm.completion, memory/mem0_store (remember/recall),
  tools/utilities (calculator, now, bmi), guardrails/policy (check_input, check_output),
  observability/trace.trace.
- M3: rag/embeddings (embed, cosine_sim), rag/faiss_store (build_index, search), rag/retrieve.retrieve
  (REPLACES keyword file_search on the agent), rag/remote (remote_retrieve), rag/local_upload
  (index_upload, retrieve_local), rag/compare.compare_sources, rag/eval.run_eval, rag/tune.sweep.
- M4: agent/medassist.build_medassist (ONE entry point + tool registry with OPTIONAL specialist
  slots), agent/system_prompt.SYSTEM_PROMPT, agent/policy.grounding_policy, agent/routing.route_source,
  memory/pii_filter.safe_to_remember, agent/budget.budget_guard, eval/probes.
- M5: specialists/ (baseline, data_summ, train_summarizer, summarizer, data_clf, train_classifier,
  classifier, compare_eval); fills M4 optional specialist slots (summarize/classify tools).
- M6: agents/ (struggle_probe, contract ResearchRequest/ResearchBrief, researcher build_researcher/
  research, delegate_policy.should_delegate, researcher_guard.guarded_research); chatbot calls
  researcher as a tool; cross-agent trace.
- M6.5: observability/langfuse_audit.audit_handler (Langfuse CallbackHandler across both agents).
- M7: deploy files (app.py entry, pinned requirements.txt, README Space frontmatter, Dockerfile for
  the Docker Space); deploys the inherited app, does not change the brain.
- M8: Dockerfile + deploy/build_and_push.sh + terraform/ (vpc, ecs_cluster, ecs_service, alb, iam,
  secrets, monitoring); deploys the inherited app to ECS/Fargate behind an ALB with Grafana.

## House rules in play
- Sequential tool calls only (no parallel batches in one block). Parallel AGENTS/subagents ARE OK.
- Plain ASCII, zero AI-tells (no em/en dash, no Unicode x, no bare --- in prose).
- Plan-first for non-trivial work; per-module DoD has STANDING approval but the skill still presents.
- Never delete in research/plan phase; absolute paths.
- Terraform (M8 build, later): init for new modules; plan -> gitignored terraform_plans/{datetime}.tfplan;
  apply on a saved plan; NEVER terraform destroy; NEVER delete .tfstate.

## Next phase (when ready)
The DoD phase is done. Next is EITHER /workflow-plan over a module's DoD to produce build cards/waves,
OR the builder phase: build the per-module app sequentially against its DoD (Module 1 first, since
every later module inherits it), then slice the course before/after materials. No app code exists yet.
The two superseded session plan files and other uncommitted prior work in `git status` are intentional
history; leave them unless asked.
