# Session Handoff - MedAssist reference_app + per-module DoDs

Last updated: 2026-06-24
Branch: main (ahead of origin by 26 commits; NOT pushed - user pushes)

================================================================================
## TL;DR
================================================================================
The DEFINITION-OF-DONE PHASE IS COMPLETE. All 9 course modules (1-8 + 6.5) have a committed,
research-validated, by-video Definition of Done, and the M7/M8 video lists are GATE-1 ratified.
A reusable skill `/iterative-app-building` produces these DoDs. NO application code is built yet
(that is the builder phase, later). Next phase: /workflow-plan a module's DoD, then build (Module 1
first). The `reference_app/module<N>/medassist` packages are skeleton `__init__.py` only.

================================================================================
## WHAT THIS PROJECT IS
================================================================================
Materials repo for the Dometrain course "MedAssist" (Let's Build It: Chatbots with Generative AI).
A video course that builds ONE medical-knowledge chatbot incrementally across 8 modules (+ optional
6.5). NOT a software product, NOT SDD/kryla. Work on main is fine.

================================================================================
## THE MODEL WE SETTLED (authoritative - this is the spine of everything)
================================================================================
- ONE canonical app at `reference_app/`, built PER MODULE in its own dir `reference_app/module<N>/`.
  Each module's app is a Python package `medassist/` that GROWS; module N starts as a copy of module
  N-1's finished app and adds to it.
- Each module has a BY-VIDEO Definition of Done at
  `reference_app/module<N>/plans/DEFINITION_OF_DONE_module<N>.md`. Every video section states the
  code it adds to `medassist/` + checklist V-rows. Plus: a summary table with a video TITLE column,
  a per-module rollup (M<N>-A..), and an optional Bedrock epilogue section.
- Module N inherits module N-1's app and references its symbols BY EXACT NAME. GRADIO IS LIVE
  THROUGHOUT (Module 1 to the end); the chat window is never removed/rebuilt, only the brain behind
  it grows, and the UI gets prettier/clearer each video.
- BUILD THEN SLICE: build the per-module app sequentially against its DoD, THEN carve each course
  video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as checkpoints.
  Course notebooks/slides are derived from those checkpoints later. Not invented up front.
- ENFORCEMENT: CHECKLIST ONLY (human-checkable boxes + a unit test per slice). No dod-gate script,
  no markers (this is not an SDD repo).
- TESTING RULE: manual via the Gradio UI is the PRIMARY check on every app-delta video. The ONLY
  EXCEPTION is DeepEval (M3 RAG eval/tune, M5 specialist-vs-generalist) which is automated/measured.

================================================================================
## THE CANONICAL PIPELINE (documented in the skill + docs/10)
================================================================================
```
/run-research-module N  ->  /audit  ->  /iterative-app-building N  ->  /workflow-plan  ->  build
   per-video research       gate        research+outline -> DoD        cards / waves      builder phase
```
We are between /iterative-app-building (done for all modules) and /workflow-plan + build.

================================================================================
## THE SKILL (built this session)
================================================================================
`/iterative-app-building <module-number | outline.md>`
File: `.claude/skills/iterative-app-building/skill.md` (committed ebda59a, upgraded 28e7514).
- Turns a module outline (+ research if present) into the by-video DoD. DoD ONLY: never builds code,
  never slices course folders. Writes exactly one file.
- PRIMARY INPUT: per-video research at `plans/module<N>/video_<K>.md` (from /run-research-module).
  When present -> research-backed mode. When absent -> FALLBACK: outline + focused per-video
  web-validation, and it WARNS. (Modules 2-8 were all fallback; only module1 has research.)
- Two human gates: confirm the video list (GATE 1), approve the DoD (GATE 2).
- Web-validates every NEW library before writing its V-rows (no framework patterns from memory).
- Reusable DoD template at `reference_app/DOD_TEMPLATE.md`.

================================================================================
## ALL 9 DoDs - DONE, COMMITTED, RATIFIED
================================================================================
| Module | file | lines | validation |
|--------|------|-------|------------|
| 1  | reference_app/module1/plans/DEFINITION_OF_DONE_module1.md   | 234 | research-backed (7 real research plans in plans/module1/) |
| 2  | reference_app/module2/plans/DEFINITION_OF_DONE_module2.md   | 347 | enriched: mem0 Memory API, tool-calling JSON schema |
| 3  | reference_app/module3/plans/DEFINITION_OF_DONE_module3.md   | 288 | enriched: ST/FAISS, Pinecone+Haystack, DeepEval (FIX: LLMTestCase from deepeval.test_case) |
| 4  | reference_app/module4/plans/DEFINITION_OF_DONE_module4.md   | 303 | enriched: integration, no new libs; budget via LiteLLM response_cost/token_counter |
| 5  | reference_app/module5/plans/DEFINITION_OF_DONE_module5.md   | 300 | enriched: PEFT LoRA SEQ_2_SEQ_LM + SEQ_CLS, HF trainers, Bedrock-import vs SageMaker split |
| 6  | reference_app/module6/plans/DEFINITION_OF_DONE_module6.md   | 260 | enriched: agent-as-tool invoke, langgraph-supervisor, Pydantic v2 contract |
| 6.5| reference_app/module6_5/plans/DEFINITION_OF_DONE_module6_5.md | 139 | validated: Langfuse v3 (CallbackHandler, @observe, propagate_attributes) - OPTIONAL module |
| 7  | reference_app/module7/plans/DEFINITION_OF_DONE_module7.md   | 407 | validated: HF Spaces (SDK + Docker Space, README frontmatter, Secrets; storage-bucket fix); RATIFIED |
| 8  | reference_app/module8/plans/DEFINITION_OF_DONE_module8.md   | 501 | validated: Docker->ECR->ECS/Fargate->ALB, Terraform, Grafana; TF house rules baked in; RATIFIED (11 videos) |

Module 7 ratified as-is (8 videos + Bedrock-backed Space epilogue).
Module 8 ratified as-is, 11 videos (4-way Terraform split v4-v7 + added v10 update/rollback/teardown kept).

================================================================================
## DOCS (the process handbook, committed)
================================================================================
docs/ has 12 files. Key ones:
- docs/10-REFERENCE-APP-MODEL.md - the CURRENT build model + canonical pipeline (supersedes the
  build half of docs/03 and docs/06, which have supersede pointers).
- docs/00..08 - the earlier research->audit->build handbook (research/audit phases still valid).
- docs/09-NEW-MODULE-FROM-SCRATCH.md - from-scratch runbook + /workflow-plan deep-dive.
- docs/diagrams/*.mmd - pipeline, artifact-model, worktree-swarm.

================================================================================
## INHERITED SYMBOLS BY MODULE (reference by EXACT name in build / later DoDs)
================================================================================
- M1: config.get_settings; llm/client.chat; memory/conversation (SYSTEM_PROMPT, new_conversation,
  add_user, add_assistant); tools/web_search.web_search; tools/file_search.file_search;
  app.respond/demo/main.
- M2: agent/loop.run_loop; tools/schemas.tool_spec; agent/graph.build_agent (LangGraph
  create_react_agent); llm/client.chat upgraded to litellm.completion; memory/mem0_store
  (remember/recall); tools/utilities (calculator, now, bmi); guardrails/policy (check_input,
  check_output); observability/trace.trace.
- M3: rag/embeddings (embed, cosine_sim); rag/faiss_store (build_index, search);
  rag/retrieve.retrieve (REPLACES keyword file_search on the agent); rag/remote (remote_retrieve);
  rag/local_upload (index_upload, retrieve_local); rag/compare.compare_sources; rag/eval.run_eval
  (DeepEval); rag/tune.sweep.
- M4: agent/medassist.build_medassist (ONE entry point + tool registry with OPTIONAL specialist
  slots); agent/system_prompt.SYSTEM_PROMPT; agent/policy.grounding_policy; agent/routing.route_source;
  memory/pii_filter.safe_to_remember; agent/budget.budget_guard; eval/probes.
- M5: specialists/ (baseline, data_summ, train_summarizer, summarizer, data_clf, train_classifier,
  classifier, compare_eval); fills M4 optional specialist slots (summarize/classify tools).
- M6: agents/ (struggle_probe; contract ResearchRequest/ResearchBrief; researcher build_researcher/
  research; delegate_policy.should_delegate; researcher_guard.guarded_research); chatbot calls
  researcher as a tool; cross-agent trace.
- M6.5: observability/langfuse_audit.audit_handler (Langfuse CallbackHandler across both agents).
- M7: deploy files (app.py entry, pinned requirements.txt, README Space YAML frontmatter, Dockerfile
  for the Docker Space). Deploys the inherited app; does not change the brain.
- M8: Dockerfile + deploy/build_and_push.sh + terraform/ (provider, backend, variables, vpc,
  ecs_cluster, ecs_service, alb, iam, secrets, monitoring, outputs). Deploys inherited app to
  ECS/Fargate behind an ALB with Grafana.

================================================================================
## CORPUS + STACK (manifest: plans/CORE_TECHNOLOGIES_AND_DECISIONS.md)
================================================================================
- Corpus: MedQA 18-textbook set, gitignored at assets/medical_textbooks/ (raw .txt NEVER committed;
  only .gitignore + README.md tracked). 18 .txt present locally (~85MB). Learner load path = HF
  mirror MedRAG/textbooks (Xiong et al. 2024, arXiv:2402.13178).
- LLM: OpenAI gpt-4o-mini, via LiteLLM from Module 2 on. Validated current APIs per module:
  OpenAI SDK 2.x, Gradio, sentence-transformers/FAISS, LiteLLM completion(), LangGraph
  create_react_agent (v1.0), mem0 Memory, PEFT LoRA, DeepEval, Langfuse v3, HF Spaces, Docker/ECR/
  ECS/Terraform/Grafana.

================================================================================
## SESSION COMMIT LOG (the work, newest first)
================================================================================
0692a44 docs: HANDOFF - M7+M8 video lists ratified
35599ca docs: HANDOFF - all 9 module DoDs done
5cb4964 dod: Module 7 (HF Spaces) + Module 8 (ECS/Terraform)
caf726b dod: Module 6.5 (optional Langfuse audit)
89f9058 docs: update HANDOFF (m1-6 done + enriched)
8d52e82 dod(m3-m6): research-enrichment pass (parallel subagents)
d613347 dod(m2): enrich (mem0 + tool schema)
28e7514 dod: Module 6 + skill upgrade to research-first + pipeline order
01a9bd9 dod: Module 5 (fine-tuned specialists)
0551634 dod: Module 3 (RAG) + Module 4 (integration)
ebda59a skill: iterative-app-building
50b7252 dod: Module 1 + Module 2 + reference_app scaffold + DOD template + reference-app-model docs
39ab498 workflow-plan(m1): cards + transitions for all 7 videos  [from the earlier research workflow]
20d5142 docs+engine: from-scratch module runbook + workflow-plan retarget
0b3326d docs: research -> audit -> build module workflow handbook
(earlier: the Module 1 research workflow - plans/module1/video_*.md + INDEX + tasks + transitions)

================================================================================
## EARLIER THIS SESSION (context for the artifacts already on disk)
================================================================================
- Built the docs/ handbook (research/audit/build workflow), the worktree-swarm runbook.
- Ran the Module 1 RESEARCH workflow: 7 per-video research plans at plans/module1/video_*.md (the
  only module with real research), an INDEX.md, and GATE-2 cards+transitions at
  plans/module1/tasks/ and plans/module1/transitions/. Hard-won fix: worktrees must be HEAD-based via
  .claude/skills/workflow-execute/scripts/worktree.sh (NOT the built-in isolation flag, which cut
  from a stale base). Batch parallel agents to dodge the Claude Max rate limit.
- LESSON (in docs/08): research/plan phase NEVER deletes. An agent once ran rm -rf ~/plans and
  destroyed unrelated files. Build agents create + commit only; absolute paths; no rm in prompts.
- Then PIVOTED to the reference_app per-module-DoD model (this is the current model above).

================================================================================
## HOUSE RULES IN PLAY
================================================================================
- Sequential tool calls only (no parallel batches in one response block). Parallel AGENTS/subagents
  ARE allowed and were used (m3-m6 and m7-m8 enrichment fanned out as subagents on disjoint files).
- Plain ASCII, zero AI-tells (no em/en dash, no Unicode multiplication sign, no bare --- in prose).
- Plan-first for non-trivial work. Per-module DoD has STANDING approval, but the skill still presents.
- Never delete in research/plan phase. Absolute paths. Python via .venv/bin/python3 (no venv exists
  in this repo yet - the reference_app modules will each get their own when built).
- Terraform (M8 build, later): init for new modules; plan -> gitignored
  terraform/terraform_plans/{datetime}.tfplan; apply on a SAVED plan; NEVER terraform destroy;
  NEVER delete .tfstate.
- Supabase: never login/push/pull (only create migrations). N/A so far.

================================================================================
## NEXT ACTION ON RESUME (pick one)
================================================================================
1. /workflow-plan over a module's DoD -> build cards/waves (turns a DoD into the runner's input).
2. BUILDER PHASE: build the per-module app sequentially against its DoD. MUST start with Module 1
   (every later module inherits its app). Each module: create its own venv + install the module's
   pinned deps, then build video-delta by video-delta, each slice tested green per the DoD, manual
   Gradio check per app-delta video (DeepEval where the DoD says so). No app code exists yet.
3. (optional) push the 26 commits to origin when ready (user pushes, not the agent).

The uncommitted files in `git status` (toolkit-retarget edits, superseded session plans like
plans/2026-06-22-*, ARTIFACTS_AND_INPUTS.md, .claude/workflows/, STUPID_CLAUDE.txt) are intentional
prior history - leave them unless asked.
