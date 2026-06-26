# Module 4 build brief (TRANSITION) 🎬

This is the per-module build brief for MedAssist Module 4. It describes HOW the module gets built,
one video at a time, by the runnable workflow `.claude/workflows/build-module4.workflow.js`. It
authors nothing itself: it is the map the build loop follows.

## Module identity

- Module number: 4
- Title: Integrating MedAssist into One Coherent System (Module 4 slice of the MedAssist app)
- Worktree: `wf/module_4` (absolute: `/Users/axelsirota/repos/chatbots-with-genai/wf/module_4`)
- Branch: wf/module_4 (the branch checked out in this worktree on disk; commits land here via git -C the worktree)
- Video count: 13 (v1 through v12, plus the epilogue)

Module 4 inherits the finished Module 3 app (LangGraph react agent via LiteLLM, mem0 memory,
guardrails, observability, all RAG sources, Gradio UI) and folds the scattered parts from Modules 2
and 3 into ONE coherent agent. It solves the problems that only appear once everything runs together:
tool selection across many tools, a single system prompt, source routing, grounding and citation
policy, memory vs PII, whole flow guardrails, end to end tracing, and a cost and latency budget.
Gradio stays the live front end the whole way; each video makes the integrated bot more coherent and
the same chat window clearer.

## The ordered video list

The order below is continuity order (the build order). For each video K: id, slug, title,
sub_folders, app_artifact_in to app_artifact_out, and the DoD declared files and symbols that define
this video's delta (what `slice_gate.py` checks the slice against). v1 is slides-only and carries no
app; v2 is the genesis app video (its before/app is the finished Module 3 app); the epilogue is the
last video. The declared sets below are SEEDS; the audit agent re-extracts the authoritative set from
the DoD section at run time.

### v1  id m4-v1  slug parts-to-system

- Title: From Parts to a System
- sub_folders: [slides]
- App: NO APP DELTA. before/app == after/app == the finished Module 3 app. prev = 0.
- app_artifact_in to out: full Module 3 surface in, full Module 3 surface out (unchanged).
- DoD declared files: (none)
- DoD declared symbols: (none)
- Note: slides-only concept video (the integration problem, making the parts cooperate in one
  codebase). Build before/slides only; create no app folders.

### v2  id m4-v2  slug one-project-one-agent

- Title: One Project, One Agent
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (the Module 3 surface: build_agent, run_agent, DEFAULT_TOOLS, public_retrieve,
  remote_retrieve, retrieve_local, web_search, tool_spec, calculator, now, bmi, check_input,
  check_output, chat, trace, mem0_store, SYSTEM_PROMPT, get_settings, respond) to app_artifact_out
  (build_medassist, run_medassist, respond). prev = 1 (genesis: v1 has no after/app; before/app[v2] =
  the finished Module 3 app).
- DoD declared files: medassist/agent/medassist.py, medassist/app.py, tests/unit/test_agent_medassist.py
- DoD declared symbols: build_medassist, run_medassist, respond

### v3  id m4-v3  slug register-all-tools

- Title: Register All the Tools on One Agent
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (build_medassist, run_medassist, build_agent, DEFAULT_TOOLS, remote_retrieve,
  web_search, retrieve, retrieve_local, calculator, now, bmi) to app_artifact_out (remote_retrieve,
  default_tools, build_medassist with web + local-RAG + remote-RAG + utilities registered, plus the
  optional specialist slots). prev = 2.
- DoD declared files: medassist/agent/medassist.py, tests/unit/test_agent_medassist.py
- DoD declared symbols: default_tools, build_medassist

### v4  id m4-v4  slug tool-selection-descriptions

- Title: Fixing Tool Selection with Better Descriptions
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (remote_retrieve, default_tools, build_medassist) to app_artifact_out
  (agent_tools as structured @tool(args_schema=...) wrappers for retrieve, remote_retrieve,
  retrieve_local, web_search, calculator, now, bmi; default_tools rebuilt from them). prev = 3.
- DoD declared files: medassist/tools/agent_tools.py, medassist/tools/schemas.py,
  tests/unit/test_tools_agent_tools.py
- DoD declared symbols: agent_tools, retrieve, remote_retrieve, retrieve_local, web_search,
  calculator, now, bmi, default_tools

### v5  id m4-v5  slug coherent-system-prompt

- Title: One Coherent System Prompt
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (build_medassist, default_tools, agent_tools, the Module 1
  memory.conversation.SYSTEM_PROMPT) to app_artifact_out (system_prompt.PERSONA, .SCOPE,
  .TOOL_POLICY, .REFUSALS, .SYSTEM_PROMPT; build_medassist now uses this SYSTEM_PROMPT). prev = 4.
- DoD declared files: medassist/agent/system_prompt.py, medassist/agent/medassist.py,
  tests/unit/test_agent_system_prompt.py
- DoD declared symbols: PERSONA, SCOPE, TOOL_POLICY, REFUSALS, SYSTEM_PROMPT

### v6  id m4-v6  slug grounding-citation-policy

- Title: A Grounding First, Cited Answer Policy
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (build_medassist, run_medassist, SYSTEM_PROMPT, agent_tools, public_retrieve,
  web_search) to app_artifact_out (grounding_policy, GroundedAnswer, UNGROUNDED_REFUSAL,
  _format_passages: retrieve-first then web-fallback then refuse, answers carry citations). prev = 5.
- DoD declared files: medassist/agent/policy.py, tests/unit/test_agent_policy.py
- DoD declared symbols: grounding_policy, GroundedAnswer, UNGROUNDED_REFUSAL, _format_passages

### v7  id m4-v7  slug routing-retrieval

- Title: Routing Retrieval: Local, Remote, or Web
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (build_medassist, run_medassist, grounding_policy, retrieve_local,
  public_retrieve, web_search, trace, request_trace) to app_artifact_out (route_source,
  dispatch_retrieval, VALID_SOURCES, _heuristic_route, _LOCAL_CUES, _WEB_CUES: heuristic by default,
  classifier specialist if present). prev = 6.
- DoD declared files: medassist/agent/routing.py, tests/unit/test_agent_routing.py
- DoD declared symbols: route_source, dispatch_retrieval, VALID_SOURCES, _heuristic_route,
  _LOCAL_CUES, _WEB_CUES

### v8  id m4-v8  slug memory-rag-pii

- Title: Memory, RAG, and PII Working Together
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (build_medassist, run_medassist, route_source, dispatch_retrieval,
  mem0_store.remember, mem0_store.recall, conversation.SYSTEM_PROMPT) to app_artifact_out
  (safe_to_remember, safe_remember, _SSN, _PHONE, _EMAIL, _DOB, _MRN, _PII_PHRASES: the write path
  runs safe_to_remember before mem0_store.remember). prev = 7.
- DoD declared files: medassist/memory/pii_filter.py, tests/unit/test_memory_pii_filter.py
- DoD declared symbols: safe_to_remember, safe_remember, _SSN, _PHONE, _EMAIL, _DOB, _MRN,
  _PII_PHRASES

### v9  id m4-v9  slug guardrails-whole-flow

- Title: Guardrails Across the Whole Flow
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist,
  run_medassist, safe_to_remember, safe_remember) to app_artifact_out (SAME surface: build_medassist
  / run_medassist now apply check_input before the agent and check_output after, on every path). This
  video WRAPS the existing entry point; in and out symbol surfaces are equal by design. prev = 8.
- DoD declared files: medassist/agent/medassist.py, tests/unit/test_agent_medassist.py
- DoD declared symbols: build_medassist, run_medassist (guardrails applied; no new public symbol)

### v10  id m4-v10  slug end-to-end-trace

- Title: One End to End Trace, Observability
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist,
  run_medassist, safe_to_remember, safe_remember, trace, _TRACES, reset_traces, get_traces) to
  app_artifact_out (PLUS Span, _ROOTS, _STACK, request_trace, get_trace_tree: one nested span tree
  per request covering routing, retrieval, specialists, memory, model). prev = 9.
- DoD declared files: medassist/observability/trace.py, tests/unit/test_observability_trace.py
- DoD declared symbols: Span, _ROOTS, _STACK, request_trace, get_trace_tree

### v11  id m4-v11  slug cost-latency-budget

- Title: A Cost and Latency Budget for the Whole Agent
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (run_medassist, request_trace, Span.children, _STACK, get_trace_tree) to
  app_artifact_out (BudgetConfig, BudgetReport, budget_guard, _cost_from_response,
  _usage_from_response: per-request cost and latency measured, caps enforced; cost/tokens read from
  LiteLLM, latency from time.perf_counter). prev = 10.
- DoD declared files: medassist/agent/budget.py, tests/unit/test_agent_budget.py
- DoD declared symbols: BudgetConfig, BudgetReport, budget_guard, _cost_from_response,
  _usage_from_response

### v12  id m4-v12  slug finished-medassist-scored

- Title: The Finished MedAssist in Gradio, Scored
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (run_medassist, respond, chat, SYSTEM_PROMPT) to app_artifact_out (PROBES,
  score_probes, ScoreRow, baseline_answer, run_scorecard: eval/probes.py holds the full probe set;
  app.py adds the scorecard view comparing the Module 1 baseline to the finished agent). prev = 11.
- DoD declared files: medassist/eval/probes.py, medassist/app.py, tests/unit/test_eval_probes.py
- DoD declared symbols: PROBES, score_probes, ScoreRow, baseline_answer, run_scorecard

### epilogue  id m4-epilogue  slug bedrock-whole

- Title: The Whole MedAssist on Bedrock
- sub_folders: [app, notebooks, slides]
- App: app_artifact_in (the full Module 4 surface: build_medassist, run_medassist, default_tools,
  remote_retrieve, build_agent, run_agent, _model_string, DEFAULT_TOOLS, SYSTEM_PROMPT,
  grounding_policy, route_source, dispatch_retrieval, budget_guard, BudgetReport, safe_to_remember,
  check_input, check_output, request_trace, reset_traces, get_trace_tree, public_retrieve, retrieve,
  get_settings, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, score_probes, PROBES, respond) to
  app_artifact_out (same PLUS bedrock_retrieve, DEFAULT_KB_ID: config switches the model
  (LiteLLM -> bedrock/...) and retrieval (-> Bedrock KB) with no change to the graph, tools, routing,
  memory, or guardrails). prev = 12. This is the LAST video (pass --last to slice_gate.py).
- DoD declared files: medassist/config.py, medassist/rag/bedrock_retrieve.py,
  tests/unit/test_epilogue_bedrock.py
- DoD declared symbols: bedrock_retrieve, DEFAULT_KB_ID
- Note: boto3 + Bedrock are mocked in tests; data stays in-account (the HIPAA-aligned configuration).

## The build loop (the heart) 🔁

For each video K in the ordered list above, in order, the workflow does exactly this:

1. BUILD video K. Run `/build-video K` in BLANKET-GO inside the worktree
   `/Users/axelsirota/repos/chatbots-with-genai/wf/module_4`. `/build-video`:
   - Slices before/app and after/app for video K from `reference_app/module4` per the card diff
     (CARVE from the built reference app; do not retype). before/app[K] = after/app[K-1]
     byte-for-byte; after/app[K] = before/app[K] PLUS exactly this video's DoD delta. For v2 the
     genesis before/app is the finished Module 3 app (`reference_app/module3`).
   - Builds the concept notebook: the before notebook ships every teaching cell as a bare `# None`
     with runnable setup cells; the after notebook fills every `# None`, cell-for-cell parity with
     the before. (v1 is slides-only and has no notebook.)
   - If the card's sub_folders includes slides, `/build-video` MUST delegate to `/build-slides 4 K`
     (the offline Dometrain Reveal deck: vendored reveal, embedded diagram PNGs, NO CDN, NO live
     mermaid). before/slides only; there is never an after/slides.
   - Builds ONLY the card's sub_folders, never invents a sub-folder a video does not declare.

2. COMMIT video K on the module_4 branch:
   `git -C /Users/axelsirota/repos/chatbots-with-genai/wf/module_4 commit -m "build(m4 K): <slug>"`.
   The commit is the durable checkpoint: once video K is committed, it is never rebuilt.

3. AUDIT video K AGAINST ITS CARD. Two checks, deterministic first:
   - GATE 1 (deterministic, the drift-vs-card gate): run
     `slice_gate.py <repo> 4 K prevK --declared-files <DoD files> --declared-symbols <DoD symbols>
     --venv /Users/axelsirota/.venv/ai-global/bin/python3` (the epilogue also passes `--last`).
     PASS = exit 0 AND `problems == []`. Soft notes (a missing per-video ref snapshot, a slides-only
     genesis-continuity note) are NOT failures.
   - GATE 2 (teaching-layer check, only if Gate 1 passed): review the slice against the card + the
     DoD V-rows: app delta correct, notebook 4-beat arc with bare `# None` in before and filled in
     after with parity, slides present, AI-tells clean. This layer never judges equality or scope
     (those belong to Gate 1).

4. If video K MATCHES its card (both checks pass), CONTINUE to video K+1. If NOT, STOP at this video:
   do not advance. A broken video corrupts every later carry (before/app[K+1] copies after/app[K]),
   so the loop breaks here. The history up to the last good video is clean and committed; fix the
   video and resume from git.

5. Repeat until the LAST video (the epilogue). Then the module is done: run one module-level audit
   plus the DoD-increment reconcile (every per-video V-row satisfied, the Module 4 rollup M4-A
   through M4-N hold), and FINISH.

## The continuity rule

- before/app[K] == after/app[K-1], byte-for-byte (excluding runtime junk: __pycache__, .pyc,
  .deepeval, .pytest_cache, .ipynb_checkpoints, .DS_Store).
- Slides-only videos have no app (v1), so they carry nothing forward; the next app video is the
  genesis app and continuity holds vacuously (a soft note, not a failure).
- The build is SEQUENTIAL within the module precisely because of this carry: video K cannot start
  until video K-1 is committed. Parallelism is only BETWEEN modules (separate worktrees, one per
  module). Never parallelize videos inside a module.

## Resume rule

The last `build(m4 K): <slug>` commit on the module_4 branch is the resume point. On a restart, the
loop reads git, finds the last good committed video, and continues from the NEXT video. Never rebuild
a committed video. git is the source of truth, not any agent return value.
