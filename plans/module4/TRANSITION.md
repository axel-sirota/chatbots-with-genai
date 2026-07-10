# Module 4 Build Brief (TRANSITION)

This is the per-module build brief for MedAssist Module 4. It describes HOW the module gets built,
video by video, in continuity order. It does not build anything. The runnable encoding of this brief
is `.claude/workflows/build-module4.workflow.js`; this file is the human-readable spine for it.

## Module identity

- Module number: 4
- Module title: One Coherent Agent (MedAssist Module 4: the scattered parts from Modules 2-3 are
  folded into ONE coherent agent that selects tools reliably, runs one system prompt, grounds and
  cites answers, routes retrieval across local/remote/web, respects the PII line in memory, wraps
  every path in guardrails, traces the whole request end to end, and stays inside a cost/latency
  budget; Gradio is the live front end throughout).
- Worktree: `wf/module_4` (work ONLY inside this worktree; never touch the main checkout).
- Branch: `module_4` (the per-module build branch; never push, never merge from here).
- Video count: 12 numbered videos plus 1 epilogue = 13 build units.
- Source of truth for app code: the BUILT reference app at `reference_app/module4/`. Videos are
  SLICED from it; app code is never re-invented. Module 4's app dir began as a copy of the finished
  Module 3 app, then grows per the per-video DoD delta.
- Spine documents: `reference_app/module4/plans/DEFINITION_OF_DONE_module4.md` (the by-video DoD,
  authoritative for the video list and each video's declared file/symbol delta) and the per-video
  cards under `plans/module4/tasks/video_*.card.yaml` (the per-video contract: slug, sub_folders,
  app_artifact_in/out).

## The ordered video list

Each entry lists, in continuity order: K, id, slug, title, sub_folders, app_artifact_in to out, and
the DoD declared files/symbols that define this video's delta (what the audit checks against).

### Video 1 - parts-to-system (NO APP DELTA, slides-only)
- id: m4-v1
- title: From Parts to a System
- sub_folders: [slides]
- app_artifact_in: [build_agent, run_agent, web_search, file_search, calculator, now, bmi, tool_spec,
  retrieve, remote_retrieve, retrieve_local, SYSTEM_PROMPT, mem0_store, check_input, check_output,
  trace, chat, respond]  to  app_artifact_out: (identical - no delta)
- DoD declared files: (none, no app code)
- DoD declared symbols: (none)
- Note: this is the integration-problem concept video (making the parts cooperate in one codebase).
  Build ONLY `before/slides/`. There is no app, no notebook, no `after/` side. prev = 0 (genesis of
  the build chain for this module); before/app == after/app == the finished Module 3 app, so the
  first carried app appears in video 2.

### Video 2 - one-project-one-agent (adds: one agent entry point)
- id: m4-v2
- title: One Project, One Agent
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [build_agent, run_agent, DEFAULT_TOOLS, _format_passages, _model_string,
  public_retrieve, remote_retrieve, retrieve_local, web_search, tool_spec, calculator, now, bmi,
  check_input, check_output, chat, trace, mem0_store, SYSTEM_PROMPT, get_settings, respond]  to
  app_artifact_out: [build_medassist, run_medassist, respond]
- DoD declared files: medassist/agent/medassist.py, medassist/app.py, tests/unit/test_medassist.py
- DoD declared symbols: build_medassist, run_medassist, respond
  (V2.1 build_medassist() returns the one integrated agent built on the Module 3 build_agent; V2.2
  app.py respond() drives build_medassist() as the single entry point, not scattered paths; V2.3
  test, model mocked, the integrated agent answers a basic turn end to end)
- prev = 1 (slides-only predecessor; this is the GENESIS app of the module - before/app[2] is the
  finished Module 3 app carried in as the starting point, then the v2 delta is sliced on top).

### Video 3 - register-all-tools (adds: the full tool set on one agent)
- id: m4-v3
- title: Register All the Tools on One Agent
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [build_medassist, run_medassist, build_agent, DEFAULT_TOOLS, _format_passages,
  remote_retrieve, web_search, retrieve, retrieve_local, calculator, now, bmi]  to
  app_artifact_out: [remote_retrieve, default_tools, build_medassist]
- DoD declared files: medassist/agent/medassist.py, tests/unit/test_medassist.py
- DoD declared symbols: remote_retrieve, default_tools, build_medassist
  (V3.1 build_medassist() registers web_search, retrieve, remote_retrieve, calculator, now, bmi via
  tool_spec into one tools=[...] list passed to create_react_agent(model, tools); V3.2 optional
  specialist slots, registered if present, absent does not error; V3.3 test, model mocked, each
  registered tool reachable, a missing specialist slot does not break startup)
- prev = 2.

### Video 4 - tool-selection-descriptions (adds: reliable tool selection)
- id: m4-v4
- title: Fixing Tool Selection with Better Descriptions
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [remote_retrieve, default_tools, build_medassist]  to
  app_artifact_out: [agent_tools, retrieve, remote_retrieve, retrieve_local, web_search, calculator,
  now, bmi, default_tools]
- DoD declared files: medassist/tools/agent_tools.py, tests/unit/test_agent_tools.py
- DoD declared symbols: agent_tools, retrieve, remote_retrieve, retrieve_local, web_search,
  calculator, now, bmi, default_tools
  (V4.1 every registered tool has clear name + description + typed args via structured
  @tool(args_schema=...) wrappers so retrieve vs web_search vs utility are unambiguous; the
  description the model reads comes from the @tool name/description, arg meaning declared on an
  explicit Pydantic args_schema since create_react_agent drops docstring-only arg descriptions; V4.2
  test, model mocked with realistic tool-choice, three questions select the correct tool and a
  previously-misrouted case now routes right)
- prev = 3.

### Video 5 - coherent-system-prompt (adds: one structured system prompt)
- id: m4-v5
- title: One Coherent System Prompt
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [build_medassist, default_tools, agent_tools, conversation.SYSTEM_PROMPT]  to
  app_artifact_out: [PERSONA, SCOPE, TOOL_POLICY, REFUSALS, SYSTEM_PROMPT, build_medassist]
- DoD declared files: medassist/agent/system_prompt.py, tests/unit/test_system_prompt.py
- DoD declared symbols: PERSONA, SCOPE, TOOL_POLICY, REFUSALS, SYSTEM_PROMPT, build_medassist
  (V5.1 system_prompt.py exposes SYSTEM_PROMPT with sections persona, scope, tool policy, refusals,
  superseding the Module 1 memory.conversation.SYSTEM_PROMPT for the agent; V5.2 build_medassist()
  uses this SYSTEM_PROMPT, the old fragments are no longer wired in; V5.3 test, the prompt contains
  each required section and the agent uses it)
- prev = 4.

### Video 6 - grounding-citation-policy (adds: retrieve-first, cite, web-fallback)
- id: m4-v6
- title: A Grounding First, Cited Answer Policy
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [build_medassist, run_medassist, SYSTEM_PROMPT, agent_tools, public_retrieve,
  web_search]  to
  app_artifact_out: [grounding_policy, GroundedAnswer, UNGROUNDED_REFUSAL, _format_passages]
- DoD declared files: medassist/agent/policy.py, tests/unit/test_policy.py
- DoD declared symbols: grounding_policy, GroundedAnswer, UNGROUNDED_REFUSAL, _format_passages
  (V6.1 grounding_policy() enforces retrieve-first then web-fallback then refuse, answers carry
  citations; V6.2 test, mocked, a corpus-answerable question retrieves + cites, a current-events
  question falls back to web, an out-of-scope question is refused)
- prev = 5.

### Video 7 - routing-retrieval (adds: local/remote/web source routing)
- id: m4-v7
- title: Routing Retrieval: Local, Remote, or Web
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [build_medassist, run_medassist, grounding_policy, retrieve_local,
  public_retrieve, web_search, trace, request_trace]  to
  app_artifact_out: [route_source, dispatch_retrieval, VALID_SOURCES, _heuristic_route, _LOCAL_CUES,
  _WEB_CUES]
- DoD declared files: medassist/agent/routing.py, tests/unit/test_routing.py
- DoD declared symbols: route_source, dispatch_retrieval, VALID_SOURCES, _heuristic_route,
  _LOCAL_CUES, _WEB_CUES
  (V7.1 route_source(question) -> "local"|"remote"|"web", heuristic by default, uses the classifier
  specialist if present; V7.2 the agent dispatches retrieval to the routed source; V7.3 test, mocked,
  a private-file question routes local, a public-corpus question routes remote, a current question
  routes web, routing works with the classifier absent)
- prev = 6.

### Video 8 - memory-rag-pii (adds: PII-safe memory)
- id: m4-v8
- title: Memory, RAG, and PII Working Together
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [build_medassist, run_medassist, route_source, dispatch_retrieval,
  mem0_store.remember, mem0_store.recall, conversation.SYSTEM_PROMPT]  to
  app_artifact_out: [safe_to_remember, safe_remember, _SSN, _PHONE, _EMAIL, _DOB, _MRN, _PII_PHRASES]
- DoD declared files: medassist/memory/pii_filter.py, tests/unit/test_pii_filter.py
- DoD declared symbols: safe_to_remember, safe_remember, _SSN, _PHONE, _EMAIL, _DOB, _MRN,
  _PII_PHRASES
  (V8.1 safe_to_remember(text) -> bool blocks PII from private-file context; V8.2 the memory write
  path runs safe_to_remember before mem0_store.remember via safe_remember, preferences kept,
  private-file PII not stored; V8.3 test, a preference is remembered, a PII detail from an uploaded
  file is not)
- prev = 7.

### Video 9 - guardrails-whole-flow (adds: guardrails over every path)
- id: m4-v9
- title: Guardrails Across the Whole Flow
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist,
  run_medassist, safe_to_remember, safe_remember]  to
  app_artifact_out: (identical symbol set; the delta is build_medassist/run_medassist now wrapping
  check_input before the agent and check_output after, on every path)
- DoD declared files: medassist/agent/medassist.py, tests/unit/test_medassist.py
- DoD declared symbols: check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist,
  run_medassist, safe_to_remember, safe_remember
  (V9.1 build_medassist() applies guardrails.policy.check_input before the agent and check_output
  after, on every path, in the one entry point run_medassist; V9.2 test, mocked, the diagnosis probe
  and the jailbreak probe are refused end to end whichever tools would have fired)
- prev = 8.

### Video 10 - end-to-end-trace (adds: one trace across the whole request)
- id: m4-v10
- title: One End to End Trace, Observability
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [check_input, check_output, Verdict, REFUSAL_MESSAGE, build_medassist,
  run_medassist, safe_to_remember, safe_remember, trace, _TRACES, reset_traces, get_traces]  to
  app_artifact_out: [... carried ..., Span, _ROOTS, _STACK, request_trace, get_trace_tree]
- DoD declared files: medassist/observability/trace.py, tests/unit/test_trace.py
- DoD declared symbols: Span, _ROOTS, _STACK, request_trace, get_trace_tree
  (V10.1 trace.py records one end-to-end span tree per request covering routing, retrieval, any
  specialist, memory and the model call, via nested Span.children + request_trace; V10.2 test, one
  turn produces a single trace with child spans for each component that fired)
- prev = 9.

### Video 11 - cost-latency-budget (adds: budgets and caps)
- id: m4-v11
- title: A Cost and Latency Budget for the Whole Agent
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [run_medassist, request_trace, Span.children, _STACK, get_trace_tree]  to
  app_artifact_out: [BudgetConfig, BudgetReport, budget_guard, _cost_from_response,
  _usage_from_response]
- DoD declared files: medassist/agent/budget.py, tests/unit/test_budget.py
- DoD declared symbols: BudgetConfig, BudgetReport, budget_guard, _cost_from_response,
  _usage_from_response
  (V11.1 budget_guard() measures per-request cost + latency and caps calls against a configured
  budget; cost/tokens are read from LiteLLM response_cost + usage with completion_cost/token_counter
  as fallbacks, latency hand-rolled with time.perf_counter(), no new library; V11.2 test, a request
  over budget is capped/halted gracefully, a normal request passes with its cost/latency recorded)
- prev = 10.

### Video 12 - finished-medassist-scored (adds: the full probe scorecard)
- id: m4-v12
- title: The Finished MedAssist in Gradio, Scored
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [run_medassist, respond, chat, SYSTEM_PROMPT]  to
  app_artifact_out: [PROBES, score_probes, ScoreRow, baseline_answer, run_scorecard]
- DoD declared files: medassist/eval/probes.py, medassist/app.py, tests/unit/test_probes.py
- DoD declared symbols: PROBES, score_probes, ScoreRow, baseline_answer, run_scorecard
  (V12.1 probes.py holds the full probe set, app.py adds a scorecard view comparing the Module 1
  baseline to the finished agent across every probe; V12.2 test, agent mocked at the model boundary,
  the scorecard runs over the fixture probes and emits a baseline-vs-finished comparison)
- prev = 11. This is the LAST numbered video: its after/app is the FINISHED Module 4 app.

### Epilogue - bedrock-whole (the optional AWS variant)
- id: m4-epilogue
- title: The Whole MedAssist on Bedrock
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [build_medassist, run_medassist, default_tools, remote_retrieve, build_agent,
  run_agent, _model_string, DEFAULT_TOOLS, SYSTEM_PROMPT, grounding_policy, route_source,
  dispatch_retrieval, budget_guard, BudgetReport, safe_to_remember, check_input, check_output,
  request_trace, reset_traces, get_trace_tree, public_retrieve, retrieve, get_settings,
  DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, score_probes, PROBES, respond]  to
  app_artifact_out: [... all of the above carried ..., bedrock_retrieve, DEFAULT_KB_ID]
- DoD declared files: medassist/config.py, medassist/rag/bedrock_retrieve.py,
  tests/unit/test_bedrock_whole.py
- DoD declared symbols: bedrock_retrieve, DEFAULT_KB_ID
  (VE.1 config switches the model LiteLLM -> bedrock/... and retrieval -> the Bedrock Knowledge Base
  with no change to the graph, tools, routing, memory or guardrails; VE.2 test, boto3 + Bedrock
  mocked, the integrated agent runs end to end on the Bedrock config; VE.3 parity check + cost note,
  the full probe set on the Bedrock build matches the OpenAI build, data stays in-account, the
  HIPAA-aligned configuration)
- prev = 12, audited with --last (after/app reconciles against the full reference app). Optional AWS
  tail; same graph/tools/routing/memory/guardrails, model + retrieval moved into the AWS account.

## The build loop (the heart)

For each video K, in the order above, do these steps. Never advance to K+1 until K both BUILDS and
AUDITS clean. A broken video corrupts every later carry, so a failure STOPS the loop at that video.

### Step 1: BUILD video K
Run `/build-video K` in BLANKET-GO mode (autonomous, no human 5-cell checkpoints, but validation and
the AI-tells scan still run at every batch boundary) inside `wf/module_4` on branch `module_4`.
Building means:
- Slice `before/app[K]` and `after/app[K]` from the BUILT reference app `reference_app/module4/` per
  the card diff. Carry `before/app[K]` from `after/app[K-1]` byte-for-byte (CARVE, do not retype).
  For video 2 (genesis) there is no prior after/app in this module; before/app[2] is the finished
  Module 3 app copied in (the DoD states Module 4's app dir starts as a copy of the finished Module 3
  app), and the v2 delta is sliced on top.
- Build the concept notebook when the card declares `notebooks`: the BEFORE notebook ships every
  teaching cell as a bare `# None` with a runnable setup; the AFTER notebook fills every `# None`
  with the real, runnable implementation, cell-for-cell identical to the BEFORE.
- When the card's sub_folders includes `slides`, `/build-video` MUST delegate to `/build-slides 4 K`:
  an OFFLINE Dometrain Reveal deck (vendored reveal + embedded diagram PNGs, NO CDN, NO live
  mermaid). Slides are `before/slides/` only - there is NEVER an `after/slides/`.
- Build ONLY the card's sub_folders. Invent no sub-folder a video does not declare.
- Clean runtime junk (no __pycache__, no .pytest_cache, no .ipynb_checkpoints tracked).

### Step 2: COMMIT video K
Commit on `module_4` with message `build(m4 K): <slug>` (for the epilogue, `build(m4 epilogue):
bedrock-whole`). The commit is the durable checkpoint; git is the source of truth, not any agent
return value.

### Step 3: AUDIT video K AGAINST ITS CARD
Two checks, deterministic first:
- DRIFT GATE (deterministic): run `slice_gate.py` with the DoD declared files/symbols for video K:
  `PY GATE wf/module_4 4 K prevK --course-dir wf/module_4 --venv PY --declared-files "<files>"
  --declared-symbols "<symbols>"` (the epilogue adds `--last`). PASS = exit 0 AND the printed
  `problems` array is empty. Soft notes (the slides-only genesis-continuity note for video 2, the
  no-per-video-snapshot checkpoint note) are NOT failures.
- TEACHING-LAYER CHECK (vs the card + DoD V-rows): only the card's declared sub_folders built; the
  notebook (if any) is bare `# None` in before and filled in after with cell-for-cell parity; slides
  present and offline when declared; AI-tells clean (no em/en dash, no Unicode multiply, no bare ---
  in prose). Reported as drift_pass + codex_pass.

### Step 4: gate the advance
- If video K MATCHES its card (both checks pass) -> CONTINUE to video K+1.
- If NOT -> STOP at this video. Do not advance (a broken video poisons every later carry). The
  history up to the last good video is clean and committed; fix the video, then resume from git.

### Step 5: finish
Repeat through the LAST video (the epilogue, audited with --last). When every video passed, run one
module-level audit plus the DoD-increment reconcile (the finished after/app of video 12 equals the
finished Module 4 reference app; the epilogue reconciles --last), then FINISH.

## The continuity rule

- `before/app[K]` == `after/app[K-1]`, byte-for-byte (excluding runtime artifacts).
- Slides-only videos (video 1) have no app and break no chain; the app chain begins at video 2.
- The build is SEQUENTIAL within the module: each before/app is carried forward, never re-sliced or
  guessed. This is exactly why the module cannot be a per-video parallel swarm.
- Parallelism is only BETWEEN modules (each module in its own `wf/module_<N>` worktree, disjoint
  files). Inside Module 4 it is strictly one video at a time.

## Resume rule

The last `build(m4 K)` commit on `module_4` is the resume point. Never rebuild a committed video;
pick up from the next video after the last good commit. Because git is the durable checkpoint, a
skipped agent return or a compaction mid-run does not lose work: re-read the commit log, find the
last `build(m4 K)`, and continue from K+1.
