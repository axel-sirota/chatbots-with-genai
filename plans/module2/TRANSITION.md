# Module 2 build brief (TRANSITION) - MedAssist

## Module identity

- Module number: 2
- Title: From Chatbot to Agent (the Module 1 chatbot becomes a production-standard LangGraph agent)
- Worktree: /Users/axelsirota/repos/chatbots-with-genai/wf/module_2
- Branch: wf/module_2 (the branch checked out in this worktree; the module label is "module_2")
- Reference app dir slug (REFDIR): module2
- Video count: 13 (v1..v12 plus the epilogue)

This brief describes HOW Module 2 gets built, one video at a time. It builds NOTHING itself. The
runnable encoding of this loop is .claude/workflows/build-module2.workflow.js in this same worktree.

The Module 2 app is the finished Module 1 app PLUS an agent layer: a hand-rolled reason-act-observe
loop, tool-calling, a LangGraph react agent that replaces the loop, LiteLLM as the swappable call
layer, mem0 memory, small utility tools, guardrails, error handling, observability, and a scorecard,
all behind the same live Gradio window.

## The ordered video list

Continuity order (the build runs them in exactly this order). Each line: video K - id, slug, title,
sub_folders, app_artifact_in to app_artifact_out, and the DoD declared files/symbols that define this
video's delta (the scope the audit checks).

### v1 - id m2-v1 - slug what-makes-an-agent - "What Makes Something an Agent"
- sub_folders: [slides]
- app_artifact_in to out: [chat, web_search, file_search, SYSTEM_PROMPT, new_conversation, add_user,
  add_assistant, respond] to (UNCHANGED, same set) - NO APP DELTA, slides-only concept video.
- DoD declared files: (none - VE0: before/app == after/app == finished Module 1 app, no code, no test)
- DoD declared symbols: (none)

### v2 - id m2-v2 - slug pure-python-loop - "Build the Agent as a Pure Python Loop"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [chat, web_search, file_search, SYSTEM_PROMPT, new_conversation,
  add_user, add_assistant, respond] to out (+ run_loop, DEFAULT_MAX_STEPS)
- DoD declared files: medassist/agent/__init__.py, medassist/agent/loop.py,
  tests/unit/test_agent_loop.py
- DoD declared symbols: run_loop, DEFAULT_MAX_STEPS

### v3 - id m2-v3 - slug web-search-tool - "Give the Agent Hands, the Web Search Tool"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [run_loop, DEFAULT_MAX_STEPS, web_search, chat, new_conversation,
  add_user, add_assistant, SYSTEM_PROMPT] to out [tool_spec, chat_with_tools, TOOLS, run_loop]
- DoD declared files: medassist/tools/schemas.py, medassist/agent/loop.py,
  tests/unit/test_agent_tools.py
- DoD declared symbols: tool_spec, chat_with_tools, TOOLS, run_loop

### v4 - id m2-v4 - slug multi-tool-routing - "A Second Tool and Letting the Agent Choose"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [run_loop, web_search, _run_tool, tool_spec] to out (+ file_search)
- DoD declared files: medassist/agent/loop.py, tests/unit/test_agent_tools.py
- DoD declared symbols: run_loop, web_search, file_search, _run_tool, tool_spec

### v5 - id m2-v5 - slug langgraph-react-agent - "The Hand Rolled Loop Gets Clunky, Enter LangGraph"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [run_loop, web_search, file_search, _run_tool, tool_spec] to out
  (+ build_agent, run_agent, DEFAULT_TOOLS, _model_string)
- DoD declared files: medassist/agent/graph.py, tests/unit/test_agent_graph.py
- DoD declared symbols: build_agent, run_agent, DEFAULT_TOOLS, _model_string

### v6 - id m2-v6 - slug litellm-provider-swap - "What If I Want Sonnet Instead, Enter LiteLLM"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [..._model_string] to out (+ chat upgraded, DEFAULT_MODEL_ID)
- DoD declared files: medassist/llm/client.py, medassist/config.py, tests/unit/test_llm_litellm.py
- DoD declared symbols: chat, DEFAULT_MODEL_ID

### v7 - id m2-v7 - slug mem0-memory - "Real Memory with mem0"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [...DEFAULT_MODEL_ID] to out (+ remember, recall)
- DoD declared files: medassist/memory/mem0_store.py, tests/unit/test_mem0_store.py
- DoD declared symbols: remember, recall

### v8 - id m2-v8 - slug small-tools - "Add a Few Small Tools for Practice"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [...remember, recall] to out (+ calculator, now, bmi)
- DoD declared files: medassist/tools/utilities.py, tests/unit/test_utilities.py
- DoD declared symbols: calculator, now, bmi

### v9 - id m2-v9 - slug guardrails - "Safety Guardrails for a Medical Assistant"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [...calculator, now, bmi] to out (+ check_input, check_output, Verdict,
  REFUSAL_MESSAGE)
- DoD declared files: medassist/guardrails/__init__.py, medassist/guardrails/policy.py,
  medassist/app.py, tests/unit/test_guardrails.py
- DoD declared symbols: check_input, check_output, Verdict, REFUSAL_MESSAGE

### v10 - id m2-v10 - slug error-handling - "Make It Not Break, Errors, Retries, and Limits"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [...REFUSAL_MESSAGE] to out (+ safe_tool, with_retries, DEFAULT_RETRIES,
  DEFAULT_BASE_DELAY)
- DoD declared files: medassist/agent/loop.py, medassist/agent/graph.py,
  tests/unit/test_agent_hardening.py
- DoD declared symbols: safe_tool, with_retries, DEFAULT_RETRIES, DEFAULT_BASE_DELAY

### v11 - id m2-v11 - slug observability - "See Inside the Agent, Observability"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [...DEFAULT_BASE_DELAY] to out (+ trace, Span, reset_traces, get_traces)
- DoD declared files: medassist/observability/__init__.py, medassist/observability/trace.py,
  tests/unit/test_observability.py
- DoD declared symbols: trace, Span, reset_traces, get_traces

### v12 - id m2-v12 - slug gradio-scorecard - "Run the Whole Agent in Gradio and Score It"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: in [respond, run_agent, chat, check_input, check_output] to out
  [score, PROBES, ProbeResult]
- DoD declared files: medassist/eval/scorecard.py, medassist/app.py, tests/unit/test_app_agent.py
- DoD declared symbols: score, PROBES, ProbeResult

### epilogue - id m2-epilogue - slug bedrock-agent - "The Agent on Bedrock"
- sub_folders: [app, notebooks, slides]
- app_artifact_in to out: [respond, build_agent, run_agent, _model_string, chat, get_settings,
  DEFAULT_MODEL_ID, SYSTEM_PROMPT, web_search, file_search, calculator, now, bmi, remember, recall,
  check_input, check_output] to (SAME set) - config-only swap to bedrock/..., no new symbols.
- DoD declared files: medassist/config.py (config model-string + AWS region/creds read), the
  epilogue test (bedrock call mocked). No new graph/tool/memory/guardrail code.
- DoD declared symbols: (none new - the existing symbols run unchanged; only the config model string
  changes)

## The build loop (the heart)

For each video K in the ordered list above, in order:

1. BUILD video K. Run /build-video K in BLANKET-GO mode inside the worktree
   /Users/axelsirota/repos/chatbots-with-genai/wf/module_2. /build-video:
   - reads the four grounding inputs (the card plans/module2/tasks/video_K.card.yaml, the DoD section
     for video K, the research plan plans/module2/video_K.md, and the built reference app at
     reference_app/module2);
   - slices before/app and after/app from reference_app/module2 per the card diff: before/app[K] is
     carried byte-for-byte from after/app[K-1], after/app[K] is before/app[K] plus exactly this
     video's DoD delta (the declared files/symbols above), content taken verbatim from
     reference_app/module2 (no hand-written app code), sliced back to this video's form;
   - builds the concept notebook: the before notebook has bare "# None" teaching cells plus runnable
     setup; the after notebook fills every "# None" with the plan's fill code, runnable, cell-for-cell
     parity (same count, order, types, markdown) with the before notebook;
   - if the card's sub_folders includes slides, /build-video MUST delegate to /build-slides 2 K - an
     offline Dometrain Reveal deck (vendored reveal plus embedded diagram PNGs, NO CDN, NO live
     mermaid). Slides are before-only: there is a before/slides, never an after/slides.
   - builds ONLY the card's sub_folders for this video, nothing more. v1 is slides-only (no app, no
     notebooks). The epilogue carries from v12 and swaps only the config model string.

2. COMMIT video K on branch wf/module_2 with message: build(m2 K): <slug>
   (for example "build(m2 2): pure-python-loop", "build(m2 epilogue): bedrock-agent"). This commit is
   the durable checkpoint - the resume point if anything stops the run.

3. AUDIT video K AGAINST ITS CARD - two checks:
   a. Deterministic drift-vs-card gate: run
      /Users/axelsirota/.venv/ai-global/bin/python3
      /Users/axelsirota/repos/chatbots-with-genai/wf/module_2/.claude/skills/workflow-execute/scripts/slice_gate.py
      /Users/axelsirota/repos/chatbots-with-genai/wf/module_2 2 K prevK
      --course-dir /Users/axelsirota/repos/chatbots-with-genai/wf/module_2
      --venv /Users/axelsirota/.venv/ai-global/bin/python3
      --declared-files "<this video's DoD declared files, comma-joined>"
      --declared-symbols "<this video's DoD declared symbols, comma-joined>"
      (append --last for the epilogue). The gate prints JSON
      {checkpoint_ok, delta_scope_ok, continuity_ok, tests_ok, problems:[...], soft_notes:[...]} and
      exits 0 (pass) or 2 (fail). PASS = exit 0 and problems == []. Soft notes (a missing per-video
      ref snapshot, a not-provided declared set, or the GENESIS continuity note for a slides-only
      predecessor) are NOT failures.
   b. Teaching-layer check vs the card plus the DoD V-rows: confirm only the card's sub_folders were
      built, the notebook before cells are bare "# None" with the 4-beat arc and a diagram per
      concept and the after cells are filled and cell-for-cell identical, slides are present and
      offline, every V-row symbol for video K is present by exact name, and AI-tells are clean (no em
      dash, no en dash, no Unicode multiplication sign, no bare separators in prose).

4. DECIDE:
   - If video K MATCHES its card (the deterministic gate PASSES with problems == [] AND the
     teaching-layer check passes) - CONTINUE to video K+1.
   - If it does NOT match - STOP at this video. Do NOT advance. A broken video corrupts the
     byte-for-byte carry into every later video, so the chain cannot continue safely. The history up
     to the last good (committed) video is clean; fix the problem and resume from git.

5. Repeat until the LAST video (the epilogue). Then the module is done: run one module-level audit
   plus the DoD-increment reconcile (for each adjacent app-delta pair, the diff of after/app[K] minus
   after/app[K-1] must equal exactly the DoD-declared video-K increment - no leakage from a later
   video, nothing missing - and the final after/app must match the built reference_app/module2), and
   FINISH.

## The continuity rule

- before/app[K] == after/app[K-1] byte-for-byte (ignore __pycache__ and other runtime junk).
- Slides-only videos (v1) have no app, so there is no app to carry for that step; the next app video
  (v2) carries from the finished Module 1 app (the GENESIS carry: v2's before/app == the finished
  Module 1 app), and the slice_gate emits a soft GENESIS continuity note there, which is not a failure.
- The build is SEQUENTIAL within the module: video K cannot start until video K-1 is committed and
  audited, because K reads K-1's after/app as its own before/app.
- Parallelism is only BETWEEN modules (each module has its own worktree). Inside Module 2 there is no
  per-video parallelism.

## Resume rule

- The last build(m2 K): <slug> commit on branch wf/module_2 is the resume point.
- Never rebuild a video that is already committed and audited. On resume, find the highest K with a
  build(m2 K) commit, set prevK to that K, and continue with the next video. git is the source of
  truth, not any agent return value.
