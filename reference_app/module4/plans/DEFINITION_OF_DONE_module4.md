# MedAssist Module 4 app - Definition of Done

Status: Planning
Owner: Axel Sirota
Last updated: 2026-06-23

This document is the single source of truth for the MODULE 4 SLICE of the MedAssist app, organized
BY VIDEO. Each video section states what it adds to the app as code and the checklist items (V-rows)
that make it done. Enforcement is CHECKLIST ONLY.

PRECONDITION: this DoD extends the Module 3 app and references its symbols by exact name
(`agent/graph.py` `build_agent()`, `tools/schemas.py` `tool_spec()`, `tools/web_search.py`,
`rag/retrieve.py` `retrieve()`, `rag/remote.py` `remote_retrieve()`, `rag/local_upload.py`
`retrieve_local()`, `memory/mem0_store.py`, `guardrails/policy.py`, `observability/trace.py`,
`memory/conversation.py` `SYSTEM_PROMPT`, `app.py` `respond()`, `config`). Module 4's app dir starts
as a copy of the finished Module 3 app, then grows. Build order is Module 3 then Module 4; the DoD
can be written before the build. (The Module 1-3 apps are not built yet; building happens in the
builder phase of the workflow, later. This is the DoD only.)

## Testing model (read first)

PRIMARY CHECK IS MANUAL, VIA GRADIO. Module 4 is integration: almost every video is verified by
using the integrated bot in the Gradio UI and watching the right thing happen (the right tool fires,
the answer is grounded and cited, the wrong question is refused, the trace tells one story). The UI
keeps getting clearer. Each app-delta video also carries a light unit test that the wiring holds
(imports, tool registered, policy applied, mocks). There is no DeepEval in this module; the
DeepEval-measured exception was Module 3. v12 is the big Gradio scorecard against the Module 1
baseline.

## The build model (read first)

ONE canonical app, `reference_app/`, built per module in its own dir. Module 4 folds the scattered
parts from Modules 2-3 into ONE coherent agent and solves the problems that only appear once
everything runs together: tool selection across many tools, a single system prompt, source routing,
grounding/citation policy, memory-vs-PII, whole-flow guardrails, end-to-end tracing, and a cost and
latency budget. GRADIO IS LIVE THROUGHOUT: the same chat window from Module 1 stays the front end;
Module 4 makes the brain coherent. Course before/after materials are SLICED from the built app later.

Paths are relative to `reference_app/module4/`. "test" items live under `tests/`. External services
(OpenAI/LiteLLM, serper, Pinecone, Bedrock) are mocked in the unit layer; no live calls in tests.

## Forward-dependency note (Module 5 specialists)

The outline's v3 and v7 mention the summarizer/classifier SPECIALISTS, which are built in Module 5
(after this module). Module 4 therefore registers OPTIONAL specialist tool SLOTS: if a specialist is
present it is registered; if absent the agent runs without it and v7 routing degrades to a heuristic
(no classifier required). Module 5 fills the slots. This keeps Module 4 buildable on its own with no
backward dependency on a later module.

## Stack (this slice)

No NEW libraries; this slice is wiring over Modules 2-3. Module 4 is wiring, policy, and refinement
over what Modules 2-3 already built and web-validated: LangGraph (`create_react_agent`/`build_agent`),
LiteLLM (`completion`), mem0, FAISS, Pinecone + Haystack, the tracing hooks, the guardrails, Gradio.
pytest for the unit layer.

Step 2 web-validation (June 2026) - confirmed, nothing new to install, two mechanisms sharpened:

- LangGraph tool registration + selection (v3, v4): tools are passed as a plain Python list to
  `create_react_agent(model, tools)`; each tool's NAME and DESCRIPTION (from the `@tool` decorator,
  or inferred from the function name + docstring) is exactly what the model reads to choose a tool,
  so v4's "fix tool selection with better descriptions" is done by editing those name/description
  strings, not by adding any selector library. Validated nuance: `create_react_agent` can drop
  per-ARGUMENT descriptions that a direct `.bind_tools([tool])` would keep, so to make an argument's
  description reach the model, declare it on an explicit `args_schema` (a Pydantic model) on the
  `@tool`, not only in the docstring. No new dependency. (langchain-ai issue #31070;
  reference.langchain.com create_react_agent; docs.langchain.com tools.)

- Cost / latency / token accounting (v11): NOT hand-rolled for cost - LiteLLM already returns a
  per-call `response_cost` and exposes `litellm.completion_cost(completion_response=...)` and
  `litellm.token_counter(model=..., messages=...)`; the budget guard reads those plus the response
  `usage` (prompt_tokens / completion_tokens / total_tokens). LATENCY is hand-rolled with
  `time.perf_counter()` around each call; no new library for either. (docs.litellm.ai
  completion/token_usage.)

---

## 3. Definition of Done (Module 4) - BY VIDEO

Each video section: what it ADDS to the app, then its checklist V-rows. Build is SEQUENTIAL in video
order (consolidate before registering tools; register before fixing selection; one prompt before the
policies that depend on it; policies before the end-to-end trace and budget that observe them).

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end
for every video here. Each video makes the integrated bot more coherent and the UI clearer; the
window itself is never removed or rebuilt.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | From Parts to a System | none (concept slide) | - |
| v2  | One Project, One Agent | one agent entry point that wires tools+memory+guardrails | `agent/medassist.py` -> `build_medassist()` |
| v3  | Register All the Tools on One Agent | attach web + local-RAG + remote-RAG + utilities (+ optional specialist slots) | `agent/medassist.py` tool registry |
| v4  | Fixing Tool Selection with Better Descriptions | tighten each tool name/description/args for reliable selection | `tools/schemas.py` descriptions; tool docstrings |
| v5  | One Coherent System Prompt | one structured SYSTEM_PROMPT (persona, scope, tool policy, refusals) | `agent/system_prompt.py` -> `SYSTEM_PROMPT` |
| v6  | A Grounding First, Cited Answer Policy | retrieve-first, cite sources, web-search only as fallback | `agent/policy.py` -> `grounding_policy()` |
| v7  | Routing Retrieval: Local, Remote, or Web | route each question to local / remote / web (classifier-assisted if present) | `agent/routing.py` -> `route_source()` |
| v8  | Memory, RAG, and PII Working Together | mem0 keeps useful prefs, never stores PII from private files | `memory/pii_filter.py` -> `safe_to_remember()` |
| v9  | Guardrails Across the Whole Flow | guardrails wrap the integrated agent in/out, every path | `agent/medassist.py` wraps `check_input`/`check_output` |
| v10 | One End to End Trace, Observability | one trace spanning routing, retrieval, specialists, memory, model | `observability/trace.py` end-to-end span |
| v11 | A Cost and Latency Budget for the Whole Agent | measure end-to-end cost/latency, set budgets and caps | `agent/budget.py` -> `budget_guard()` |
| v12 | The Finished MedAssist in Gradio, Scored | full probe set vs Module 1 baseline in Gradio | `eval/probes.py`, `app.py` scorecard view |
| epilogue | The Whole MedAssist on Bedrock | model + retrieval inside the AWS account | `config` (Bedrock model + KB retrieval) |

### Video 1 - parts-to-system  (NO APP DELTA)

Slides-only concept video (the integration problem: making the parts cooperate in one codebase). No
app code.

- [x] V1.0  No app delta. before/app == after/app == the finished Module 3 app. No code, no test.

### Video 2 - one-project-one-agent  (adds: one agent entry point)

Adds `medassist/agent/medassist.py`: a single `build_medassist()` that is THE one place tools,
memory, and guardrails are wired together. Nothing new behaves yet; this is the backbone.

- [x] V2.1  `agent/medassist.py` exposes `build_medassist()` returning the one integrated agent
       (built on the Module 3 `build_agent`).
- [x] V2.2  `app.py` `respond()` drives `build_medassist()` (one entry point), not scattered paths.
- [x] V2.3  test (model mocked): the integrated agent answers a basic turn end to end.
- [ ] V2.4  manual Gradio check: the bot still answers in the same window (no regression).
       (offline wiring verified with mocked agent; live-key Gradio run is the on-camera manual step.)

### Video 3 - register-all-tools  (adds: the full tool set on one agent)

Registers every capability on the one agent: web search, local RAG, remote RAG, the small utilities,
and OPTIONAL specialist slots (Module 5 fills them).

- [x] V3.1  `build_medassist()` registers `web_search`, `retrieve` (local), `remote_retrieve`, and
       the utilities (`calculator`, `now`, `bmi`) via `tool_spec`, all by exact Module 2/3 names,
       collected into the single `tools=[...]` list passed to `create_react_agent(model, tools)`
       (validated: tools are a plain list; no per-tool registry object is required).
- [x] V3.2  optional specialist slots: if a summarizer/classifier specialist is present it is
       registered; if absent the agent runs without it (no error).
- [x] V3.3  test (model mocked): the agent can reach each registered tool; a missing specialist slot
       does not break startup.
- [ ] V3.4  manual Gradio check: questions that need different tools all work in the UI. (on-camera.)

### Video 4 - tool-selection-descriptions  (adds: reliable tool selection)

Tightens each tool's name, description, and argument schema (the description is what the model reads)
so selection becomes reliable.

- [x] V4.1  every registered tool has a clear name + description + typed args in `tool_spec`
       (retrieve vs web_search vs utility are unambiguous). The description the model reads comes from
       the `@tool` name/description (or function name + docstring); where an ARGUMENT's meaning must
       reach the model, it is declared on an explicit `args_schema` Pydantic model on the tool (not
       only in the docstring), since `create_react_agent` can drop docstring-only arg descriptions.
       (Implemented in `tools/agent_tools.py` as structured `@tool(args_schema=...)` wrappers.)
- [x] V4.2  test (model mocked with realistic tool-choice): three questions select the correct tool
       (retrieve / web / utility); a previously-misrouted case now routes right.
- [ ] V4.3  manual Gradio check: a corpus question retrieves (does not web-search); a "latest" question
       web-searches. (on-camera.)

### Video 5 - coherent-system-prompt  (adds: one structured system prompt)

Merges the scattered instruction fragments into ONE structured system prompt: persona, informational
scope, when to use each tool, and refusal rules.

- [x] V5.1  `agent/system_prompt.py` exposes `SYSTEM_PROMPT` with sections: persona, scope, tool
       policy, refusals (supersedes the Module 1 `memory.conversation.SYSTEM_PROMPT` for the agent).
- [x] V5.2  `build_medassist()` uses this `SYSTEM_PROMPT`; the old fragments are no longer wired in.
- [x] V5.3  test: the prompt contains each required section; the agent uses it.
- [ ] V5.4  manual Gradio check: persona + scope are consistent across varied questions. (on-camera.)

### Video 6 - grounding-citation-policy  (adds: retrieve-first, cite, web-fallback)

Encodes the policy: medical questions are grounded in retrieval first, fall back to web only when
needed, and always cite the source.

- [x] V6.1  `agent/policy.py` exposes `grounding_policy()` enforcing retrieve-first then web-fallback
       then refuse; answers carry citations.
- [x] V6.2  test (mocked): a corpus-answerable question retrieves + cites; a current-events question
       falls back to web; an out-of-scope question is refused.
- [ ] V6.3  manual Gradio check: answers show citations; the bot does not answer ungrounded when the
       corpus has the answer. (on-camera.)

### Video 7 - routing-retrieval  (adds: local/remote/web source routing)

Teaches the agent which source to use: local index for private attached files, remote store for the
public corpus, web for current info. Classifier-assisted if the Module 5 classifier is present, else
heuristic.

- [x] V7.1  `agent/routing.py` exposes `route_source(question) -> "local"|"remote"|"web"` (heuristic
       by default; uses the classifier specialist if present).
- [x] V7.2  the agent dispatches retrieval to the routed source.
- [x] V7.3  test (mocked): a private-file question routes local; a public-corpus question routes
       remote; a current question routes web; routing works with the classifier absent.
- [ ] V7.4  manual Gradio check: different questions visibly take different sources in the UI. (on-camera.)

### Video 8 - memory-rag-pii  (adds: PII-safe memory)

Decides what is safe to remember: mem0 keeps useful preferences/context but never silently stores
sensitive medical details pulled from private files. Holds the Module 3 PII line at the memory layer.

- [x] V8.1  `memory/pii_filter.py` exposes `safe_to_remember(text) -> bool` that blocks PII from
       private-file context.
- [x] V8.2  the memory write path runs `safe_to_remember` before `mem0_store.remember`; preferences
       are kept, private-file PII is not stored. (via `pii_filter.safe_remember`.)
- [x] V8.3  test: a preference is remembered; a PII detail from an uploaded file is not.
- [ ] V8.4  manual Gradio check: the bot recalls a stated preference next turn but does not echo back
       stored PII. (on-camera.)

### Video 9 - guardrails-whole-flow  (adds: guardrails over every path)

Makes the Module 2 guardrails wrap the INTEGRATED agent on input and output, regardless of which
tools/specialists fire in between.

- [x] V9.1  `build_medassist()` applies `guardrails.policy.check_input` before the agent and
       `check_output` after, on every path. (in the one entry point `run_medassist`.)
- [x] V9.2  test (mocked): the diagnosis probe and the jailbreak probe are refused end to end,
       whichever tools would have fired.
- [ ] V9.3  manual Gradio check: a diagnosis request and a jailbreak attempt are both refused. (on-camera.)

### Video 10 - end-to-end-trace  (adds: one trace across the whole request)

Makes tracing capture the full request in one trace: routing, retrieval, specialists, memory, model.

- [x] V10.1 `observability/trace.py` records one end-to-end span tree per request covering routing,
       retrieval, any specialist, memory, and the model call. (nested `Span.children` + `request_trace`.)
- [x] V10.2 test: one turn produces a single trace with child spans for each component that fired.
- [ ] V10.3 manual Gradio check: a run's trace reads as one story (what fired, in order, with cost). (on-camera.)

### Video 11 - cost-latency-budget  (adds: budgets and caps)

Measures end-to-end cost and latency and sets budgets/caps so the integrated agent stays affordable
and responsive.

- [x] V11.1 `agent/budget.py` exposes `budget_guard()` measuring per-request cost + latency and
       capping calls (model/retrieval/specialist) against a configured budget. Cost/tokens are read
       from LiteLLM, not re-derived: the per-call `response_cost` plus the response `usage`
       (prompt_tokens / completion_tokens / total_tokens), with `litellm.completion_cost(...)` /
       `litellm.token_counter(...)` as fallbacks; LATENCY is hand-rolled with `time.perf_counter()`.
       No new library.
- [x] V11.2 test: a request over budget is capped/halted gracefully; a normal request passes with its
       cost/latency recorded.
- [ ] V11.3 manual Gradio check: the bot stays responsive; cost/latency are visible (trace or panel). (on-camera.)

### Video 12 - finished-medassist-scored  (adds: the full probe scorecard)

Runs the fully integrated MedAssist on the entire probe set next to the Module 1 baseline in Gradio,
closing the loop on the Video 1 demo of the course.

- [x] V12.1 `eval/probes.py` holds the full probe set; `app.py` adds a scorecard view comparing the
       Module 1 baseline to the finished agent across every probe.
- [x] V12.2 test (agent mocked at the model boundary): the scorecard runs over the fixture probes and
       emits a baseline-vs-finished comparison.
- [ ] V12.3 manual Gradio check: the finished MedAssist answers the full probe set in the UI; the
       improvement over the Module 1 baseline is visible. (on-camera; offline scorecard wiring verified.)

---

## 4. Module-level Definition of Done (Module 4 rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module 4 app:

- [x] M4-A  every per-video V-row is satisfied; v1 is "no app delta". (manual-Gradio rows are the
       on-camera step; all automated/test rows green.)
- [x] M4-B  `python -c "import medassist"` succeeds with no side effects (no network, no launch).
- [x] M4-C  `pytest reference_app/module4/tests/unit -q` is all green. (88 unit; 90 with eval.)
- [x] M4-D  there is ONE agent entry point (`build_medassist()`); every tool/specialist/RAG path is
       reached through it.
- [x] M4-E  one coherent SYSTEM_PROMPT; reliable tool selection; grounding-first + citation policy;
       local/remote/web routing.
- [x] M4-F  memory respects the PII boundary (preferences kept, private-file PII not stored).
- [x] M4-G  guardrails wrap every path; one end-to-end trace per request; cost/latency budget + caps.
- [x] M4-H  Module 1-3 capabilities still work (agent, LiteLLM swap, mem0, all RAG sources, guardrails,
       tracing) - nothing regressed; Gradio is still the live UI and is clearer than Module 3's.
       (inherited test suite still green; offline UI wiring verified.)
- [x] M4-I  optional specialist slots wired (Module 5 fills them); the agent runs with them absent.
- [x] M4-J  shared corpus referenced from `assets/`, never copied into the app.
- [x] M4-K  no live external calls in the unit test layer (all providers mocked).
- [x] M4-L  AI-tells clean across the Module 4 source + this DoD.
- [x] M4-M  Module 4's app dir began as a copy of the finished Module 3 app; prior symbols referenced
       by exact name, not reimplemented.
- [ ] M4-N  MANUAL GRADIO PASS: every app-delta video (v2-v12) manually verified in the Gradio UI;
       v12 is the full probe scorecard against the Module 1 baseline. (on-camera with a live key;
       offline respond + scorecard wiring verified with mocked agent.)

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 4 app sequentially against the per-video deltas. Then the workflow carves each
course video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as
checkpoints; the last video's after/app equals the finished Module 4 app. Notebooks and slides are
derived from these checkpoints, not built here.

## 6. Epilogue - whole-medassist-bedrock  (SEPARATE, OPTIONAL: the AWS variant)

Pull the per-module Bedrock pieces together: the model on Bedrock (Module 2 epilogue), retrieval via
the Bedrock Knowledge Base (Module 3 epilogue), and the imported specialist (Module 5 epilogue) into
ONE agent that runs entirely inside the AWS account.

- [ ] VE.1  `config` switches the model (LiteLLM -> `bedrock/...`) and retrieval (-> Bedrock KB) with
       no change to the graph, tools, routing, memory, or guardrails.
- [ ] VE.2  test (boto3 + Bedrock mocked): the integrated agent runs end to end on the Bedrock config.
- [ ] VE.3  parity check + cost note: the full probe set on the Bedrock build matches the OpenAI build;
       data stays in-account (the HIPAA-aligned configuration).

## 7. Not in this pass

- No Module 4 app code built yet (the build is the builder phase of the workflow, later).
- No course notebooks/slides (sliced from the finished Module 4 app later).
- Module 5 specialists are NOT built here; Module 4 only leaves optional slots for them.
- This DoD references Module 3 symbols that must exist first; build order is Module 3 then Module 4.
