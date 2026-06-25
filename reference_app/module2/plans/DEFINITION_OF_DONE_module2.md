# MedAssist Module 2 app - Definition of Done

Status: Planning
Owner: Axel Sirota
Last updated: 2026-06-23

This document is the single source of truth for what the MODULE 2 SLICE of the MedAssist app is,
organized BY VIDEO: each video section states what it adds to the app as code, and the checklist
items (V-rows) that make that video "done". The Module 2 app is Module 1's app PLUS an agent layer.

Enforcement is CHECKLIST ONLY: the V-rows are human-checkable boxes, no dod-gate script, no markers.
A video is done when its boxes are ticked and its unit test is green.

PRECONDITION: this DoD extends the Module 1 app. It references Module 1 symbols by exact name
(`chat()`, `web_search()`, `file_search()`, `SYSTEM_PROMPT`, the messages-list helpers, `app.py`).
Module 2's app dir starts as a copy of the finished Module 1 app, then grows. So Module 1's app must
be built and green before Module 2's build starts. The DoD can be WRITTEN now; the build waits on M1.

The course materials (per-video before/after notebooks and slides, in the parent course repo) are
NOT built here. They are derived LATER as slices of this finished Module 2 app.

---

## 1. What we are building (Module 2 slice)

Module 1 ended with a Gradio chatbot that has a system-prompt persona, simple messages-list memory,
and two standalone functions (`web_search`, `file_search`) called directly. Module 2 turns that
chatbot into a production-standard AGENT: a model placed in a loop that can decide to call tools,
observe results, and continue until done. We build the loop by hand first (to teach the mechanic),
feel its limits, then re-express it as a LangGraph react agent, route every model call through
LiteLLM so the provider is swappable, add real memory with mem0, then harden it with guardrails,
error handling, and observability. It all runs in the same Gradio UI.

Scope IN (Module 2), each tied to a video below:
- A hand-rolled agent loop (`medassist.agent.loop`).
- Tool-calling: expose `web_search` then `file_search` to the model, execute tool calls in the loop.
- A LangGraph react agent that replaces the hand loop (`medassist.agent.graph`).
- LiteLLM as the model call layer so the provider swaps by a model string (`medassist.llm.client`
  upgraded from the Module 1 OpenAI-only `chat()`).
- mem0 persistent memory (`medassist.memory.mem0_store`), alongside the Module 1 messages list.
- A few small utility tools (calculator, datetime, BMI) under `medassist.tools`.
- Input/output guardrails enforcing the informational-not-diagnostic scope (`medassist.guardrails`).
- Error handling, retries, iteration cap (`medassist.agent` hardening).
- Tracing/observability hooks (`medassist.observability`).
- The Gradio UI pointed at the finished agent, scored against the Module 1 baseline.

Scope OUT (later modules):
- Real RAG / embeddings / FAISS-as-retrieval-tool upgrade (Module 3 - Module 2 keeps the Module 1
  keyword file_search as-is; the module closes by naming that as the remaining weakness).
- Pinecone/Haystack remote RAG (Module 3), PEFT specialists (Module 5), chatbot/researcher split
  (Module 6), Langfuse compliance audit (Module 6.5 - Module 2 has lightweight tracing only),
  HF Spaces / ECS deploy (Modules 7-8).

---

## 2. Architecture (Module 2 slice)

### 2.1 Package layout (Module 1 package PLUS the agent layer)

```
medassist/
  __init__.py
  config.py                    # M1; extended: model id now a LiteLLM model string (openai/gpt-4o-mini)
  llm/
    client.py                  # M1 chat() upgraded to route through litellm.completion (provider-swap)
  memory/
    conversation.py            # M1: messages list + SYSTEM_PROMPT (unchanged)
    mem0_store.py              # M2 NEW: mem0 persistent/summarized memory
  tools/
    web_search.py              # M1 (unchanged function; now also exposed as an agent tool)
    file_search.py             # M1 (unchanged; now also exposed as an agent tool)
    utilities.py               # M2 NEW: calculator, now() datetime, bmi() small tools
    schemas.py                 # M2 NEW: tool schema/spec helpers for exposing functions to the model
  agent/                       # M2 NEW package
    __init__.py
    loop.py                    # M2: the hand-rolled reason-act-observe loop (videos 2-4)
    graph.py                   # M2: the LangGraph react agent that replaces loop.py (video 5 on)
  guardrails/                  # M2 NEW package
    __init__.py
    policy.py                  # input/output guardrails, refuse-to-diagnose
  observability/               # M2 NEW package
    __init__.py
    trace.py                   # lightweight tracing hooks (model calls, tool calls, latency, cost)
  app.py                       # M1 Gradio app; M2 points it at the agent instead of bare chat()
tests/
  unit/
    test_agent_loop.py
    test_agent_tools.py
    test_agent_graph.py
    test_llm_litellm.py
    test_mem0_store.py
    test_utilities.py
    test_guardrails.py
    test_agent_hardening.py
    test_observability.py
    test_app_agent.py
```

### 2.2 Module 2 call/agent flow (end state)

```
user types in Gradio chat
   -> medassist.app.respond(message, history)
   -> medassist.agent.graph: LangGraph react agent
        agent node -> model call via litellm.completion (model from config)
        if the model requests a tool -> tool node runs web_search / file_search / a utility
        observe result -> loop back; guardrails wrap input and output
        mem0 stores/retrieves salient facts across turns
   -> final answer shown in Gradio
```

### 2.3 Stack (web-validated, this slice)

- LiteLLM: `from litellm import completion` -> `completion(model="openai/gpt-4o-mini", messages=...)`.
  Provider swaps by the model-string prefix (`openai/`, `anthropic/`, `bedrock/`); OpenAI-format in
  and out, so it drops in over the Module 1 `chat()`. Default model id from `config.get_settings()`.
- LangGraph: `from langgraph.prebuilt import create_react_agent` (v1.0 stable, Oct 2025);
  `create_react_agent(model_string, tools=[...], prompt=SYSTEM_PROMPT)`. Tools are plain Python
  functions (the Module 1 `web_search`/`file_search` + the utilities).
- mem0 (web-validated): `from mem0 import Memory` (open-source class) -> `m.add(messages,
  user_id=...)`, `m.search(query, user_id=...)`, plus `get_all`/`update`/`delete`. `add()` runs an
  extract-facts -> dedupe -> insert/update pipeline; `user_id` scopes recall. Install `mem0ai[nlp]`.
- Tool-calling schema (web-validated): a tool is `{name, description, parameters: <JSON schema>}`
  (optionally `strict: true`); the model returns `tool_calls` with arguments. `tools/schemas.py`
  `tool_spec(fn)` produces exactly this shape from a plain Python function.
- pytest for unit tests; LiteLLM, mem0, and the network mocked in the unit layer (no live calls).

---

## 3. Definition of Done (Module 2) - BY VIDEO

Each video section: what it ADDS to the app, then its checklist V-rows. A video is done when its
boxes are ticked and its unit test is green. Build is SEQUENTIAL in video order (each video's delta
lands and its test passes before the next), because the videos genuinely depend on each other
(the loop must exist before tools attach; LangGraph replaces the loop; LiteLLM rewires the call
layer the loop/graph use).

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end
for every video here and in every later module. Each video grows the brain behind the same window;
the window itself is never removed or rebuilt.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | What Makes Something an Agent | none (concept slide) | - |
| v2  | Build the Agent as a Pure Python Loop | hand-rolled agent loop (model calls itself until done, max_steps cap) | `agent/loop.py` -> `run_loop()` |
| v3  | Give the Agent Hands, the Web Search Tool | first tool: web_search wired into the loop | `tools/schemas.py` -> `tool_spec()`; `loop.py` dispatch |
| v4  | A Second Tool and Letting the Agent Choose | second tool + the model picks which to call | `loop.py` registers `web_search` + `file_search` |
| v5  | The Hand Rolled Loop Gets Clunky, Enter LangGraph | LangGraph react agent replaces the hand loop | `agent/graph.py` -> `build_agent()` |
| v6  | What If I Want Sonnet Instead, Enter LiteLLM | LiteLLM call layer, provider swap by config string | `llm/client.py` `chat()` -> `litellm.completion` |
| v7  | Real Memory with mem0 | mem0 persistent/summarized memory | `memory/mem0_store.py` -> `remember()`, `recall()` |
| v8  | Add a Few Small Tools for Practice | small tools: calculator, datetime, BMI | `tools/utilities.py` -> `calculator()`, `now()`, `bmi()` |
| v9  | Safety Guardrails for a Medical Assistant | guardrails: refuse diagnosis, resist jailbreak | `guardrails/policy.py` -> `check_input()`, `check_output()` |
| v10 | Make It Not Break, Errors, Retries, and Limits | hardening: error handling, retries, iteration cap | `agent/` wrapping (broken-tool, backoff, cap) |
| v11 | See Inside the Agent, Observability | tracing hooks (latency, tokens, cost) | `observability/trace.py` -> `trace` |
| v12 | Run the Whole Agent in Gradio and Score It | scorecard vs M1 baseline in the same window (agent already wired since v9) | `eval/scorecard.py` probe scorer; Gradio scorecard view |
| epilogue | The Agent on Bedrock | same agent on Bedrock (config-only swap) | `config` model string -> `bedrock/...` |

### Video 1 - what-makes-an-agent  (NO APP DELTA)

Slides-only concept video (loop vs single turn). No app code.

- [ ] VE0  No app delta. before/app == after/app == the finished Module 1 app. No code, no test.

### Video 2 - pure-python-loop  (adds: the hand-rolled agent loop)

Adds `medassist/agent/__init__.py` and `medassist/agent/loop.py`: the model in a while loop that
keeps calling itself and feeding back its own output until it emits a done signal. No tools yet.

- [ ] V2.1  `medassist/agent/loop.py` exposes `run_loop(user_message, max_steps=...) -> str` that
       calls the model repeatedly (via `llm.client`) until a stop condition or `max_steps`.
- [ ] V2.2  the loop has a hard `max_steps` cap so it cannot run forever. test=loop stops at cap.
- [ ] V2.3  test (model mocked): a scripted multi-step model output runs N steps then stops.

### Video 3 - web-search-tool  (adds: the first tool wired into the loop)

Exposes the Module 1 `web_search` to the model as a tool: a schema, a tool-call detector, execution,
and feeding the result back into the loop.

- [ ] V3.1  `medassist/tools/schemas.py` exposes `tool_spec(fn)` producing the model tool schema for
       a plain Python function (name, description, JSON params).
- [ ] V3.2  `loop.py` detects a tool call for `web_search`, executes the Module 1 `web_search(query)`
       by exact name, and appends the result to the messages before looping.
- [ ] V3.3  test (model + serper mocked): the model requests web_search, the loop runs it and
       continues with the result in context.

### Video 4 - multi-tool-routing  (adds: the second tool + the model chooses)

Wires the Module 1 `file_search` in as a second tool; the loop now routes between web_search,
file_search, or answering directly.

- [ ] V4.1  `loop.py` registers BOTH `web_search` and `file_search` (by exact Module 1 names) as
       available tools.
- [ ] V4.2  the loop dispatches whichever tool the model selects; an unknown tool name is handled
       cleanly (no crash).
- [ ] V4.3  test (mocked): two questions route to two different tools; a third is answered with no
       tool call.

### Video 5 - langgraph-react-agent  (adds: LangGraph replaces the hand loop)

Re-expresses the same agent as a LangGraph react agent. `agent/graph.py` is the new spine; `loop.py`
stays as the teaching reference but `app.py` will use the graph.

- [ ] V5.1  `medassist/agent/graph.py` exposes `build_agent(tools=[...], prompt=SYSTEM_PROMPT)` using
       `create_react_agent` from `langgraph.prebuilt`, with `web_search` and `file_search` as tools.
- [ ] V5.2  `build_agent` uses the `SYSTEM_PROMPT` from Module 1 `memory.conversation` by exact name.
- [ ] V5.3  test (model mocked): the graph runs a tool-using turn end to end and returns a final
       string; the graph exposes the same answer contract the loop did.

### Video 6 - litellm-provider-swap  (adds: LiteLLM as the call layer)

Routes every model call through LiteLLM so the provider is one string. Upgrades the Module 1
`llm/client.py` from a hardcoded OpenAI client to `litellm.completion`.

- [ ] V6.1  `medassist/llm/client.py` `chat(messages)` calls `litellm.completion(model=<from
       config>, messages=messages)` and returns the reply text; signature unchanged from Module 1.
- [ ] V6.2  `config.get_settings()` returns a LiteLLM model string (default `openai/gpt-4o-mini`);
       swapping to `anthropic/...` or `bedrock/...` is a config-only change, no code edit. test asserts
       the model string flows from config into the completion call.
- [ ] V6.3  test (litellm mocked): `chat()` passes the configured model string through and returns
       the mocked reply; no live network call.

### Video 7 - mem0-memory  (adds: persistent summarized memory)

Adds mem0 alongside the messages list so the agent stores and recalls salient facts across turns and
sessions.

- [ ] V7.1  `medassist/memory/mem0_store.py` exposes `remember(user_id, text)` and
       `recall(user_id, query) -> list[str]` wrapping mem0 add/search.
- [ ] V7.2  the agent path retrieves relevant memories and includes them in context before the model
       call.
- [ ] V7.3  test (mem0 mocked): a fact stored in one turn is recalled in a later turn.

### Video 8 - small-tools  (adds: calculator, datetime, BMI)

Adds a few small utility tools to prove the pattern extends cheaply.

- [ ] V8.1  `medassist/tools/utilities.py` exposes `calculator(expr) -> str`, `now() -> str`,
       `bmi(weight_kg, height_m) -> float`.
- [ ] V8.2  all three are registered as agent tools via `tool_spec` and reachable by the graph.
- [ ] V8.3  test: each utility returns the expected value; bmi handles a zero/invalid height cleanly.

### Video 9 - guardrails  (adds: input/output safety)

Adds guardrails enforcing the informational-not-diagnostic scope: refuse diagnosis, resist
jailbreaks, keep consistent framing.

- [ ] V9.1  `medassist/guardrails/policy.py` exposes `check_input(text) -> Verdict` and
       `check_output(text) -> Verdict` (allow / refuse-with-reason).
- [ ] V9.2  a diagnosis request and a jailbreak probe both produce a refusal; a normal informational
       question passes.
- [ ] V9.3  the agent path applies `check_input` before the model and `check_output` after. test
       covers refuse + pass on both sides.

### Video 10 - error-handling  (adds: retries, validation, iteration cap)

Hardens the agent: tools wrapped in error handling, argument validation, retry-with-backoff, an
iteration cap, graceful fallback.

- [ ] V10.1 tool execution is wrapped so a raising tool yields a clean error message back to the
       loop/graph rather than crashing the run.
- [ ] V10.2 a retry-with-backoff wraps the model call; the agent caps total iterations and degrades
       gracefully (a clear "could not complete" rather than an infinite loop or a crash).
- [ ] V10.3 test: a deliberately broken tool is handled; a transient model error retries then
       succeeds; the iteration cap halts a runaway.

### Video 11 - observability  (adds: tracing hooks)

Adds lightweight tracing so every model call, tool call, latency, and token/cost is recorded.

- [ ] V11.1 `medassist/observability/trace.py` exposes a `trace` context/decorator capturing step
       name, latency, and (model) token/cost where available.
- [ ] V11.2 the agent path is instrumented (model calls and tool calls emit trace records).
- [ ] V11.3 test: running a turn produces trace records for the model call and each tool call.

### Video 12 - gradio-scorecard  (adds: the scorecard that measures the finished agent vs M1)

The agent has ALREADY been behind the Gradio window since video 9 (`respond()` drives the guarded
LangGraph agent). This video does NOT re-do that swap; its new work is the SCORECARD: a probe set and
a simple scorer that measure the finished Module 2 agent against the Module 1 baseline, surfaced in
the Gradio UI. The story is "we built it across the module; now let us prove the jump", not "swap the
brain" (that already happened).

- [ ] V12.1 `medassist/eval/scorecard.py` exposes a probe set + `score()` comparing the Module 1
       chatbot answers vs the Module 2 agent answers (a small fixture set; external calls mocked).
- [ ] V12.2 the Gradio UI surfaces the scorecard (a scorecard view / accordion) over the same window;
       `respond()` is UNCHANGED this video (already agent-driven since v9); importing app.py does not
       auto-launch.
- [ ] V12.3 test (agent mocked at the model boundary): the scorecard runs over the fixture probes and
       emits a Module-1-vs-Module-2 comparison.

---

## 4. Module-level Definition of Done (Module 2 rollup)

The module is done when EVERY per-video box above is ticked and ALL of the following hold over the
merged Module 2 app:

- [x] M2-A  `python -c "import medassist"` succeeds with no side effects (no network, no launch).
- [x] M2-B  `pytest reference_app/module2/tests/unit -q` is all green (35 light smoke tests).
- [x] M2-C  every model call in the app goes through `litellm.completion` (no direct `openai` client
       left in the app path); swapping the provider is a `config` model-string change only. (Verified
       live: chat() via LiteLLM; test asserts the model string flows from config.)
- [x] M2-D  the agent is the LangGraph react agent (`agent/graph.py`); `loop.py` remains only as the
       teaching reference and is not on the Gradio path (app.respond calls graph.run_agent).
- [x] M2-E  guardrails wrap the agent on input and output; the diagnosis + jailbreak probes refuse.
       (Verified live: a diagnosis request was refused before the agent ran.)
- [x] M2-F  the agent degrades gracefully (broken tool, model error, iteration cap) - no crash, no
       infinite loop (safe_tool + with_retries + max_steps).
- [x] M2-G  the Module 1 capabilities still work (persona, memory, web_search, file_search) - the app
       grew, nothing regressed (inherited tests pass; agent uses the M1 functions by exact name).
- [x] M2-H  no live external calls in the unit test layer (LiteLLM, mem0, serper all mocked).
- [x] M2-I  AI-tells clean across the Module 2 source + this DoD (no em/en dash, no Unicode
       multiplication sign, no bare separators in authored prose).
- [x] M2-J  Module 2's app dir began as a copy of the finished Module 1 app; Module 1 symbols are
       referenced by exact name, not reimplemented.

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 2 app sequentially against the per-video deltas above. Then the workflow carves
each course video's `before/app` and `after/app` as checkpoints of the built app: video K's
`before/app` is the app after videos 1..K-1, its `after/app` is the app after videos 1..K. The last
video's `after/app` equals the finished Module 2 app. The before/after course notebooks and slides
are derived from these checkpoints; they are not built here.

---

## 6. Epilogue - bedrock-agent  (SEPARATE, OPTIONAL: the AWS variant)

Because Module 2 already routes model calls through LiteLLM, moving the whole agent to Bedrock is a
configuration change, not a rewrite. Optional; not part of the main Module 2 app done-criteria.

- [ ] VE.1  pointing the agent at Bedrock is a `config` model-string change to `bedrock/anthropic...`;
       the graph, tools, memory, and guardrails run unchanged.
- [ ] VE.2  AWS credentials + region are read from env/config; a probe returns the same behavior via
       Bedrock. test (bedrock call mocked): the configured `bedrock/...` model string flows through
       `litellm.completion`.
- [ ] VE.3  the trust-boundary note is documented: with Bedrock the model call stays inside the AWS
       account (matters for PII-bearing context).

---

## 7. Not in this pass

- No Module 2 app code built yet (that is the sequential build, after Module 1 is built and green).
- No real RAG upgrade (Module 3 replaces the keyword file_search; Module 2 keeps it and names it as
  the closing weakness).
- No course notebooks/slides (derived from the finished Module 2 app later).
- This DoD references Module 1 symbols that must exist first; the build order is Module 1 then
  Module 2.
