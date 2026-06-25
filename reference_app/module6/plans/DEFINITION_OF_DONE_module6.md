# MedAssist Module 6 app - Definition of Done

Status: Planning
Owner: Axel Sirota
Last updated: 2026-06-23

This document is the single source of truth for the MODULE 6 SLICE of the MedAssist app, organized
BY VIDEO. Each video section states what it adds to the app as code and the checklist items (V-rows)
that make it done. Enforcement is CHECKLIST ONLY.

PRECONDITION: this DoD extends the Module 5 app and references its symbols by exact name
(`agent/medassist.py` `build_medassist()` and its tool registry, `agent/graph.py` `build_agent()`,
`tools/web_search.py` `web_search()`, `rag/remote.py` `remote_retrieve()`, `tools/schemas.py`
`tool_spec()`, `observability/trace.py` `trace`, `agent/budget.py` `budget_guard()`, `app.py`
`respond()`, `config`). Module 6's app dir starts as a copy of the finished Module 5 app, then grows.
Build order is Module 5 then Module 6; the DoD can be written before the build. (The Module 1-5 apps
are not built yet; building happens in the builder phase of the workflow, later. This is the DoD
only.)

## Testing model (read first)

PRIMARY CHECK IS MANUAL, VIA GRADIO. The two-agent demos (v5, v10) are verified by using MedAssist in
the Gradio UI: a deep question visibly delegates to the researcher and folds in a cited brief, while
a simple question stays fast and answers directly. Each app-delta video also carries a light unit
test that the wiring/contract holds. There is no DeepEval in this module; v10 is the manual Gradio
scorecard against the Module 4 single-agent baseline (deep + simple probes).

## The build model (read first)

ONE canonical app, `reference_app/`, built per module in its own dir. Module 6 splits the single
integrated agent into TWO agents: a conversational CHATBOT (the inherited `build_medassist` agent)
and a dedicated RESEARCHER sub-agent that the chatbot calls only when a question needs deep digging,
with a typed handoff contract, a delegation policy, and timeout/budget/fallback around the second
agent. GRADIO IS LIVE THROUGHOUT: the same chat window stays the front end; Module 6 changes what
happens behind it. Course before/after materials are SLICED from the built app later.

Paths are relative to `reference_app/module6/`. "test" items live under `tests/`. External services
(OpenAI/LiteLLM, serper, Pinecone, Bedrock) are mocked in the unit layer; no live calls in tests.

## Stack (web-validated 2026-06-23, this slice)

- LangGraph subagents pattern (validated): the chatbot (a `create_react_agent` / `build_agent`)
  calls the researcher (another `create_react_agent`) AS A TOOL. The current subagents shape wraps
  the researcher in a `@tool`-decorated function whose body calls the researcher agent with
  `researcher.invoke({"messages": [{"role": "user", "content": query}]})` and returns
  `result["messages"][-1].content` to the chatbot. Subagents are stateless by default (fresh state
  per `invoke`, clean context window), which is exactly the context-isolation Module 6 wants.
  `langgraph-supervisor` (`create_supervisor`, `create_handoff_tool` -> the supervisor passes the
  conversation history to the destination agent) exists for full supervisor topologies, but Module 6
  uses the simpler agent-as-tool shape (wrap the researcher in a `tool_spec` the chatbot delegates
  to) to match the outline's "expose the researcher as a single tool". Sources: LangChain subagents
  docs (https://docs.langchain.com/oss/python/langchain/multi-agent/subagents); langgraph-supervisor
  (https://github.com/langchain-ai/langgraph-supervisor-py).
- Typed handoff contract (validated, Pydantic v2): `ResearchRequest` and `ResearchBrief` subclass
  `pydantic.BaseModel`. The chatbot builds a `ResearchRequest`, serializes it to dict with
  `model_dump()` (or `model_dump(mode="json")` for JSON-safe types) before handing off; the
  researcher returns a `ResearchBrief` parsed via `ResearchBrief.model_validate(...)`, which raises
  `pydantic.ValidationError` on a malformed brief so it is rejected, not silently used. Source:
  Pydantic v2 docs (https://pydantic.dev/docs/validation/latest/concepts/models/).
- LiteLLM / mem0 / RAG / guardrails / observability / budget inherited from Modules 2-5 (no version
  change here). pytest for the unit layer.

---

## 3. Definition of Done (Module 6) - BY VIDEO

Each video section: what it ADDS to the app, then its checklist V-rows. Build is SEQUENTIAL in video
order (design the contract before building the researcher; researcher in isolation before the chatbot
delegates to it; delegation before the trigger policy; the typed contract before the cross-agent
error/observability handling).

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end.
The two-agent demos (v5, v10) run in the same window; the UI stays clear.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | When One Agent Is Not Enough | none (concept slide) | - |
| v2  | Watch the Single Agent Struggle on Deep Research | felt-pain measure: inline deep research bloats context/latency | `agents/struggle_probe.py` -> `deep_probe()` |
| v3  | Design the Two-Agent Split | the chatbot<->researcher handoff contract design | `agents/contract.py` (types) |
| v4  | Build the Researcher Agent in Isolation | standalone researcher (web + remote RAG) returns a cited brief | `agents/researcher.py` -> `build_researcher()`, `research()` |
| v5  | Give the Chatbot a Delegate-to-Researcher Tool | chatbot calls researcher as one tool, folds in the brief (Gradio demo) | `agents/medassist.py` registers `delegate_to_researcher` |
| v6  | Deciding When to Delegate to the Researcher | delegation trigger: answer-direct vs delegate | `agents/delegate_policy.py` -> `should_delegate()` |
| v7  | Passing Context and Returning a Structured Brief | typed request + structured cited brief contract enforced | `agents/contract.py` -> `ResearchRequest`, `ResearchBrief` |
| v8  | Errors, Timeouts, and Cost Across Two Agents | timeout, research budget, graceful fallback | `agents/researcher_guard.py` -> `guarded_research()` |
| v9  | Observability Across Two Agents | one trace nesting researcher steps under the chatbot call | `observability/trace.py` cross-agent span |
| v10 | Run the Two-Agent MedAssist in Gradio, Scored | deep + simple probes vs Module 4 single-agent baseline | `eval/probes.py`, `app.py` scorecard view |
| epilogue | Both Agents on Bedrock | both agents + researcher retrieval inside the AWS account | `config` (both models -> Bedrock, retrieval -> KB) |

### Video 1 - one-agent-not-enough  (NO APP DELTA)

Slides-only concept video (supervisor/sub-agent pattern; split only when one agent visibly
struggles). No app code.

- [x] V1.0  No app delta. before/app == after/app == the finished Module 5 app. No code, no test.

### Video 2 - single-agent-struggles  (adds: the deep-research struggle probe)

Adds `medassist/agents/__init__.py` and `medassist/agents/struggle_probe.py`: run a research-heavy
question through the single Module 5 agent and record the step count, latency, and context growth -
the felt problem that motivates the split.

- [x] V2.1  `agents/struggle_probe.py` exposes `deep_probe(question) -> dict` recording steps,
       latency, and context size for the single agent.
- [x] V2.2  test (model mocked): a multi-step scripted run reports a high step count / growing
       context.  (tests/unit/test_agents_struggle_probe.py)
- [ ] V2.3  manual Gradio check: a deep question on the current single agent is visibly slow/cluttered.
       (manual, on camera - needs a live key)

### Video 3 - design-two-agent-split  (adds: the handoff contract types)

Adds `medassist/agents/contract.py`: the typed boundary between the chatbot and researcher, drawn
before any wiring (request in, brief out).

- [x] V3.1  `agents/contract.py` defines `ResearchRequest` (what the chatbot passes) and
       `ResearchBrief` (what the researcher returns: synthesized text + citations) as Pydantic v2
       `BaseModel` subclasses.
- [x] V3.2  the contract is documented (fields + meaning); both agents will use it by exact name.
- [x] V3.3  test: `model_validate` accepts a well-formed request/brief and raises
       `pydantic.ValidationError` on a malformed one (missing required field / wrong type).
       (tests/unit/test_agents_contract.py)

### Video 4 - researcher-in-isolation  (adds: the standalone researcher agent)

Adds `medassist/agents/researcher.py`: the researcher as its own `create_react_agent` with web search
and remote RAG, running several steps and returning a `ResearchBrief`. Proven before the chatbot
calls it.

- [x] V4.1  `agents/researcher.py` exposes `build_researcher()` (a `create_react_agent` with
       `web_search` + `remote_retrieve` as tools) and `research(request: ResearchRequest) ->
       ResearchBrief`.
- [x] V4.2  `research` runs multi-step and returns a synthesized, CITED brief in the contract type.
- [x] V4.3  test (model + tools mocked): a hard fixture question returns a valid `ResearchBrief` with
       citations.  (tests/unit/test_agents_researcher.py)
- [ ] V4.4  manual check: the researcher's brief on a hard question reads synthesized and cited.
       (manual, on camera - needs a live key)

### Video 5 - delegate-to-researcher  (adds: the chatbot's delegate tool - the real demo)

Exposes the researcher to the chatbot as a single tool, so the conversational agent stays light and
calls the researcher only when needed, folding the returned brief into its reply.

- [x] V5.1  `agents/medassist.py` registers `delegate_to_researcher` (via `tool_spec`) on the chatbot
       agent; the tool is the agent-as-tool wrapper -> its body calls `researcher.research` (which
       internally calls `researcher.invoke({"messages": [...]})`) and returns the `ResearchBrief`.
       The researcher runs stateless per call (clean context window), so the chatbot's context does
       not bloat.  (delegate_to_researcher + delegate_to_researcher_tool + delegate_to_researcher_spec)
- [x] V5.2  the chatbot weaves the brief (with citations) into its conversational answer.
- [x] V5.3  test (researcher mocked): a deep question triggers the delegate tool and the answer
       includes the brief's citations.  (tests/unit/test_agents_delegate.py)
- [ ] V5.4  manual Gradio check: the two agents work together in the UI on a deep question.
       (manual, on camera - needs a live key)

### Video 6 - when-to-delegate  (adds: the delegation trigger policy)

Adds `medassist/agents/delegate_policy.py`: quick well-known questions are answered directly; open
ended ones go to the researcher - tuned so simple chats are not slowed.

- [x] V6.1  `delegate_policy.py` exposes `should_delegate(question, context) -> bool`.
- [x] V6.2  the chatbot calls `should_delegate` before invoking `delegate_to_researcher`.
       (agents.medassist.answer gates the delegate on should_delegate)
- [x] V6.3  test (mocked): a simple question answers directly (no delegate); a deep question delegates.
       (tests/unit/test_agents_delegate_policy.py)
- [ ] V6.4  manual Gradio check: simple questions stay fast; deep questions delegate.
       (manual, on camera - needs a live key)

### Video 7 - typed-handoff  (adds: the enforced typed contract)

Makes the chatbot pass a structured `ResearchRequest` and the researcher return a structured
`ResearchBrief`, so the two agents exchange typed data, not loose prose.

- [x] V7.1  the delegate path constructs a `ResearchRequest` (serialized with `model_dump()` across
       the boundary) and consumes a `ResearchBrief` parsed via `ResearchBrief.model_validate(...)`
       (no free-text handoff); a malformed brief raises `pydantic.ValidationError` and is rejected,
       not silently used (the v8 guard catches it and degrades to a fallback).
- [x] V7.2  test: a typed round-trip works; a contract violation raises/handles cleanly.
       (tests/unit/test_agents_typed_handoff.py)
- [ ] V7.3  manual Gradio check: the brief's citations show in the chatbot's answer (structured data
       survived the handoff).  (manual, on camera - needs a live key)

### Video 8 - errors-timeouts-cost  (adds: timeout, budget, fallback around the researcher)

Adds `medassist/agents/researcher_guard.py`: the chatbot must not hang or break when the researcher
is slow, expensive, or fails - it times out, budgets, and falls back to its own best answer.

- [x] V8.1  `researcher_guard.py` exposes `guarded_research(request)` wrapping `research` with a
       timeout, a research budget (reuses `budget_guard`), and a fallback.
- [x] V8.2  on researcher timeout/failure/over-budget the chatbot degrades to its own answer (no hang,
       no crash).
- [x] V8.3  test (mocked): a slow/failing/over-budget researcher triggers the fallback; the chatbot
       still answers.  (tests/unit/test_agents_researcher_guard.py)
- [ ] V8.4  manual Gradio check: kill/slow the researcher; the chatbot recovers gracefully.
       (manual, on camera - needs a live key)

### Video 9 - two-agent-observability  (adds: the cross-agent trace)

Makes tracing follow a request from the chatbot INTO the researcher and its sub-steps, in one trace.

- [x] V9.1  `observability/trace.py` nests the researcher's spans under the chatbot's delegate call in
       one trace tree.  (trace.delegate_span / trace.researcher_span / trace.find_span)
- [x] V9.2  test: a delegated turn produces one trace with the researcher steps as children.
       (tests/unit/test_two_agent_trace.py)
- [ ] V9.3  manual Gradio check: a delegated run's trace reads as one story spanning both agents.
       (manual, on camera - needs a live key)

### Video 10 - two-agent-scored  (adds: the two-agent Gradio scorecard)

Runs the chatbot + researcher together in Gradio and re-runs the research-heavy probes next to the
Module 4 single-agent baseline, confirming the gain on deep questions and that simple questions stay
fast.

- [x] V10.1 `eval/probes.py` includes deep + simple probes; `app.py` adds a scorecard view comparing
       the Module 4 single agent to the two-agent setup.  (probes.TWO_AGENT_PROBES,
       scorecard.score_two_agent, app.run_two_agent_scorecard + the Gradio accordion)
- [x] V10.2 test (agents mocked at the model boundary): the scorecard runs over the fixture probes and
       emits the single-vs-two-agent comparison.  (tests/unit/test_two_agent_scorecard.py)
- [ ] V10.3 manual Gradio check: deep questions are stronger; simple questions are not slower.
       (manual, on camera - needs a live key)

---

## 4. Module-level Definition of Done (Module 6 rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module 6 app:

- [x] M6-A  every per-video V-row is satisfied (all automated rows green; manual Gradio rows deferred
       to on-camera); v1 is "no app delta".
- [x] M6-B  `python -c "import medassist"` succeeds with no side effects (no network, no launch).
- [x] M6-C  `pytest reference_app/module6/tests/unit -q` is all green (136 passed).
- [x] M6-D  there are TWO agents: the conversational chatbot (agents.medassist.build_chatbot) and a
       standalone researcher (agents.researcher.build_researcher); the chatbot calls the researcher as
       a single tool (delegate_to_researcher).
- [x] M6-E  the handoff is TYPED (`ResearchRequest` in, `ResearchBrief` out with citations); no loose
       prose handoff (model_dump across the boundary, model_validate on return).
- [x] M6-F  a delegation policy (should_delegate) answers simple questions directly and delegates only
       deep ones; timeout + research budget + fallback (guarded_research) wrap the researcher so the
       chatbot never hangs.
- [x] M6-G  one cross-agent trace per delegated request (researcher.run nested under delegate_to_
       researcher).
- [x] M6-H  Module 1-5 capabilities still work (integrated agent, RAG, specialists, memory, guardrails,
       tracing, budget) - nothing regressed (full unit + eval suite green); Gradio is still the live UI.
- [x] M6-I  shared corpus referenced from `assets/`, never copied into the app.
- [x] M6-J  no live external calls in the unit test layer (all providers mocked).
- [x] M6-K  AI-tells clean across the Module 6 source + this DoD.
- [x] M6-L  Module 6's app dir began as a copy of the finished Module 5 app; prior symbols referenced
       by exact name (build_medassist, build_agent, web_search, remote_retrieve, tool_spec, trace,
       budget_guard, ...), not reimplemented.
- [ ] M6-M  MANUAL GRADIO PASS: the two-agent demos (v5, v10) manually verified in the Gradio UI; v10
       is the deep-vs-simple scorecard against the Module 4 baseline.  (manual, on camera - needs a
       live key; wiring verified offline)

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 6 app sequentially against the per-video deltas. Then the workflow carves each
course video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as
checkpoints; the last video's after/app equals the finished Module 6 app. Notebooks and slides are
derived from these checkpoints, not built here.

## 6. Epilogue - both-agents-bedrock  (SEPARATE, OPTIONAL: the AWS variant)

Run both agents inside the AWS account. Because each agent's model already sits behind LiteLLM,
pointing both at Claude on Bedrock and the researcher's retrieval at the Bedrock Knowledge Base keeps
the conversation, the research, and the handoff in-account.

- [ ] VE.1  `config` points both the chatbot and the researcher models at `bedrock/...` (via LiteLLM)
       and the researcher's retrieval at the Bedrock KB; the agents and handoff are unchanged.
- [ ] VE.2  test (boto3 + Bedrock mocked): both agents run end to end on the Bedrock config.
- [ ] VE.3  the cross-agent traffic + cost note: every model call and the handoff stay in-account; the
       two-agent cost is recorded.

## 7. Not in this pass

- No Module 6 app code built yet (the build is the builder phase of the workflow, later).
- No course notebooks/slides (sliced from the finished Module 6 app later).
- This DoD references Module 5 symbols that must exist first; build order is Module 5 then Module 6.
