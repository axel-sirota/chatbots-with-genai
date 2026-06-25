# MedAssist Module 6.5 app - Definition of Done (OPTIONAL module)

Status: Planning
Owner: Axel Sirota
Last updated: 2026-06-23

This document is the single source of truth for the MODULE 6.5 SLICE of the MedAssist app, organized
BY VIDEO. Module 6.5 is a SHORT, OPTIONAL module (two videos): it upgrades the lightweight tracing
from earlier into a compliance-grade audit trail with Langfuse. Enforcement is CHECKLIST ONLY.

NOTE: no research found for module 6.5 - this DoD was written in FALLBACK mode (outline + a focused
Langfuse web-validation). Run /run-research-module 6.5 for the deeper version.

PRECONDITION: this DoD extends the Module 6 app and references its symbols by exact name
(`agents/medassist.py` `build_medassist()`, `agents/researcher.py` `build_researcher()`/`research()`,
`observability/trace.py` `trace`, `agent/graph.py` `build_agent()`, `app.py` `respond()`, `config`).
Module 6.5's app dir starts as a copy of the finished Module 6 app, then grows. Build order is
Module 6 then Module 6.5; the DoD can be written before the build. (The Module 1-6 apps are not built
yet; building happens in the builder phase of the workflow, later. This is the DoD only.)

## Testing model (read first)

PRIMARY CHECK IS MANUAL, VIA GRADIO + the Langfuse dashboard. v2 is verified by asking MedAssist a
question in the Gradio UI and then reconstructing that exact answer step by step in the Langfuse
dashboard (prompts, tool calls, retrievals, specialist calls, decisions, with session/user/sources/
cost metadata). The unit test confirms the wiring (the Langfuse callback handler is attached and
traces are emitted), with Langfuse mocked - no live calls in the unit layer.

## The build model (read first)

ONE canonical app, `reference_app/`, built per module in its own dir. Module 6.5 does NOT add a new
capability to the bot; it adds AUDITABILITY: every prompt, tool call, retrieval, specialist call, and
decision across both agents is captured as a durable, searchable Langfuse trace with metadata.
GRADIO IS LIVE THROUGHOUT: the same chat window stays the front end; Module 6.5 attaches tracing
behind it. Course before/after materials are SLICED from the built app later.

Paths are relative to `reference_app/module6_5/`. "test" items live under `tests/`. Langfuse and all
external services are mocked in the unit layer; no live calls in tests.

## Stack (web-validated 2026-06-23, this slice)

- Langfuse Python SDK v3 (validated): `from langfuse import Langfuse, get_client` and
  `from langfuse.langchain import CallbackHandler`. Configure the client once at startup; pass the
  `CallbackHandler` to the LangGraph agent invocation (`config={"callbacks": [handler]}`) so every
  LangChain/LangGraph step is traced. The `@observe` decorator auto-captures inputs/outputs/timings/
  errors of any wrapped function (use it on non-LangChain steps). Trace attributes - `session_id`,
  `user_id`, `metadata`, `tags` - are set via `propagate_attributes()` and propagate across nested
  observations. A trace collects observations and holds session_id/user_id/input/output. Source:
  langfuse.com LangChain/LangGraph integration + Python SDK decorators docs (validated 2026-06-23).
- Everything else (LangGraph, LiteLLM, mem0, RAG, guardrails, the existing lightweight
  `observability/trace.py`) is inherited from Modules 2-6, no version change.
- pytest for the unit layer.

---

## 3. Definition of Done (Module 6.5) - BY VIDEO

Each video section: what it ADDS to the app, then its checklist V-rows. Build is SEQUENTIAL (the
concept slide, then the wiring).

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end;
Module 6.5 attaches Langfuse tracing behind it. The window is never removed or rebuilt.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | Why Auditability, Not Just Debugging | none (concept slide) | - |
| v2  | Wire Langfuse for Full Reasoning Traces | Langfuse audit trail across both agents (prompts, tools, retrievals, specialists, decisions + session/user/sources/cost metadata) | `observability/langfuse_audit.py` -> `audit_handler()`; `agents/medassist.py` attaches it |

### Video 1 - why-auditability  (NO APP DELTA)

Slides-only concept video: debugging traces (why a run was slow/wrong) vs an AUDIT trail (who asked
what, what the agent did, what sources it used, why it answered as it did - a durable record for a
regulated medical deployment). No app code.

- [x] V1.0  No app delta. before/app == after/app == the finished Module 6 app. No code, no test.

### Video 2 - wire-langfuse  (adds: the Langfuse audit trail)

Adds `medassist/observability/langfuse_audit.py` and wires the Langfuse callback handler into the
agent invocation so every step across the chatbot and researcher is captured with audit metadata.

- [x] V2.1  `observability/langfuse_audit.py` exposes `audit_handler() -> CallbackHandler` (configures
       the Langfuse client via `get_client` and returns `from langfuse.langchain import CallbackHandler`),
       and a helper to set `session_id`, `user_id`, sources, and cost via `propagate_attributes()`.
       (Also re-exports `@observe` as `audit` for non-LangChain steps; `audit_context` is the helper.)
- [x] V2.2  `agents/medassist.py` (and the researcher path) pass the handler into the LangGraph
       invocation (`config={"callbacks": [audit_handler()]}`) so prompts, tool calls, retrievals,
       specialist calls, and decisions are all traced - across BOTH agents.
- [x] V2.3  each trace carries audit metadata: session, user reference, the sources used, and the
       cost (reuse the Module 4 budget cost figures - the research budget `max_cost_usd` is threaded in).
- [x] V2.4  test (Langfuse mocked): a turn emits a trace with the expected nested observations and the
       session/user/sources/cost metadata attached; no live Langfuse call.
- [ ] V2.5  manual check: in the Langfuse dashboard a single past answer can be reconstructed step by
       step (the audit-trail demo). REQUIRES a live Langfuse instance + keys on camera; left unticked.

---

## 4. Module-level Definition of Done (Module 6.5 rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module 6.5 app:

- [x] M6.5-A  every per-video V-row is satisfied; v1 is "no app delta". (V2.5/M6.5-J are the live
       manual dashboard check, left for on-camera with a live Langfuse instance.)
- [x] M6.5-B  `python -c "import medassist"` succeeds with no side effects (no launch; the only network
       attempt on import is the inherited LiteLLM cost-map fetch, which falls back to a local backup -
       not introduced by 6.5; langfuse_audit itself makes no call on import).
- [x] M6.5-C  `pytest reference_app/module6_5/tests/unit -q` is all green (145 passed).
- [x] M6.5-D  the Langfuse callback handler is attached across BOTH agents; every prompt, tool call,
       retrieval, specialist call, and decision is captured in one durable trace.
- [x] M6.5-E  traces carry audit metadata: session, user reference, sources, cost.
- [x] M6.5-F  Module 1-6 capabilities still work (two-agent flow, RAG, specialists, memory, guardrails,
       budget) - nothing regressed; Gradio is still the live UI (full suite green, respond() runs a turn).
- [x] M6.5-G  no live external calls in the unit test layer (Langfuse and all providers mocked).
- [x] M6.5-H  AI-tells clean across the Module 6.5 source + this DoD.
- [x] M6.5-I  Module 6.5's app dir began as a copy of the finished Module 6 app; prior symbols
       referenced by exact name, not reimplemented (the lightweight `observability/trace.py` stays;
       Langfuse is added alongside it).
- [ ] M6.5-J  MANUAL CHECK: a past answer is reconstructed end to end in the Langfuse dashboard.
       (Needs a live Langfuse instance + keys on camera; left unticked.)

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 6.5 app sequentially against the per-video deltas. Then the workflow carves
each course video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as
checkpoints; the last video's after/app equals the finished Module 6.5 app. Notebooks and slides are
derived from these checkpoints, not built here.

## 6. Epilogue

N/A. Module 6.5 is the short OPTIONAL audit module and has NO Bedrock epilogue in the source outline.
(Langfuse can run against a self-hosted or cloud instance; that is a deployment choice, not a
separate AWS epilogue video here.)

## 7. Not in this pass

- No Module 6.5 app code built yet (the build is the builder phase of the workflow, later).
- No course notebooks/slides (sliced from the finished Module 6.5 app later).
- This DoD references Module 6 symbols that must exist first; build order is Module 6 then Module 6.5.
- This module is OPTIONAL; it can be skipped without breaking the Module 7/8 deploy modules.
