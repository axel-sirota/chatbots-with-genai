# Module 6.5 Video 2: Wire Langfuse for Full Reasoning Traces - Build Plan

> Title (recording): "Wire Langfuse for Full Reasoning Traces"
> Slug: wire-langfuse
> sub_folders: [app, notebooks, slides]   (concept notebook + before-side concept deck + app delta)

## Context

By the end of Module 6, MedAssist is the finished two-agent product: a conversational chatbot that
answers simple medical questions directly and delegates deep or current ones to a researcher
sub-agent, with RAG, memory, guardrails, a cost budget, and one end-to-end in-memory trace. As code,
the inherited finished Module 6 app (copied into `reference_app/module6_5/` and grown here) exposes:
`agents/medassist.py` `respond_with_medassist()` (the chatbot entry, with `should_delegate()` and
`delegate_to_researcher()`), `agents/researcher.py` `build_researcher()` / `research()` (the second
agent, returning the typed `ResearchBrief`), `agents/chatbot.py` `build_chatbot()`,
`agents/delegate_policy.py` `should_delegate()`, the cost figure `budget/...` `BudgetReport.cost_usd`
(Module 4), the lightweight tracer `observability/trace.py` `trace` (`request_trace()`,
`delegate_span()`, `researcher_span()`, `get_trace_tree()`), `llm/client.py` `chat()` (routed
through LiteLLM), and `app.py` `respond()` driving the same Gradio window since Module 1.

The course narrative: in Video 1 (the slides-only opener) the learner SAW the difference between a
DEBUGGING trace and an AUDIT trail. The lightweight `observability/trace.py` answers "why was this run
slow or wrong" - it is an in-memory list of spans gone the moment the process exits. A regulated
medical deployment needs more: a durable, searchable record of who asked what, what each agent did
(every prompt, tool call, retrieval, specialist call, and decision), what sources grounded the answer,
and what it cost - kept AFTER the run for review. This video wires that in with Langfuse, ALONGSIDE the
lightweight tracer (the lightweight tracer stays - both surfaces coexist).

The key insight the learner leaves with: a compliance-grade audit trail is one callback handler away.
You do not re-instrument every step by hand. You attach a single Langfuse `CallbackHandler` to the
agent invocation (`config={"callbacks": [audit_handler()]}`) and Langfuse captures every
LangChain/LangGraph step of that run as nested observations under one durable trace - automatically.
You scope the run with `audit_context(...)` so the trace carries the session, the user reference, the
sources, and the cost. Because BOTH agents attach the handler under the SAME session id, the chatbot
turn and the researcher turn are grouped into one searchable session you can replay end to end.

**Coordination with Video 1 (why-auditability)**: Video 1 wrote no code; it installed the mental model
(debugging trace vs audit trail) with two diagrams. This video makes that model real. `before/app` of
this video equals the finished Module 6 app (== Video 1's `before/app` == Video 1's `after/app`,
byte-for-byte, since Video 1 had no app delta). `app_artifact_in` for this video is the finished
Module 6 symbols; `app_artifact_out` adds the new `observability/langfuse_audit.py` module and the
audit wiring across both agents. This matches DoD rows V2.1 to V2.4.

**Coordination with the rest of the course**: Module 6.5 is the short OPTIONAL audit module and ends
here (no Bedrock epilogue in the source outline; Langfuse runs against a self-hosted or cloud instance,
including the HIPAA-region Langfuse Cloud, which is a deployment choice). This video hands forward a
fully audited MedAssist: every later deployment work inherits the audit trail unchanged.

**Key decisions:**
- **Environment**: local laptop + Google Colab for the concept notebook (the main track runs on the
  learner's machine). No Bedrock here. Langfuse keys are loaded with `getpass` in Colab; the unit layer
  mocks Langfuse, so the notebook can teach the wiring without a live instance, and the live dashboard
  reconstruction (V2.5) is the on-camera demo against a real Langfuse instance.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Modules 2 to 6). The model is not
  re-introduced; it is the thing whose every prompt/decision now becomes an audited observation.
- **Library choices**: NEW this video = `langfuse` (the app pins langfuse==4.11.0; the v3-validated
  imports and patterns hold unchanged into v4). Imports are exactly
  `from langfuse import get_client, observe, propagate_attributes` and
  `from langfuse.langchain import CallbackHandler`. Everything else (LangGraph, LiteLLM, mem0, RAG,
  guardrails, the lightweight `observability/trace.py`) is inherited, no version change.
- **Dataset / source choices**: none loaded this video. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is unchanged; it is named
  only as the source whose citations become the trace's `sources` audit metadata.
- **App artifact**: carried IN = the finished Module 6 symbols [`respond_with_medassist`,
  `should_delegate`, `delegate_to_researcher`, `build_chatbot`, `build_researcher`, `research`,
  `ResearchBrief`, `BudgetReport.cost_usd`, `trace` (`request_trace` / `delegate_span` /
  `researcher_span`), `chat`, `app.py` `respond`]; produced OUT = the same PLUS new
  `observability/langfuse_audit.py` (`audit_handler()`, `audit_client()`, `audit_metadata()`,
  `audit_context()`, `observe`/`audit`) and the audit wiring inside `agents/medassist.py` and
  `agents/researcher.py`.
- **Diagram index** (three concepts, each taught with a diagram):
  - Diagram slug: `debug_trace_vs_audit_trail.mmd`
  - Diagram path: `plans/module6_5/video_2/diagrams/debug_trace_vs_audit_trail.mmd`
  - Description: A BEFORE / AFTER split panel contrasting the two trace surfaces. LEFT panel titled
    "Debugging trace (observability/trace.py)": an in-memory tree of spans (request_trace ->
    delegate_span -> researcher_span -> model/tool spans) inside a dashed "process memory" box, with a
    red caption "gone when the process exits; not searchable; no who/sources/cost." RIGHT panel titled
    "Audit trail (Langfuse)": the SAME run shipped out of the process to a durable "Langfuse store"
    cylinder, drawn as a searchable table of past traces, each row carrying session id, user reference,
    sources, and cost; a green caption "kept after the run; searchable; chronological; replayable." A
    center arrow labelled "config={'callbacks': [audit_handler()]}" shows the one wiring move that turns
    the left into the right. This is the first teaching device.
  - Diagram slug: `callback_handler_captures_steps.mmd`
  - Diagram path: `plans/module6_5/video_2/diagrams/callback_handler_captures_steps.mmd`
  - Description: WHERE the hook attaches and WHAT it captures, for ONE agent run. A box "agent.invoke(
    payload, config={'callbacks': [audit_handler()]})" feeds a LangGraph run; inside, the steps fire in
    order (prompt to the model -> model decision -> tool call -> retrieval -> next model call -> final
    answer). A single Langfuse `CallbackHandler` sits to the side with dashed capture-arrows touching
    EVERY step, each producing a nested "observation" under one root "trace" node on the right. A side
    note reads "one handler, zero per-step code; every prompt / tool / retrieval / decision becomes a
    nested observation automatically." This is the second teaching device.
  - Diagram slug: `two_agents_one_session.mmd`
  - Diagram path: `plans/module6_5/video_2/diagrams/two_agents_one_session.mmd`
  - Description: How BOTH agents land in ONE searchable, replayable session with audit metadata. A
    Gradio question enters `respond_with_medassist()`; `should_delegate()` branches. The DIRECT branch
    shows the chatbot run wrapped in `audit_context(session_id=sid, user_id=uid)` producing trace A
    ("medassist.chatbot"). The DELEGATE branch shows `delegate_to_researcher()` -> `research()`, the
    researcher run wrapped in `audit_context(session_id=sid, user_id=uid)` producing trace B
    ("medassist.researcher"), with a final `update_current_span(metadata={sources, cost_usd})` writing
    the citations and the Module 4 `BudgetReport.cost_usd` onto the trace. Both trace A and trace B are
    drawn inside one rounded "Session sid" container (Langfuse groups by session id), with a caption
    "same session id => one replayable session across BOTH agents, with who / sources / cost attached."
    This is the third teaching device and matches the App Delta and Beat 4 of Concept 3.

## App Delta

This video has an `app` sub-folder change. It is taken directly from the built reference app at
`reference_app/module6_5/medassist/` (the app is already built; the app-delta is read from the real
code by exact symbol name, not re-derived). It realizes DoD rows V2.1 to V2.4.

What `before/app/` already contains (== finished Module 6 `after/app/`, byte-for-byte):
- `medassist/agents/medassist.py` `respond_with_medassist(question, context, session_id, user_id, ...)`
  with `should_delegate()` (from `agents/delegate_policy.py`) and `delegate_to_researcher()` - the
  chatbot entry that answers directly or delegates.
- `medassist/agents/researcher.py` `build_researcher()` / `research(request, ..., session_id, user_id,
  cost_usd)` returning the typed `ResearchBrief` (with `.citations`, each citation carrying `.source`).
- `medassist/agents/chatbot.py` `build_chatbot()`; `medassist/agents/delegate_policy.py`
  `should_delegate()`.
- the Module 4 cost figure `BudgetReport.cost_usd` (the dollar cost of the turn, reused as the audit
  `cost_usd`).
- `medassist/observability/trace.py` `trace` (`request_trace()`, `delegate_span()`,
  `researcher_span()`, `get_trace_tree()`) - the lightweight in-memory tracer, which STAYS.
- `medassist/llm/client.py` `chat()` (LiteLLM); `medassist/app.py` `respond()` and the Gradio `demo`.

What `after/app/` must add this video (exact, from the built code):
- NEW module `medassist/observability/langfuse_audit.py` exposing (V2.1):
  - imports `from langfuse import get_client, observe, propagate_attributes` and
    `from langfuse.langchain import CallbackHandler`; re-exports `observe` and an alias `audit = observe`
    for decorating non-LangChain steps.
  - `audit_client()` -> returns the singleton Langfuse client via `get_client()` (configured from
    `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`; constructing it makes no live call).
  - `audit_handler() -> CallbackHandler` -> the LangChain/LangGraph callback handler to attach to an
    agent invocation; reads the same client; construction makes no live call.
  - `audit_metadata(sources=None, cost_usd=None, **extra) -> dict` -> builds the audit metadata dict
    ({"sources": [...], "cost_usd": float, ...}).
  - `audit_context(session_id=None, user_id=None, sources=None, cost_usd=None, tags=None,
    trace_name=None, **extra) -> contextmanager` -> a named wrapper over `propagate_attributes(...)`
    that scopes the session / user reference / sources / cost onto the current trace and every child
    observation.
- WIRING in `medassist/agents/medassist.py` (V2.2, V2.3): import `audit_context, audit_handler`; in the
  DIRECT (non-delegating) chatbot branch wrap the invocation:
  `with audit_context(session_id=session_id, user_id=user_id, trace_name="medassist.chatbot"):` then
  `agent.invoke({...}, config={"callbacks": [audit_handler()]})` so the chatbot run is one audited trace.
- WIRING in `medassist/agents/researcher.py` (V2.2, V2.3): import `audit_client, audit_context,
  audit_handler, audit_metadata`; wrap the researcher invocation:
  `with audit_context(session_id=session_id, user_id=user_id, trace_name="medassist.researcher"):` then
  `agent.invoke({...}, config={"callbacks": [audit_handler()]})` (keeping the lightweight
  `trace.researcher_span(...)` nested inside); after the brief is built, attach the citations and cost
  as audit metadata: `audit_client().update_current_span(metadata=audit_metadata(sources=sources,
  cost_usd=cost_usd))` where `sources = [c.source for c in citations]` and `cost_usd` is the threaded
  Module 4 `BudgetReport.cost_usd`.
- TEST (V2.4) in `tests/unit/test_langfuse_audit.py` (Langfuse mocked, no live call): `audit_handler()`
  returns a `CallbackHandler`; both agents pass the handler into their LangGraph invocation via
  `config={"callbacks": [...]}`; the session / user / sources / cost metadata is applied via
  `propagate_attributes` and `update_current_span`.

- **app_artifact_in** = [`respond_with_medassist`, `should_delegate`, `delegate_to_researcher`,
  `build_chatbot`, `build_researcher`, `research`, `ResearchBrief`, `BudgetReport.cost_usd`, `trace`
  (`request_trace` / `delegate_span` / `researcher_span` / `get_trace_tree`), `chat`, `app.py`
  `respond`] (the finished Module 6 app, copied in).
- **app_artifact_out** = the above PLUS `observability/langfuse_audit.py` (`audit_handler`,
  `audit_client`, `audit_metadata`, `audit_context`, `observe`/`audit`) and the audit wiring inside
  `agents/medassist.py` (the direct chatbot branch) and `agents/researcher.py` (the researcher branch +
  the sources/cost metadata write). `before/app` of this video equals `after/app` of Video 1
  (byte-for-byte == finished Module 6); `app_artifact_in` of this video equals `app_artifact_out` of
  Video 1 (Video 1 had no delta, so it equals the finished Module 6 symbols).

## Slides Outline

BEFORE-side concept deck (`module_6_5/video_2/before/slides/`), presented on camera, not filled in.
There is no after/slides. Three concepts, each taught with one of the three diagrams above: (1) the two
trace surfaces and the one wiring move that turns debugging into audit; (2) the callback handler that
captures every step automatically; (3) both agents in one replayable session with who / sources / cost.
The deck frames the felt problem first (the debugging trace cannot answer the auditor), delivers the
three diagrams, and bridges into the build. Full slide content is below.

### Slide 1 - Title and hook
- Title: "Wire Langfuse for Full Reasoning Traces"
- Body: "In the last video we drew the line between debugging and auditing. Our lightweight tracer is a
  great debugger: it shows the spans of one run while the process is alive. But picture a clinical
  review three weeks from now. Someone asks: for this exact answer, what did MedAssist do, what sources
  did it stand on, and what did it cost? Our in-memory trace is long gone. In this video we wire in
  Langfuse so every answer leaves behind a durable, searchable record we can reopen and replay."
- Visual: the MedAssist Gradio window with a small "3 weeks later" sticky note and a magnifying glass
  over a past answer. No diagram (diagrams are Slides 4, 7, 10).

### Slide 2 - Where we are: a great debugger, not yet an auditor
- Title: "Our trace is in-memory and ephemeral"
- Body (three short lines):
  - "observability/trace.py records spans per run: request_trace, delegate_span, researcher_span."
  - "It answers why a run was slow or wrong, while the process is alive."
  - "It does not answer who asked, what sources, what cost, after the fact - and it disappears on exit."
- Visual: a list of the lightweight tracer spans inside a dashed "process memory" box with a small
  power-off icon and "lost on exit." No diagram (callback to Video 1).

### Slide 3 - The problem, felt: the trace cannot answer the auditor
- Title: "A debugging trace cannot answer 'how did you reach THIS answer?'"
- Body: "Here is the uncomfortable moment. A patient asked about a drug interaction last month; the
  reviewer wants to see exactly how MedAssist answered - the prompt, the retrieval, whether the
  researcher was called, which textbook chunks grounded it, and what it cost. With only the in-memory
  trace, the honest answer is: that run is gone. We can rerun the question, but a fresh run is not the
  record. An audit trail is chronological and kept; a debugger is live and discarded. We need the kept
  kind."
- Visual: an auditor icon asking "show me THIS answer" pointed at an empty memory box with a faded "X".
  No diagram yet.
- On-camera note: keep it felt; this is the gap that motivates the whole video. Name the medical stakes.

### Slide 4 - The first diagram: debugging trace vs audit trail
- Title: "Two surfaces, one wiring move"
- Body: "Here is the whole idea in one picture. On the left, what we have: the in-memory span tree,
  alive only during the run. On the right, what we want: the same run shipped out to a durable Langfuse
  store - a searchable table of past answers, each row tagged with session, user, sources, and cost. We
  do not throw the debugger away. We add the audit trail next to it. And the bridge between the two is a
  single line of config."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: debug_trace_vs_audit_trail -->`
  - [View diagram](video_2/diagrams/debug_trace_vs_audit_trail.mmd)
  - First primary teaching device. Full description in the Diagram index above.
- On-camera note: point at the LEFT first; let "gone on exit" land before revealing the durable store.

### Slide 5 - The idea: one callback handler, attached once
- Title: "The fix: attach a Langfuse callback handler"
- Body: "Langfuse plugs into LangChain and LangGraph through the standard callback mechanism. We build a
  CallbackHandler and pass it into the agent run as config={'callbacks': [audit_handler()]}. From that
  moment, Langfuse captures every step of that run automatically - no per-step instrumentation, no
  decorating every function. The model's prompts and decisions, the tool calls, the retrievals: each
  becomes a nested observation under one trace. One line wires the whole agent."
- Visual: a single labelled handler chip `audit_handler()` plugged into an `agent.invoke(...)` box,
  with a "captures everything" tag. No new diagram yet (the diagram is Slide 7).
- On-camera note: name the exact config line; it is the heart of V2.2.

### Slide 6 - Naming the metadata: who, what sources, what cost
- Title: "An audit trail needs WHO, SOURCES, and COST"
- Body: "A trace of steps is not yet an audit record. The auditor's questions are who asked (a user
  reference), in what conversation (a session), what grounded the answer (the sources we cited), and
  what it cost (the dollar figure from our Module 4 budget). Langfuse lets us attach all of that to the
  trace with propagate_attributes, which flows the attributes onto the trace and every child
  observation. We wrap each turn in audit_context(...) to set the session and user reference, and we
  write the sources and cost onto the trace once the answer is built."
- Visual: a trace card with four metadata chips (session, user reference, sources, cost) snapping onto
  it. No new diagram.
- On-camera note: connect cost back to the Module 4 BudgetReport.cost_usd the learner already has.

### Slide 7 - The second diagram: the handler captures every step
- Title: "One handler, every step, zero extra code"
- Body: "Here is what 'captures everything' really means. When the agent runs, steps fire in order: a
  prompt goes to the model, the model decides, a tool is called, a retrieval happens, the model is
  called again, an answer comes out. The single callback handler we attached is listening to all of it,
  and turns each step into a nested observation under one trace. We wrote none of that capture code; the
  handler did it because it was passed in the config."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: callback_handler_captures_steps -->`
  - [View diagram](video_2/diagrams/callback_handler_captures_steps.mmd)
  - Second primary teaching device. Full description in the Diagram index above.
- On-camera note: trace one arrow at a time so the nesting (steps -> observations -> one trace) lands.

### Slide 8 - The harder problem: it is TWO agents
- Title: "MedAssist is two agents - audit BOTH, in one session"
- Body: "There is a wrinkle. MedAssist is not one agent. A simple question is answered by the chatbot
  directly; a deep one is delegated to the researcher. If we only audited the chatbot, the most
  important runs - the researched ones, with web search and remote retrieval - would have no record. So
  both agents attach the handler, and both are wrapped with the SAME session id. Langfuse groups traces
  by session, so the chatbot turn and the researcher turn show up as ONE replayable session for that
  conversation."
- Visual: two agent boxes (chatbot, researcher) each emitting a trace, both falling into one "Session"
  bucket. No new diagram yet (the diagram is Slide 10).
- On-camera note: stress that the researched turns are exactly the ones an auditor cares about most.

### Slide 9 - Where the sources and cost come from
- Title: "Citations become sources; the budget becomes cost"
- Body: "The researcher returns a typed ResearchBrief with citations, each carrying its source. After
  the run we read those out as the sources list and write them onto the trace, together with the turn's
  dollar cost from the Module 4 budget. So the audit record is not generic - it names the exact textbook
  chunks and web pages that grounded the answer, and what that answer cost to produce."
- Visual: a ResearchBrief.citations list flowing into a trace's "sources" chip, and BudgetReport.cost_usd
  flowing into a "cost" chip. No new diagram.

### Slide 10 - The third diagram: both agents, one session, full metadata
- Title: "The full picture: one session, both agents, who / sources / cost"
- Body: "Here is everything together. A question comes in. The chatbot either answers directly - one
  audited trace - or delegates to the researcher - a second audited trace. Both runs are scoped to the
  same session id, so they group into one replayable session, and the researcher writes the cited
  sources and the turn cost onto its trace. That is a compliance-grade audit trail: reopen the session,
  and you can reconstruct exactly how this answer was reached."
- Visual: THE third diagram of this video.
  - `<!-- DIAGRAM: two_agents_one_session -->`
  - [View diagram](video_2/diagrams/two_agents_one_session.mmd)
  - Third primary teaching device. Full description in the Diagram index above.
- On-camera note: this is the slide that mirrors the live dashboard demo (V2.5); point ahead to it.

### Slide 11 - The payoff and the demo
- Title: "Reconstruct one past answer, step by step"
- Body: "And here is the payoff we promised in Video 1. We open the Langfuse dashboard, search for one
  past answer, and walk it: the prompt, the delegation decision, the web search, the retrievals, the
  synthesis, the sources, the cost - the whole story, kept after the run, in one session. The
  lightweight tracer is still there for fast debugging; Langfuse is the durable record for review. That
  is the difference between debugging and auditing, now real in MedAssist."
- Visual: a Langfuse trace-table screenshot mock with one row expanded into a step-by-step tree. No new
  diagram (callback to the Slide 10 diagram).
- On-camera note: this previews the live dashboard reconstruction recorded against a real instance.

### Slide 12 - Honest note: keys, regions, and what is NOT a call
- Title: "What this costs you operationally"
- Body: "Two honest notes. First, this needs a Langfuse instance and keys - cloud or self-hosted; for a
  medical deployment Langfuse offers a HIPAA region, or you self-host. Second, building the client and
  the handler makes NO network call; only emitting and flushing a trace does, which is why our tests can
  mock Langfuse entirely and stay offline. The audit trail is opt-in infrastructure, not magic, and you
  decide where the records live."
- Visual: a small two-row table, "you gain -> a durable, searchable, replayable audit trail" and "you
  owe -> a Langfuse instance + keys, and a decision on where records live (self-host / HIPAA region)."
  No new diagram.

### Slide 13 - Where we go next
- Title: "Next: wire it into MedAssist"
- Body: "Enough framing. In the notebook we build observability/langfuse_audit.py - the handler, the
  client, the metadata helper, and the audit_context wrapper - and then attach it across both agents so
  every prompt, tool, retrieval, specialist call, and decision is captured with session, user, sources,
  and cost. The lightweight tracer stays right where it is. Let's make MedAssist auditable."
- Visual: the three diagrams shrunk into a strip with a "you are here -> build it" marker on the build.
  No new diagram (callback strip).

## Deliverables

- **Before notebook (unsolved)**: `module_6_5/video_2/before/notebooks/wire_langfuse.ipynb`
- **After notebook (solved)**:    `module_6_5/video_2/after/notebooks/wire_langfuse.ipynb`
- **Before app (full copy)**:     `module_6_5/video_2/before/app/`  (== Video 1 after/app == finished Module 6)
- **After app (full copy)**:      `module_6_5/video_2/after/app/`   (adds langfuse_audit.py + the wiring)
- **Before slides (HTML deck)**:  `module_6_5/video_2/before/slides/`  (the ~13-slide concept deck above)
- **Diagram 1**: `plans/module6_5/video_2/diagrams/debug_trace_vs_audit_trail.mmd`
- **Diagram 2**: `plans/module6_5/video_2/diagrams/callback_handler_captures_steps.mmd`
- **Diagram 3**: `plans/module6_5/video_2/diagrams/two_agents_one_session.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab setup (install langfuse, imports, getpass keys) | 3 min | Code (runnable) |
| Concept 1: debugging trace vs audit trail (problem + diagram + 2 live-fill cells) | 9 min | Problem + Diagram + 2 `# None` |
| Concept 2: one callback handler captures every step (problem + diagram + 2 live-fill cells) | 10 min | Problem + Diagram + 2 `# None` |
| Concept 3: both agents, one session, who/sources/cost (problem + diagram + 2 live-fill cells) | 11 min | Problem + Diagram + 2 `# None` |
| Wrap-up: the app delta + the live dashboard demo pointer | 3 min | Markdown + narration |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `wire_langfuse`. Three concepts, each a full 4-beat arc (Problem, Diagram, isolated
demo `# None`, app-build `# None`). Setup cells (install, imports, keys) are fully runnable in BOTH the
before and after notebooks; only the teaching code cells are a bare `# None` in the before copy and
filled in the after copy. The "after-fill" note under each `# None` cell is the instructor's on-camera
reference for the solved notebook, NOT content that ships in the before notebook.

## Cell 0 - Markdown: Title and Overview

```markdown
# Module 6.5 Video 2: Wire Langfuse for Full Reasoning Traces

In Video 1 we drew the line between a DEBUGGING trace (why a run was slow or wrong, in memory, gone on
exit) and an AUDIT trail (who asked what, what the agent did, what sources it used, what it cost - a
durable, searchable record). MedAssist already has the debugger: the lightweight `observability/trace.py`.
This video adds the audit trail with Langfuse, ALONGSIDE the debugger.

Learning objectives:
- Attach a single Langfuse `CallbackHandler` to an agent run so every prompt, tool call, retrieval,
  specialist call, and decision is captured automatically as nested observations under one trace.
- Scope each turn with `audit_context(...)` so the trace carries the session, user reference, sources,
  and cost (`propagate_attributes` under the hood).
- Audit BOTH agents (the chatbot and the researcher) under the SAME session id so a whole conversation
  is one replayable session.

App capability built this video: `medassist/observability/langfuse_audit.py` plus the audit wiring in
`agents/medassist.py` and `agents/researcher.py`, turning MedAssist into a compliance-grade auditable
assistant. Medical note: MedAssist stays informational, not diagnostic; the audit trail is exactly what
a regulated medical deployment needs to show how an answer was reached.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install Langfuse and load our keys. Building the Langfuse client and the callback handler makes NO
network call - only emitting a trace does - so this setup is safe to run before we have anything to
trace. For a real medical deployment you would point `LANGFUSE_HOST` at a self-hosted instance or the
Langfuse HIPAA cloud region; for this notebook any Langfuse project (or the mocked path) works.
```

## Cell 2 - Code: Installs

```python
# Langfuse is the new library this video; everything else is inherited from Modules 2 to 6.
# The app pins langfuse==4.11.0; the v3-validated imports/patterns hold unchanged into v4.
!pip install -q "langfuse==4.11.0" "langchain>=0.3" "langgraph>=0.2" "langchain-openai>=0.2" litellm openai
```

## Cell 3 - Code: Imports + keys (getpass) + LiteLLM/OpenAI client

```python
import os
import getpass

# OpenAI key (inherited): the model whose prompts/decisions we will now audit.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

# Langfuse keys + host: read by get_client() / CallbackHandler() from the environment.
# (Use the EU/US/HIPAA cloud host or a self-hosted URL; leave blank to run the mocked path.)
if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
    os.environ["LANGFUSE_PUBLIC_KEY"] = getpass.getpass("Langfuse public key (pk-lf-...): ")
if not os.environ.get("LANGFUSE_SECRET_KEY"):
    os.environ["LANGFUSE_SECRET_KEY"] = getpass.getpass("Langfuse secret key (sk-lf-...): ")
os.environ.setdefault("LANGFUSE_HOST", "https://cloud.langfuse.com")

# The canonical Langfuse SDK surface for the LangChain/LangGraph integration:
from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
print("langfuse imports ready; building the client makes no network call.")
```

## Cell 4 - Markdown: Concept 1 - Beat 1 (Problem): the debugger cannot answer the auditor

```markdown
## Concept 1: a debugging trace is not an audit trail

Our lightweight tracer records spans per run and reads them back with `get_trace_tree()` - while the
process is alive. But an auditor asks a different question weeks later: for THIS exact answer, what did
MedAssist do, what sources grounded it, and what did it cost? The in-memory trace is gone. Let's feel
the gap: the debug trace lives and dies inside one process.

<!-- on camera: run the cell, point out that the spans vanish the moment a new process would start;
there is no who, no sources, no cost, and nothing kept. This is the felt pain. -->
```

## Cell 5 - Code: Beat 1 runnable naive example (the ephemeral debug trace)

```python
# RUNNABLE (not a teaching cell): the inherited lightweight tracer - great for debugging, but ephemeral.
from medassist.observability import trace

trace.reset_traces()
with trace.request_trace("demo-request"):
    with trace.delegate_span(question="drug interaction?"):
        with trace.researcher_span("run", question="drug interaction?"):
            pass

tree = trace.get_trace_tree()
print("in-memory span tree this run:", [s.name for s in tree])
print("...but this list is gone when the process exits. No who / sources / cost. No search later.")
```

## Cell 6 - Markdown: Concept 1 - Beat 2 (Diagram): debug trace vs audit trail

```markdown
The fix is to ship the same run out of the process into a durable, searchable store - and the bridge is
a single line of config. The diagram contrasts the two surfaces.

<!-- DIAGRAM: debug_trace_vs_audit_trail -->

[View diagram](diagrams/debug_trace_vs_audit_trail.mmd)

The diagram shows the in-memory span tree on the left (gone on exit) and the durable Langfuse store on
the right (searchable rows tagged with session, user, sources, cost), bridged by
`config={"callbacks": [audit_handler()]}`.
```

## Cell 7 - Markdown: Concept 1 - Beat 3 (isolated demo) lead-in

```markdown
### Isolated demo: build a Langfuse client and handler (no app yet)

In isolation: get the singleton Langfuse client from the environment and build a callback handler.
Constructing them makes no network call - that is what lets our tests stay offline.

<!-- on camera: fill the two lines; stress that get_client() reads the env keys and that building the
handler does NOT emit anything. -->
```

## Cell 8 - Code: Concept 1 - Beat 3 isolated demo (# None)

```python
# Isolated demo: the singleton client and the LangChain/LangGraph callback handler.
# None
```

```text
After-fill reference (solved notebook only):
client = get_client()                 # reads LANGFUSE_PUBLIC_KEY / SECRET / HOST from the env; no call
handler = CallbackHandler()           # reads the same client; building it makes no network call
print(type(client).__name__, type(handler).__name__)
```

## Cell 9 - Markdown: Concept 1 - Beat 4 (app build) lead-in

```markdown
### Add it to MedAssist: the `audit_handler()` / `audit_client()` factory

Now the app build. We start `medassist/observability/langfuse_audit.py` with two factories the rest of
the app calls: `audit_client()` (the singleton client) and `audit_handler()` (the handler to attach to
an agent run). This is V2.1.

<!-- on camera: fill the two functions; note this module sits ALONGSIDE the lightweight trace.py, it
does not replace it. -->
```

## Cell 10 - Code: Concept 1 - Beat 4 app build (# None)

```python
# medassist/observability/langfuse_audit.py (Module 6.5 V2.1) - the client + handler factories.
# None
```

```text
After-fill reference (solved notebook only):
def audit_client():
    return get_client()                       # singleton Langfuse client from the env; no live call

def audit_handler() -> CallbackHandler:
    audit_client()                            # ensure the client is configured
    return CallbackHandler()                  # attach as config={"callbacks": [audit_handler()]}
# audit = observe is also re-exported for decorating non-LangChain steps.
```

## Cell 11 - Markdown: Concept 2 - Beat 1 (Problem): hand-instrumenting every step does not scale

```markdown
## Concept 2: one callback handler captures every step

We could call the tracer by hand around every model call, tool call, and retrieval - but MedAssist runs
a LangGraph agent that fires many steps per turn, and hand-instrumenting each one is brittle and
incomplete. We want every step captured automatically.

<!-- on camera: contrast "wrap each step by hand" (lots of code, easy to miss a step) with "attach one
handler and get them all." -->
```

## Cell 12 - Markdown: Concept 2 - Beat 2 (Diagram): the handler captures every step

```markdown
A single handler passed in the invocation config listens to the whole run and turns each step into a
nested observation under one trace - we write no capture code.

<!-- DIAGRAM: callback_handler_captures_steps -->

[View diagram](diagrams/callback_handler_captures_steps.mmd)

The diagram shows `agent.invoke(payload, config={"callbacks": [audit_handler()]})`, the in-order steps
(prompt, decision, tool, retrieval, model, answer), and the handler producing one nested observation per
step under one root trace.
```

## Cell 13 - Markdown: Concept 2 - Beat 3 (isolated demo) lead-in

```markdown
### Isolated demo: attach the handler to a tiny LangGraph agent

In isolation: pass the handler into a minimal agent run via the `callbacks` config so Langfuse captures
its steps. This is the exact wiring shape MedAssist will use.

<!-- on camera: fill the invoke call; the key teaching point is the config={"callbacks": [...]} channel,
not the toy agent itself. -->
```

## Cell 14 - Code: Concept 2 - Beat 3 isolated demo (# None)

```python
# Isolated demo: a tiny LangGraph/LangChain agent run, with the Langfuse handler attached.
from langchain.agents import create_agent

def add_numbers(a: int, b: int) -> int:
    """Add two numbers and return the result."""
    return a + b

demo_agent = create_agent(model="openai:gpt-4o-mini", tools=[add_numbers],
                          system_prompt="You do math with the tool.")

# Attach the handler so every step of THIS run is captured as nested observations under one trace.
# None
```

```text
After-fill reference (solved notebook only):
result = demo_agent.invoke(
    {"messages": [{"role": "user", "content": "what is 42 + 58?"}]},
    config={"callbacks": [audit_handler()]},
)
print(result["messages"][-1].content)   # the run is now one trace in Langfuse (every step nested)
```

## Cell 15 - Markdown: Concept 2 - Beat 4 (app build) lead-in

```markdown
### Add it to MedAssist: attach the handler in the chatbot's direct branch

Now the app build. In `agents/medassist.py`, the direct (non-delegating) chatbot answer is produced by
`agent.invoke(...)`. We attach `audit_handler()` to that invocation so the chatbot run is one audited
trace. This is half of V2.2 (the researcher half comes in Concept 3). We reference the existing
`respond_with_medassist` flow and `should_delegate()` by exact name.

<!-- on camera: fill the invoke config; note we are editing the SAME respond_with_medassist path the bot
already uses, only adding the callbacks channel. -->
```

## Cell 16 - Code: Concept 2 - Beat 4 app build (# None)

```python
# agents/medassist.py - the direct chatbot branch of respond_with_medassist(...), now audited (V2.2).
# (should_delegate() already routes simple turns here; build_chatbot() is the injected agent.)
# None
```

```text
After-fill reference (solved notebook only):
agent = agent if agent is not None else build_chatbot()
with audit_context(session_id=session_id, user_id=user_id, trace_name="medassist.chatbot"):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"callbacks": [audit_handler()]},
    )
# (the existing message-extraction below is unchanged)
```

## Cell 17 - Markdown: Concept 3 - Beat 1 (Problem): two agents, and the metadata is missing

```markdown
## Concept 3: both agents in one session, with who / sources / cost

Two problems remain. First, MedAssist is TWO agents: a simple question is answered by the chatbot, a
deep one is delegated to the researcher - and the researched turns (web search, remote retrieval) are
exactly the ones an auditor cares about most. Second, a trace of steps still has no WHO, no SOURCES, and
no COST. An audit record needs all of it.

<!-- on camera: remind them of should_delegate / delegate_to_researcher from Module 6; if we only
audited the chatbot, the most important runs would have no record. -->
```

## Cell 18 - Markdown: Concept 3 - Beat 2 (Diagram): both agents, one session, full metadata

```markdown
Both agents attach the handler under the SAME session id, so Langfuse groups them into one replayable
session; the researcher writes its cited sources and the turn cost onto its trace.

<!-- DIAGRAM: two_agents_one_session -->

[View diagram](diagrams/two_agents_one_session.mmd)

The diagram shows the chatbot trace and the researcher trace both inside one "Session sid" container
(grouped by session id), with `update_current_span(metadata={sources, cost_usd})` writing the audit
metadata onto the researcher trace.
```

## Cell 19 - Markdown: Concept 3 - Beat 3 (isolated demo) lead-in

```markdown
### Isolated demo: scope a run with audit_context (session, user, sources, cost)

In isolation: wrap a block in our `audit_context(...)` so the session, user reference, sources, and
cost propagate onto the current trace and every child observation. Under the hood this is Langfuse's
`propagate_attributes`.

<!-- on camera: fill the context manager call; show that the attributes apply to everything created in
the with-block, not just one observation. -->
```

## Cell 20 - Code: Concept 3 - Beat 3 isolated demo (# None)

```python
# Isolated demo: scope a turn's audit attributes onto the trace via propagate_attributes.
# None
```

```text
After-fill reference (solved notebook only):
with propagate_attributes(
    session_id="sess-demo",
    user_id="user-demo",
    metadata={"sources": ["MedRAG/textbooks#123"], "cost_usd": 0.0021},
    trace_name="demo.turn",
):
    demo_agent.invoke(
        {"messages": [{"role": "user", "content": "what is 2 + 2?"}]},
        config={"callbacks": [audit_handler()]},
    )
# every observation in this with-block now carries the session / user / sources / cost.
```

## Cell 21 - Markdown: Concept 3 - Beat 4 (app build) lead-in

```markdown
### Add it to MedAssist: audit the researcher and attach sources + cost

Now the app build, completing V2.2 and V2.3. In `agents/researcher.py` `research(...)`, we wrap the
researcher's `agent.invoke(...)` in `audit_context(...)` with the same `session_id` / `user_id` threaded
from the chatbot, attach `audit_handler()`, keep the lightweight `trace.researcher_span(...)` nested
inside, and AFTER the brief is built write the citations' sources and the Module 4 `BudgetReport.cost_usd`
onto the trace with `audit_client().update_current_span(...)`. We reference `ResearchBrief.citations`
(each `.source`) and `cost_usd` by exact name.

<!-- on camera: fill the with-block and the metadata write; stress same session id => both agents in one
replayable session, and sources/cost come from the brief's citations and the budget figure we already have. -->
```

## Cell 22 - Code: Concept 3 - Beat 4 app build (# None)

```python
# agents/researcher.py - research(...), now audited with sources + cost (V2.2, V2.3).
# (build_researcher() is the injected agent; citations come from the run; cost_usd is threaded in.)
# None
```

```text
After-fill reference (solved notebook only):
with audit_context(session_id=session_id, user_id=user_id, trace_name="medassist.researcher"):
    with trace.researcher_span("run", question=request.question[:80]):
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_turn}]},
            config={"callbacks": [audit_handler()]},
        )
    citations = _citations_from_messages(result.get("messages", []))
    sources = [c.source for c in citations]
    audit_client().update_current_span(
        metadata=audit_metadata(sources=sources, cost_usd=cost_usd)
    )
# return ResearchBrief(..., citations=citations, ...)  # unchanged
```

## Cell 23 - Markdown: Wrap-up - the app delta and the live dashboard demo

```markdown
## Wrap-up: MedAssist is now auditable

We built `medassist/observability/langfuse_audit.py` (`audit_client`, `audit_handler`, `audit_metadata`,
`audit_context`, and `audit`/`observe` for non-LangChain steps) and wired the Langfuse callback handler
across BOTH agents. Every prompt, tool call, retrieval, specialist call, and decision is now captured in
one durable trace, scoped by session and user reference, with the sources and cost attached. The
lightweight `observability/trace.py` stays for fast debugging; Langfuse is the durable audit trail.

On camera next (V2.5, against a live Langfuse instance): open the dashboard, search one past answer, and
reconstruct it step by step in one session - the audit-trail demo promised in Video 1.

This is the end of Module 6.5 (the optional audit module). The audited MedAssist carries forward into the
deployment work unchanged.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear: wire Langfuse so every prompt/tool/retrieval/specialist
      call/decision across BOTH agents is captured as a durable, searchable audit trail with session,
      user, sources, and cost (matches DoD v2 rows V2.1 to V2.4).
- [ ] sub_folders declared = [app, notebooks, slides]; before/app, after/app, before/notebooks,
      after/notebooks, before/slides all present; no after/slides (slides are presented, not filled).
- [ ] App Delta states app_artifact_in (finished Module 6 symbols) and app_artifact_out (adds
      langfuse_audit.py + the audit wiring in agents/medassist.py and agents/researcher.py), by exact
      symbol name, taken from the built reference_app/module6_5 code.
- [ ] before/app == prior after/app continuity recorded: before/app == Video 1 after/app == finished
      Module 6 (byte-for-byte); app_artifact_in == Video 1 app_artifact_out.
- [ ] Colab setup runnable: Cell 2 installs langfuse==4.11.0 (+ inherited libs), Cell 3 imports
      get_client/observe/propagate_attributes + CallbackHandler, OpenAI + Langfuse keys via getpass.
- [ ] Three concepts, each with all 4 beats (problem markdown, `<!-- DIAGRAM: -->`, isolated `# None`,
      app-build `# None`).
- [ ] Exactly three diagrams, each indexed in Context with all three fields (slug, path, description):
      debug_trace_vs_audit_trail, callback_handler_captures_steps, two_agents_one_session, all under
      plans/module6_5/video_2/diagrams/; three `<!-- DIAGRAM: -->` placeholders match the three entries.
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16, 20, 22); the after-fill
      references are clearly marked as solved-notebook reference, not before-notebook content.
- [ ] Beat 3 cells are isolated demos (a tiny create_agent / a bare propagate_attributes), not the app;
      Beat 4 cells advance MedAssist and reference prior artifacts by exact name (respond_with_medassist,
      should_delegate, build_chatbot, build_researcher, research, ResearchBrief.citations.source,
      BudgetReport.cost_usd, trace.researcher_span).
- [ ] Setup cells (2, 3) and the runnable naive example (5) are fully runnable, not `# None`.
- [ ] Slides Outline present with full slide-by-slide content (13 slides), problem-first, three diagrams.
- [ ] Medical scope framed informational, not diagnostic; felt-pain uses a clinical-review/drug-interaction
      scenario; corpus citations (MedRAG/textbooks) become the trace sources.
- [ ] Stack matches manifest: OpenAI gpt-4o-mini via LiteLLM (inherited); langfuse the only new lib;
      no SageMaker / get_execution_role / Bedrock on this main-track video.
- [ ] No branding: no external training-company names anywhere.
- [ ] Recording timing reasonable (~36 min, within 20 to 40).
- [ ] Wrap-up names the capability built (auditable MedAssist) and points to the live dashboard demo (V2.5).
- [ ] AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication, no bare separators in prose.

# RESEARCH VALIDATED (June 2026)

1. https://langfuse.com/integrations/frameworks/langchain - Langfuse integrates with LangChain/LangGraph
   via the standard callback mechanism: `from langfuse import get_client` + `from langfuse.langchain
   import CallbackHandler`, then `get_client()` for the singleton client and `CallbackHandler()` for the
   handler; instrumenting a LangGraph agent is "pass the handler to the agent invocation" as
   `agent.invoke({...}, config={"callbacks": [langfuse_handler]})`. This is the exact app pattern in
   agents/medassist.py and agents/researcher.py (V2.2). The doc also notes a HIPAA cloud region
   (https://hipaa.cloud.langfuse.com), grounding the Slide 12 medical-deployment note.
2. https://langfuse.com/docs/observability/sdk/upgrade-path/python-v3-to-v4 - the Python SDK v4
   introduces the observation-centric data model where correlating attributes (user_id, session_id,
   metadata, tags) propagate to every observation; you set trace attributes with `propagate_attributes()`
   (a context manager applying attributes to the current and all child observations) rather than
   imperatively updating the trace. Confirms the app's `audit_context()` wrapper over
   `propagate_attributes` (V2.3) is the current, correct pattern at langfuse==4.11.0.
3. https://langfuse.com/docs/observability/features/sessions - Sessions group observations across
   multiple traces by propagating a `sessionId` (US-ASCII, under 200 chars); all observations with the
   same sessionId are grouped, including their enclosing traces, giving a session replay of the whole
   interaction. Grounds the two-agents-one-session design: the chatbot trace and researcher trace, both
   scoped with the same session_id, become one replayable session (Slide 8/10, Concept 3).
4. https://langfuse.com/docs/observability/features/metadata - observations and traces can be enriched
   with metadata you can filter by; combined with Token & Cost Tracking
   (https://langfuse.com/docs/observability/features/token-and-cost-tracking) this is how the sources and
   cost (the Module 4 BudgetReport.cost_usd) are written onto the trace as durable, searchable audit
   metadata via update_current_span (V2.3).
5. https://arxiv.org/a/audit_trails_accountability_llms (arXiv: "Audit Trails for Accountability in
   Large Language Models") - proposes LLM audit trails as a chronological, tamper-evident, context-rich
   ledger of lifecycle events and decisions, a mechanism for continuous accountability distinct from
   debugging. Grounds the Video 1/2 framing that an audit trail (kept, chronological, replayable) answers
   a different question than a debugging trace (live, discarded), and that regulated settings require the
   kept kind (Slides 3 to 4).
6. https://www.accountablehq.com/post/llms-in-healthcare-and-hipaa-compliance - LLMs in healthcare must
   maintain traceability and accountability over PHI workflows for HIPAA; reconstructing how an AI reached
   an answer (prompts, sources, decisions) is part of audit-readiness. Grounds the medical-domain stakes
   for the felt-pain framing (the clinical reviewer asking "how did you reach THIS answer?", Slide 3).

