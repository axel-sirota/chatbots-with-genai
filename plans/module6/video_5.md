# Module 6 Video 5: Give the Chatbot a Delegate-to-Researcher Tool - Build Plan

sub_folders: [app, notebooks, slides]
slug: delegate-to-researcher-tool

## Context

Module 6 splits MedAssist into TWO agents: the conversational CHATBOT (the inherited integrated
agent) and a dedicated RESEARCHER sub-agent that digs deeply only when a question warrants it.
Video 1 introduced the supervisor / sub-agent pattern (slide-only). Video 2 made the pain concrete
with `medassist/agents/struggle_probe.py` `deep_probe(question)`: a research-heavy question run
through the single Module 5 agent bloats its context, balloons the step count, and slows every later
turn. Video 3 drew the boundary first, adding `medassist/agents/contract.py` with the typed
`ResearchRequest` and `ResearchBrief` (Pydantic v2). Video 4 built the researcher in isolation:
`medassist/agents/researcher.py` `build_researcher()` (its own `create_react_agent` with
`web_search` + `remote_retrieve`) and `research(request) -> ResearchBrief`, proven on a hard
question before any wiring.

This video is the REAL DEMO: we connect the two. We expose the researcher to the chatbot as ONE
extra tool, `delegate_to_researcher`, so the conversational agent stays light and calls the
researcher only when a topic needs a deep dig, then folds the returned, cited brief into its reply.
This is the agent-as-tool pattern (web-validated 2026-06-25, LangChain subagents docs): a
`@tool`-decorated wrapper whose body calls the researcher with
`researcher.invoke({"messages": [...]})` (inside `research`) and returns the brief. Because the
researcher runs STATELESS per call (a fresh state, a clean context window), the chatbot's own
context does not bloat with the research steps. That context isolation is exactly the cure for the
v2 pain.

The key insight the learner leaves with: a second agent is connected to the first not through a
new framework feature but as a PLAIN TOOL. The chatbot already calls tools; the researcher just
becomes one more tool whose body happens to be another agent. The tool's DESCRIPTION (its docstring)
is what teaches the model when to reach for it, and the stateless sub-agent keeps the deep research
out of the conversational context. The brief comes back as structured data and is woven into the
answer with its sources.

**Coordination with Video 4**: Video 4 hands forward `medassist/agents/researcher.py`
`build_researcher()` and `research(request: ResearchRequest) -> ResearchBrief`, plus the v3
`medassist/agents/contract.py` types (`ResearchRequest`, `ResearchBrief`, `Citation`). So
`before/app` of this video equals Video 4 `after/app` byte-for-byte. `app_artifact_in` of this video
equals `app_artifact_out` of Video 4: `medassist.agents.researcher.research` (and `build_researcher`),
the `medassist.agents.contract` types, plus the inherited Module 4/5 spine
(`medassist.agent.medassist.build_medassist` with its tool registry + `default_tools`,
`medassist.tools.schemas.tool_spec`, `medassist.observability.trace`, `config`). This video does NOT
touch the contract, the researcher, the policy, or the guard; it adds the chatbot-side delegate tool
that calls `research`.

**Coordination with Video 6**: This video hands forward `medassist/agents/medassist.py` with
`delegate_to_researcher` (the plain callable), `delegate_to_researcher_tool` (the `@tool` the react
agent calls), `delegate_to_researcher_spec()` (the `tool_spec` schema by exact name), and
`build_chatbot(tools=None, specialists=None)` (the inherited agent + the delegate tool appended).
Video 6 (when-to-delegate) adds `medassist/agents/delegate_policy.py` `should_delegate(question,
context)` and gates the delegate call behind it in `medassist.agents.medassist.answer`, so simple
questions stay fast. This video's `delegate_to_researcher` is the call video 6 will gate. (In this
video the chatbot delegates whenever the model chooses the tool; v6 adds the explicit policy.)

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). The notebook can
  run the isolated demo offline (a tiny in-memory fake research function) and shows the app wiring
  with the researcher mocked, so no live key is needed to teach the cell; the real two-agent run is
  the on-camera Gradio demo (V5.4).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (from Module 2 on; the inherited `_model_string()` both
  agents use). This video makes no new model decision; it wires one agent to call another.
- **Library choices** (web-verified, June 2026): `langchain_core.tools.tool` (the `@tool` decorator
  with an `args_schema` Pydantic v2 `BaseModel`) is the current way to make a callable tool a
  react agent can use; `langgraph.prebuilt.create_react_agent` (langgraph 1.2.6) is the inherited
  agent builder. `pydantic` v2 (`BaseModel`, `Field`) for the tool args schema. The delegate tool's
  body calls `research`, which internally runs `agent.invoke({"messages": [...]})` and reads
  `result["messages"][-1].content` (the validated subagents shape).
- **Dataset / source choices**: no new dataset. The researcher reuses the inherited `web_search` +
  `remote_retrieve` (the remote medical corpus referenced from repo-root `assets/`); the chatbot's
  delegate tool just calls `research`. In the notebook the researcher is faked / mocked so the
  lesson is fast and offline.
- **App artifact**: carried IN = `medassist.agents.researcher.research`,
  `medassist.agents.researcher.build_researcher`, the `medassist.agents.contract` types,
  `medassist.agent.medassist.build_medassist` + `default_tools`, `medassist.tools.schemas.tool_spec`,
  `medassist.observability.trace`, `config`. Produced OUT =
  `medassist.agents.medassist.delegate_to_researcher`,
  `medassist.agents.medassist.delegate_to_researcher_tool`,
  `medassist.agents.medassist.delegate_to_researcher_spec`,
  `medassist.agents.medassist.build_chatbot`.
- **Diagram index** (one concept, one diagram):
  - Diagram slug: `chatbot-delegates-to-researcher.mmd`
  - Diagram path: `plans/module6/video_5/diagrams/chatbot-delegates-to-researcher.mmd`
  - Description: a left-to-right flow of one conversational turn through the two agents. START: a
    "user" box with a deep question (e.g. "What is the current guidance for resistant
    hypertension?") into a "CHATBOT (build_chatbot = inherited build_medassist + delegate tool)"
    box, drawn with its tool belt as small chips: web_search, remote_retrieve, ..., and ONE
    highlighted chip "delegate_to_researcher". Show the chatbot's react loop deciding to call the
    delegate tool (a labeled arrow "model picks delegate_to_researcher because the question needs a
    deep dig - driven by the tool's description"). The delegate chip expands into a dashed box
    "delegate_to_researcher(question, context)" whose body: (1) builds a ResearchRequest, (2) calls
    researcher.research(request). Draw a CLEAR BOUNDARY (a dashed rectangle labeled "stateless
    sub-agent: fresh state, clean context window") around the RESEARCHER side: a "RESEARCHER
    (build_researcher)" box running its own react loop over web_search + remote_retrieve for several
    steps, returning a "ResearchBrief {summary, citations}" object. An arrow carries the
    ResearchBrief BACK across the boundary into the chatbot, where a "_format_brief" step renders
    "summary + Sources block" and the chatbot weaves it into its final answer to the user. Two
    callouts: (a) "the researcher's many steps stay OUTSIDE the chatbot's context (no bloat)" on the
    boundary; (b) "the chatbot already calls tools - the researcher is just ONE more tool" on the
    delegate chip. Contrast note at the bottom: this is the cure for the v2 single-agent struggle
    (inline research bloated the one context).

## App Delta

What `before/app/` already contains (== Video 4 `after/app/`, byte-for-byte):
- `medassist/agents/__init__.py` (the agents package, added in v2).
- `medassist/agents/struggle_probe.py` `deep_probe(question)` (v2, the felt-pain measure).
- `medassist/agents/contract.py` (v3): `Citation`, `ResearchRequest`, `ResearchBrief` (Pydantic v2
  `BaseModel` subclasses); `ResearchBrief.cited_sources()`.
- `medassist/agents/researcher.py` (v4): `build_researcher(tools=None)` (its own
  `create_react_agent` with `RESEARCHER_TOOLS = [web_search, remote_retrieve]`) and
  `research(request, agent=None) -> ResearchBrief` (drives the agent multi-step and parses a cited
  brief).
- The inherited Module 4/5 spine: `medassist/agent/medassist.py` `build_medassist(tools=None,
  specialists=None)` + `default_tools()` + `remote_retrieve`, `medassist/agent/graph.py`
  `web_search` + `_model_string()`, `medassist/tools/schemas.py` `tool_spec(fn)`,
  `medassist/observability/trace.py` `trace`, `medassist/app.py` `respond()` driving the Gradio UI,
  RAG / routing / memory / guardrails / budget modules, `config`.

What `after/app/` must add this video (one new file, `medassist/agents/medassist.py` - the chatbot):
- `delegate_to_researcher(question, context="", focus="") -> str`: the plain callable that wires the
  chatbot to the researcher. It builds a `ResearchRequest(question, context, focus)`, calls
  `research(request)` (the v4 researcher, which runs `agent.invoke({"messages": [...]})` internally
  and returns a `ResearchBrief`), and returns the brief rendered for the chat. (In this video the
  body simply calls `research`; v8 will wrap it in `guarded_research`, v9 opens a delegate span - not
  added here.)
- `_format_brief(brief: ResearchBrief) -> str`: render the brief as the text the chatbot weaves in -
  the `summary` leads, then a "Sources:" block listing `c.source` for each citation (V5.2: the cited
  sources travel into the answer).
- `delegate_to_researcher_tool`: the EXECUTABLE tool the react agent calls. A
  `@tool("delegate_to_researcher", args_schema=_DelegateArgs)`-decorated wrapper (from
  `langchain_core.tools import tool`) whose body calls `delegate_to_researcher(...)`. `_DelegateArgs`
  is a small Pydantic v2 `BaseModel` (question / context / focus) so the model passes clean args.
  (`create_react_agent` needs callable langchain tools, not an OpenAI-format dict.)
- `delegate_to_researcher_spec() -> dict`: returns `tool_spec(delegate_to_researcher)` - the
  inherited `tools.schemas.tool_spec` schema (name + description + typed params) by exact name, for
  the trace / docs and to show the tool the chatbot exposes.
- `build_chatbot(tools=None, specialists=None)`: builds the conversational chatbot - it resolves the
  inherited `default_tools()` (the full Module 4/5 toolset: web + local/remote RAG + utilities),
  APPENDS `delegate_to_researcher_tool`, and passes the combined list to `build_medassist` (imported
  as `build_integrated_agent`). Returns a compiled react agent; call `.invoke({"messages": [...]})`.
- No change to `contract.py`, `researcher.py`, the agent core, the UI, RAG, routing, memory,
  guardrails, budget, config, or the LiteLLM client. The Gradio UI keeps running unchanged; behind
  it the chatbot can now delegate a deep question to the researcher.

Beat 4 builds on the prior artifacts by exact name: `delegate_to_researcher` calls
`medassist.agents.researcher.research`; it builds a `medassist.agents.contract.ResearchRequest` and
consumes a `medassist.agents.contract.ResearchBrief`; `delegate_to_researcher_spec` calls
`medassist.tools.schemas.tool_spec`; `build_chatbot` calls
`medassist.agent.medassist.build_medassist` + `default_tools` and appends the delegate tool. This is
the chatbot side of the typed boundary v3 drew and the researcher v4 built.

app_artifact_in: `medassist.agents.researcher.research`,
`medassist.agents.researcher.build_researcher`, `medassist.agents.contract.ResearchRequest`,
`medassist.agents.contract.ResearchBrief`, `medassist.agent.medassist.build_medassist`,
`medassist.agent.medassist.default_tools`, `medassist.tools.schemas.tool_spec`,
`medassist.observability.trace`, `config`
app_artifact_out: `medassist.agents.medassist.delegate_to_researcher`,
`medassist.agents.medassist.delegate_to_researcher_tool`,
`medassist.agents.medassist.delegate_to_researcher_spec`,
`medassist.agents.medassist.build_chatbot`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(connect the two agents by exposing the researcher as a single tool the chatbot delegates to):
- Slide 1: Title hook - "Give the Chatbot a Delegate-to-Researcher Tool." Subtitle: the two agents
  finally work together inside MedAssist.
- Slide 2: The problem felt - v2 showed the single agent struggling on deep research (its one
  context bloated, slow). v4 built a researcher in isolation, but it is not connected to the chat
  yet. How do we let the conversational chatbot use the researcher WITHOUT pulling all that research
  back into its own context?
- Slide 3: The concept - the chatbot already calls tools (web_search, remote_retrieve, ...). We make
  the researcher ONE more tool: `delegate_to_researcher`. Its body calls `researcher.research(...)`
  and returns the brief. Present `chatbot-delegates-to-researcher.mmd` (the chatbot's react loop, the
  delegate chip, the stateless researcher boundary, the brief coming back).
- Slide 4: Why a tool, and why stateless - the agent-as-tool pattern (LangChain subagents): wrap the
  researcher in a `@tool` and the chatbot can call it like any other tool. The researcher runs
  stateless per call (fresh state, clean context window), so the deep research stays OUT of the
  chatbot's context. That is the cure for the v2 pain. The tool's DESCRIPTION teaches the model when
  to reach for it.
- Slide 5: The bridge into the build - we add `medassist/agents/medassist.py`:
  `delegate_to_researcher` + `delegate_to_researcher_tool` + `delegate_to_researcher_spec` +
  `build_chatbot` (inherited agent + the delegate tool). Then we demo the two agents together in
  Gradio. Next video: decide WHEN to delegate so simple chats stay fast.

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_5/before/notebooks/delegate_to_researcher_tool.ipynb`
- **After notebook (solved)**:    `module_6/video_5/after/notebooks/delegate_to_researcher_tool.ipynb`
- **Before app (full copy)**:     `module_6/video_5/before/app/`  (== Video 4 after/app, byte-for-byte)
- **After app (full copy)**:      `module_6/video_5/after/app/`   (adds agents/medassist.py: delegate_to_researcher + _tool + _spec + build_chatbot)
- **Before slides (HTML deck)**:  `module_6/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - a standalone researcher the chat cannot reach | 5 min | Problem markdown + naive "call research by hand" demo (runnable) |
| Section 2: The delegation diagram (chatbot calls researcher as a tool) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - wrap a function as a @tool and call it | 8 min | Beat 3, live-fill # None |
| Section 4: App build - delegate_to_researcher + build_chatbot in agents/medassist.py | 10 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 6 | 3 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (connect the two agents: expose the researcher as a single tool the chatbot
delegates to, and weave the cited brief into the reply), taught with the full 4-beat arc. Setup cells
are fully runnable in both before and after. Teaching code cells are a bare `# None` in before;
filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Give the Chatbot a Delegate-to-Researcher Tool 🤝

In the last video we built the researcher in isolation: its own agent with web search and remote
RAG, returning a synthesized, cited brief on a hard question. It works on its own, but it is not
connected to the chat yet. In this video we connect the two agents, the real demo of Module 6.

The idea is simpler than it sounds: the conversational chatbot already calls tools. We make the
researcher just ONE more tool, `delegate_to_researcher`. When a question needs a deep dig, the
chatbot calls that tool, the researcher runs its own multi-step research, and the chatbot folds the
returned, cited brief into its answer.

In this video you will:
- Feel why a researcher that only runs on its own does not help the chat until it is connected.
- Learn the agent-as-tool pattern: wrap an agent in a tool so another agent can call it, and why
  running the sub-agent STATELESS keeps the deep research out of the chatbot's context.
- Build `delegate_to_researcher` + `build_chatbot` in `medassist/agents/medassist.py`, wiring the
  inherited chatbot agent to the v4 researcher and weaving the brief (with its sources) into the reply.

The big idea: a second agent is connected to the first as a PLAIN TOOL. No new framework magic, just
one more tool whose body happens to be another agent, run with a clean context window.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the agent stack for this video: `langgraph` (the inherited `create_react_agent`),
`langchain-core` (the `@tool` decorator), `langchain-openai` / `litellm` (the inherited model
client), and `pydantic` (the tool args schema and the v3 contract). We do not need a live OpenAI key
to teach the wiring: the isolated demo uses a tiny in-memory fake, and the app cell runs with the
researcher mocked. The real two-agent run is the on-camera Gradio demo. These setup cells are fully
runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph langchain-core langchain-openai litellm pydantic
```

## Cell 3 - Code: Imports + the inherited contract + a getpass key load (runnable setup)

```python
import os
from getpass import getpass

from pydantic import BaseModel, Field
from langchain_core.tools import tool

# The typed handoff from video 3 - the chatbot builds a ResearchRequest and consumes a ResearchBrief.
# (In the notebook we redefine tiny stand-ins so the cell runs standalone; in the app these come from
# medassist.agents.contract by exact name.)
class Citation(BaseModel):
    source: str
    snippet: str = ""

class ResearchRequest(BaseModel):
    question: str
    context: str = ""
    focus: str = ""

class ResearchBrief(BaseModel):
    question: str
    summary: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.5

# We only need the key for the real two-agent run (the Gradio demo); the teaching cells run offline.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("OpenAI API key (optional here; press Enter to skip): ") or "skip"
print("contract ready:", ResearchBrief.__name__, "| tool decorator ready:", tool.__name__)
```

## Cell 4 - Code: A tiny fake researcher (runnable setup)

```python
# A stand-in for video 4's researcher.research(request) -> ResearchBrief, so the notebook runs offline
# with no live agent. It returns a fixed cited brief. In the app, the real research() runs the
# researcher agent (web_search + remote_retrieve) for several steps; the SHAPE it returns is the same.
def fake_research(request: ResearchRequest) -> ResearchBrief:
    return ResearchBrief(
        question=request.question,
        summary="Confirm adherence, then add a mineralocorticoid receptor antagonist (e.g. spironolactone).",
        citations=[
            Citation(source="Cardiology_Tiny.txt", snippet="add spironolactone for resistant HTN"),
            Citation(source="https://cdc.gov/htn", snippet="confirm adherence first"),
        ],
        confidence=0.85,
    )

demo = fake_research(ResearchRequest(question="resistant hypertension guidance?"))
print("brief summary:", demo.summary[:60], "| sources:", [c.source for c in demo.citations])
```

## Cell 5 - Markdown: Beat 1 - the problem (a researcher the chat cannot reach)

```markdown
## Section 1: The problem - a standalone researcher the chat cannot reach

We have a great researcher now, but the user never talks to it. To use it today we would have to call
`research(...)` by hand, outside the conversation. And if we instead let the chatbot do all that deep
research inline (like the single agent in video 2), every research step would pile back into the
chatbot's own context and slow every later turn. We need a way for the conversational chatbot to USE
the researcher without dragging the research into its own context.

<!-- on camera: stress that the researcher works but is disconnected - the chat cannot reach it. Show
that calling research() by hand is not a chatbot using a tool; it is us doing the routing manually.
The single agent already showed the cost of doing deep research inline (v2). We want delegation. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the gap)

```python
# Today, using the researcher means calling it by hand - the chat plays no part in deciding to do it.
req = ResearchRequest(question="What is the current guidance for resistant hypertension?")
brief = fake_research(req)                         # WE called the researcher, not the chatbot
print("we manually routed to the researcher; the chatbot was not involved")
print("brief:", brief.summary[:60], "...")
# The chatbot cannot reach this on its own yet. It has tools (web_search, remote_retrieve, ...) but
# the researcher is not one of them. Until it is, the two agents do not actually work together.
```

## Cell 7 - Markdown: Beat 2 - the delegation diagram

```markdown
## Section 2: The chatbot delegates to the researcher (diagram first)

Before any code: here is one conversational turn through both agents. The user asks a deep question.
The chatbot (its inherited tool belt PLUS one new chip, `delegate_to_researcher`) decides - from the
tool's description - that this needs a deep dig and calls the delegate tool. The tool builds a
`ResearchRequest` and calls `research(...)`. The researcher runs its OWN react loop over web search
and remote RAG for several steps, inside a clean, stateless context, and returns a `ResearchBrief`.
The brief crosses back to the chatbot, which renders the summary plus a Sources block and weaves it
into its answer.

<!-- DIAGRAM: chatbot-delegates-to-researcher -->

The diagram makes two things unmistakable: (1) the researcher is just ONE more tool the chatbot
calls - no new framework feature; (2) the researcher runs stateless, so its many research steps stay
OUTSIDE the chatbot's context. That context isolation is the cure for the single-agent struggle from
video 2.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (wrap a function as a @tool)

```markdown
## Section 3: Isolated demo - wrap any function as a tool an agent can call

The whole trick is the agent-as-tool pattern: take a plain function and turn it into a tool a react
agent can call, using the `@tool` decorator with a small Pydantic args schema. Nothing here knows
about MedAssist yet. We wrap a trivial function, look at the tool's name and description (what the
model reads to decide when to call it), and call the tool directly. This is exactly the mechanic the
delegate tool uses, just with a toy body.

<!-- on camera: show that @tool turns a function into a callable tool with a .name and .description
taken from the decorator + docstring; show that the args_schema defines the typed inputs the model
must pass; call the tool with .invoke({...}) to see it run. The description is what teaches the model
WHEN to call it. -->
```

## Cell 9 - Code: Beat 3 - define a tiny args schema and wrap a function as a tool (bare # None)

```python
# Wrap a plain function as a tool a react agent could call (the agent-as-tool mechanic, in isolation).
# 1. class _ToyArgs(BaseModel):
#        topic: str = Field(description="The topic to look up.")
# 2. @tool("toy_lookup", args_schema=_ToyArgs)
#    def toy_lookup(topic: str) -> str:
#        """Look up a topic and return a one-line note. Use when the user asks about a topic."""
#        return f"note about {topic}"
# 3. print("tool name:", toy_lookup.name)                 # toy_lookup
# 4. print("tool description:", toy_lookup.description)   # what the model reads to decide to call it
# None
```

## Cell 10 - Code: Beat 3 - call the wrapped tool the way an agent would (bare # None)

```python
# Call the tool the way a react agent calls it: .invoke({...}) with the typed args.
# 1. result = toy_lookup.invoke({"topic": "resistant hypertension"})
# 2. print("tool returned:", result)                      # "note about resistant hypertension"
# 3. # the body could be ANYTHING - including another agent. That is exactly how we will wrap the
#    # researcher: a tool whose body calls research(...). The agent does not care what is inside.
# None
```

## Cell 11 - Markdown: Beat 3 - the leap to agent-as-tool

```markdown
The toy tool's body returned a string. Now imagine the body instead calls our researcher:
`research(ResearchRequest(question=...))` and returns the brief. The chatbot calls it like any tool;
inside, a whole second agent runs. That is the agent-as-tool pattern, and it is all we need to connect
the two agents. The next section builds the real one in MedAssist.

<!-- on camera: make the leap explicit - the tool body is just code; replacing "return a note" with
"call the researcher and return its brief" turns this into a real delegation. Same mechanic, real
body. -->
```

## Cell 12 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build delegate_to_researcher and build_chatbot in MedAssist

Now we add this to MedAssist for real, in a NEW file `medassist/agents/medassist.py` (the chatbot).
We import the v4 researcher's `research` and the v3 `ResearchRequest` / `ResearchBrief` by exact name,
plus the inherited `build_medassist` (as `build_integrated_agent`), `default_tools`, and `tool_spec`.
We build four pieces:
- `delegate_to_researcher(question, context="", focus="")`: builds a `ResearchRequest`, calls
  `research(request)`, and returns the brief rendered by `_format_brief` (summary + Sources block).
- `delegate_to_researcher_tool`: the `@tool`-decorated wrapper (with a `_DelegateArgs` schema) the
  react agent actually calls - `create_react_agent` needs callable langchain tools.
- `delegate_to_researcher_spec()`: returns `tool_spec(delegate_to_researcher)` - the inherited
  schema by exact name, for docs / trace.
- `build_chatbot(...)`: resolves `default_tools()`, APPENDS `delegate_to_researcher_tool`, and passes
  the combined list to `build_integrated_agent` - the inherited chatbot plus one new tool.

<!-- on camera: emphasize this is the chatbot SIDE of the boundary v3 drew and v4 built. We reuse the
researcher's research() and the contract types by exact name - no reimplementation. The chatbot is the
SAME inherited build_medassist agent with ONE extra tool appended. _format_brief is what carries the
citations into the answer (V5.2). -->
```

## Cell 13 - Code: Beat 4 - delegate_to_researcher + _format_brief (bare # None)

```python
# In medassist/agents/medassist.py - the plain delegate callable and the brief renderer.
# from medassist.agents.researcher import research                     # v4 researcher, by exact name
# from medassist.agents.contract import ResearchBrief, ResearchRequest # v3 typed contract
#
# def _format_brief(brief: ResearchBrief) -> str:
#     lines = [brief.summary.strip()]
#     if brief.citations:
#         lines.append("")
#         lines.append("Sources:")
#         for c in brief.citations:
#             lines.append(f"- {c.source}")          # the cited sources travel into the answer (V5.2)
#     return "\n".join(lines)
#
# def delegate_to_researcher(question, context="", focus=""):
#     request = ResearchRequest(question=question, context=context, focus=focus)
#     brief = research(request)                       # call the v4 researcher (stateless per call)
#     return _format_brief(brief)
# None
```

## Cell 14 - Code: Beat 4 - the @tool wrapper + the tool_spec by exact name (bare # None)

```python
# The executable tool the react agent calls, plus the inherited tool_spec schema by exact name.
# from medassist.tools.schemas import tool_spec
#
# class _DelegateArgs(BaseModel):
#     question: str = Field(description="The deep medical question to research.")
#     context: str = Field(default="", description="Relevant conversation context for the researcher.")
#     focus: str = Field(default="", description="An optional narrowing of the research focus.")
#
# @tool("delegate_to_researcher", args_schema=_DelegateArgs)
# def delegate_to_researcher_tool(question, context="", focus=""):
#     """Delegate a deep medical question to MedAssist's research specialist and get a cited brief.
#     Use this only when a question needs a deep, multi-source dig beyond a quick direct answer."""
#     return delegate_to_researcher(question, context=context, focus=focus)
#
# def delegate_to_researcher_spec():
#     return tool_spec(delegate_to_researcher)        # name + description + typed params, by exact name
# None
```

## Cell 15 - Code: Beat 4 - build_chatbot appends the delegate tool to the inherited agent (bare # None)

```python
# build_chatbot: the inherited integrated agent + the delegate tool appended to its toolset.
# from medassist.agent.medassist import build_medassist as build_integrated_agent, default_tools
#
# def build_chatbot(tools=None, specialists=None):
#     base_tools = list(tools) if tools is not None else default_tools()   # inherited Module 4/5 tools
#     base_tools.append(delegate_to_researcher_tool)                       # the researcher as ONE tool
#     return build_integrated_agent(tools=base_tools, specialists=specialists)
# None
```

## Cell 16 - Markdown: Beat 4 - exercise the delegate path with the researcher mocked

```markdown
Now confirm the delegate path with the researcher mocked (no live agent, no key). We patch `research`
to return our fixed brief, call `delegate_to_researcher`, and check that the chatbot's text weaves in
the summary AND the cited sources. This is exactly what the unit test for this video asserts and what
the on-camera Gradio demo shows live with the real researcher.

<!-- on camera: patch research with the fake brief; call delegate_to_researcher and show the summary
plus the Sources block in the returned text; point out Cardiology_Tiny.txt and the cdc.gov source
survived into the answer (V5.2 / V5.3). Then mention build_chatbot appends the tool so the live agent
can pick it - that is the Gradio demo. -->
```

## Cell 17 - Code: Beat 4 - verify the delegate path (bare # None)

```python
# Verify the delegate path with the researcher mocked (notebook stand-ins: fake_research + the local
# _format_brief / delegate_to_researcher you filled above). No live call.
# 1. out = delegate_to_researcher(
#        "What is the current guidance for resistant hypertension?", context="patient on 3 meds")
# 2. print(out)
# 3. assert "mineralocorticoid receptor antagonist" in out      # the summary is woven in
# 4. assert "Cardiology_Tiny.txt" in out and "https://cdc.gov/htn" in out  # the citations travel (V5.2)
# 5. # in the app, delegate_to_researcher_tool wraps this so build_chatbot's react agent can call it.
# None
```

## Cell 18 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the two agents now work together

You connected the chatbot to the researcher by exposing the researcher as ONE tool. The chatbot is
the SAME inherited `build_medassist` agent with `delegate_to_researcher_tool` appended; when a
question needs a deep dig, it calls the tool, the researcher runs its own stateless multi-step
research, and the chatbot folds the cited brief into its reply. The deep research stays out of the
chatbot's context, which is the cure for the single-agent struggle from video 2. We packaged it as
`delegate_to_researcher` + `delegate_to_researcher_tool` + `delegate_to_researcher_spec` +
`build_chatbot` in `medassist/agents/medassist.py`.

Production take-homes:
- The tool's DESCRIPTION is the steering wheel. The model decides to delegate from the docstring, so
  say plainly "use only when a question needs a deep, multi-source dig." A vague description leads to
  over-delegation (every turn pays for the researcher) or under-delegation (deep questions answered
  shallowly). Next video adds an explicit policy on top of this.
- Run the sub-agent STATELESS (a fresh state, a clean context window per call). That context
  isolation is the whole point: the researcher's many steps do not bloat the conversational agent.
- Delegation is not free. Anthropic's multi-agent research system reported roughly 15x the token use
  of a single agent for about 90% better answers on hard research - great for deep questions, wasteful
  for simple ones. That trade-off is exactly why videos 6 and 8 add a delegation policy and a budget.
- Keep the handoff TYPED. The chatbot builds a `ResearchRequest` and consumes a `ResearchBrief`, so
  the citations survive as structured data rather than loose prose (video 7 enforces this end to end).
- `create_react_agent` is being superseded by `create_agent` in newer LangChain, but the agent-as-tool
  pattern (wrap an agent in a `@tool`, call `.invoke({"messages": [...]})`, read
  `result["messages"][-1].content`) is the same regardless of the builder.

Next video: we decide WHEN to delegate - quick, well-known questions answered directly, open-ended
ones sent to the researcher - so simple chats stay fast and the second agent only runs when it earns
its cost (`should_delegate` in `medassist/agents/delegate_policy.py`).
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (connect the two agents via a delegate-to-researcher tool)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 4 after/app recorded (byte-for-byte); app_artifact_in == Video 4 app_artifact_out
- [ ] Colab setup: install (langgraph + langchain-core + langchain-openai + litellm + pydantic) + imports + contract + getpass, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (chatbot-delegates-to-researcher), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (wrap a toy function as a @tool and call it), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds agents/medassist.py (delegate_to_researcher + _tool + _spec + build_chatbot)
- [ ] Beat 4 references prior artifacts by exact name (research, ResearchRequest/ResearchBrief, build_medassist, default_tools, tool_spec)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: langgraph create_react_agent + langchain_core @tool + pydantic v2; OpenAI via LiteLLM; no new dataset
- [ ] Agent-as-tool taught: wrap an agent in a @tool, researcher runs stateless (clean context), brief woven with citations
- [ ] Library paths web-verified current stable (langchain_core.tools.tool args_schema, langgraph.prebuilt.create_react_agent, subagents invoke shape)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 6 (should_delegate policy so simple chats stay fast) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://docs.langchain.com/oss/python/langchain/multi-agent/subagents - the subagents pattern
   wraps a sub-agent as a tool the main agent calls: `@tool def call_research_agent(query): result =
   subagent.invoke({"messages": [{"role": "user", "content": query}]}); return
   result["messages"][-1].content`. Subagents are stateless (no memory of past interactions), giving
   context isolation: each invocation works in a clean context window, preventing context bloat in
   the main conversation. Confirms the exact agent-as-tool shape and the stateless context-isolation
   rationale behind delegate_to_researcher and build_chatbot.
2. https://reference.langchain.com/python/langgraph/prebuilt/ (create_react_agent /
   langgraph.prebuilt) - `create_react_agent` is imported from `langgraph.prebuilt` and creates an
   agent graph that calls tools in a loop; it needs callable langchain tools. Confirms the inherited
   build_researcher / build_medassist builder and why delegate_to_researcher_tool must be a callable
   @tool, not an OpenAI-format dict. (Also notes create_react_agent is deprecated in favor of
   create_agent in LangChain v1.0 - captured in the take-homes.)
3. https://reference.langchain.com/python/langchain_core/tools/ (tool decorator) - the
   `langchain_core.tools.tool` decorator converts a function into a tool, taking an optional name and
   an `args_schema` (a Pydantic BaseModel) that defines the typed input parameters; the tool's
   description (from the decorator / docstring) is what the agent uses to choose the tool. Confirms
   the `@tool("delegate_to_researcher", args_schema=_DelegateArgs)` form and that the docstring drives
   when the model delegates.
4. https://www.useparagon.com/learn/optimizing-tool-calling/ - tool descriptions and the number of
   tools materially affect tool-calling behavior and latency; clear descriptions reduce wrong/extra
   tool calls. Supports the take-home that the delegate tool's description is the steering wheel for
   when the chatbot delegates (over- vs under-delegation), motivating the v6 policy.
5. https://theaiengineer.substack.com/p/how-anthropic-built-multi-agent-deep-research -
   Anthropic's multi-agent research system uses an orchestrator-worker (lead agent delegating to
   specialized sub-agents) architecture and reports roughly 15x the token usage of single-agent chat
   for about 90.2% better answers on hard research tasks. Confirms the cost/quality trade-off
   take-home: delegate only when a deep dig is worth it (the rationale for the v6 policy and v8
   budget).
6. https://pydantic.dev/docs/validation/latest/concepts/models/ - Pydantic v2 BaseModel subclasses
   (ResearchRequest, ResearchBrief, _DelegateArgs) define typed fields with Field(...) and validate
   inputs; this is the same v2 contract the v3 handoff uses. Confirms the typed args schema for the
   delegate tool and that the citations cross the boundary as structured data.


