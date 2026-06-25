# Module 6 Video 4: Build the Researcher Agent in Isolation - Build Plan

## Context

By the start of this video MedAssist is a single integrated LangGraph react agent (from Modules 4-5)
that already does everything inline: it chats, retrieves from the remote medical corpus, runs web
search, applies guardrails, tracks a budget, and traces every call. In Module 6 we are splitting that
one agent into TWO: a light conversational chatbot and a dedicated RESEARCHER sub-agent that only digs
deep when a question warrants it. Videos 1-3 set this up: v1 the concept slide, v2 the felt pain (the
single agent visibly struggling on a deep question), v3 the typed handoff CONTRACT
(`ResearchRequest` in, `ResearchBrief` out) drawn before any wiring.

This video builds the researcher in ISOLATION. We add `agents/researcher.py` with `build_researcher()`
(its own `create_react_agent` over the inherited `web_search` + `remote_retrieve` tools) and
`research(request: ResearchRequest) -> ResearchBrief`, then run it directly on a hard question and read
back a synthesized, cited brief. We prove the second agent works on its own BEFORE the chatbot ever
calls it (v5). The key insight the learner leaves with: a sub-agent is just another `create_react_agent`
you `.invoke()` on its own; building and testing it in isolation, with its own prompt and its own tools,
is what lets you trust it later as a single tool the chatbot delegates to. Because the sub-agent runs
stateless per invoke (a fresh state, a clean context window), its many research steps never bloat the
conversational chatbot's context - that context isolation is the whole point of the split.

**Coordination with Video 3**: v3's `after/app/` already contains `agents/contract.py` with
`ResearchRequest`, `ResearchBrief`, and `Citation` (Pydantic v2 models). `before/app/` of this video is
byte-for-byte v3's `after/app/`. This video imports those exact contract types by name and produces the
first thing that actually RETURNS a `ResearchBrief`.

**Coordination with Video 5**: this video hands forward a working `build_researcher()` and
`research()` that v5 wraps as the chatbot's single `delegate_to_researcher` tool. v5 does not rebuild the
researcher; it calls `research(...)` and folds the returned brief into the chatbot's reply.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM (the researcher's model string comes from the inherited
  `agent.graph._model_string()`, so swapping the provider later swaps both agents at once)
- **Library choices**: `langgraph` 1.2.x (`create_react_agent` from `langgraph.prebuilt`),
  `langchain-core` (message types), `pydantic` 2.13.x (the contract types), `litellm`, `openai`,
  `sentence-transformers` + Pinecone client for remote RAG (inherited), `serper`/requests for web
  search (inherited). No new heavy dependency this video; the researcher reuses the existing tools.
- **Dataset / source choices**: the MedRAG/textbooks corpus, reached only through the inherited
  `remote_retrieve` tool (Pinecone remote index built in Module 5), referenced from repo-root
  `assets/`. No new dataset load this video.
- **App artifact**: carried IN = `ResearchRequest`, `ResearchBrief`, `Citation` (from
  `agents/contract.py`), `web_search` (from `agent/graph.py`), `remote_retrieve` (from
  `agent/medassist.py`), `_model_string` (from `agent/graph.py`), `trace` (from `observability/`).
  produced OUT = `agents/researcher.py` with `build_researcher()`, `research()`, `RESEARCHER_TOOLS`,
  `RESEARCHER_PROMPT`.
- **Diagram index:**
  - Concept 1 (the isolated researcher loop):
    - Diagram slug: `researcher_loop.mmd`
    - Diagram path: `plans/module6/video_4/diagrams/researcher_loop.mmd`
    - Description: the researcher as its own create_react_agent: a ResearchRequest enters, the agent
      runs a reason -> act (web_search or remote_retrieve) -> observe loop several times, then emits a
      final synthesized message; the loop sits in its own box separate from the chatbot to show the
      isolated, stateless context.
  - Concept 2 (request in, cited brief out):
    - Diagram slug: `request_brief_flow.mmd`
    - Diagram path: `plans/module6/video_4/diagrams/request_brief_flow.mmd`
    - Description: the typed boundary in action - a ResearchRequest (question + context + focus) goes
      in, the agent's tool-result messages carry [source] tagged lines, and research() parses the final
      message into a ResearchBrief (summary + citations + confidence), showing where citations come from
      and how confidence drops to low when no sources are found.

## App Delta

What `before/app/` already contains (== Video 3 `after/app/`, byte-for-byte):
- `agents/contract.py` with `ResearchRequest`, `ResearchBrief`, `Citation` (Pydantic v2 BaseModels),
  and `ResearchBrief.cited_sources()`.
- `agent/graph.py` with `web_search(query) -> str` (serper-backed), `_format_passages(...)` (the
  `[source] text` line formatting), and `_model_string() -> str` (the LiteLLM model id).
- `agent/medassist.py` with `remote_retrieve(query) -> str` (the Pinecone remote corpus tool) and the
  inherited `build_medassist()` single agent.
- `observability/trace.py` with the `trace` object (tracing context managers from Module 5).
- `agents/__init__.py` and `agents/struggle_probe.py` (from v2).

What `after/app/` must add this video:
- `agents/researcher.py`. It defines:
  - `RESEARCHER_PROMPT` - the research-specialist system prompt ("dig deeply, ground claims, name your
    sources, you do not chat - you research and report").
  - `RESEARCHER_TOOLS = [web_search, remote_retrieve]` - the EXACT inherited tool wrappers, by name, so
    the researcher uses the same web + remote-corpus paths the single agent had, just isolated.
  - `build_researcher(tools=None)` - returns a `create_react_agent(_model_string(), tools=...,
    prompt=RESEARCHER_PROMPT)`; defaults to `RESEARCHER_TOOLS`. The agent runs stateless per `.invoke`.
  - `_citations_from_messages(messages)` - scans the agent's tool-result messages for `[source] text`
    lines and turns each into a `Citation`.
  - `research(request, agent=None)` - builds the user turn from the `ResearchRequest`
    (question + context + focus), invokes the researcher inside a `trace.researcher_span`, reads
    `result["messages"][-1].content` as the summary, pulls citations from the tool messages, and returns
    a `ResearchBrief` (confidence 0.8 when there are citations, 0.4 when there are none). `agent` is
    injected so the unit layer mocks it (no live call).
- The researcher builds on the prior artifacts by EXACT name: it imports `web_search` and
  `_model_string` from `agent.graph`, `remote_retrieve` from `agent.medassist`, the contract types from
  `agents.contract`, and `trace` from `observability`.

(This video declares sub_folders = [app, notebooks, slides]. The notebook is the concept explainer; the
app delta above is what `after/app/` realizes; slides are the before-side concept deck.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in.

Concept 1 - the researcher as its own agent:
- Slide 1: title / hook - "One agent, one job: build the researcher alone first."
- Slide 2: the problem felt - in v2 the single agent did research INLINE; deep digs bloated its context
  and slowed every later turn. Before we let a chatbot delegate, we need a researcher we trust.
- Slide 3: the concept + diagram (`researcher_loop`) - a sub-agent is just another
  `create_react_agent`; give it its OWN prompt and tools and call `.invoke()` directly. Stateless per
  invoke = clean context window = the isolation we wanted.
- Slide 4: the researcher's toolset - the SAME `web_search` + `remote_retrieve` the single agent had,
  reused by exact name, just scoped to a dedicated agent.

Concept 2 - request in, cited brief out:
- Slide 5: the typed boundary (from v3) is now live - `ResearchRequest` in, `ResearchBrief` out.
- Slide 6: the concept + diagram (`request_brief_flow`) - where citations come from (the `[source]`
  tagged tool results), and why a brief with no sources is low-confidence.
- Slide 7: bridge into the build - prove it in isolation here on a hard question; in v5 the chatbot
  will call this exact `research()` as one tool.

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_4/before/notebooks/researcher_in_isolation.ipynb`
- **After notebook (solved)**:    `module_6/video_4/after/notebooks/researcher_in_isolation.ipynb`
- **Before app (full copy)**:     `module_6/video_4/before/app/`  (== Video 3 after/app, byte-for-byte)
- **After app (full copy)**:      `module_6/video_4/after/app/`
- **Before slides (HTML deck)**:  `module_6/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The researcher as its own agent (Concept 1) | 13 min | Problem + Diagram + isolated `# None` + app-build `# None` |
| Section 2: Request in, cited brief out (Concept 2) | 13 min | Problem + Diagram + isolated `# None` + app-build `# None` |
| Section 3: Run the researcher on a hard question + wrap-up | 6 min | Live run + bridge to v5 |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# Build the Researcher Agent in Isolation (MedAssist Module 6, Video 4)

In Module 6 we are splitting MedAssist into two agents: a light conversational chatbot and a dedicated
researcher that only digs deep when a question warrants it. This notebook builds the RESEARCHER on its
own and proves it works before the chatbot ever calls it.

**Learning objectives**
- Build a researcher as its own `create_react_agent` with its own prompt and tools.
- Reuse the inherited `web_search` and `remote_retrieve` tools, scoped to the new agent.
- Run the researcher multi-step and parse its output into a typed, cited `ResearchBrief`.
- Understand why a stateless sub-agent keeps the chatbot's context clean (the isolation we want).

By the end, `agents/researcher.py` exposes `build_researcher()` and `research(request) -> ResearchBrief`
that Video 5 will wire in as the chatbot's single delegate tool.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We run on Google Colab. The cells below install the stack, import what we need, and load the OpenAI key.
These setup cells are fully runnable as-is - only the teaching cells later are blank for you to fill on
camera. No new heavy dependency this video: the researcher reuses the agent stack we already have.
```

## Cell 2 - Code: Installs

```python
!pip install -q "langgraph>=1.2,<2" "langchain-core>=0.3" "pydantic>=2.13,<3" \
  litellm openai sentence-transformers pinecone requests
```

## Cell 3 - Code: Imports + LiteLLM model string + getpass

```python
import os, getpass
from typing import Any

from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError

# OpenAI key for the LiteLLM-backed model (researcher and chatbot share the same model string).
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

# In MedAssist this comes from agent.graph._model_string(); inline here so the notebook is standalone.
def _model_string() -> str:
    return "gpt-4o-mini"

print("setup ready, model:", _model_string())
```

## Cell 4 - Code: The contract types (runnable setup, mirrors agents/contract.py)

```python
# These are exactly the types from agents/contract.py (built in Video 3). Defined here so the notebook
# runs standalone; in the app we import them by name.
class Citation(BaseModel):
    source: str = Field(description="The source label: a textbook name, a URL, or a retrieval tag.")
    snippet: str = Field(default="", description="The supporting passage text (kept short).")

class ResearchRequest(BaseModel):
    question: str
    context: str = ""
    focus: str = ""
    max_sources: int = 5

class ResearchBrief(BaseModel):
    question: str
    summary: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.5
    def cited_sources(self) -> list[str]:
        return [c.source for c in self.citations]

print("contract types loaded:", ResearchRequest.__name__, ResearchBrief.__name__)
```

## Cell 5 - Code: The inherited tools, stubbed for the demo (runnable setup)

```python
# In MedAssist these are the REAL web_search (agent.graph) and remote_retrieve (agent.medassist) tools.
# For the isolated demo we use tiny stand-ins that return the same '[source] text' line format the real
# tools produce (via _format_passages), so the citation parsing we write later behaves identically.
def web_search(query: str) -> str:
    """Stand-in for agent.graph.web_search - returns cited '[url] snippet' lines."""
    return "[https://cdc.gov/htn] Confirm medication adherence before labeling hypertension resistant."

def remote_retrieve(query: str) -> str:
    """Stand-in for agent.medassist.remote_retrieve - returns cited '[source] snippet' lines."""
    return "[Cardiology_Tiny.txt] Resistant hypertension is BP above goal on three agents at full dose."

print("tools ready:", web_search.__name__, remote_retrieve.__name__)
```

## Cell 6 - Markdown: Concept 1, Beat 1 - the problem (research tangled inside one agent)

```markdown
## Section 1: The researcher as its own agent

In Video 2 we watched the single agent do deep research INLINE, in the middle of a conversation. Every
web search and retrieval landed in the SAME context the chatbot uses to talk, so the context filled with
raw tool output and every later turn got slower and less focused. We do not want to fix that by making
the one agent cleverer. We want a SECOND agent whose only job is to dig - run it on its own, prove it,
and only then let the chatbot call it.

<!-- on camera: remind them of v2's bloated single-agent run; the fix is a separate agent, not a smarter prompt -->
```

## Cell 7 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# The pain, made concrete: one agent's context is BOTH the chat AND the raw research. Watch it grow.
chat_context = ["user: I have a hard question about resistant hypertension"]
for step in range(4):  # the single agent runs research steps inline, dumping raw output into its context
    chat_context.append(web_search("resistant hypertension guidance"))
    chat_context.append(remote_retrieve("resistant hypertension definition"))
print("messages now carried by the ONE agent:", len(chat_context))
print("every later chat turn re-sends all of this raw research as context")
```

## Cell 8 - Markdown: Concept 1, Beat 2 - the researcher-loop diagram

```markdown
<!-- DIAGRAM: researcher_loop -->

The diagram below shows the researcher as its OWN create_react_agent: a ResearchRequest enters, the
agent runs a reason -> act (web_search or remote_retrieve) -> observe loop several times, then emits one
final synthesized message. The loop lives in its own box, separate from the chatbot, so the deep,
many-step research runs in an isolated, stateless context that never touches the conversation.

[View diagram](diagrams/researcher_loop.mmd)
```

## Cell 9 - Markdown: Concept 1, Beat 3 - isolated demo lead-in (build a tiny research agent)

```markdown
A sub-agent is not a special object - it is just another `create_react_agent` with its OWN prompt and
its OWN tools, that you `.invoke()` directly. Let's build a minimal one in isolation: give it a research
prompt and the two tools, then invoke it on a question and read its final message. Nothing about the
chatbot is involved here.

<!-- on camera: type create_react_agent with a research prompt + the two tools; invoke it; read result["messages"][-1].content -->
```

## Cell 10 - Code: Beat 3 - build and invoke a tiny researcher (bare # None)

```python
# None
```

(After/solved reference: build a minimal researcher and invoke it standalone.
```python
demo_prompt = "You are a research specialist. Dig with your tools, then report a cited summary."
demo_researcher = create_react_agent(_model_string(), tools=[web_search, remote_retrieve], prompt=demo_prompt)
demo_result = demo_researcher.invoke({"messages": [{"role": "user", "content": "What is resistant hypertension?"}]})
print(demo_result["messages"][-1].content)
```
)

## Cell 11 - Markdown: Concept 1, Beat 4 - app-build lead-in (add the researcher to MedAssist)

```markdown
Now we add the real thing to MedAssist as `agents/researcher.py`. The app version reuses the EXACT
inherited tools - `web_search` from `agent.graph` and `remote_retrieve` from `agent.medassist` - and the
model string from `_model_string()`, so the researcher digs through the same web and remote-corpus paths
the single agent had, just isolated in its own agent. We define `RESEARCHER_PROMPT`, `RESEARCHER_TOOLS`,
and `build_researcher()`.

<!-- on camera: write RESEARCHER_PROMPT, RESEARCHER_TOOLS = [web_search, remote_retrieve], and build_researcher() returning create_react_agent(_model_string(), tools=..., prompt=RESEARCHER_PROMPT) -->
```

## Cell 12 - Code: Beat 4 - build_researcher in MedAssist (bare # None)

```python
# None
```

(After/solved reference, the `agents/researcher.py` delta:
```python
RESEARCHER_PROMPT = (
    "You are MedAssist's research specialist. You dig deeply into a medical question using web search "
    "and the remote medical library, then return a synthesized, CITED brief. Always ground claims in "
    "the sources you retrieved and name those sources. Be thorough but concise. You do not chat; you "
    "research and report."
)
RESEARCHER_TOOLS = [web_search, remote_retrieve]  # the exact inherited tools, by name

def build_researcher(tools=None):
    return create_react_agent(
        _model_string(),
        tools=tools if tools is not None else RESEARCHER_TOOLS,
        prompt=RESEARCHER_PROMPT,
    )
```
In the app, `web_search` and `_model_string` come from `medassist.agent.graph`, `remote_retrieve` from
`medassist.agent.medassist`.)

## Cell 13 - Markdown: Concept 2, Beat 1 - the problem (a raw final message is not a usable brief)

```markdown
## Section 2: Request in, cited brief out

The researcher agent runs, but `result["messages"][-1].content` is just a blob of text. The chatbot that
will call it (in Video 5) needs two things it can rely on: the synthesized answer AND the sources that
back it. A loose text blob gives neither in a structured way. In Video 3 we drew the typed boundary -
`ResearchRequest` in, `ResearchBrief` out - exactly so the two agents never trade loose prose. Now we
make `research()` honor it.

<!-- on camera: point back at v3's contract; the researcher must RETURN a ResearchBrief, not a blob -->
```

## Cell 14 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# A raw final message: no structured citations, nothing the chatbot can fold in reliably.
raw = demo_result["messages"][-1].content
print("type the chatbot would receive:", type(raw).__name__)
print("can it list the sources? not without parsing the text by hand")
```

## Cell 15 - Markdown: Concept 2, Beat 2 - the request-to-brief diagram

```markdown
<!-- DIAGRAM: request_brief_flow -->

The diagram shows the typed boundary in action: a ResearchRequest (question + context + focus) goes in,
the agent's tool-result messages carry [source] tagged lines, and research() parses the final message
into a ResearchBrief (summary + citations + confidence). It highlights where citations come from (the
[source] tool results) and why a brief with no sources is marked low-confidence.

[View diagram](diagrams/request_brief_flow.mmd)
```

## Cell 16 - Markdown: Concept 2, Beat 3 - isolated demo lead-in (pull citations from tool messages)

```markdown
The citations are not invented - they come straight from the tool results. Each retrieval/web tool
returns lines like `[source] text...`, so to collect citations we scan the agent's tool messages for
those `[source]` tags. Let's write that parser in isolation over a small scripted message list, before
we wrap it into `research()`.

<!-- on camera: loop over messages, keep tool messages, split each '[source] snippet' line into a Citation -->
```

## Cell 17 - Code: Beat 3 - parse citations from tool messages (bare # None)

```python
# None
```

(After/solved reference: scan tool messages for `[source] text` lines.
```python
def citations_from_messages(messages):
    out = []
    for m in messages:
        if getattr(m, "type", None) != "tool":
            continue
        for line in str(getattr(m, "content", "") or "").splitlines():
            line = line.strip()
            if line.startswith("[") and "]" in line:
                src = line[1:line.index("]")].strip()
                snip = line[line.index("]") + 1:].strip()
                if src:
                    out.append(Citation(source=src, snippet=snip[:300]))
    return out

scripted = [ToolMessage(content="[Cardiology_Tiny.txt] BP above goal on three agents.", tool_call_id="t1")]
print([c.source for c in citations_from_messages(scripted)])
```
)

## Cell 18 - Markdown: Concept 2, Beat 4 - app-build lead-in (research returns a ResearchBrief)

```markdown
Now the real `research(request: ResearchRequest) -> ResearchBrief` in MedAssist. It turns the typed
request into the researcher's user turn (question + context + focus), invokes `build_researcher()`
inside a `trace.researcher_span` (so Video 9 can nest it under the chatbot's call), reads the final
message as the summary, pulls citations from the tool messages, and returns a `ResearchBrief`. Confidence
is 0.8 when there are citations and 0.4 when there are none - a brief with nothing to ground on is
low-confidence by construction. The `agent` argument is injected so tests mock it (no live call).

<!-- on camera: build user_turn from the ResearchRequest, invoke inside trace.researcher_span, parse summary + citations, return ResearchBrief; agent=None defaults to build_researcher() -->
```

## Cell 19 - Code: Beat 4 - research() in MedAssist (bare # None)

```python
# None
```

(After/solved reference, the `agents/researcher.py` delta:
```python
def research(request: ResearchRequest, agent=None) -> ResearchBrief:
    agent = agent if agent is not None else build_researcher()
    parts = [request.question]
    if request.context:
        parts.append(f"Conversation context: {request.context}")
    if request.focus:
        parts.append(f"Focus on: {request.focus}")
    user_turn = "\n".join(parts)
    with trace.researcher_span("run", question=request.question[:80]):
        result = agent.invoke({"messages": [{"role": "user", "content": user_turn}]})
    messages = result.get("messages", []) if isinstance(result, dict) else []
    last = messages[-1] if messages else None
    summary = getattr(last, "content", "") if last is not None else ""
    citations = _citations_from_messages(messages)
    return ResearchBrief(
        question=request.question,
        summary=str(summary or ""),
        citations=citations,
        confidence=0.8 if citations else 0.4,
    )
```
In the app, `trace` is imported from `medassist.observability` and `_citations_from_messages` is the
module-level parser written in Cell 17.)

## Cell 20 - Markdown: Run the researcher on a hard question

```markdown
## Section 3: Prove it in isolation

Let's run the finished `research()` on a hard question and read the brief: a synthesized summary plus the
sources it cited, with a confidence score. This is the researcher standing on its own, exactly as Video 5
will call it.

<!-- on camera: call research(ResearchRequest(...)) and print summary + cited_sources() + confidence -->
```

## Cell 21 - Code: Run research() end to end (bare # None)

```python
# None
```

(After/solved reference: run it and read the brief.
```python
req = ResearchRequest(question="What is resistant hypertension?", context="patient on three meds")
brief = research(req, agent=demo_researcher)
print("summary:", brief.summary)
print("sources:", brief.cited_sources())
print("confidence:", brief.confidence)
```
)

## Cell 22 - Markdown: Wrap-up and bridge to Video 5

```markdown
## Wrap-up

We built the researcher in ISOLATION: `build_researcher()` is its own `create_react_agent` over the
inherited `web_search` + `remote_retrieve` tools, and `research(request) -> ResearchBrief` runs it
multi-step and returns a synthesized, cited brief in the typed contract. Because the researcher is
stateless per `.invoke`, its deep digging never bloats the conversational context - the isolation we set
out to get.

Take-homes for production: a sub-agent's clean, fresh context per call is what protects the main agent
from context bloat and keeps cost and latency predictable; always GROUND the brief in retrieved sources
and surface a confidence signal so a source-less answer is treated with suspicion, not trust; and prove
a sub-agent on its own before wiring it in, so when something breaks later you know which agent to blame.

Next (Video 5): we give the chatbot a single `delegate_to_researcher` tool that calls this exact
`research()` and folds the returned `ResearchBrief` (with its citations) into the conversation - the two
agents working together in Gradio.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] app_artifact_in / app_artifact_out stated (contract types + tools IN; agents/researcher.py OUT)
- [ ] before/app of video 4 == after/app of video 3, byte-for-byte (recorded in Coordination + App Delta)
- [ ] Colab setup: install + imports + model string + getpass + contract types + tools, all runnable
- [ ] Concept 1 has all 4 beats (problem Cell 6/7, diagram Cell 8, isolated # None Cell 10, app-build # None Cell 12)
- [ ] Concept 2 has all 4 beats (problem Cell 13/14, diagram Cell 15, isolated # None Cell 17, app-build # None Cell 19)
- [ ] Every concept has a diagram placeholder (researcher_loop, request_brief_flow)
- [ ] Every teaching code cell is a bare `# None` (Cells 10, 12, 17, 19, 21)
- [ ] Beat 3 cells are isolated demos (no MedAssist app dependency)
- [ ] Beat 4 cells advance MedAssist and reference prior artifacts by exact name (web_search,
      remote_retrieve, _model_string, ResearchRequest, ResearchBrief, trace)
- [ ] Slides outline present (before-side concept deck)
- [ ] Remote corpus reached only via inherited remote_retrieve (referenced from assets/, not copied)
- [ ] All library versions pinned to web-verified current stable (langgraph 1.2.x, pydantic 2.13.x)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 5 in wrap-up (delegate_to_researcher calls research())
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)

# RESEARCH VALIDATED (June 2026)

1. https://docs.langchain.com/oss/python/langchain/multi-agent/subagents - the LangChain/LangGraph
   subagents pattern: a sub-agent is its own create_react_agent that you call as a tool; the parent
   invokes it with .invoke({"messages": [{"role": "user", "content": query}]}) and reads
   result["messages"][-1].content. Sub-agents are stateless by default (fresh state per invoke, clean
   context window), which is the context isolation Module 6 wants.
2. https://reference.langchain.com/python/langgraph.prebuilt - create_react_agent lives in
   langgraph.prebuilt and takes a model, a tools list, and a prompt; this is the exact constructor
   build_researcher() uses. langgraph 1.2.x is the current stable line in 2026.
3. https://www.pinecone.io/learn/langgraph-research-agent/ - research agents are multi-step agents that
   provide in-depth answers, differing from conversational agents; they run a reason-act-observe loop
   over search/retrieval tools and synthesize a final answer - the shape of the researcher_loop diagram.
4. https://pydantic.dev/docs/concepts/models/ - Pydantic v2 BaseModel.model_validate raises
   pydantic.ValidationError on a malformed payload (missing required field / wrong type), so a bad brief
   is rejected, not silently used; model_dump() serializes across the boundary. Confirms the v3 contract
   types this video returns. pydantic 2.13.x is current stable.
5. https://www.vellum.ai/blog/how-to-build-multi-agent-ai-system - production multi-agent guidance:
   context engineering keeps a deep sub-agent's many steps from bloating the main agent's context and
   keeps cost/latency predictable; ground outputs in retrieved sources to reduce hallucination - the
   take-homes in the wrap-up cell.
