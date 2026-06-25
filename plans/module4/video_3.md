# Module 4 Video 3: Register All the Tools on One Agent - Build Plan

sub_folders: [app, notebooks, slides]
slug: register-all-tools

## Context

Module 4 is the integration module. Video 2 gave MedAssist a single backbone:
`medassist/agent/medassist.py` now exposes `build_medassist()`, the ONE place where the agent is
assembled, and `app.py` `respond()` drives it instead of scattered paths. But video 2 wired nothing
new behaviorally. `build_medassist()` just rebuilt the inherited Module 3 agent
(`agent/graph.py` `build_agent`) with its old default tool list. The bot can answer, but it cannot yet
reach every capability the course has built: the REMOTE Pinecone retrieval, the private uploaded-file
retrieval, and the small utilities all exist in the codebase but are not all hanging off the one
agent. Worse, the Module 5 specialists (a summarizer, a classifier) do not exist yet, so the one agent
has to be built in a way that can accept them LATER without breaking today.

This video makes the one agent hold EVERYTHING. We collect web search, local RAG (`retrieve`), remote
RAG (`remote_retrieve`), the user's private-file retrieval (`retrieve_local`), and the utilities
(`calculator`, `now`, `bmi`) into a single Python list and pass that straight to
`create_react_agent(model, tools)` through `build_agent`. We add OPTIONAL specialist slots: a
`specialists` parameter that is appended to the tool list if present and simply ignored if absent, so
Module 5 can fill the slots later with zero changes here. The agent can now reach every tool at once.

That win immediately surfaces the NEXT problem, which is the whole reason video 4 exists: once one
agent holds many overlapping tools (three of them are "search" of one kind or another), the model
starts choosing the wrong one. Registering everything is correct, but it is what makes tool selection
hard. We feel that pain at the end of this video and fix it in the next.

The key insight the learner leaves with: in LangGraph you register tools by passing a plain Python
LIST to `create_react_agent`. There is no registry object and no router library. Each tool's name and
description is what the model reads to choose. Building the list conditionally (append a tool only if
it is present) is how you get optional, forward-compatible capabilities that degrade gracefully.

**Coordination with Video 2**: Video 2 hands forward `medassist/agent/medassist.py` with
`build_medassist()` (the one entry point, returning the Module 3 agent as-is) and `run_medassist()`
plus `app.py` `respond()` driving it. So `before/app` of this video equals Video 2 `after/app`
byte-for-byte. `app_artifact_in` of this video equals `app_artifact_out` of Video 2:
`medassist.agent.medassist.build_medassist`, `medassist.agent.medassist.run_medassist`, plus the
inherited Module 3 symbols (`agent/graph.py` `build_agent` and its `DEFAULT_TOOLS`, the tool functions
`web_search` / `retrieve` / `retrieve_local` / `calculator` / `now` / `bmi`, `rag/remote.py`
`remote_retrieve`, `app.py` `respond`, `config`).

**Coordination with Video 4**: This video hands forward a `build_medassist()` that registers the FULL
tool set (via a new `default_tools()` helper and the new `remote_retrieve` agent-tool wrapper) and
accepts an optional `specialists` list. Video 4 (tool-selection-descriptions) does NOT add tools; it
SHARPENS the ones registered here by giving each a clear name, a disambiguating description, and a
typed args_schema (the structured `tools/agent_tools.py` set), so the overlap pain felt at the end of
this video goes away. `default_tools()` is the exact seam video 4 swaps its tightened set into.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (from Module 2 on). The agent's model is selected by the
  Module 3 `_model_string()` helper as an init-chat-model string ("openai:gpt-4o-mini"). The concept
  notebook needs NO live model call to teach registration: we register tools and inspect the list the
  agent holds. A short optional live invoke is shown only to make the overlap pain visible on camera.
- **Library choices**: NO new libraries this video (the DoD is explicit: Module 4 is wiring over
  Modules 2 and 3). Pinned and web-verified (June 2026): `langgraph` 1.2.6
  (`from langgraph.prebuilt import create_react_agent`), `langchain-core` 1.4.8
  (`from langchain_core.tools import tool`), `litellm` 1.84+. No new pin is introduced here.
- **Dataset / source choices**: the MedQA 18-textbook corpus is referenced from repo-root
  `assets/medical_textbooks/` by the retrieval tools; this video does not load it directly (it
  registers the tools, it does not run a full retrieval build). Tests use tiny stand-in tools.
- **App artifact**: carried IN = `medassist.agent.medassist.build_medassist`,
  `medassist.agent.medassist.run_medassist`, `medassist.agent.graph.build_agent`,
  `medassist.agent.graph.DEFAULT_TOOLS`, the tool functions `web_search` / `retrieve` /
  `retrieve_local` / `calculator` / `now` / `bmi`, `medassist.rag.remote.remote_retrieve`. Produced
  OUT = `medassist.agent.medassist.default_tools`, `medassist.agent.medassist.remote_retrieve` (the
  agent-tool wrapper over `rag.remote.remote_retrieve`), and `build_medassist(tools=None,
  specialists=None)` extended to register the full set plus optional specialist slots.
- **Diagram index**:
  - Diagram slug: `tools-on-one-agent.mmd`
  - Diagram path: `plans/module4/video_3/diagrams/tools-on-one-agent.mmd`
  - Description: a hub-and-spoke picture of the ONE agent in the center (label
    "build_medassist() -> create_react_agent(model, tools)") with every registered tool drawn as a
    spoke around it. Solid spokes for the always-present tools, grouped by kind: a RETRIEVAL group
    (retrieve = local public index, remote_retrieve = remote Pinecone store, retrieve_local = the
    user's private uploaded files), a WEB group (web_search = current info), and a UTILITIES group
    (calculator, now, bmi). Then two DASHED spokes labeled "optional specialist slots (Module 5):
    summarizer, classifier" with a small note "appended only if present; absent = agent still builds".
    Below the hub show the mechanic as a flat box: "tools = [retrieve, remote_retrieve, retrieve_local,
    web_search, calculator, now, bmi] (+ specialists if present)" with an arrow into
    "create_react_agent(model, tools)". Caption the punchline: registration is a plain Python list, no
    registry object; the agent can now reach every tool.
  - Diagram slug: `overlap-selection-pain.mmd`
  - Diagram path: `plans/module4/video_3/diagrams/overlap-selection-pain.mmd`
  - Description: the felt-pain bridge to video 4. CENTER: the user question "what does insulin do?".
    From it, three arrows point at three tools that all look like "search": retrieve (local index),
    remote_retrieve (Pinecone), web_search (the web), each with a small generic one-line description
    so they look interchangeable. A big question mark over the agent labeled "which one?". Show two
    outcomes side by side: a GOOD pick (retrieve -> grounded, cited corpus answer) and a BAD pick
    (web_search -> ungrounded, slower, may miss the corpus). Add a side note: "the model chooses by
    NAME + DESCRIPTION only; when three tools all say 'search', it guesses". Caption: registering
    everything is correct, but overlapping tools make selection unreliable. Next video fixes the
    descriptions, not the tool list.

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` -> `build_medassist()` (the one entry point; in video 2 it just
  returns `build_agent()` with the inherited Module 3 default tools) and `run_medassist(user_message)`
  (build the agent, run one turn, return the answer string).
- `medassist/app.py` -> `respond()` drives `run_medassist` (the one path the Gradio UI uses).
- The inherited Module 3 agent: `medassist/agent/graph.py` -> `build_agent(tools=None, prompt=...)`
  calling `create_react_agent(_model_string(), tools=tools or DEFAULT_TOOLS, prompt=prompt)`, plus the
  tool functions `web_search`, `retrieve`, `retrieve_local`, and `DEFAULT_TOOLS = [web_search,
  retrieve, retrieve_local, calculator, now, bmi]` (note: `remote_retrieve` is NOT in this list yet).
- `medassist/rag/remote.py` -> `remote_retrieve(query)` (the Pinecone + Haystack remote store from
  Module 3), `medassist/rag/retrieve.py` -> `retrieve()`, `medassist/rag/local_upload.py` ->
  `retrieve_local()`, `medassist/tools/utilities.py` -> `calculator` / `now` / `bmi`,
  `medassist/tools/schemas.py` -> `tool_spec()`, the guardrails, mem0 memory, the LiteLLM client,
  `config`.

What `after/app/` must add this video (in `medassist/agent/medassist.py`):
- NEW module-level function `remote_retrieve(query) -> str`: an agent-facing wrapper that lazily
  imports `medassist.rag.remote` and calls its `remote_retrieve(query)`, then formats the passages
  with the Module 3 `graph._format_passages(...)` (cited "[source] text" lines). Lazy import keeps the
  Haystack/Pinecone stack out of package import time. This makes the REMOTE store reachable as an
  agent tool, which it was not in the Module 3 `DEFAULT_TOOLS`.
- NEW function `default_tools() -> list`: returns the FULL Module 4 tool set as a plain Python list:
  `web_search`, `retrieve` (local), `remote_retrieve` (the new wrapper), `retrieve_local`, and the
  utilities `calculator`, `now`, `bmi`, all by their exact Module 2/3 names. This is the list passed
  straight to `create_react_agent` through `build_agent`; no registry object is required (web-validated:
  tools are a plain list). This `default_tools()` is the exact seam video 4 replaces with its tightened
  structured tool set.
- `build_medassist()` extended to `build_medassist(tools=None, specialists=None)`:
  - `tool_list = list(tools) if tools is not None else default_tools()`
  - `if specialists: tool_list.extend(specialists)` (optional slots; absent = nothing appended)
  - `return build_agent(tools=tool_list, prompt=...)` (still the Module 3 `build_agent`; the prompt
    stays whatever video 2 used, the system prompt is video 5's job, not this one).
- No change to `app.py`, `graph.py`, the RAG modules, guardrails, memory, config, or the LiteLLM
  client. The Gradio UI keeps running unchanged through `run_medassist`; it just now reaches more
  tools.

Beat 4 builds on the Video 2 artifact by exact name: it grows the SAME `build_medassist()` from video
2 and calls the SAME Module 3 `build_agent(tools=...)`; the new `remote_retrieve` wrapper calls the
inherited `rag.remote.remote_retrieve` and `graph._format_passages` by exact name; `default_tools()`
references `web_search` / `retrieve` / `retrieve_local` / `calculator` / `now` / `bmi` by exact name.

app_artifact_in: `medassist.agent.medassist.build_medassist`, `medassist.agent.medassist.run_medassist`,
`medassist.agent.graph.build_agent`, `medassist.agent.graph.DEFAULT_TOOLS`,
`medassist.rag.remote.remote_retrieve`, `web_search`, `retrieve`, `retrieve_local`, `calculator`,
`now`, `bmi`
app_artifact_out: `medassist.agent.medassist.default_tools`,
`medassist.agent.medassist.remote_retrieve` (agent-tool wrapper),
`medassist.agent.medassist.build_medassist(tools=None, specialists=None)` registering the full tool
set plus optional specialist slots

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(register every tool on the one agent and feel the selection problem that creates):
- Slide 1: Title hook - "Register All the Tools on One Agent." Subtitle: one agent, every capability.
- Slide 2: The problem felt - video 2 gave us one entry point, but it still rebuilt the old Module 3
  tool list. The remote Pinecone store, the private-file retrieval, and the utilities exist in the
  codebase but are not all on the one agent. And Module 5's specialists do not exist yet, so the agent
  must accept them LATER without breaking today.
- Slide 3: The concept - in LangGraph you register tools by passing a plain Python LIST to
  `create_react_agent(model, tools)`. No registry object, no router. The model chooses by each tool's
  NAME and DESCRIPTION. Present `tools-on-one-agent.mmd` (hub-and-spoke: every tool on one agent, the
  optional specialist slots dashed).
- Slide 4: Optional, forward-compatible slots - a `specialists` list appended only if present; absent
  means the agent still builds (an empty tools list degrades to a single LLM node, no error). This is
  how Module 5 plugs in later with zero changes here.
- Slide 5: The payoff and the pain - the agent can now reach every tool. But three of them are
  "search" of some kind, and the model starts picking the wrong one. Present
  `overlap-selection-pain.mmd`. Registering everything is correct; it is exactly what makes selection
  hard. Next video fixes the DESCRIPTIONS, not the tool list.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_3/before/notebooks/register_all_tools.ipynb`
- **After notebook (solved)**:    `module_4/video_3/after/notebooks/register_all_tools.ipynb`
- **Before app (full copy)**:     `module_4/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_4/video_3/after/app/`   (adds default_tools + remote_retrieve wrapper + specialists slot in agent/medassist.py)
- **Before slides (HTML deck)**:  `module_4/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - one entry point, but not every tool is on it | 5 min | Problem markdown + naive "only the old tools" demo (runnable) |
| Section 2: The registration diagrams (one agent, all tools; the overlap pain) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - register two tools on a create_react_agent and inspect the list | 8 min | Beat 3, live-fill # None |
| Section 4: App build - default_tools + remote_retrieve wrapper + optional specialists in build_medassist | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 4 | 3 min | Markdown |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (register every tool on the one agent and feel the selection problem it
creates), taught with the full 4-beat arc. Setup cells are fully runnable in both before and after.
Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Register All the Tools on One Agent 🧰

In the last video we gave MedAssist one backbone: `build_medassist()`, the single place the agent is
assembled. But it still rebuilt the OLD Module 3 tool list. The remote Pinecone store, the private
uploaded-file search, and the small utilities all live in our codebase, but they are not all hanging
off the one agent yet. And the Module 5 specialists (a summarizer, a classifier) do not exist yet, so
the one agent has to be built so it can accept them LATER without breaking today.

In this video you will:
- Feel why "one entry point" is not the same as "every tool reachable".
- Learn how LangGraph registers tools: a plain Python LIST passed to `create_react_agent(model, tools)`,
  no registry object and no router library.
- Build the FULL MedAssist tool set on the one agent: web search, local RAG, remote RAG, private-file
  retrieval, and the utilities.
- Add OPTIONAL specialist slots that are appended only if present, so the agent degrades gracefully
  when they are absent and Module 5 can plug in with zero changes here.

The big idea: registration is just a list, and the model chooses a tool by its NAME and DESCRIPTION.
Putting every tool on one agent is correct, and it is exactly what makes the next problem, choosing
the right one, appear.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same agent stack from Modules 2 and 3 (no new libraries this video): `langgraph` for
the react agent, `langchain-core` for the `@tool` decorator, and `litellm` so the model stays
swappable. We set the OpenAI key with `getpass` so the agent CAN run, but the registration lessons in
this notebook need no live model call: we register tools and inspect the list the agent holds. These
setup cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph==1.2.6 langchain-core==1.4.8 litellm
```

## Cell 3 - Code: Imports + OpenAI key via getpass (runnable setup)

```python
import os
import getpass

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# LiteLLM (and the LangGraph openai: model string) read OPENAI_API_KEY. We set it so the agent CAN run,
# though the registration demos below only inspect the tools list and need no live call.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai:gpt-4o-mini"  # the init-chat-model string MedAssist uses (provider-prefixed)
print("tool decorator and create_react_agent ready")
```

## Cell 4 - Code: A few stand-in tools to register (runnable setup)

```python
# Tiny stand-ins for MedAssist's real tools, so we can teach registration without loading the corpus,
# Pinecone, or serper. Each is a plain @tool: its name and docstring are what the model reads to choose.
@tool
def retrieve(query: str) -> str:
    """Look up passages in the local public medical-textbook library."""
    return f"[corpus] (stub) passages about: {query}"

@tool
def web_search(query: str) -> str:
    """Search the public web for current information."""
    return f"[web] (stub) latest results for: {query}"

print("stand-in tools:", retrieve.name, "|", web_search.name)
```

## Cell 5 - Markdown: Beat 1 - the problem (one entry point, not every tool)

```markdown
## Section 1: The problem - one entry point is not every tool

Video 2 gave us `build_medassist()`, one place to assemble the agent. Good. But it just rebuilt the
Module 3 default tool list, which never included the REMOTE Pinecone store as a tool. So the agent has
one clean entry point and still cannot reach a capability we already built. "Consolidated" is not the
same as "complete".

<!-- on camera: stress the gap. We did the hard refactor in video 2, but the agent's reach did not
grow. The remote store, the private-file search, the utilities have to be REGISTERED on the one agent,
not just sitting in the codebase. And the specialists are not built yet, so we need optional slots. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# The Module 3 default list (what video 2's build_medassist still rebuilt): no remote_retrieve.
MODULE3_DEFAULT_TOOLS = [retrieve, web_search]  # plus utilities; remote store is NOT here
registered = {t.name for t in MODULE3_DEFAULT_TOOLS}
print("agent can reach:", sorted(registered))
print("can it reach the remote Pinecone store?", "remote_retrieve" in registered)
# False. The capability exists in rag/remote.py, but it is not on the agent. That is the gap.
```

## Cell 7 - Markdown: Beat 2 - the registration diagram

```markdown
## Section 2: How LangGraph registers tools (diagram first)

Before any code: registering tools in LangGraph is not a special API. You build a plain Python LIST of
tools and pass it to `create_react_agent(model, tools)`. There is no registry object and no router
library. Each tool's NAME and DESCRIPTION is what the model reads to decide which to call.

<!-- DIAGRAM: tools-on-one-agent -->

The diagram shows one agent in the center with every tool as a spoke: a retrieval group (local,
remote, private files), a web group, and utilities, all in one `tools=[...]` list, plus dashed
optional specialist slots that are appended only if present.
```

## Cell 8 - Markdown: Beat 2 - the overlap-pain diagram

```markdown
The second diagram shows what registering everything UNCOVERS: three of our tools are all some kind of
"search" (local retrieve, remote retrieve, web search). The model picks by name and description alone,
so when they look interchangeable it guesses, and a corpus question can wrongly go to the web.

<!-- DIAGRAM: overlap-selection-pain -->

The diagram shows one question fanning out to three look-alike "search" tools with a big "which one?"
over the agent, and a good pick versus a bad pick. Registering everything is correct; the overlap is
the problem the NEXT video fixes by sharpening the descriptions.
```

## Cell 9 - Markdown: Beat 3 - isolated demo lead-in (register and inspect)

```markdown
## Section 3: Isolated demo - register tools on an agent and inspect what it holds

Let's register tools on a real `create_react_agent` in isolation. We put our two stand-in tools in a
list, build the agent, and confirm it holds exactly those tools. The point is the MECHANIC: tools are
a plain list, and we can read each tool's `.name` to see what the model will be offered. Nothing here
knows about MedAssist yet.

<!-- on camera: show that create_react_agent takes the model string and the tools LIST directly; build
a name set from the list; note that an EMPTY tools list still builds (the agent degrades to a single
LLM node with no error) - that is what makes optional slots safe. -->
```

## Cell 10 - Code: Beat 3 - register a list of tools (bare # None)

```python
# Register a plain LIST of tools on a create_react_agent and inspect what it holds.
# 1. tools = [retrieve, web_search]                       # a plain Python list, no registry object
# 2. agent = create_react_agent(MODEL, tools)             # registration IS passing the list
# 3. names = {t.name for t in tools}                      # what the model will be offered, by name
# 4. print the names; assert "retrieve" in names and "web_search" in names
# None
```

## Cell 11 - Markdown: Beat 3 - optional slot / graceful absence

```markdown
Now show the graceful-absence trick that makes optional tools safe. Build the tool list conditionally:
start from the base tools, and append an extra "specialist" tool ONLY if one is supplied. When none is
supplied, the agent still builds. This is exactly how we will leave room for the Module 5 specialists.

<!-- on camera: build the list with and without a specialist; show the name appears only when present;
note that even an empty list builds (single LLM node), so absence never raises. -->
```

## Cell 12 - Code: Beat 3 - conditional optional tool (bare # None)

```python
# Append an optional tool only if it is present, and confirm the agent builds either way.
# 1. def make_tools(specialists=None):
#        base = [retrieve, web_search]
#        if specialists: base = base + list(specialists)   # append only if present
#        return base
# 2. with_spec = make_tools([web_search])  # pretend web_search is the optional specialist stand-in
# 3. without = make_tools(None)
# 4. create_react_agent(MODEL, without)    # still builds with no specialist - no error
# 5. print({t.name for t in with_spec}, "vs", {t.name for t in without})
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Register the full tool set on MedAssist

Now we add this to MedAssist for real, by growing the SAME `build_medassist()` from video 2 in
`medassist/agent/medassist.py`. Three changes, all in that one file:
1. a `remote_retrieve` wrapper so the Module 3 remote Pinecone store (`rag/remote.py`) becomes an
   agent tool (it was missing from the Module 3 default list),
2. a `default_tools()` helper that returns the FULL list (web, local retrieve, remote_retrieve,
   private-file retrieve_local, and the utilities) by exact name, and
3. `build_medassist(tools=None, specialists=None)` that builds the list, appends specialists only if
   present, and passes it to the Module 3 `build_agent`.

<!-- on camera: emphasize we reuse video 2's build_medassist and Module 3's build_agent by exact name;
the new remote_retrieve wraps rag.remote.remote_retrieve and formats with graph._format_passages; the
specialists param is the forward-compatible slot Module 5 fills. No system prompt work here - that is
video 5. -->
```

## Cell 14 - Code: Beat 4 - the remote_retrieve agent-tool wrapper (bare # None)

```python
# Wrap the Module 3 REMOTE store so the agent can call it as a tool (it was not in DEFAULT_TOOLS).
# def remote_retrieve(query: str) -> str:
#     """Look up passages in MedAssist's REMOTE public medical library (Pinecone), with sources.
#     Use for the public corpus when hosted remotely; for uploaded private files use retrieve_local."""
#     from medassist.rag import remote as remote_mod          # lazy import (keep Pinecone off load)
#     results = remote_mod.remote_retrieve(query)             # the inherited Module 3 function, by name
#     return graph_mod._format_passages(results, "No relevant passages in the remote library.")
# None
```

## Cell 15 - Code: Beat 4 - default_tools() with the full set (bare # None)

```python
# Collect the FULL Module 4 tool set as a plain Python list, all by exact Module 2/3 names.
# def default_tools() -> list:
#     """web + local RAG + remote RAG + private-file RAG + utilities, the list create_react_agent gets."""
#     return [
#         graph_mod.web_search,        # web (current info)
#         graph_mod.retrieve,          # local public index
#         remote_retrieve,             # remote Pinecone store (the new wrapper above)
#         graph_mod.retrieve_local,    # the user's uploaded private files
#         utilities.calculator,        # small deterministic utilities
#         utilities.now,
#         utilities.bmi,
#     ]
# None
```

## Cell 16 - Code: Beat 4 - build_medassist with optional specialist slots (bare # None)

```python
# Grow video 2's build_medassist to register the full set plus optional specialist slots.
# def build_medassist(tools=None, specialists=None):
#     """The ONE integrated agent with the full tool set; specialists appended only if present."""
#     tool_list = list(tools) if tools is not None else default_tools()
#     if specialists:                     # optional slots (Module 5 summarizer/classifier)
#         tool_list.extend(specialists)   # absent -> nothing appended, agent still builds
#     return build_agent(tools=tool_list)  # the Module 3 build_agent, by exact name
# None
```

## Cell 17 - Markdown: Beat 4 - confirm the agent reaches everything

```markdown
Confirm the registration without any live call: inspect the list `build_medassist` would pass to the
agent and show every capability is now present, including `remote_retrieve`. Then show a present
specialist appears and an absent one does not break startup. This is exactly what the unit test for
this video checks.

<!-- on camera: print the tool names from default_tools(); show remote_retrieve is now in the set;
build with specialists=[a stub] and with specialists=None to show the slot is optional. -->
```

## Cell 18 - Code: Beat 4 - inspect the registered set (bare # None)

```python
# Inspect the full registered set and the optional-slot behaviour (no live model call).
# 1. names = [getattr(t, "name", getattr(t, "__name__", str(t))) for t in default_tools()]
# 2. print(sorted(names)); assert "remote_retrieve" in names and "retrieve_local" in names
# 3. def summarize(text: str) -> str:
#        """Module 5 specialist stand-in (the fine-tuned summarizer slot)."""
#        return text
# 4. with_spec = list(default_tools()) + [summarize]   # what build_medassist(specialists=[summarize]) holds
# 5. print("summarize present?", any(getattr(t, "name", getattr(t, "__name__", "")) == "summarize"
#          for t in with_spec))
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: one agent that holds everything

You put every MedAssist capability on the one agent. Registration in LangGraph is a plain Python LIST
passed to `create_react_agent(model, tools)`: no registry object, no router library. The model chooses
a tool by its NAME and DESCRIPTION. `default_tools()` returns the full set (web, local RAG, remote RAG,
private-file RAG, utilities); `build_medassist(specialists=...)` appends specialists only if present,
so absent slots never break startup and Module 5 plugs in with zero changes here.

Production take-homes:
- Curate the tool set; more tools is not better. Tool-selection accuracy degrades as the catalogue
  grows (benchmarks show accuracy collapsing as tools go from a handful to dozens), and every tool's
  schema sits in the prompt, so each one costs tokens on every turn. Keep a namespace under about 10
  tools. MedAssist's 7 (plus optional specialists) is comfortably within that.
- Avoid overlapping tools. Every tool should be describable without reference to another; if a
  description needs "unlike X, this one...", that is a design smell. Our three retrieval-ish tools
  (retrieve, remote_retrieve, web_search) overlap, which is exactly why the next video sharpens their
  descriptions rather than adding more tools.
- Use clear, consistent names (snake_case) and unambiguous parameter names (user_id, not user). The
  name and the description are the entire interface the model reasons over.
- Build the list conditionally for optional, forward-compatible capabilities. An empty tools list
  still builds (the agent degrades to a single LLM node), so appending a tool only when present is a
  safe way to leave slots open for features that do not exist yet.

Next video: the agent can now reach every tool, but it sometimes reaches for the WRONG one because the
retrieval tools overlap. We fix tool selection by tightening each tool's name, description, and typed
arguments, since the description is what the model actually reads. We do NOT add or remove tools, we
make the ones we registered here unmistakable.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (register the full tool set on the one agent)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 2 after/app recorded (byte-for-byte); app_artifact_in == Video 2 app_artifact_out
- [ ] Colab setup: install (langgraph 1.2.6 + langchain-core 1.4.8 + litellm) + imports + getpass, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (tools-on-one-agent, overlap-selection-pain), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (register a list on create_react_agent, inspect names, optional slot), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds default_tools + remote_retrieve wrapper + specialists slot in agent/medassist.py
- [ ] Beat 4 references the prior app artifact by exact name (build_medassist, build_agent, rag.remote.remote_retrieve, the tool fns)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] No new libraries (DoD: Module 4 is wiring); stack is LangGraph + LiteLLM + the Module 2/3 tools
- [ ] Optional specialist slot taught: present specialist appended, absent slot does not break startup
- [ ] Library versions pinned to web-verified current stable (langgraph 1.2.6, langchain-core 1.4.8, litellm 1.84+)
- [ ] Recording timing reasonable for one video (~34 min)
- [ ] Bridges to Video 4 (fix tool selection with better descriptions, no new tools) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent -
   the tools parameter accepts a plain list of tools (or a ToolNode); an EMPTY list builds an agent
   that is a single LLM node with no tool calling (no error). Justifies registration-as-a-list and the
   graceful-absence basis for optional specialist slots.
2. https://docs.langchain.com/oss/python/langchain/agents - tools are standard Python functions
   decorated with @tool from langchain_core; pass them as a list to create_react_agent(model, tools).
   Confirms the import path `from langchain_core.tools import tool` and the registration mechanic.
3. https://pypi.org/project/langgraph/ and https://pypi.org/project/langchain-core/ - current stable
   (June 2026) are langgraph 1.2.6 and langchain-core 1.4.8; 1.0 line is backward compatible with no
   breaking changes until 2.0. Pins the install cell; no new library is needed for this wiring video.
4. https://www.anthropic.com/engineering/writing-tools-for-agents - curate the tool set ("more tools
   don't always lead to better outcomes"); each tool should serve a clear, DISTINCT purpose (avoid
   overlapping tools); use namespacing and unambiguous parameter names (user_id over user). Supports
   the curate / no-overlap / naming take-homes and the v3->v4 bridge.
5. https://tianpan.co/blog/2026-04-09-tool-selection-problem-agent-tool-routing-at-scale - tool-
   selection accuracy degrades sharply as the tool count grows (Berkeley Function Calling Leaderboard:
   accuracy dropping from ~43% with 4 tools toward single digits with ~50), and overlapping tools are
   the worst offenders. Justifies the felt-pain framing and the "keep the catalogue small" take-home.
6. https://arxiv.org/abs/2602.20426 - tool interfaces (name, description, parameter schema) are the
   bottleneck for reliable selection; descriptions clear in isolation start overlapping as the set
   grows. Supports fixing DESCRIPTIONS in video 4 rather than adding tools.
7. https://openai.github.io/openai-agents-python/tools/ - tool definitions consume context tokens; only
   register the tools the agent needs and keep a namespace small (rule of thumb under about 10
   functions). Supports the token-cost take-home and the "MedAssist's 7 tools is within range" note.
8. https://github.com/langchain-ai/langgraph/issues/5884 - create_react_agent registers each tool by
   building a tools_by_name map ({tool.name: tool for tool in tools}); the model is offered tools by
   name. Confirms inspecting `.name` in the isolated demo mirrors how registration actually works.
