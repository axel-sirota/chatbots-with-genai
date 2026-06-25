# Module 4 Video 3: Register All the Tools on One Agent - Build Plan

> Title (recording): "Register All the Tools on One Agent"
> Slug: register-all-tools
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

Module 4 is the integration module: it folds the scattered parts from Modules 2 and 3 into one
coherent agent. Video 2 did the first, deliberately small step of that: it gave MedAssist a single
backbone. As code, the inherited Video 2 `after/app` exposes `medassist/agent/medassist.py` with
`build_medassist()` (THE one place the agent is assembled) and `run_medassist(user_message)` (the one
request lane the Gradio `app.py` `respond()` drives). But Video 2 wired nothing new behaviorally:
`build_medassist()` just rebuilt the inherited Module 3 agent (`agent/graph.py` `build_agent`) on its
old `DEFAULT_TOOLS` list. So the bot can answer, but it cannot yet reach every capability the course
already built. The remote Pinecone store (`rag/remote.py` `remote_retrieve`) is NOT in the Module 3
`DEFAULT_TOOLS` at all; the private uploaded-file retrieval (`retrieve_local`) and the utilities
(`calculator`, `now`, `bmi`) exist in the codebase, but the point of this module is to be deliberate
about exactly what hangs off the ONE agent. And the Module 5 specialists (a fine-tuned summarizer, a
classifier) do not exist yet, so the one agent has to be built in a way that can accept them LATER
without breaking today.

This video makes the one agent hold EVERYTHING. We collect web search, local RAG (`retrieve`), remote
RAG (`remote_retrieve`), the user's private-file retrieval (`retrieve_local`), and the utilities
(`calculator`, `now`, `bmi`) into a single plain Python list and pass that straight to
`create_react_agent(model, tools)` through the Module 3 `build_agent`. We add OPTIONAL specialist
slots: a `specialists` parameter that is appended to the tool list if present and simply ignored if
absent, so Module 5 can fill the slots later with zero changes here. The agent can now reach every
tool at once. This matches DoD Video 3 rows V3.1 (the full set registered by exact name into the
single `tools=[...]` list), V3.2 (optional specialist slots: present is appended, absent still
builds), and V3.3 (a model-mocked test reaches each registered tool and a missing specialist slot does
not break startup). V3.4 is the on-camera Gradio check.

The learner should FEEL the problem first. Video 2's refactor was real, but the agent's REACH did not
grow: the same default tool list rebuilt, the remote store still unreachable. "Consolidated" is not the
same as "complete". And that win, once we register everything, immediately surfaces the NEXT problem,
which is the whole reason Video 4 exists: once one agent holds many overlapping tools (three of them
are "search" of one kind or another), the model starts choosing the wrong one. Registering everything
is correct, and it is exactly what makes tool selection hard. We feel that pain at the end of this
video and fix it in the next.

The key insight the learner leaves with: in LangGraph you register tools by passing a plain Python
LIST to `create_react_agent(model, tools)`. There is no registry object and no router library. Each
tool's NAME and DESCRIPTION is what the model reads to choose. Building the list conditionally (append
a tool only if it is present) is how you get optional, forward-compatible capabilities that degrade
gracefully: an empty tools list still builds (the agent degrades to a single LLM node), so absent slots
never raise.

**Coordination with Video 2 (one-project-one-agent)**: Video 2 hands forward
`medassist/agent/medassist.py` with `build_medassist()` (the one entry point, returning the Module 3
agent as-is) and `run_medassist()`, plus `app.py` `respond()` driving it. So `before/app` of this
video equals Video 2 `after/app` byte-for-byte. `app_artifact_in` of this video equals
`app_artifact_out` of Video 2: `medassist.agent.medassist.build_medassist`,
`medassist.agent.medassist.run_medassist`, plus the inherited Module 3 symbols (`agent/graph.py`
`build_agent` and its `DEFAULT_TOOLS`, the tool functions `web_search` / `retrieve` / `retrieve_local`
/ `calculator` / `now` / `bmi`, `rag/remote.py` `remote_retrieve`, `app.py` `respond`, `config`).

**Coordination with Video 4 (tool-selection-descriptions)**: This video hands forward a
`build_medassist()` that registers the FULL tool set (via a new `default_tools()` helper and the new
`remote_retrieve` agent-tool wrapper) and accepts an optional `specialists` list. Video 4 does NOT add
tools; it SHARPENS the ones registered here by giving each a clear name, a disambiguating description,
and a typed `args_schema` (the structured `tools/agent_tools.py` set), so the overlap pain felt at the
end of this video goes away. `default_tools()` is the exact seam Video 4 swaps its tightened set into
(in the finished app, `default_tools()` already returns `agent_tools.agent_tools()`; for THIS video's
slice it returns the plain inherited tool functions, and Video 4 is the one that introduces the
structured wrappers).

**Key decisions:**
- **Environment**: local laptop + Google Colab (Bedrock only in the Module 4 epilogue / deploy work).
  The concept notebook runs on Colab: it installs the inherited agent stack, registers tools, and
  inspects the list the agent holds. No corpus is loaded.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (from Module 2 on). The agent's model is selected by the
  Module 3 `_model_string()` helper as an init-chat-model string ("openai:gpt-4o-mini"). The concept
  notebook needs NO live model call to teach registration: we register tools and inspect the list the
  agent holds, so the lesson is taught with zero token spend. The real model is exercised on camera in
  Gradio; the overlap pain is shown there (or with one short optional invoke).
- **Library choices**: NO new libraries this video (the DoD is explicit: Module 4 is wiring over
  Modules 2 and 3). Pinned and web-verified (June 2026): `langgraph` 1.2.6
  (`from langgraph.prebuilt import create_react_agent`), `langchain-core` 1.4.x
  (`from langchain_core.tools import tool`), `litellm` (inherited from Module 2). No new pin is
  introduced here. NOTE (web-validated): `langgraph-prebuilt` 1.0.5 had a bug passing a list of
  `BaseTool` to `create_react_agent`; the pinned 1.2.6 line is the fixed, current stable, so the plan
  pins `langgraph==1.2.6` rather than an older 1.0.x.
- **Dataset / source choices**: the MedQA 18-textbook corpus is referenced from repo-root
  `assets/medical_textbooks/` by the retrieval tools; this video does not load it directly (it
  registers the tools, it does not run a full retrieval build). The notebook uses tiny stand-in `@tool`
  functions so registration is taught without the corpus, Pinecone, or serper.
- **App artifact**: carried IN = `medassist.agent.medassist.build_medassist`,
  `medassist.agent.medassist.run_medassist`, `medassist.agent.graph.build_agent`,
  `medassist.agent.graph.DEFAULT_TOOLS`, `medassist.agent.graph._format_passages`, the tool functions
  `web_search` / `retrieve` / `retrieve_local` / `calculator` / `now` / `bmi`,
  `medassist.rag.remote.remote_retrieve`. Produced OUT =
  `medassist.agent.medassist.remote_retrieve` (the agent-tool wrapper over `rag.remote.remote_retrieve`),
  `medassist.agent.medassist.default_tools`, and `build_medassist(tools=None, specialists=None)`
  extended to register the full set plus optional specialist slots.
- **Diagram index** (one concept, two diagrams):
  - Diagram slug: `tools-on-one-agent.mmd`
  - Diagram path: `plans/module4/video_3/diagrams/tools-on-one-agent.mmd`
  - Description: a hub-and-spoke picture of the ONE agent in the center, labeled
    "build_medassist() -> build_agent(tools=[...]) -> create_react_agent(model, tools)", with every
    registered tool drawn as a spoke around it. Solid spokes for the always-present tools, grouped by
    kind: a RETRIEVAL group (retrieve = local public index, remote_retrieve = remote Pinecone store,
    retrieve_local = the user's private uploaded files), a WEB group (web_search = current info), and a
    UTILITIES group (calculator, now, bmi). Then two DASHED spokes labeled "optional specialist slots
    (Module 5): summarizer, classifier" with a small note "appended only if present; absent = agent
    still builds". Below the hub, show the mechanic as a flat box: "tools = [web_search, retrieve,
    remote_retrieve, retrieve_local, calculator, now, bmi] (+ specialists if present)" with an arrow
    into "create_react_agent(model, tools)". Caption the punchline: registration is a plain Python
    LIST, no registry object and no router; the agent can now reach every tool. This is the primary
    teaching device of the video.
  - Diagram slug: `overlap-selection-pain.mmd`
  - Diagram path: `plans/module4/video_3/diagrams/overlap-selection-pain.mmd`
  - Description: the felt-pain bridge to Video 4. CENTER: the user question "what does insulin do?".
    From it, three arrows point at three tools that all look like "search": retrieve (local index),
    remote_retrieve (Pinecone), web_search (the web), each with a small generic one-line description so
    they look interchangeable. A big question mark over the agent labeled "which one?". Show two
    outcomes side by side: a GOOD pick (retrieve -> grounded, cited corpus answer) and a BAD pick
    (web_search -> ungrounded, slower, may miss the corpus). Add a side note: "the model chooses by
    NAME + DESCRIPTION only; when three tools all say 'search', it guesses, and accuracy drops as the
    catalogue grows". Caption: registering everything is correct, but overlapping tools make selection
    unreliable. The NEXT video fixes the DESCRIPTIONS, not the tool list. This is the second teaching
    device and the bridge into Video 4.

## App Delta

This video DOES change `app`. It grows the SAME `build_medassist()` from Video 2 so the one agent
registers the full tool set plus optional specialist slots. This matches DoD Video 3 rows V3.1, V3.2,
and V3.3 (V3.4 is the on-camera Gradio check).

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` -> `build_medassist(tools=None, specialists=None)` (the one entry
  point; in Video 2 its body builds the inherited Module 3 `build_agent` as-is, defaulting to that
  agent's own `DEFAULT_TOOLS`) and `run_medassist(user_message)` (build the agent, run one turn, return
  the answer string).
- `medassist/app.py` -> `respond(message, history)` drives `run_medassist` (the one path the Gradio UI
  uses); the upload widget and the Gradio `demo` are unchanged.
- The inherited Module 3 agent: `medassist/agent/graph.py` -> `build_agent(tools=None, prompt=...)`
  calling `create_react_agent(_model_string(), tools=tools or DEFAULT_TOOLS, prompt=prompt)`, the tool
  functions `web_search`, `retrieve`, `retrieve_local`, the helper `_format_passages(results,
  empty_msg)`, and `DEFAULT_TOOLS = [web_search, retrieve, retrieve_local, calculator, now, bmi]`
  (note: `remote_retrieve` is NOT in this list yet; the remote store is unreachable as an agent tool).
- `medassist/rag/remote.py` -> `remote_retrieve(query)` (the Pinecone + Haystack remote store from
  Module 3), `medassist/rag/retrieve.py` -> `public_retrieve()`, `medassist/rag/local_upload.py` ->
  `retrieve_local()`, `medassist/tools/utilities.py` -> `calculator` / `now` / `bmi`,
  `medassist/tools/schemas.py` -> `tool_spec()`, the guardrails, mem0 memory, the LiteLLM client,
  `config`.

What `after/app/` must add this video (in `medassist/agent/medassist.py`, taken from the built
reference app):
- NEW module-level function `remote_retrieve(query) -> str`: an agent-facing wrapper that lazily
  imports `medassist.rag.remote` and calls its `remote_retrieve(query)`, then formats the passages with
  the Module 3 `graph._format_passages(results, "No relevant passages found in the remote medical
  library.")` (cited "[source] text" lines). The lazy import (like Module 3's public_retrieve) keeps
  the Haystack/Pinecone stack out of package import time. This makes the REMOTE store reachable as an
  agent tool, which it was NOT in the Module 3 `DEFAULT_TOOLS`.
- NEW function `default_tools() -> list`: returns the FULL Module 4 tool set as a plain Python list:
  `web_search`, `retrieve` (local), `remote_retrieve` (the new wrapper), `retrieve_local`, and the
  utilities `calculator`, `now`, `bmi`, all by their exact Module 2/3 names. This is the list passed
  straight to `create_react_agent` through `build_agent`; no registry object is required (web-validated:
  tools are a plain list, and `create_react_agent` builds a `{tool.name: tool}` map internally, so the
  model is offered tools BY NAME). `default_tools()` is the exact seam Video 4 replaces with its
  tightened structured tool set.
- `build_medassist()` body filled (the signature already accepts `tools=None, specialists=None` from
  Video 2; this video fills the body):
  - `tool_list = list(tools) if tools is not None else default_tools()`
  - `if specialists: tool_list.extend(specialists)` (optional slots; absent = nothing appended)
  - `return build_agent(tools=tool_list, prompt=...)` (still the Module 3 `build_agent`, by exact name;
    the prompt stays whatever Video 2 used, the one structured SYSTEM_PROMPT is Video 5's job, not this
    one).
- Light test (model mocked): `tests/unit/test_agent_medassist_tools.py`. With `create_react_agent`
  mocked (no live model), it asserts (V3.1) `default_tools()` registers `web_search`, `retrieve`,
  `retrieve_local`, `remote_retrieve`, `calculator`, `now`, `bmi` by exact name; (V3.3)
  `build_medassist()` passes the full list to `create_react_agent`; (V3.2) a present specialist is
  appended to the tool list and an absent specialist (None or []) still builds with no error and no
  name leaked. No live calls.
- No change to `app.py`, `graph.py`, the RAG modules, guardrails, memory, config, or the LiteLLM
  client. The Gradio UI keeps running unchanged through `run_medassist`; it just now reaches more tools.

Beat 4 builds on the Video 2 artifact by exact name: it grows the SAME `build_medassist()` from Video 2
and calls the SAME Module 3 `build_agent(tools=...)`; the new `remote_retrieve` wrapper calls the
inherited `rag.remote.remote_retrieve` and `graph._format_passages` by exact name; `default_tools()`
references `web_search` / `retrieve` / `retrieve_local` / `calculator` / `now` / `bmi` by exact name.

- **app_artifact_in** = `medassist.agent.medassist.build_medassist`,
  `medassist.agent.medassist.run_medassist`, `medassist.agent.graph.build_agent`,
  `medassist.agent.graph.DEFAULT_TOOLS`, `medassist.agent.graph._format_passages`,
  `medassist.rag.remote.remote_retrieve`, `web_search`, `retrieve`, `retrieve_local`, `calculator`,
  `now`, `bmi`.
- **app_artifact_out** = `medassist.agent.medassist.remote_retrieve` (agent-tool wrapper),
  `medassist.agent.medassist.default_tools`, and
  `medassist.agent.medassist.build_medassist(tools=None, specialists=None)` registering the full tool
  set plus optional specialist slots.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 3 is
byte-for-byte equal to `after/app` of Video 2. `app_artifact_in` of Video 3 equals `app_artifact_out`
of Video 2 (`build_medassist`, `run_medassist`, `app.respond` driving them, plus the inherited Module 3
symbols).

## Slides Outline

BEFORE-side concept deck (`module_4/video_3/before/slides/`), presented on camera, not filled in. There
is no after/slides. One concept (register every tool on the one agent and feel the selection problem
that creates). Target ~6 slides.

- Slide 1: Title and hook - "Register All the Tools on One Agent". One agent, every capability. Visual:
  the one entry point from Video 2 with a fan of tool icons about to attach.
- Slide 2: The problem, felt - Video 2 gave us one entry point, but it still rebuilt the OLD Module 3
  tool list. The remote Pinecone store is not even on the agent; the private-file retrieval and the
  utilities sit in the codebase but were never deliberately wired onto the one agent. "Consolidated" is
  not "complete". Visual: the one agent with one capability (the remote store) greyed-out and
  unreachable.
- Slide 3: The problem, named - and the Module 5 specialists do not exist yet, so the one agent must
  accept them LATER without breaking today. We need optional, forward-compatible slots. Visual: a dashed
  empty slot labeled "Module 5 specialist (not built yet)".
- Slide 4: The concept and the primary diagram - in LangGraph you register tools by passing a plain
  Python LIST to `create_react_agent(model, tools)`. No registry object, no router library. The model
  chooses by each tool's NAME and DESCRIPTION. An empty list still builds (a single LLM node), which is
  what makes optional slots safe. Present `tools-on-one-agent.mmd` (hub-and-spoke: every tool on one
  agent; the optional specialist slots dashed). `<!-- DIAGRAM: tools-on-one-agent -->`
- Slide 5: The payoff and the pain - the agent can now reach every tool. But three of them are "search"
  of some kind (local retrieve, remote retrieve, web search), and the model starts picking the wrong
  one; selection accuracy drops as the catalogue grows. Present `overlap-selection-pain.mmd`.
  Registering everything is correct; it is exactly what makes selection hard.
  `<!-- DIAGRAM: overlap-selection-pain -->`
- Slide 6: Where we go next - we do NOT add or remove tools next video. We sharpen each tool's NAME and
  DESCRIPTION (and typed args), because that is the entire interface the model reasons over. Visual:
  three overlapping "search" labels resolving into three crisp, distinct ones, with a "you are here"
  marker pointing at Video 4.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_3/before/notebooks/register_all_tools.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_4/video_3/after/notebooks/register_all_tools.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_4/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_4/video_3/after/app/`   (adds the `remote_retrieve` wrapper,
  `default_tools()`, and the filled `build_medassist(tools=None, specialists=None)` body in
  `agent/medassist.py`)
- **Before slides (HTML deck)**:  `module_4/video_3/before/slides/`  (the ~6-slide deck above)
- **Diagram 1**: `plans/module4/video_3/diagrams/tools-on-one-agent.mmd`
- **Diagram 2**: `plans/module4/video_3/diagrams/overlap-selection-pain.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 3: hook, the not-every-tool-on-the-agent pain, the optional-slot need | 4 min | Slides (presented) |
| Slides 4 to 6: the two diagrams + the bridge to Video 4 | 4 min | Slides + diagrams |
| Section 0: Colab setup (install + imports + stand-in tools) | 3 min | Code (runnable) |
| Beat 1: the problem - one entry point, but not every tool is on it | 4 min | Problem markdown + runnable naive demo |
| Beat 2: the registration diagrams (one agent, all tools; the overlap pain) | 4 min | Diagram (primary teaching device) |
| Beat 3: isolated demo - register a list on create_react_agent, inspect, optional slot | 8 min | 2 live-fill `# None` cells |
| Beat 4: app build - remote_retrieve wrapper + default_tools + build_medassist slots | 9 min | 4 live-fill `# None` cells |
| Wrap-up + take-homes + bridge to Video 4 | 3 min | Markdown |
| **Total** | **~39 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `register_all_tools`. One concept this video (register every tool on the one agent and
feel the selection problem it creates), taught with the full 4-beat arc. Setup cells (0 to 4) are
fully runnable in both before and after; every teaching code cell is a bare `# None` in the before
notebook and the filled, runnable implementation in the after notebook. The after-fill reference for
each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🧰 MedAssist Module 4, Video 3: Register All the Tools on One Agent

In the last video we gave MedAssist one backbone: `build_medassist()`, the single place the agent is
assembled. But it still rebuilt the OLD Module 3 tool list. The remote Pinecone store, the private
uploaded-file search, and the small utilities all live in our codebase, but they are not all hanging
off the one agent yet. And the Module 5 specialists (a summarizer, a classifier) do not exist yet, so
the one agent has to be built so it can accept them LATER without breaking today.

**Learning objectives**
- Feel why "one entry point" is not the same as "every tool reachable".
- Learn how LangGraph registers tools: a plain Python LIST passed to `create_react_agent(model, tools)`,
  no registry object and no router library, with the model choosing by each tool's NAME and DESCRIPTION.
- Build the FULL MedAssist tool set on the one agent: web search, local RAG, remote RAG, private-file
  retrieval, and the utilities, all by exact Module 2/3 name.
- Add OPTIONAL specialist slots that are appended only if present, so the agent degrades gracefully
  when they are absent and Module 5 can plug in with zero changes here.

The big idea: registration is just a list, and putting every tool on one agent is correct, and it is
exactly what makes the next problem (choosing the right one among overlapping tools) appear.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the same agent stack from Modules 2 and 3 (no new
libraries this video): `langgraph` for the react agent, `langchain-core` for the `@tool` decorator, and
`litellm` so the model stays swappable. We set the OpenAI key with `getpass` so the agent CAN run, but
the registration lessons here need no live model call: we register tools and inspect the list the agent
holds. These setup cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new library this video; this is the inherited
# Module 2/3 agent stack, pinned to web-verified current stable (June 2026). langgraph 1.2.6 is the
# fixed line (1.0.5 had a list-of-BaseTool bug in create_react_agent).
!pip install -q langgraph==1.2.6 langchain-core langchain-openai litellm
```

## Cell 3 - Code: Imports + OpenAI key via getpass (runnable setup)

```python
# Setup cell - fully runnable in before and after.
import os
import getpass

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# LiteLLM (and the LangGraph openai: model string) read OPENAI_API_KEY. We set it so the agent CAN run,
# though the registration demos below only inspect the tools list and need no live call.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai:gpt-4o-mini"  # the init-chat-model / LiteLLM provider-prefixed form MedAssist uses
print("tool decorator and create_react_agent ready; model string:", MODEL)
```

## Cell 4 - Code: A few stand-in tools to register (runnable setup)

```python
# Setup cell - fully runnable. Tiny stand-ins for MedAssist's real tools, so we can teach registration
# without loading the corpus, Pinecone, or serper. Each is a plain @tool: its name and docstring are
# what the model reads to choose. In the app these are the real web_search / retrieve / remote_retrieve.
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

## Cell 5 - Markdown: Beat 1 (Problem) - one entry point is not every tool

```markdown
## Section 1: The problem - one entry point is not every tool

Video 2 gave us `build_medassist()`, one place to assemble the agent. Good. But it just rebuilt the
Module 3 default tool list, which never included the REMOTE Pinecone store as a tool. So the agent has
one clean entry point and still cannot reach a capability we already built. "Consolidated" is not the
same as "complete".

<!-- on camera: stress the gap. We did the hard refactor in Video 2, but the agent's reach did not
grow. The remote store, the private-file search, the utilities have to be REGISTERED on the one agent,
not just sitting in the codebase. And the specialists are not built yet, so we need optional slots. -->

Let me show the gap concretely first, then build the fix.
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# Runnable naive example (NOT a teaching cell): the Module 3 default list, what Video 2's build_medassist
# still rebuilt. The remote store is simply not in it.
MODULE3_DEFAULT_TOOLS = [retrieve, web_search]  # plus the utilities; remote_retrieve is NOT here
registered = {t.name for t in MODULE3_DEFAULT_TOOLS}
print("agent can reach:", sorted(registered))
print("can it reach the remote Pinecone store?", "remote_retrieve" in registered)
# False. The capability exists in rag/remote.py, but it is not on the agent. That is the gap this video
# closes: collect EVERY tool into one list and register it on the one agent.
```

## Cell 7 - Markdown: Beat 2 (Diagram) - the registration diagram

```markdown
## Section 2: How LangGraph registers tools (diagram first)

Before any code: registering tools in LangGraph is not a special API. You build a plain Python LIST of
tools and pass it to `create_react_agent(model, tools)`. There is no registry object and no router
library. Each tool's NAME and DESCRIPTION is what the model reads to decide which to call (under the
hood the agent keeps a `{tool.name: tool}` map, so the name IS the handle).

<!-- DIAGRAM: tools-on-one-agent -->

The diagram shows one agent in the center with every tool as a spoke: a retrieval group (local, remote,
private files), a web group, and utilities, all in one `tools=[...]` list, plus dashed optional
specialist slots that are appended only if present.

[View diagram](video_3/diagrams/tools-on-one-agent.mmd)
```

## Cell 8 - Markdown: Beat 2 (Diagram) - the overlap-pain diagram

```markdown
The second diagram shows what registering everything UNCOVERS: three of our tools are all some kind of
"search" (local retrieve, remote retrieve, web search). The model picks by name and description alone,
so when they look interchangeable it guesses, and a corpus question can wrongly go to the web. Studies
of agent tool use show selection accuracy dropping sharply as the catalogue grows and as tools overlap.

<!-- DIAGRAM: overlap-selection-pain -->

One question fans out to three look-alike "search" tools with a big "which one?" over the agent, and a
good pick versus a bad pick. Registering everything is correct; the overlap is the problem the NEXT
video fixes by sharpening the descriptions, not by adding more tools.

[View diagram](video_3/diagrams/overlap-selection-pain.mmd)
```

## Cell 9 - Markdown: Beat 3 (Isolated demo) lead-in - register and inspect

```markdown
## Section 3: Isolated demo - register tools on an agent and inspect what it holds

Let us register tools on a real `create_react_agent` in isolation. We put our two stand-in tools in a
list, build the agent, and confirm we can read each tool's `.name` to see what the model will be
offered. The point is the MECHANIC: tools are a plain list, no registry object. Nothing here knows
about MedAssist yet.

<!-- on camera: I fill this live. Show that create_react_agent takes the model string and the tools
LIST directly; build a name set from the list; the names are exactly what the model will choose among. -->
```

## Cell 10 - Code: Beat 3 - register a list of tools (bare # None)

```python
# Isolated demo (NOT the app). Register a plain LIST of tools on a create_react_agent and inspect what
# it would offer the model. Fill the teaching lines.
# None
# <!-- after-fill reference:
# tools = [retrieve, web_search]                  # a plain Python list, no registry object
# agent = create_react_agent(MODEL, tools)        # registration IS passing the list
# names = {t.name for t in tools}                 # what the model will be offered, by name
# print("registered:", sorted(names))
# assert "retrieve" in names and "web_search" in names
# -->
```

## Cell 11 - Markdown: Beat 3 (Isolated demo) lead-in - the optional-slot trick

```markdown
Now the graceful-absence trick that makes optional tools safe. Build the tool list conditionally: start
from the base tools and append an extra "specialist" tool ONLY if one is supplied. When none is
supplied, the agent still builds. An empty tools list builds an agent that is just a single LLM node
(no tool calling), with no error. This is exactly how we will leave room for the Module 5 specialists.

<!-- on camera: I fill this live. Build the list with and without a specialist; show the name appears
only when present; note that even an empty list builds, so absence never raises. -->
```

## Cell 12 - Code: Beat 3 - conditional optional tool (bare # None)

```python
# Isolated demo (NOT the app). Append an optional tool only if present, and confirm the agent builds
# either way. Fill the teaching lines.
# None
# <!-- after-fill reference:
# def make_tools(specialists=None):
#     base = [retrieve, web_search]
#     if specialists:
#         base = base + list(specialists)          # append only if present
#     return base
#
# with_spec = make_tools([web_search])             # pretend web_search stands in for the optional specialist
# without   = make_tools(None)
# create_react_agent(MODEL, without)               # still builds with no specialist - no error
# print({t.name for t in with_spec}, "vs", {t.name for t in without})
# -->
```

## Cell 13 - Markdown: Beat 4 (App build) lead-in - register the full tool set on MedAssist

```markdown
## Section 4: Register the full tool set on MedAssist

Now we add this to MedAssist for real, by growing the SAME `build_medassist()` from Video 2 in
`medassist/agent/medassist.py`. Three changes, all in that one file:
1. a `remote_retrieve` wrapper so the Module 3 remote Pinecone store (`rag/remote.py`) becomes an agent
   tool (it was missing from the Module 3 default list),
2. a `default_tools()` helper that returns the FULL list (web, local retrieve, remote_retrieve,
   private-file retrieve_local, and the utilities) by exact name, and
3. `build_medassist(tools=None, specialists=None)` that builds the list, appends specialists only if
   present, and passes it to the Module 3 `build_agent`.

<!-- on camera: emphasize we reuse Video 2's build_medassist and Module 3's build_agent by exact name;
the new remote_retrieve wraps rag.remote.remote_retrieve and formats with graph._format_passages; the
specialists param is the forward-compatible slot Module 5 fills. No system prompt work here - that is
Video 5. -->
```

## Cell 14 - Code: Beat 4 - the remote_retrieve agent-tool wrapper (bare # None)

```python
# App build (medassist/agent/medassist.py). Wrap the Module 3 REMOTE store so the agent can call it as a
# tool (it was not in DEFAULT_TOOLS). In the app, graph_mod is medassist.agent.graph. Fill the body.
from medassist.agent import graph as graph_mod  # the Module 3 agent module (for _format_passages), by name
# None
# <!-- after-fill reference:
# def remote_retrieve(query: str) -> str:
#     """Look up passages in MedAssist's REMOTE public medical library (the Pinecone store), with sources."""
#     from medassist.rag import remote as remote_mod          # lazy import (keep Pinecone off load time)
#     results = remote_mod.remote_retrieve(query)             # the inherited Module 3 function, by name
#     return graph_mod._format_passages(
#         results, "No relevant passages found in the remote medical library."
#     )
# -->
```

## Cell 15 - Code: Beat 4 - default_tools() with the full set (bare # None)

```python
# App build (medassist/agent/medassist.py). Collect the FULL Module 4 tool set as a plain Python list,
# all by exact Module 2/3 name. This is the seam Video 4 swaps its tightened tools into. Fill the body.
from medassist.tools import utilities  # the inherited calculator / now / bmi, by name
# None
# <!-- after-fill reference:
# def default_tools() -> list:
#     """web + local RAG + remote RAG + private-file RAG + utilities: the list create_react_agent gets."""
#     return [
#         graph_mod.web_search,        # web (current info)
#         graph_mod.retrieve,          # local public index
#         remote_retrieve,             # remote Pinecone store (the new wrapper above)
#         graph_mod.retrieve_local,    # the user's uploaded private files
#         utilities.calculator,        # small deterministic utilities
#         utilities.now,
#         utilities.bmi,
#     ]
# -->
```

## Cell 16 - Code: Beat 4 - build_medassist with optional specialist slots (bare # None)

```python
# App build (medassist/agent/medassist.py). Fill the body of the SAME build_medassist from Video 2 so it
# registers the full set plus optional specialist slots. build_agent is the Module 3 builder, by name.
from medassist.agent.graph import build_agent  # the Module 3 agent builder we extend (do NOT replace)
# None
# <!-- after-fill reference:
# def build_medassist(tools=None, specialists=None):
#     """THE one integrated agent with the full tool set; specialists appended only if present."""
#     tool_list = list(tools) if tools is not None else default_tools()
#     if specialists:                     # optional slots (Module 5 summarizer/classifier)
#         tool_list.extend(specialists)   # absent -> nothing appended, agent still builds
#     return build_agent(tools=tool_list)  # the Module 3 build_agent, by exact name (prompt stays as-is)
# -->
```

## Cell 17 - Markdown: Beat 4 - confirm the agent reaches everything (lead-in)

```markdown
### Confirm the registration (mocked, no live call)

The real proof is chatting in Gradio on camera. Here we just confirm the registration without any live
call: inspect the list `default_tools()` builds and show every capability is now present, including
`remote_retrieve`. Then show a present specialist appears and an absent one does not break startup. This
is exactly what the V3.1 / V3.2 / V3.3 unit test for this video checks.

<!-- on camera: I fill the assertions. Print the tool names from default_tools(); show remote_retrieve
is now in the set; build the list with a specialist stub and without one to show the slot is optional. -->
```

## Cell 18 - Code: Beat 4 - inspect the registered set (bare # None)

```python
# Confirm the full registered set and the optional-slot behaviour (no live model call). Fill the lines.
# None
# <!-- after-fill reference:
# names = [getattr(t, "name", getattr(t, "__name__", str(t))) for t in default_tools()]
# print("registered:", sorted(names))
# assert "remote_retrieve" in names and "retrieve_local" in names and "web_search" in names
#
# def summarize(text: str) -> str:
#     """Module 5 specialist stand-in (the fine-tuned summarizer slot)."""
#     return text
#
# with_spec = list(default_tools()) + [summarize]   # what build_medassist(specialists=[summarize]) holds
# present = any(getattr(t, "name", getattr(t, "__name__", "")) == "summarize" for t in with_spec)
# print("summarize present when supplied?", present)            # True
# print("summarize present by default?", "summarize" in names) # False - absent never breaks startup
# -->
```

## Cell 19 - Markdown: Wrap-up, take-homes, and bridge to Video 4

```markdown
## Wrap-up: one agent that holds everything

You put every MedAssist capability on the one agent. Registration in LangGraph is a plain Python LIST
passed to `create_react_agent(model, tools)`: no registry object, no router library. The model chooses
a tool by its NAME and DESCRIPTION. `default_tools()` returns the full set (web, local RAG, remote RAG,
private-file RAG, utilities); `build_medassist(specialists=...)` appends specialists only if present, so
absent slots never break startup and Module 5 plugs in with zero changes here.

**App capability added this video**: the one agent now registers the FULL tool set (via `default_tools`
and the new `remote_retrieve` wrapper) plus optional specialist slots, all through the same
`build_medassist`.

**Production take-homes**
- Curate the tool set; more tools is not better. Selection accuracy degrades as the catalogue grows and
  as tools overlap, and every tool's schema sits in the prompt, so each one costs tokens on every turn.
  Keep a namespace small (a rule of thumb is roughly under ten functions). MedAssist's seven (plus
  optional specialists) is comfortably within that.
- Avoid overlapping tools. Each tool should serve a clear, distinct purpose, describable without
  reference to another; if a description needs "unlike X, this one...", that is a design smell. Our
  three retrieval-ish tools (retrieve, remote_retrieve, web_search) overlap, which is exactly why the
  next video sharpens their descriptions rather than adding more tools.
- Use clear, consistent names (snake_case) and unambiguous parameter names. The name and the
  description are the entire interface the model reasons over; namespacing tools defines clear
  boundaries.
- Build the list conditionally for optional, forward-compatible capabilities. An empty tools list still
  builds (the agent degrades to a single LLM node), so appending a tool only when present is a safe way
  to leave slots open for features that do not exist yet.

**Next (Video 4, Fixing Tool Selection with Better Descriptions)**: the agent can now reach every tool,
but it sometimes reaches for the WRONG one because the retrieval tools overlap. We fix tool selection by
tightening each tool's name, description, and typed arguments, since the description is what the model
actually reads. We do NOT add or remove tools; we make the ones we registered here unmistakable.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear: register the full tool set (web + local RAG + remote
      RAG + private-file RAG + utilities) plus optional specialist slots on the one agent.
- [ ] sub_folders declared = [app, notebooks, slides]; all three present (app delta + concept notebook +
      before-side slide deck); no after/slides (slides are not filled in).
- [ ] App Delta states before/app contents (== Video 2 after/app) and the after/app additions by exact
      artifact name: NEW `remote_retrieve` wrapper, NEW `default_tools()`, and the filled
      `build_medassist(tools=None, specialists=None)` body in `agent/medassist.py`. Matches DoD
      V3.1/V3.2/V3.3.
- [ ] app_artifact_in (build_medassist, run_medassist, build_agent, DEFAULT_TOOLS, _format_passages,
      rag.remote.remote_retrieve, the tool fns) and app_artifact_out (medassist.remote_retrieve wrapper,
      default_tools, build_medassist registering the full set + slots) both stated.
- [ ] before/app == prior after/app continuity recorded: before/app of Video 3 == after/app of Video 2
      byte-for-byte; app_artifact_in of v3 == app_artifact_out of v2.
- [ ] Colab setup runnable: Cell 2 install (langgraph 1.2.6 + langchain-core + langchain-openai +
      litellm), Cell 3 imports + key via getpass + model string, Cell 4 stand-in @tool functions; none
      is `# None`.
- [ ] One concept with all 4 beats. Beat 1 Cells 5-6 (problem + runnable naive "remote not reachable"
      demo), Beat 2 Cells 7-8 (the two diagrams), Beat 3 Cells 9-12 (isolated `# None`: register+inspect,
      optional slot), Beat 4 Cells 13-18 (app build `# None`: remote_retrieve wrapper, default_tools,
      build_medassist, inspect).
- [ ] Every concept has a diagram placeholder: Cell 7 -> tools-on-one-agent, Cell 8 ->
      overlap-selection-pain; both also referenced in the slide deck (Slides 4 and 5).
- [ ] Diagram index has both diagrams with slug + path + description; two `<!-- DIAGRAM: -->`
      placeholders exist (Cell 7, Cell 8) mapping to the indexed diagrams.
- [ ] Every teaching code cell is a bare `# None` (Cells 10, 12, 14, 15, 16, 18); after-fill references
      are in HTML comments, not leaked into the before cell. No `# YOUR CODE`, no tiers, no signature stubs.
- [ ] Setup/naive cells that are meant to run are fully runnable (Cells 2, 3, 4, 6), NOT `# None`.
- [ ] Beat 3 is an isolated demo (Cells 10, 12: register a list on create_react_agent, inspect names,
      conditional optional tool), no MedAssist app dependency. Beat 4 advances MedAssist (Cells 14-16 add
      remote_retrieve + default_tools + build_medassist body in agent/medassist.py).
- [ ] Beat 4 references the prior app artifact by exact name: `build_medassist` (Video 2), `build_agent`
      and `_format_passages` (Module 3 graph), `rag.remote.remote_retrieve`, and the tool functions
      web_search / retrieve / retrieve_local / calculator / now / bmi.
- [ ] Slides Outline present with ~6 slides; concept-first, problem felt before the fix; both diagrams
      referenced.
- [ ] No new dataset/library this video; medical corpus referenced from assets/ only (reached through
      the tools, not loaded here); notebook uses stand-in @tool functions.
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM (model string "openai:gpt-4o-mini");
      create_react_agent from langgraph.prebuilt; @tool from langchain_core.tools; no SageMaker /
      get_execution_role / boto3 on the main track; Bedrock only in the epilogue.
- [ ] No branding: no external training-company names anywhere.
- [ ] Library versions pinned to web-verified current stable (langgraph 1.2.6, langchain-core 1.4.x,
      litellm inherited); 1.0.5 list-of-BaseTool bug noted as the reason for the 1.2.6 pin.
- [ ] Optional specialist slot taught: present specialist appended, absent slot (None or []) does not
      break startup (empty list still builds a single LLM node).
- [ ] Recording timing reasonable (~39 min, within 20-40).
- [ ] Wrap-up names the capability added (full tool set + optional slots on the one agent) and bridges to
      Video 4 (fix tool selection with better descriptions, no new tools).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators in
      authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent -
   `create_react_agent` (langgraph.prebuilt) accepts the model and a `tools` parameter that is a plain
   list of tools (or a ToolNode); an EMPTY list builds an agent that is a single LLM node with no tool
   calling and no error. Justifies registration-as-a-list (`default_tools()` -> `build_agent` ->
   `create_react_agent`) and the graceful-absence basis for the optional specialist slots (V3.2/V3.3).
2. https://docs.langchain.com/oss/python/langchain/agents - tools are standard Python functions
   decorated with `@tool` from `langchain_core.tools`; you pass them as a list to
   `create_react_agent(model, tools)`. Confirms the import path `from langchain_core.tools import tool`
   and the registration mechanic taught in the isolated demo and the stand-in tools (Cells 3, 4, 10).
3. https://pypi.org/project/langgraph/ - the current stable LangGraph on PyPI (June 2026) is 1.2.6 and
   `create_react_agent` is still shipped from `langgraph.prebuilt`. Pins the install cell; no new library
   is needed for this wiring video.
4. https://github.com/langchain-ai/langgraph (langgraph-prebuilt issue: "prebuilt==1.0.5 breaks
   create_react_agent when passing a list of BaseTool") - 1.0.5 of langgraph-prebuilt had a bug passing a
   list of BaseTool to create_react_agent. Justifies pinning `langgraph==1.2.6` (the fixed, current
   stable) rather than an older 1.0.x, and is recorded as the reason in the Key Decisions and Cell 2 note.
5. https://www.anthropic.com/engineering/writing-tools-for-agents - key principles for high-quality
   tools: choose which tools to implement and which NOT to (more tools is not better); namespace tools to
   define clear functional boundaries; optimize tool responses for token efficiency; prompt-engineer the
   tool descriptions and specs. Supports the curate / no-overlap / naming / token-cost take-homes and the
   v3 -> v4 bridge (sharpen descriptions, not the tool list).
6. https://tianpan.co/blog/2026-04-09-tool-selection-problem-agent-tool-routing-at-scale - tool-selection
   accuracy is reliable with a handful of tools and degrades sharply as the count grows (give an LLM four
   tools and it usually picks the right one; give it fifty and it struggles); overlapping tools are the
   worst offenders. Justifies the felt-pain framing of the overlap-selection-pain diagram and the "keep
   the catalogue small" take-home.
7. https://achan2013.medium.com/how-tool-complexity-impacts-ai-agents-selection-accuracy - as the number
   and complexity of tools grow, selection accuracy degrades, causing inefficiency, errors, and a poorer
   user experience. Grounds the Beat 1 / Beat 2 felt-pain that registering many overlapping tools is
   exactly what makes selection unreliable, motivating Video 4.
8. https://dev.to/.../reduce-agent-errors-and-token-costs-with-semantic-tool-selection - when agents have
   many similar tools they often confuse them and waste tokens; reducing or disambiguating the offered
   set improves both accuracy and cost. Supports the token-cost take-home (every registered tool's schema
   sits in the prompt) and the v4 plan to disambiguate rather than add tools.
