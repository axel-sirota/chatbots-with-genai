# Module 4 Video 4: Fixing Tool Selection with Better Descriptions - Build Plan

sub_folders: [app, notebooks, slides]
slug: tool-selection

## Context

Module 4 is the integration module. Video 3 put EVERY capability on the one agent: web search, local
RAG (`retrieve`), remote RAG (`remote_retrieve`), the user's private-file retrieval
(`retrieve_local`), and the small utilities (`calculator`, `now`, `bmi`), collected into one plain
Python list by `medassist/agent/medassist.py` `default_tools()` and passed straight to
`create_react_agent(model, tools)` through `build_agent`. The agent can now REACH every tool. But it
reaches for the WRONG one. Three of the tools are some flavor of "search" (local retrieve, remote
retrieve, web search), and in Module 3 each carried a generic one-line docstring. The model picks a
tool by reading its NAME and DESCRIPTION, so when three descriptions all sound like "search," it
guesses: a plain corpus question like "what does insulin do" can wrongly go to `web_search` instead
of `retrieve`, giving a slower, ungrounded, uncited answer. That is the felt pain video 3 deliberately
left on the table.

This video fixes selection WITHOUT adding, removing, or routing tools. We rewrite what the model
reads. Each tool becomes a STRUCTURED tool in a new module `medassist/tools/agent_tools.py`: a clear
name, a disambiguating description (a positive trigger plus a negative boundary that names the sibling
tool, "use this FIRST for general medical knowledge; do NOT use the web for these; for uploaded files
use retrieve_local"), and a typed `args_schema` Pydantic model so each argument's meaning reaches the
model too. Then `default_tools()` is re-pointed to return this tightened set. Same seven capabilities,
same wiring; the agent now selects reliably.

The key insight the learner leaves with: in a LangGraph react agent the tool's name + description +
argument schema IS the selection interface. The model never sees your code, only that contract. When
tools overlap, you do not add a router; you sharpen the descriptions. A good description says when to
use the tool AND when not to (naming the sibling), and argument descriptions must live on an explicit
`args_schema`, because `create_react_agent` can drop descriptions that exist only in the docstring
(langchain-ai issue #31070).

**Coordination with Video 3**: Video 3 hands forward `medassist/agent/medassist.py` with
`build_medassist(tools=None, specialists=None)`, the `remote_retrieve` agent-tool wrapper, and
`default_tools()` returning the FULL but plainly-described Module 3 tool functions (`graph.web_search`,
`graph.retrieve`, `graph.retrieve_local`, the new `remote_retrieve` wrapper, `utilities.calculator`,
`utilities.now`, `utilities.bmi`). So `before/app` of this video equals Video 3 `after/app`
byte-for-byte. `app_artifact_in` of this video equals `app_artifact_out` of Video 3:
`medassist.agent.medassist.default_tools`, `medassist.agent.medassist.remote_retrieve`,
`medassist.agent.medassist.build_medassist`, plus the inherited tool functions
`medassist.agent.graph.retrieve` / `retrieve_local` / `web_search` and
`medassist.tools.utilities.calculator` / `now` / `bmi`.

**Coordination with Video 5**: This video hands forward a `default_tools()` that returns the tightened
structured tool set from `medassist/tools/agent_tools.py`, so the agent now selects the right tool
reliably. Video 5 (coherent-system-prompt) does NOT touch tools; it merges the scattered instruction
fragments into ONE structured `SYSTEM_PROMPT` (persona, scope, tool policy, refusals) in
`agent/system_prompt.py` and wires it into the same `build_medassist()`. The tool descriptions
sharpened here and the system-prompt tool policy written there are complementary: descriptions tell
the model what each tool is, the system prompt tells it the overall policy for using them.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (from Module 2 on). The agent's model is selected by the
  Module 3 `_model_string()` helper as an init-chat-model string ("openai:gpt-4o-mini"). The concept
  notebook needs NO live model call to teach the selection contract: we build structured tools and
  inspect the schema the model would read. A short optional live invoke is shown only to make a
  misroute visible on camera.
- **Library choices**: NO new libraries this video (the DoD is explicit: Module 4 is wiring over
  Modules 2 and 3). Pinned and web-verified (June 2026): `langgraph` 1.2.6
  (`from langgraph.prebuilt import create_react_agent`), `langchain-core` 1.4.8
  (`from langchain_core.tools import tool`), `pydantic` 2.x (`from pydantic import BaseModel, Field`),
  `litellm` 1.84+. No new pin is introduced here.
- **Dataset / source choices**: the MedQA 18-textbook corpus is referenced from repo-root
  `assets/medical_textbooks/` by the retrieval tools; this video does not load it directly (it
  rewrites tool descriptions, it does not run a full retrieval build). Tests use tiny stand-in tools.
- **App artifact**: carried IN = `medassist.agent.medassist.default_tools`,
  `medassist.agent.medassist.remote_retrieve`, `medassist.agent.medassist.build_medassist`,
  `medassist.agent.graph.retrieve`, `medassist.agent.graph.retrieve_local`,
  `medassist.agent.graph.web_search`, `medassist.tools.utilities.calculator` / `now` / `bmi`. Produced
  OUT = the new module `medassist.tools.agent_tools` (structured `@tool(args_schema=...)` wrappers
  `retrieve` / `remote_retrieve` / `retrieve_local` / `web_search` / `calculator` / `now` / `bmi` plus
  the `agent_tools()` list), and `medassist.agent.medassist.default_tools` re-pointed to return
  `agent_tools.agent_tools()`.
- **Diagram index**:
  - Diagram slug: `selection-by-description.mmd`
  - Diagram path: `plans/module4/video_4/diagrams/selection-by-description.mmd`
  - Description: how create_react_agent surfaces tools to the model for selection. LEFT: a user
    question "what does insulin do?". CENTER: the model, with a stacked panel labeled "what the model
    reads" showing the three look-alike retrieval-ish tools as JSON tool schemas, each box with three
    rows: name, description, parameters(args_schema). Draw the Module 3 state: all three descriptions
    say a generic "Search for information," so the boxes look interchangeable; a big "?" over the
    model and an arrow landing on the WRONG tool (web_search) with a red note "ungrounded, slower, no
    citation." Add a side caption: "the model never sees your code, only name + description +
    parameters; identical-sounding descriptions = arbitrary pick." Bottom strip: a legend mapping each
    schema field to its source (name = @tool name, description = docstring/`@tool` description,
    parameters = args_schema Field descriptions), with the note "create_react_agent can drop
    docstring-only ARGUMENT descriptions, so put them on args_schema (issue #31070)."
  - Diagram slug: `descriptions-before-after.mmd`
  - Diagram path: `plans/module4/video_4/diagrams/descriptions-before-after.mmd`
  - Description: the fix, side by side. SAME question "what does insulin do?" at the top feeding both
    columns. LEFT column "BEFORE (Module 3)": three tool cards with vague one-line descriptions
    (retrieve: "search the library", remote_retrieve: "search the remote store", web_search: "search
    the web") and an arrow to web_search marked WRONG (red). RIGHT column "AFTER (video 4)": the same
    three tools, each card now showing a tightened description with a POSITIVE trigger and a NEGATIVE
    boundary that names the sibling (retrieve: "use FIRST for general medical knowledge; do NOT use the
    web; for uploaded files use retrieve_local"; web_search: "ONLY for current/latest info; for stable
    knowledge use retrieve"), plus a typed args_schema row (query: "the user's medical question");
    arrow now lands on retrieve marked RIGHT (green) "grounded, cited." Caption: "same seven tools,
    same wiring; we only rewrote the contract the model reads. A description should say when to use the
    tool AND when not to."

## App Delta

What `before/app/` already contains (== Video 3 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` -> `build_medassist(tools=None, specialists=None)` (the one entry
  point; builds the tool list, appends specialists if present, calls the Module 3 `build_agent`),
  `remote_retrieve(query)` (the agent-tool wrapper over `rag.remote.remote_retrieve` formatting with
  `graph._format_passages`), `default_tools()` (returns the FULL but plainly-described Module 3 tool
  functions as a plain list), and `run_medassist(user_message)`.
- `medassist/agent/graph.py` -> `build_agent(tools=None, prompt=...)`, the tool functions
  `web_search`, `retrieve`, `retrieve_local` (each with a plain Module 3 docstring), `_format_passages`,
  `_model_string`, `DEFAULT_TOOLS`.
- `medassist/tools/utilities.py` -> `calculator`, `now`, `bmi`; `medassist/tools/schemas.py` ->
  `tool_spec()`; the RAG modules (`rag/retrieve.py`, `rag/remote.py`, `rag/local_upload.py`), the
  guardrails, mem0 memory, the LiteLLM client, `config`.

What `after/app/` must add this video (a NEW module `medassist/tools/agent_tools.py`):
- A shared `_QueryArgs(BaseModel)` with `query: str = Field(description="The user's medical question or
  search phrase, in plain words.")` - the typed args_schema for the retrieval/search tools, so the
  ARGUMENT description reaches the model (not dropped, unlike a docstring-only arg).
- Four structured retrieval/search tools, each `@tool("<name>", args_schema=_QueryArgs)` wrapping the
  inherited Module 2/3/4 implementation by EXACT name and carrying a disambiguating docstring:
  - `retrieve(query)` -> `graph_mod.retrieve(query)`; "use FIRST for general medical knowledge; do NOT
    use the web; for uploaded files use retrieve_local."
  - `remote_retrieve(query)` -> `medassist_agent.remote_retrieve(query)` (lazy import of
    `medassist.agent.medassist`); "the REMOTE Pinecone store, same public corpus as retrieve."
  - `retrieve_local(query)` -> `graph_mod.retrieve_local(query)`; "ONLY for the user's OWN uploaded
    private files; for the public library use retrieve."
  - `web_search(query)` -> `graph_mod.web_search(query)`; "ONLY for CURRENT/latest info; for stable
    knowledge use retrieve; for uploaded files use retrieve_local."
- Three structured utility tools: `calculator(expr)` with `_CalcArgs` (expr typed + described),
  `now()` (no args), and `bmi(weight_kg, height_m)` with `_BmiArgs` (both args typed + described),
  each wrapping `utilities.*` by exact name.
- `agent_tools() -> list` returning `[retrieve, remote_retrieve, retrieve_local, web_search,
  calculator, now, bmi]` (the tightened structured set).

And ONE change in `medassist/agent/medassist.py`:
- `default_tools()` re-pointed to `from medassist.tools import agent_tools; return
  agent_tools.agent_tools()`, so `build_medassist()` now registers the tightened structured tools
  instead of the plainly-described Module 3 functions. No change to `build_medassist`'s signature, to
  `app.py`, to `graph.py`, the RAG modules, guardrails, memory, config, or the LiteLLM client. The
  Gradio UI keeps running unchanged through `run_medassist`; it just selects the right tool now.

Beat 4 builds on the Video 3 artifacts by exact name: the structured wrappers call the inherited
`graph.retrieve` / `graph.retrieve_local` / `graph.web_search`, `medassist.remote_retrieve`, and
`utilities.calculator` / `now` / `bmi`; the re-pointed `default_tools()` is the SAME function video 3
created, now returning `agent_tools.agent_tools()`. No capability is added or removed; only the
selection contract is sharpened.

app_artifact_in: `medassist.agent.medassist.default_tools`,
`medassist.agent.medassist.remote_retrieve`, `medassist.agent.medassist.build_medassist`,
`medassist.agent.graph.retrieve`, `medassist.agent.graph.retrieve_local`,
`medassist.agent.graph.web_search`, `medassist.tools.utilities.calculator`,
`medassist.tools.utilities.now`, `medassist.tools.utilities.bmi`
app_artifact_out: new module `medassist.tools.agent_tools` (structured `@tool(args_schema=...)`
wrappers `retrieve` / `remote_retrieve` / `retrieve_local` / `web_search` / `calculator` / `now` /
`bmi` + `agent_tools()`); `medassist.agent.medassist.default_tools` re-pointed to return
`agent_tools.agent_tools()`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(fix tool selection by rewriting the description contract the model reads):
- Slide 1: Title hook - "Fixing Tool Selection with Better Descriptions." Subtitle: same tools, a
  sharper contract.
- Slide 2: The problem felt - video 3 put every tool on the one agent, but three are "search" of some
  kind. The model picks by name and description, so a plain corpus question can wrongly hit the web:
  ungrounded, slower, no citation. Show the misroute.
- Slide 3: The concept - in a react agent the tool's NAME + DESCRIPTION + argument schema IS the
  selection interface; the model never sees your code. Present `selection-by-description.mmd` (the
  three JSON tool schemas the model reads, the "?" over identical-sounding descriptions).
- Slide 4: The fix - a disambiguating description has a POSITIVE trigger and a NEGATIVE boundary that
  names the sibling ("use this when X; do NOT use it for Y; for Y use tool Z"), and argument
  descriptions go on an explicit args_schema (create_react_agent can drop docstring-only arg
  descriptions). Present `descriptions-before-after.mmd`.
- Slide 5: The payoff and the bridge - same seven tools, same wiring, reliable selection (a previously
  misrouted question now routes right). Descriptions tell the model what each tool IS; next video
  merges the scattered instructions into ONE system prompt that sets the overall policy.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_4/before/notebooks/tool_selection.ipynb`
- **After notebook (solved)**:    `module_4/video_4/after/notebooks/tool_selection.ipynb`
- **Before app (full copy)**:     `module_4/video_4/before/app/`  (== Video 3 after/app, byte-for-byte)
- **After app (full copy)**:      `module_4/video_4/after/app/`   (adds tools/agent_tools.py; re-points default_tools in agent/medassist.py)
- **Before slides (HTML deck)**:  `module_4/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - three "search" tools, the model picks wrong | 5 min | Problem markdown + naive misroute demo (runnable) |
| Section 2: The selection diagrams (what the model reads; before/after descriptions) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - two overlapping tools, tighten descriptions + args_schema, inspect the schema | 8 min | Beat 3, live-fill # None |
| Section 4: App build - tools/agent_tools.py structured tools + re-point default_tools | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 5 | 3 min | Markdown |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (fix tool selection by rewriting the description contract the model reads),
taught with the full 4-beat arc. Setup cells are fully runnable in both before and after. Teaching code
cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Fixing Tool Selection with Better Descriptions 🎯

In the last video we put EVERY tool on the one agent: web search, the local public library
(`retrieve`), the remote Pinecone store (`remote_retrieve`), the user's uploaded private files
(`retrieve_local`), and the small utilities. The agent can reach everything now. The trouble is it
reaches for the WRONG thing. Three of our tools are some kind of "search," and the model chooses a tool
by reading its NAME and DESCRIPTION. When three descriptions all sound like "search," the model
guesses, and a plain corpus question like "what does insulin do?" can land on `web_search` instead of
`retrieve`: slower, ungrounded, and with no citation.

In this video you will:
- Feel the misroute: three look-alike "search" tools and a question that goes to the wrong one.
- Learn how a react agent surfaces tools to the model: each tool is offered as a NAME, a DESCRIPTION,
  and a PARAMETERS schema. The model never sees your code, only that contract.
- Write disambiguating descriptions: a positive trigger ("use this FIRST for general medical
  knowledge") plus a negative boundary that names the sibling ("do NOT use the web for these; for
  uploaded files use retrieve_local").
- Put argument descriptions on a typed `args_schema`, because `create_react_agent` can drop
  descriptions that live only in the docstring.

The big idea: when tools overlap you do not add a router; you sharpen the descriptions. Same seven
tools, same wiring, reliable selection.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same agent stack from Modules 2 and 3 (no new libraries this video): `langgraph` for
the react agent, `langchain-core` for the `@tool` decorator, `pydantic` for the typed `args_schema`,
and `litellm` so the model stays swappable. We set the OpenAI key with `getpass` so the agent CAN run,
but the selection lessons in this notebook need no live model call: we build structured tools and
inspect the SCHEMA the model would read. These setup cells are fully runnable; you fill in only the
teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph==1.2.6 langchain-core==1.4.8 pydantic litellm
```

## Cell 3 - Code: Imports + OpenAI key via getpass (runnable setup)

```python
import os
import getpass

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

# LiteLLM (and the LangGraph openai: model string) read OPENAI_API_KEY. We set it so the agent CAN run,
# though the selection demos below only inspect each tool's schema and need no live call.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai:gpt-4o-mini"  # the init-chat-model string MedAssist uses (provider-prefixed)
print("tool decorator, create_react_agent, and pydantic ready")
```

## Cell 4 - Code: Two overlapping stand-in tools (runnable setup)

```python
# Two tiny stand-ins that BOTH look like "search," so we can teach selection without the corpus or
# Pinecone. Each is a plain @tool with a vague Module-3-style docstring: name + docstring are all the
# model gets. Notice how interchangeable they read.
@tool
def retrieve(query: str) -> str:
    """Search for information."""
    return f"[library] passages about: {query}"

@tool
def web_search(query: str) -> str:
    """Search for information."""
    return f"[web] results for: {query}"

print("two look-alike tools:", retrieve.name, "|", web_search.name)
```

## Cell 5 - Markdown: Beat 1 - the problem (the model picks the wrong tool)

```markdown
## Section 1: The problem - three "search" tools, the model picks wrong

Registering everything (video 3) was correct, and it is exactly what created this problem. The model
selects a tool by NAME and DESCRIPTION. When `retrieve`, `remote_retrieve`, and `web_search` all carry
a generic "Search for information," they look interchangeable, so the model resolves the ambiguity
arbitrarily. A stable, in-corpus question ("what does insulin do?") can wrongly go to `web_search`:
slower, ungrounded, no citation, and it may miss the answer our library already has.

<!-- on camera: stress that the model never sees our code. It only sees the tool contract: name,
description, parameters. If two descriptions are identical, no amount of good code helps; the choice is
a coin flip. We are going to fix the CONTRACT, not add a router. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# What the model sees for each tool is its name + description (and parameters). Print them side by side.
for t in (retrieve, web_search):
    print(t.name, "->", repr(t.description))
# Both say "Search for information." Faced with "what does insulin do?", the model has no signal to
# prefer the library over the web, so it guesses. That is the misroute we are about to fix.
```

## Cell 7 - Markdown: Beat 2 - the selection-mechanic diagram

```markdown
## Section 2: How the agent surfaces tools to the model (diagram first)

Before any code: a react agent offers each tool to the model as a small JSON schema with three parts -
a NAME, a DESCRIPTION, and a PARAMETERS schema. That schema is the entire interface; the model reasons
over it, never over your function body.

<!-- DIAGRAM: selection-by-description -->

The diagram shows the question on the left, the model in the center reading three look-alike tool
schemas, and a big "?" because the descriptions are identical. It also maps each schema field to its
source: name from the @tool name, description from the docstring, and parameters from the args_schema -
and notes that create_react_agent can drop docstring-only ARGUMENT descriptions, so they belong on the
args_schema.
```

## Cell 8 - Markdown: Beat 2 - the before/after-descriptions diagram

```markdown
The second diagram shows the fix side by side: the SAME question, vague descriptions sending it to the
wrong tool on the left, and tightened descriptions (a positive trigger plus a negative boundary that
names the sibling tool) plus a typed args_schema sending it to the right tool on the right.

<!-- DIAGRAM: descriptions-before-after -->

The diagram makes the punchline visual: same seven tools, same wiring; we only rewrote the contract the
model reads. A good description says when to use the tool AND when not to.
```

## Cell 9 - Markdown: Beat 3 - isolated demo lead-in (tighten descriptions + args_schema)

```markdown
## Section 3: Isolated demo - rewrite two overlapping tools so selection is unambiguous

Let's fix the two look-alike tools in isolation. We rebuild each as a STRUCTURED tool: a clear name, a
disambiguating description (positive trigger + a negative boundary that names the other tool), and a
typed `args_schema` so the argument's meaning reaches the model too. Then we inspect the schema the
model would read and confirm the descriptions are now distinct. Nothing here knows about MedAssist yet.

<!-- on camera: show the description pattern out loud - "Use this FIRST for X. Do NOT use it for Y; for
Y use <other tool>." Then show that the args_schema Field description appears in the tool's args schema,
which is what survives into the parameters the model sees (unlike a docstring-only arg description). -->
```

## Cell 10 - Code: Beat 3 - a shared typed args_schema (bare # None)

```python
# Define ONE typed args_schema so each tool's argument carries a description the model will read.
# 1. class QueryArgs(BaseModel):
#        query: str = Field(description="The user's question or search phrase, in plain words.")
# 2. print(QueryArgs.model_json_schema())   # the parameters schema the model is offered
# None
```

## Cell 11 - Markdown: Beat 3 - rewrite the tools with disambiguating descriptions

```markdown
Now rebuild the two tools as structured tools that say when to use them AND when not to, each pointing
at the other as the boundary. Pass the `args_schema` so the argument description is part of the
contract. The descriptions should be impossible to confuse.

<!-- on camera: the positive trigger goes first ("use FIRST for stable knowledge"), then the negative
boundary naming the sibling ("do NOT use the web for these; for current info use web_search"). Read
both new descriptions and contrast them with the identical "Search for information" from Beat 1. -->
```

## Cell 12 - Code: Beat 3 - structured tools with tightened descriptions (bare # None)

```python
# Rebuild both tools as structured @tool(args_schema=...) with disambiguating descriptions.
# 1. @tool("retrieve", args_schema=QueryArgs)
#    def retrieve2(query: str) -> str:
#        """Look up passages in the LOCAL medical library. Use FIRST for stable medical knowledge.
#        Do NOT use the web for these; for current/latest info use web_search."""
#        return f"[library] passages about: {query}"
# 2. @tool("web_search", args_schema=QueryArgs)
#    def web_search2(query: str) -> str:
#        """Search the public web, ONLY for CURRENT/latest info not in the library.
#        For stable medical knowledge use retrieve."""
#        return f"[web] results for: {query}"
# 3. for t in (retrieve2, web_search2): print(t.name, "->", repr(t.description))
# 4. # confirm the argument description reached the schema:
#    print(retrieve2.args)   # shows query with its Field description (parameters the model reads)
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Tighten MedAssist's real tools

Now we add this to MedAssist for real. We create a new module `medassist/tools/agent_tools.py` that
wraps each inherited tool by EXACT name and only sharpens what the model reads. The retrieval/search
tools share a `_QueryArgs` args_schema; each gets a disambiguating description naming its siblings:
- `retrieve` -> the local public library (use FIRST; not the web; uploaded files use retrieve_local)
- `remote_retrieve` -> the remote Pinecone store (same public corpus, hosted)
- `retrieve_local` -> the user's OWN uploaded private files (not the public library)
- `web_search` -> ONLY current/latest info
The utilities get typed args too (`_CalcArgs`, `_BmiArgs`). Then `agent_tools()` returns the set, and
we re-point `default_tools()` in `agent/medassist.py` to return it.

<!-- on camera: emphasize we wrap the EXACT inherited functions - graph.retrieve, graph.retrieve_local,
graph.web_search, medassist.remote_retrieve, utilities.calculator/now/bmi - and change only the
name/description/args_schema. No tool is added or removed; no router. The one wiring change is
re-pointing default_tools() so build_medassist() registers the tightened set. -->
```

## Cell 14 - Code: Beat 4 - the shared args_schema and one structured retrieval tool (bare # None)

```python
# medassist/tools/agent_tools.py - the typed args_schema + the local retrieve tool, wrapping graph.retrieve.
# from langchain_core.tools import tool
# from pydantic import BaseModel, Field
# from medassist.agent import graph as graph_mod
#
# class _QueryArgs(BaseModel):
#     query: str = Field(description="The user's medical question or search phrase, in plain words.")
#
# @tool("retrieve", args_schema=_QueryArgs)
# def retrieve(query: str) -> str:
#     """Look up passages in the LOCAL public medical-textbook library and cite their sources.
#     Use this FIRST for general medical knowledge. Do NOT use the web for these; for the user's own
#     uploaded files use retrieve_local; for current/breaking info use web_search."""
#     return graph_mod.retrieve(query)     # the inherited Module 3 function, by exact name
# None
```

## Cell 15 - Code: Beat 4 - the remaining search tools + utilities (bare # None)

```python
# The other retrieval/search tools (each wraps the inherited impl by exact name) and the typed utilities.
# @tool("remote_retrieve", args_schema=_QueryArgs)
# def remote_retrieve(query: str) -> str:
#     """The REMOTE Pinecone store, same public corpus as retrieve. Use for general medical knowledge
#     when the deployment routes to the remote source."""
#     from medassist.agent import medassist as medassist_agent
#     return medassist_agent.remote_retrieve(query)   # the video 3 wrapper, by exact name
# @tool("retrieve_local", args_schema=_QueryArgs)
# def retrieve_local(query: str) -> str:
#     """The user's OWN UPLOADED private files (never sent remote). For the public library use retrieve."""
#     return graph_mod.retrieve_local(query)
# @tool("web_search", args_schema=_QueryArgs)
# def web_search(query: str) -> str:
#     """The public web, ONLY for CURRENT/latest info. For stable knowledge use retrieve."""
#     return graph_mod.web_search(query)
# class _CalcArgs(BaseModel):
#     expr: str = Field(description="A simple arithmetic expression, for example '2 + 2 * 3'.")
# @tool("calculator", args_schema=_CalcArgs)
# def calculator(expr: str) -> str:
#     """Evaluate a simple arithmetic expression. Use for math, not medical facts."""
#     return utilities.calculator(expr)
# None
```

## Cell 16 - Code: Beat 4 - agent_tools() list + re-point default_tools (bare # None)

```python
# Collect the tightened set, and re-point default_tools() in agent/medassist.py to return it.
# def agent_tools() -> list:
#     """The tightened, structured tool set: same capabilities, clearer contract."""
#     return [retrieve, remote_retrieve, retrieve_local, web_search, calculator, now, bmi]
#
# # in medassist/agent/medassist.py, default_tools() now returns the tightened set:
# def default_tools() -> list:
#     from medassist.tools import agent_tools
#     return agent_tools.agent_tools()    # build_medassist() now registers the tightened tools
# None
```

## Cell 17 - Markdown: Beat 4 - confirm selection is now unambiguous

```markdown
Confirm the fix without any live call: inspect the descriptions `default_tools()` would now register
and show each is distinct (a positive trigger plus a sibling-naming boundary), and that each search
tool's argument carries its `args_schema` description. This is exactly what the unit test for this
video checks: three questions select the correct tool, and a previously-misrouted corpus question now
routes to `retrieve`, not `web_search`.

<!-- on camera: print name + description for each tool in default_tools(); contrast the new distinct
descriptions with the identical "Search for information" we started with; show retrieve.args carries the
query description. Note the test asserts the right tool is chosen for three probes. -->
```

## Cell 18 - Code: Beat 4 - inspect the tightened set (bare # None)

```python
# Inspect the registered descriptions and the argument schema (no live model call).
# 1. from medassist.agent.medassist import default_tools
# 2. for t in default_tools():
#        print(t.name, "->", repr(t.description)[:90])
# 3. descs = {t.name: t.description for t in default_tools()}
#    assert "do NOT use the web" in descs["retrieve"]          # positive trigger + negative boundary
#    assert "CURRENT" in descs["web_search"] or "latest" in descs["web_search"]
# 4. retrieve_tool = next(t for t in default_tools() if t.name == "retrieve")
#    print("query arg described?", "query" in retrieve_tool.args)   # args_schema reached the contract
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: same tools, a sharper contract

You fixed tool selection without adding, removing, or routing tools. In a LangGraph react agent the
tool's NAME + DESCRIPTION + argument schema IS the selection interface; the model never sees your code.
When tools overlap, you sharpen the descriptions. A disambiguating description has a positive trigger
("use this FIRST for X") and a negative boundary that names the sibling ("do NOT use it for Y; for Y use
tool Z"), and argument descriptions go on an explicit `args_schema` because `create_react_agent` can
drop descriptions that live only in the docstring. `medassist/tools/agent_tools.py` holds the tightened
set; `default_tools()` now returns it, so `build_medassist()` selects reliably.

Production take-homes:
- Treat the description as a CONTRACT and write it for the MODEL, not for a human reader. Spell out the
  trigger condition and, just as importantly, when NOT to use the tool. Negative boundaries that name
  the sibling tool cut false positives sharply; explicit "use this when X; use <other tool> when Y"
  disambiguation is the single most reliable description pattern.
- Put argument descriptions on an explicit `args_schema` Pydantic model with `Field(description=...)`.
  create_react_agent can drop docstring-only ARGUMENT descriptions (langchain-ai issue #31070); the
  args_schema is the robust, machine-parsed path that reaches the model.
- Use clear, consistent snake_case names. The name and the description are the entire interface the
  model reasons over; a vague name forces the description to do all the work.
- Regression-test selection with a small, fixed probe set of (question -> expected tool) and a
  DETERMINISTIC tool-correctness check (no LLM judge needed - you assert the chosen tool name). Because
  model output is nondeterministic, a one-off "it worked once" is not evidence; a probe set is.
- Watch the per-turn token cost: every tool's schema sits in the prompt on EVERY turn, so keep
  descriptions tight and the catalogue small. Keeping the tools array STABLE across a conversation also
  preserves the provider's prompt cache (cached prefixes are billed at a fraction of the input rate).
- Tool selection degrades sharply as the catalogue grows past a few dozen overlapping tools; fewer,
  well-named, non-overlapping tools beat a large pile of look-alikes.

Next video: the descriptions tell the model what each tool IS, but MedAssist's overall instructions
(persona, scope, when to use each tool, refusal rules) are still scattered fragments. We merge them
into ONE structured system prompt that sets the policy the agent runs under, complementing the tool
descriptions we sharpened here.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (fix tool selection by rewriting tool descriptions)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 3 after/app recorded (byte-for-byte); app_artifact_in == Video 3 app_artifact_out
- [ ] Colab setup: install (langgraph 1.2.6 + langchain-core 1.4.8 + pydantic + litellm) + imports + getpass, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (selection-by-description, descriptions-before-after), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (two overlapping stand-in tools, tighten descriptions + args_schema, inspect schema), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds tools/agent_tools.py structured tools + re-points default_tools() in agent/medassist.py
- [ ] Beat 4 references the prior app artifact by exact name (default_tools, remote_retrieve, graph.retrieve/retrieve_local/web_search, utilities.*)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] No new libraries (DoD: Module 4 is wiring); stack is LangGraph + langchain-core + pydantic + LiteLLM + the Module 2/3 tools
- [ ] args_schema-vs-docstring nuance taught (create_react_agent can drop docstring-only arg descriptions; issue #31070)
- [ ] Library versions pinned to web-verified current stable (langgraph 1.2.6, langchain-core 1.4.8, pydantic 2.x, litellm 1.84+)
- [ ] Recording timing reasonable for one video (~34 min)
- [ ] Bridges to Video 5 (one coherent system prompt) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent -
   create_react_agent builds an agent that calls tools from the list it is passed; the model reads each
   tool's name and description to choose. Confirms the selection mechanic and the "the model reads name
   + description" framing for the diagram. (Verified via kryla wsk; the reference also notes
   create_react_agent is now deprecated in favor of create_agent - we keep create_react_agent to match
   the built Module 3 build_agent and add no new library.)
2. https://github.com/langchain-ai/langchain/issues/31070 - the default react agent from
   create_react_agent LOSES tool ARGUMENT descriptions when they live only in the docstring; declaring
   an explicit args_schema Pydantic model with Field(description=...) is the fix. Justifies the
   args_schema-vs-docstring nuance and the take-home, exactly as the built agent_tools.py does.
3. https://pypistats.org/packages/langchain-core - current stable (June 2026) is langchain-core 1.4.8;
   requires pydantic 2. https://pypistats.org/packages/langgraph - langgraph 1.2.6 (requires
   langchain-core, langgraph-prebuilt, pydantic). Pins the install cell; no new library is needed for
   this wiring video.
4. https://www.anthropic.com/engineering/writing-tools-for-agents - write tool descriptions for the
   AGENT, not for other engineers; pick names that reflect natural task subdivisions and keep the tool
   set small so the model can disambiguate. Supports the "description is a contract, write it for the
   model" and naming take-homes.
5. https://arxiv.org/abs/2410.13616 - "Learning to Rewrite Tool Descriptions for Reliable LLM-Agent
   Tool Use": agent performance depends on the quality of the tool interfaces it consumes; rewriting
   tool descriptions to explicitly state when to use a tool versus another, and when NOT to use it,
   improves selection reliability measurably. Justifies the positive-trigger + negative-boundary
   pattern, the "previously-misrouted case now routes right" test design, and the no-new-router approach.
6. https://machinelearningmastery.com/ai-agent-tool-design-what-works-and-what-doesnt/ - tool
   descriptions are model-facing documentation that must do two things: explain when to use the tool
   and explain when NOT to use it. Reinforces the disambiguating-description pattern and the felt-pain
   framing.
7. https://www.confident-ai.com/blog/llm-agent-evaluation-metrics-in-2026 - tool-selection quality is
   tracked with a deterministic Tool Correctness check that compares the tools actually called against
   the tools expected (asserts the chosen tool name; no LLM judge). Supports the regression-probe
   take-home and the v4.2 test design.
8. https://deepeval.com/docs/metrics-tool-correctness - the Tool Correctness metric assesses an agent's
   tool-calling by comparing whether every expected tool was actually used, matching on tool name (and
   optionally parameters). Confirms the deterministic, name-based tool-correctness check the unit test
   uses.
9. https://crosscheck.cloud/blog/llm-prompt-caching - every tool schema sits in the prompt on each turn;
   keeping the prompt prefix (including the tools array) stable lets the provider serve cached input
   tokens at roughly a tenth of the standard rate. Supports the per-turn token-cost and stable-array
   prompt-caching take-homes.
