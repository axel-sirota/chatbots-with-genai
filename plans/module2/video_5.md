# Module 2 Video 5: The Hand Loop Gets Clunky, Enter LangGraph - Build Plan

sub_folders: [app, notebooks, slides]
slug: langgraph-react-agent

## Context

At the start of this video MedAssist is a hand-rolled agent loop that routes between two tools. Video
2 built the bare loop (`run_loop`, the model calling itself until a stop or a `max_steps` cap). Video
3 gave it one tool (`web_search` via `tool_spec` + `_run_tool` dispatch). Video 4 added a second tool
(`file_search`) so the model routes between web, file, or a direct answer. The loop works, but the
plumbing is all ours: we build the tool specs by hand, parse the model's `tool_calls`, dispatch each
by name, append results as messages, and re-loop, all inside `run_loop`. Every new capability (memory,
retries, streaming) means more hand-written wiring in that one function.

This video re-expresses the EXACT same two-tool agent as a LangGraph react agent. The key insight the
learner leaves with: an agent is a standard, well-understood graph (model node, tool node, loop edge),
and a mature library already implements it. We do not invent anything new; we hand LangGraph the same
two tools and the same system prompt and get the same reason-act-observe behavior with far less
plumbing. The hand loop stays in the codebase as the teaching reference (it is how the mechanic
works); the LangGraph agent becomes the spine the app uses from here on.

**Coordination with Video 4**: `before/app/` of this video is byte-for-byte equal to video 4's
`after/app/`. That state is: `medassist/agent/loop.py` with `run_loop`, `TOOLS = {web_search,
file_search}`, `_tool_specs()`, `_run_tool(name, arguments)`; `medassist/tools/schemas.py`
`tool_spec`; `medassist/llm/client.py` `chat`/`chat_with_tools`; the Module 1 `web_search`,
`file_search`, and `SYSTEM_PROMPT`. `app_artifact_in` of this video equals `app_artifact_out` of
video 4.

**Coordination with Video 6**: this video hands forward `medassist/agent/graph.py` with `build_agent`
and `run_agent`. Video 6 (litellm-provider-swap) changes the model CALL layer underneath the graph
(routing `chat` through `litellm.completion` and making the model a config string), but the graph
itself is unchanged: the model-string the graph already uses simply becomes provider-swappable.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini`. LangGraph selects the model with an init-chat-model string
  (`openai:gpt-4o-mini`); the app derives that string from `config.get_settings()`.
- **Library choices**: `langgraph` (validated 1.2.6, Jun 2026) `create_react_agent` from
  `langgraph.prebuilt`; `langchain` + `langchain-openai` (validated 1.3.x) provide the model
  integration that resolves the `openai:` model string. NOTE (currency): in LangGraph v1
  `create_react_agent` is deprecated toward `langchain.agents.create_agent` (same idea,
  `system_prompt=` instead of `prompt=`); it still works and is the clearest name for teaching the
  react-agent concept, so we use it and note the forward path in a comment.
- **Dataset / source choices**: the tools are the unchanged Module 1 `web_search` and `file_search`
  (the latter over `assets/medical_textbooks/`, HF mirror `MedRAG/textbooks`). The notebook mocks the
  model and the tools so it teaches the graph shape without live keys or the corpus.
- **App artifact**: carried IN = `run_loop` + `TOOLS={web_search, file_search}` + `_run_tool` +
  `tool_spec` + `chat_with_tools` + `SYSTEM_PROMPT` (the two-tool hand loop). Produced OUT =
  `agent/graph.py` `build_agent(tools, prompt)` + `run_agent(user_message)` (a LangGraph react agent
  over `[web_search, file_search]` using `SYSTEM_PROMPT`), with `loop.py` retained as the teaching
  reference.
- **Diagram index**:
  - Concept A (the agent is a graph; LangGraph implements it):
    - Diagram slug: `react-agent-graph.mmd`
    - Diagram path: `plans/module2/video_5/diagrams/react-agent-graph.mmd`
    - Description: A state graph. START -> agent node (the model call with the tool menu). A
      conditional edge: if the model emitted tool_calls, go to the tool node; else go to END. The
      tool node runs the chosen tool and edges BACK to the agent node (the observe-and-continue loop).
      A note marks that this is exactly the reason-act-observe shape the hand loop coded by hand, now
      provided by `create_react_agent`.
  - Concept B (same tools, same prompt, less plumbing):
    - Diagram slug: `handloop-to-graph.mmd`
    - Diagram path: `plans/module2/video_5/diagrams/handloop-to-graph.mmd`
    - Description: A side-by-side. LEFT: the hand loop boxes we wrote (build specs, call model, parse
      tool_calls, dispatch by name, append result, re-loop, max_steps cap). RIGHT: one call,
      `create_react_agent(model, tools=[web_search, file_search], prompt=SYSTEM_PROMPT)`, returning a
      compiled graph invoked with `.invoke({"messages": [...]})`. An arrow maps each hand-loop box to
      the single graph call, stressing that the BEHAVIOR is identical and only the plumbing shrinks.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/agent/loop.py`: `run_loop`, `TOOLS = {web_search, file_search}`, `_tool_specs()`,
  `_run_tool(name, arguments)` (the two-tool hand loop).
- `medassist/tools/schemas.py` `tool_spec(fn)`.
- `medassist/llm/client.py` `chat(messages)` and `chat_with_tools(messages, tools)`.
- `medassist/memory/conversation.py` `SYSTEM_PROMPT` (the MedAssist persona) + the messages helpers.
- The Module 1 `tools/web_search.py` `web_search` and `tools/file_search.py` `file_search`.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/agent/graph.py` exposing:
  - `web_search(query) -> str` and `file_search(query) -> str`: thin tool wrappers over the Module 1
    functions (string-returning, so they read cleanly as LangGraph tools), each with a one-line
    docstring the agent routes on. These mirror the wrappers the hand loop used.
  - `DEFAULT_TOOLS = [web_search, file_search]` (Module 1 functions by exact name; video 8 will append
    the small utilities here).
  - `_model_string()`: derives the init-chat-model string from `config.get_settings().model_id`
    (accepts `gpt-4o-mini`, `openai/gpt-4o-mini`, or `openai:gpt-4o-mini`; normalizes to the `openai:`
    form LangGraph expects).
  - `build_agent(tools=DEFAULT_TOOLS, prompt=SYSTEM_PROMPT)`: returns
    `create_react_agent(_model_string(), tools=tools, prompt=prompt)` (the compiled graph). It uses
    the Module 1 `SYSTEM_PROMPT` by exact name (imported from `memory.conversation`).
  - `run_agent(user_message, tools=None) -> str`: builds the agent, calls
    `.invoke({"messages": [{"role": "user", "content": user_message}]})`, returns the final message
    content. This gives the graph the SAME simple answer contract `run_loop` had.
- `loop.py` is NOT removed: it remains as the teaching reference (how the mechanic works by hand).
  `app.py` is not pointed at the graph yet (that is video 12); this video introduces the graph as the
  new agent spine and proves it reproduces the hand loop's behavior.
- `after/app/` remains a FULL runnable copy of the whole package, not a patch.

These map to the DoD V-rows for video 5:
- V5.1: `agent/graph.py` exposes `build_agent(tools, prompt)` using `create_react_agent` from
  `langgraph.prebuilt`, with `web_search` and `file_search` as tools.
- V5.2: `build_agent` uses the `SYSTEM_PROMPT` from Module 1 `memory.conversation` by exact name.
- V5.3: the graph runs a tool-using turn end to end and returns a final string; same answer contract
  as the loop (`run_agent`).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - The agent is a graph, and a library already implements it:
- Slide 1: "Our loop works, but we wrote all of it" - the hook. Every tool, every parse, every
  dispatch, every re-loop is hand-written in one function, and it only grows.
- Slide 2: The problem felt - to add memory or retries next, we would thread more code through
  `run_loop`. The mechanic is sound but the plumbing does not scale.
- Slide 3: The concept + diagram - an agent is a standard state graph: a model node, a tool node, and
  a loop edge. Presents `react-agent-graph.mmd`. LangGraph's `create_react_agent` gives us that graph.
- Slide 4: Bridge into the build - we hand LangGraph our two tools and our system prompt and get the
  same agent back as a compiled graph.

Group 2 - Same tools, same prompt, far less plumbing:
- Slide 5: "What actually changes" - the hook. The behavior is identical; only the amount of code we
  maintain changes.
- Slide 6: The problem felt - show the hand-loop boxes we no longer have to own.
- Slide 7: The concept + diagram - one `create_react_agent(model, tools, prompt)` call replaces the
  whole hand loop. Presents `handloop-to-graph.mmd` (each hand-loop box maps to the single call).
- Slide 8: Bridge into the build - we write `agent/graph.py` `build_agent`/`run_agent`, keep `loop.py`
  as the reference, and confirm the graph answers a tool-using turn just like the loop did.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_5/before/notebooks/langgraph-react-agent.ipynb`
- **After notebook (solved)**:    `module_2/video_5/after/notebooks/langgraph-react-agent.ipynb`
- **Before app (full copy)**:     `module_2/video_5/before/app/`  (== video 4 after/app)
- **After app (full copy)**:      `module_2/video_5/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install langgraph/langchain, imports, mocked tools + model) | 4 min | Code (runnable) |
| Section 1: Concept A - The agent is a graph LangGraph implements (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - Same tools/prompt, less plumbing (problem + diagram + 2 live-fill cells) | 11 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app graph.py) + wrap-up | 5 min | Live app code + bridge |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `langgraph-react-agent.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the
before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after
copy fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None`
cell is preceded by a short markdown lead-in and an HTML-comment narration cue. To teach the graph
shape without live keys, the notebook uses two tiny stand-in tools and a fake model so the focus stays
on the graph structure and the equivalence to the hand loop.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - The Hand Loop Gets Clunky, Enter LangGraph

Our hand-rolled loop routes between two tools, but we wrote every line of the plumbing: building the
tool specs, parsing tool_calls, dispatching by name, feeding results back, capping the iterations. In
this notebook we re-express the SAME agent as a LangGraph react agent: a model node, a tool node, and
a loop edge that a mature library already implements.

What we cover:
1. An agent is a standard state graph, and `create_react_agent` gives it to us with the same two
   tools and the same system prompt.
2. The behavior is identical to our hand loop; only the plumbing shrinks. We keep loop.py as the
   teaching reference and make the graph the app's agent.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install LangGraph and its model integration, import them, and set up two tiny stand-in tools plus
a fake model so we can study the graph shape without live API keys. In the real app the tools are the
Module 1 web_search and file_search and the model is gpt-4o-mini selected by a model string.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q langgraph langchain langchain-openai
```

## Cell 3 - Code: Imports + model string + getpass (RUNNABLE in before and after)

```python
import os
from getpass import getpass

# LangGraph selects the model with an init-chat-model string. The app derives this from config;
# default is openai:gpt-4o-mini.
MODEL = "openai:gpt-4o-mini"

# The graph demos below use a fake model, so a live key is optional here.
if not os.environ.get("OPENAI_API_KEY"):
    try:
        os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden, optional): ")
    except Exception:
        pass
```

## Cell 4 - Code: Stand-in tools (RUNNABLE in before and after)

```python
# Two tiny stand-in tools so we can study the graph without live keys or the corpus. In MedAssist
# these are the real Module 1 web_search and file_search functions.
def web_search(query: str) -> str:
    """Search the public web for current information."""
    return f"web result about {query}"

def file_search(query: str) -> str:
    """Search MedAssist's local medical-textbook library for relevant passages."""
    return f"textbook passage about {query}"

# The MedAssist persona (the same SYSTEM_PROMPT the app uses, abbreviated for the demo).
SYSTEM_PROMPT = "You are MedAssist, an informational medical assistant. You are not a doctor."
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (we wrote the whole loop)

```markdown
## Section 1 - An agent is a graph, and LangGraph implements it

Our hand loop works, but look at everything we own: building tool specs, calling the model, reading
tool_calls, dispatching by name, appending results, re-looping, and a max_steps cap. Adding memory or
retries next means threading more code through that one function. The mechanic is right; the plumbing
does not scale.

<!-- on camera: scroll the hand-loop run_loop and count the responsibilities we hand-wrote. That is the pain. -->
```

## Cell 6 - Code: Concept A Beat 1 - the hand-loop responsibilities (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (not a teaching `# None`). It
lists, in plain text, the steps the hand loop manages by hand.

```python
hand_loop_steps = [
    "build tool specs from the functions",
    "call the model with the messages + specs",
    "parse the model's tool_calls",
    "dispatch each call by name",
    "append the tool result as a message",
    "loop back to the model",
    "stop at max_steps",
]
for i, s in enumerate(hand_loop_steps, 1):
    print(f"{i}. {s}")
print("\nEvery one of these is code we wrote and must maintain.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (the react-agent graph)

```markdown
An agent is a standard state graph: a model node that may request a tool, a tool node that runs it,
and an edge that loops the tool result back to the model until the model answers. That is exactly the
reason-act-observe shape our loop coded by hand. LangGraph's create_react_agent builds this graph for
us.

<!-- DIAGRAM: see react-agent-graph.mmd. Walk START -> agent -> (tool? -> tool node -> back to agent : -> END). -->

[View diagram](video_5/diagrams/react-agent-graph.mmd)
```

- Diagram slug: `react-agent-graph.mmd`
- Diagram path: `plans/module2/video_5/diagrams/react-agent-graph.mmd`
- Description: A state graph. START -> agent node (model call with the tool menu). A conditional edge:
  tool_calls present -> tool node; else -> END. The tool node runs the chosen tool and edges BACK to
  the agent node. A note marks this is the reason-act-observe shape the hand loop coded by hand, now
  provided by create_react_agent.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us build the react agent in isolation with a fake model, so we see the graph shape with no app and
no live key. We hand create_react_agent a model, our two tool functions, and the system prompt, and
get back a compiled graph we invoke with a messages list.

<!-- on camera: fill this live. The whole agent is one create_react_agent call; invoke it with {"messages": [...]}. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
from langgraph.prebuilt import create_react_agent

# A fake chat model so the graph runs deterministically with no live key: it answers directly.
class FakeModel:
    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content="A normal resting heart rate is 60-100 bpm.")
    def bind_tools(self, tools):
        return self

agent = create_react_agent(FakeModel(), tools=[web_search, file_search], prompt=SYSTEM_PROMPT)
result = agent.invoke({"messages": [{"role": "user", "content": "normal heart rate?"}]})
print(result["messages"][-1].content)
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (build_agent in graph.py)

```markdown
Now the real thing in MedAssist. We add medassist/agent/graph.py with build_agent: it calls
create_react_agent with the model string from config, our two Module 1 tools, and the SYSTEM_PROMPT
by exact name. run_agent gives the graph the same simple answer contract run_loop had.

<!-- on camera: this is the after/app graph.py. Point out SYSTEM_PROMPT is imported by exact name and the tools are the Module 1 functions. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app graph.py core):

```python
from langgraph.prebuilt import create_react_agent
from medassist.config import get_settings
from medassist.memory.conversation import SYSTEM_PROMPT
from medassist.tools import file_search as file_search_mod
from medassist.tools import web_search as web_search_mod

def web_search(query: str) -> str:
    """Search the public web for current information."""
    results = web_search_mod.web_search(query)
    return "\n".join(f"{r['title']}: {r['snippet']}" for r in results[:5])

def file_search(query: str) -> str:
    """Search MedAssist's local medical-textbook library for relevant passages."""
    results = file_search_mod.file_search(query)
    return "\n".join(f"[{r['source']}] {r['text'][:300]}" for r in results)

DEFAULT_TOOLS = [web_search, file_search]

def _model_string() -> str:
    model_id = get_settings().model_id
    if ":" in model_id or "/" in model_id:
        return model_id.replace("/", ":", 1)
    return f"openai:{model_id}"

def build_agent(tools=None, prompt: str = SYSTEM_PROMPT):
    return create_react_agent(
        _model_string(),
        tools=tools if tools is not None else DEFAULT_TOOLS,
        prompt=prompt,
    )
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (is the behavior really the same?)

```markdown
## Section 2 - Same tools, same prompt, far less plumbing

Switching to a library is only worth it if the behavior is the same. The hand loop chose a tool, ran
it, observed the result, and looped until it answered. We need to confirm the graph does exactly that,
and see precisely which of our hand-written boxes it replaces.

<!-- on camera: line up the hand-loop responsibilities against the single create_react_agent call. -->
```

## Cell 13 - Code: Concept B Beat 1 - what the graph replaces (RUNNABLE, not # None)

```python
replaced_by_graph = {
    "build tool specs": "create_react_agent does it from the functions",
    "call model + parse tool_calls": "the agent node",
    "dispatch by name": "the tool node",
    "append result + re-loop": "the loop edge",
    "max_steps cap": "the graph's recursion_limit",
}
for ours, theirs in replaced_by_graph.items():
    print(f"- our '{ours}'  ->  {theirs}")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (hand loop to one call)

```markdown
Here is the whole trade laid out: every box we wrote on the left maps to a single create_react_agent
call on the right. The reason-act-observe behavior is identical; the code we maintain shrinks to one
line plus our tools and prompt.

<!-- DIAGRAM: see handloop-to-graph.mmd. Map each hand-loop box to the single graph call. -->

[View diagram](video_5/diagrams/handloop-to-graph.mmd)
```

- Diagram slug: `handloop-to-graph.mmd`
- Diagram path: `plans/module2/video_5/diagrams/handloop-to-graph.mmd`
- Description: A side-by-side. LEFT: the hand-loop boxes (build specs, call model, parse tool_calls,
  dispatch, append result, re-loop, max_steps). RIGHT: one create_react_agent(model, tools, prompt)
  call returning a compiled graph invoked with .invoke. Arrows map each left box to the single call;
  a note stresses identical behavior, less plumbing.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us prove the equivalence: give the graph the same answer contract the hand loop had. We wrap the
agent in a run_agent helper that takes a user message and returns the final answer string, exactly
like run_loop returned a string.

<!-- on camera: fill this live. run_agent builds the agent, invokes it with the message, returns the last message content. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def run_agent(user_message, agent):
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content

# Same contract as run_loop: a string in, a string out.
print(run_agent("what is a normal heart rate?", agent))
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (run_agent in graph.py)

```markdown
The real run_agent in graph.py is the same shape. It builds the agent and returns the final message
content, so the rest of MedAssist can call the graph exactly like it called run_loop. loop.py stays
in the codebase as the teaching reference; the graph is now the agent the app will use.

<!-- on camera: this is the after/app graph.py run_agent. Stress the same string-in string-out contract as run_loop. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app graph.py run_agent):

```python
def run_agent(user_message: str, tools=None) -> str:
    """Build the agent, run one user message, and return the final answer string.

    Gives the graph the same simple answer contract the hand loop had (run_loop).
    """
    agent = build_agent(tools=tools)
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content
```

## Cell 19 - Code: See the graph answer a turn (RUNNABLE, not # None)

A small runnable proof using the fake model: build the agent and run a turn through run_agent, showing
the same string-in string-out contract as the hand loop.

```python
agent = create_react_agent(FakeModel(), tools=[web_search, file_search], prompt=SYSTEM_PROMPT)

def run_agent_demo(user_message):
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content

print("Graph answer ->", run_agent_demo("what is a normal heart rate?"))
```

## Cell 20 - Markdown: Wrap-up and bridge to Video 6

```markdown
## Wrap-up

MedAssist is now a LangGraph react agent. We added medassist/agent/graph.py with build_agent (the same
two Module 1 tools, the same SYSTEM_PROMPT by exact name, the model selected by a config string) and
run_agent (the same string-in string-out contract as run_loop). The reason-act-observe behavior is
identical to the hand loop; the plumbing collapsed into one create_react_agent call. loop.py stays as
the teaching reference.

A few things worth keeping in mind:
- create_react_agent is the standard react agent: model node, tool node, loop edge, recursion limit.
  Knowing the hand loop first is what makes the graph legible.
- The tools are plain Python functions with clear docstrings. The graph routes on those docstrings
  exactly as the hand loop did on the tool descriptions.
- In LangGraph v1 create_react_agent is deprecated toward langchain.agents.create_agent; it still
  works and is the clearest teaching name, so we use it and note the forward path in the code.

Next video: the model is still pinned to OpenAI. We route every model call through LiteLLM so the
provider becomes a single config string, and swapping to Claude on Bedrock later is a one-line change.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (an agent is a graph; create_react_agent reproduces the hand loop with the same tools and prompt; same answer contract)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`build_agent`, `run_agent`, `DEFAULT_TOOLS`, `_model_string`, `SYSTEM_PROMPT`, `web_search`, `file_search`)
- [ ] Colab setup: install langgraph/langchain + imports + model string + getpass, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`react-agent-graph.mmd`, `handloop-to-graph.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and proof demos (cells 6, 13, 19) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (fake model, no MedAssist app); Beat 4 advances MedAssist (graph.py build_agent/run_agent)
- [ ] Beat 4 references the prior app artifact by exact name (SYSTEM_PROMPT from memory.conversation; web_search/file_search from Module 1)
- [ ] app_artifact_in / app_artifact_out stated (in = two-tool hand loop; out = graph.py build_agent + run_agent, loop.py retained)
- [ ] Slides outline present (two groups: the agent is a graph; same tools/prompt less plumbing)
- [ ] tools reuse the Module 1 functions; the notebook mocks model + tools so it needs no live keys
- [ ] All library versions pinned to web-verified current stable (langgraph 1.2.6, langchain 1.3.x, langchain-openai 1.3.x)
- [ ] Recording timing reasonable for one video (~33 min, within 20-40)
- [ ] Bridges to next video in wrap-up (litellm-provider-swap)
- [ ] before/app == video 4 after/app, byte-for-byte (the two-tool hand loop)
- [ ] after/app is a FULL runnable copy with agent/graph.py added and loop.py retained as the reference

# RESEARCH VALIDATED (June 2026)

1. https://langchain-ai.github.io/langgraph/reference/prebuilt/ - create_react_agent(model, tools, prompt, ...) from langgraph.prebuilt builds a compiled react-agent graph (model node + tool node + loop edge); the model may be a chat-model instance or an init-chat-model string like "openai:gpt-4o-mini". Confirms build_agent's call shape.
2. https://www.gradio.app/main/guides/gradio-6-migration-guide - (cross-module) confirms the app still drives respond() unchanged; the graph is introduced behind the existing UI in video 12.
3. https://pypi.org/project/langgraph/ - langgraph current stable 1.2.6 (Jun 2026); create_react_agent is present in langgraph.prebuilt and emits a LangGraphDeprecatedSinceV10 notice pointing to langchain.agents.create_agent. Basis for the currency note and keeping create_react_agent for teaching.
4. https://pypi.org/project/langchain-openai/ - langchain-openai 1.3.x provides the ChatOpenAI integration that resolves the "openai:gpt-4o-mini" init-chat-model string; required alongside langchain for create_react_agent's string-model path.
5. https://langchain-ai.github.io/langgraph/how-tos/create-react-agent/ - the compiled agent is invoked with .invoke({"messages": [{"role": "user", "content": ...}]}) and the final answer is the last message's content. Confirms run_agent's contract.
