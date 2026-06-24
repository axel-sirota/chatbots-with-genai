# Module 2 Video 4: A Second Tool and Letting the Agent Choose - Build Plan

sub_folders: [app, notebooks, slides]

## Context

At the start of this video MedAssist is a hand-rolled agent loop with exactly ONE tool. Video 2
built the bare loop (`run_loop`, the model calling itself until a stop or a `max_steps` cap). Video 3
gave that loop HANDS: it exposed the Module 1 `web_search` function to the model as a tool via
`tool_spec`, detected the model's tool call, ran the real function, fed the result back, and looped.
So today the loop can reach the live web, but it is still half-blind: it cannot read MedAssist's own
medical library, and because there is only one tool there is no real CHOICE to make. The model either
calls `web_search` or it answers from its own knowledge.

The key insight the learner leaves with: once an agent has more than one tool, the agent has to PICK
the right one, and it makes that pick entirely from each tool's NAME and DESCRIPTION. There is no
hidden routing logic. You hand the model a menu (the tool schemas), it reads the descriptions, and it
decides which tool fits the question (or that no tool is needed). Adding a tool is therefore two
moves: register the function so it is on the menu, and make sure the loop can dispatch whichever name
the model returns. Good, non-overlapping descriptions are what make the routing reliable.

**Coordination with Video 3**: `before/app/` of this video is byte-for-byte equal to video 3's
`after/app/`. That state is: `medassist/agent/loop.py` with `run_loop`, a `TOOLS` dict holding ONLY
`web_search`, the `_tool_specs()` helper, the `_run_tool(name, arguments)` dispatcher, and
`medassist/tools/schemas.py` `tool_spec`. The model call layer is `llm.client.chat_with_tools`. This
video extends the SAME `run_loop`, the SAME `TOOLS` dict, and the SAME `_run_tool` dispatcher; it does
not rebuild the loop. `app_artifact_in` of this video equals `app_artifact_out` of video 3.

**Coordination with Video 5**: this video hands forward a hand loop that routes between two tools
(`run_loop` over `TOOLS = {web_search, file_search}`). Video 5 (langgraph-react-agent) feels the hand
loop get clunky and re-expresses the EXACT same two-tool agent as a LangGraph react agent
(`agent/graph.py`), passing `[web_search, file_search]` as the tool list. So the two-tool routing we
build here is precisely what video 5 reproduces with less plumbing.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini`, routed through LiteLLM (Module 2 uses LiteLLM as the call layer; the
  model string comes from `config.get_settings()`, default `openai/gpt-4o-mini`).
- **Library choices**: `litellm` (validated 1.89.3, Jun 2026) for the model call. No new library this
  video: routing is pure Python over the same `chat_with_tools` and `tool_spec` from video 3. The
  notebook also installs `openai` and `httpx` for the isolated demo and to keep the loop importable.
- **Dataset / source choices**: the Module 1 `file_search` reads the MedQA corpus from repo-root
  `assets/medical_textbooks/` (HF mirror `MedRAG/textbooks`); it is reused unchanged, not reloaded
  here. The notebook mocks both tools so it does not need live keys or the corpus to teach routing.
- **App artifact**: carried IN = `run_loop` + `TOOLS={web_search}` + `_run_tool` + `tool_spec` (the
  one-tool hand loop from video 3); produced OUT = `run_loop` + `TOOLS={web_search, file_search}` +
  `_run_tool` (the same loop now routing between two tools, unknown tool handled cleanly).
- **Diagram index**:
  - Concept A (registering a second tool, the model chooses):
    - Diagram slug: `tool-routing-decision.mmd`
    - Diagram path: `plans/module2/video_4/diagrams/tool-routing-decision.mmd`
    - Description: A decision flowchart. A user question enters the agent; the model reads the tool
      MENU (two schemas: web_search "search the public web for current information", file_search
      "search MedAssist's local medical-textbook library"). A branch node shows three outcomes: call
      web_search (current/public question), call file_search (textbook/medical-library question), or
      answer directly (no tool needed). Each tool branch runs the real function, feeds the result
      back, and loops to the model; the direct branch returns the answer. A note marks that the model
      picks the branch ONLY from the tool names and descriptions.
  - Concept B (dispatch by name and clean unknown-tool handling):
    - Diagram slug: `dispatch-by-name.mmd`
    - Diagram path: `plans/module2/video_4/diagrams/dispatch-by-name.mmd`
    - Description: A flowchart of `_run_tool(name, arguments)`. The model returns a tool_call with a
      name and a JSON arguments string. Lookup node: `TOOLS.get(name)`. If found, parse arguments
      (try-except on `json.loads`), call the function, return its result as a string. If NOT found,
      return a clean error string ("unknown tool 'name'") rather than crashing. A note: the loop
      keeps running either way, so a hallucinated tool name does not kill the run.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/agent/loop.py` with:
  - `run_loop(user_message, max_steps=DEFAULT_MAX_STEPS) -> str`: calls `client.chat_with_tools` each
    step with the current tool specs; if the model returns no tool_calls it returns the answer; if it
    returns tool_calls it records the request, runs each tool via `_run_tool`, appends the result as a
    message, and loops; a hard `max_steps` cap guarantees termination.
  - `TOOLS = {"web_search": web_search}`: the registry, holding ONLY `web_search` (the Module 1
    function wrapped by exact name).
  - `_tool_specs()`: builds `[tool_spec(fn) for fn in TOOLS.values()]`.
  - `_run_tool(name, arguments)`: looks the name up in `TOOLS`, parses the JSON arguments, runs the
    function, returns a string. (In video 3 this already has the unknown-name guard pattern, but with
    one tool it is never exercised.)
- `medassist/tools/schemas.py` `tool_spec(fn)`: turns a plain function into the model tool schema.
- `medassist/llm/client.py` `chat_with_tools(messages, tools) -> {"content", "tool_calls"}`.

What `after/app/` must add this video (the delta over `before/app/`):
- In `medassist/agent/loop.py`, add a `file_search` wrapper that calls the Module 1
  `tools.file_search.file_search` by exact name (mirroring the existing `web_search` wrapper), with a
  one-line docstring that clearly says it searches MedAssist's LOCAL medical-textbook library (this
  docstring is what the model routes on).
- Register it: `TOOLS = {"web_search": web_search, "file_search": file_search}`. The `_tool_specs()`
  helper now emits two schemas with no other change.
- Confirm `_run_tool(name, arguments)` dispatches whichever name the model returns and returns a clean
  error string for an unknown name (`"Error: unknown tool 'name'."`) instead of crashing. This guard
  already exists in shape from video 3; this video is where it actually matters and gets tested.
- `run_loop` is unchanged in body: it already iterates over `msg["tool_calls"]` and calls `_run_tool`
  per call, so it routes between two tools for free once `TOOLS` has two entries.
- Everything else (the `web_search` wrapper, `_tool_specs`, `chat_with_tools`, `tool_spec`, the
  `max_steps` cap) stays as in `before/app/`. `after/app/` remains a FULL runnable copy of the whole
  package, not a patch.

This delta exactly realizes Beat 4 of both concepts: Concept A adds `file_search` to `TOOLS` (so the
model can choose); Concept B is the `_run_tool` dispatch that handles the chosen name and an unknown
name cleanly. Both reference the prior `run_loop`, `TOOLS`, `_run_tool`, and `tool_spec` by exact name.

These map to the DoD V-rows for video 4:
- V4.1: `loop.py` registers BOTH `web_search` and `file_search` by exact Module 1 names.
- V4.2: the loop dispatches whichever tool the model selects; an unknown tool name is handled cleanly.
- V4.3: two questions route to two different tools; a third is answered with no tool call.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - A second tool, and now the agent must choose:
- Slide 1: "One tool is no choice" - the hook. Our agent can search the web, but it still cannot read
  MedAssist's own medical library, and with one tool there is nothing to decide.
- Slide 2: The problem felt - ask a textbook question ("how does insulin lower blood glucose") and the
  web-only agent either guesses from memory or runs a web search when the answer is sitting in our own
  corpus. We need a second tool AND a way to pick.
- Slide 3: The concept + diagram - register `file_search` next to `web_search`; the model reads BOTH
  descriptions and routes. Presents `tool-routing-decision.mmd` (question -> read the menu -> web /
  file / answer directly). The routing lives entirely in the tool names and descriptions.
- Slide 4: Bridge into the build - we add a `file_search` wrapper to the loop, drop it into the same
  `TOOLS` dict, and watch the agent choose differently per question.

Group 2 - Dispatch by name, and do not crash on a bad name:
- Slide 5: "What if the model names a tool that does not exist" - the hook. The model can hallucinate
  a tool name, and a naive dispatcher would crash the whole run.
- Slide 6: The problem felt - with two tools the dispatcher has to look the name up, and an unknown
  name (or bad JSON arguments) must not kill the loop mid-answer.
- Slide 7: The concept + diagram - `_run_tool` looks the name up in `TOOLS`, runs the function on
  parsed arguments, and returns a clean error string for an unknown name. Presents
  `dispatch-by-name.mmd` (lookup -> parse args -> run, or unknown -> error string, loop continues).
- Slide 8: Bridge into the build - we wire the dispatcher to route by name and prove an unknown tool
  yields a clean message instead of a crash.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_4/before/notebooks/multi-tool-routing.ipynb`
- **After notebook (solved)**:    `module_2/video_4/after/notebooks/multi-tool-routing.ipynb`
- **Before app (full copy)**:     `module_2/video_4/before/app/`  (== video 3 after/app)
- **After app (full copy)**:      `module_2/video_4/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, mocked tools + model) | 4 min | Code (runnable) |
| Section 1: Concept A - A second tool, the agent chooses (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - Dispatch by name, clean unknown-tool (problem + diagram + 2 live-fill cells) | 11 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta) + wrap-up | 5 min | Live app code + bridge |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `multi-tool-routing.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the
before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after
copy fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None`
cell is preceded by a short markdown lead-in and an HTML-comment narration cue. To teach routing
without live keys or the corpus, the notebook uses two tiny stand-in tools and a scripted model, so
the focus stays on the CHOICE the agent makes.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - A Second Tool and Letting the Agent Choose

Our agent already has one tool: it can search the web. But it still cannot read MedAssist's own
medical library, and with a single tool there is no real decision to make. In this notebook we add a
second tool and watch the agent ROUTE: pick the web tool, pick the file tool, or just answer.

What we cover:
1. Registering a second tool so the model has a real choice, and seeing that the choice comes
   entirely from the tool names and descriptions.
2. Dispatching whichever tool the model names, and handling an unknown tool name cleanly so a bad
   name never crashes the run.

By the end, the same hand loop from the last video routes between web_search and file_search, and
answers directly when no tool is needed.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install the libraries, import them, and set up two tiny stand-in tools plus a scripted model so we
can study the routing decision without live API keys or the medical corpus. In the real app these are
the Module 1 web_search and file_search functions and the LiteLLM model call.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q litellm openai httpx
```

## Cell 3 - Code: Imports + LiteLLM model string + getpass (RUNNABLE in before and after)

```python
import json
import os
from getpass import getpass

# The course routes every model call through LiteLLM from Module 2 on; the model is just a string.
MODEL = "openai/gpt-4o-mini"

# LiteLLM reads the provider key from the environment. We load it with getpass so it never shows in
# the notebook. The routing demos below use a scripted model, so a live key is optional here.
if not os.environ.get("OPENAI_API_KEY"):
    try:
        os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden, optional): ")
    except Exception:
        pass
```

## Cell 4 - Code: Stand-in tools + scripted model (RUNNABLE in before and after)

```python
# Two tiny stand-in tools so we can study routing without live keys or the corpus. In MedAssist these
# are the real Module 1 web_search and file_search functions.
def web_search(query: str):
    """Search the public web for current information and return top results."""
    return [{"title": "Web result", "snippet": f"current info about {query}"}]

def file_search(query: str):
    """Search MedAssist's local medical-textbook library for relevant passages."""
    return [{"source": "Textbook", "text": f"library passage about {query}"}]

# A scripted model: it returns a tool_calls list when we want a tool, or a plain answer when not.
# This stands in for client.chat_with_tools so the routing is deterministic on camera.
def scripted_model(script):
    steps = iter(script)
    def call(messages, tools):
        return next(steps)
    return call
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (one tool is no choice)

```markdown
## Section 1 - A second tool, and now the agent must choose

Right now the agent has only web_search. Ask it a question whose answer lives in our own medical
textbooks, like how insulin lowers blood glucose, and it has no way to reach that library: it either
guesses from memory or runs a web search for something we already own. Watch the menu it sees today:
a single tool. With one tool there is no decision to make.

<!-- on camera: show the one-item tool list and point out there is nothing to choose between. The pain is that the textbook answer is unreachable. -->
```

## Cell 6 - Code: Concept A Beat 1 - the one-tool menu (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (it is not a teaching `# None`).
It shows the current single-tool registry.

```python
TOOLS = {"web_search": web_search}
print("Tools the agent can choose from:", list(TOOLS.keys()))
print("There is only one, so the agent cannot reach the medical library yet.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (the routing decision)

```markdown
The fix is to give the model a real MENU and let it route. We register a second tool, file_search,
next to web_search. The model reads both descriptions and picks: a current or public question goes to
web_search, a medical-library question goes to file_search, and a question it can answer on its own
gets a direct reply. The routing logic is not code we write; it lives in the tool names and
descriptions the model reads.

<!-- DIAGRAM: see tool-routing-decision.mmd. Walk the three branches and stress that the model picks from the descriptions alone. -->

[View diagram](video_4/diagrams/tool-routing-decision.mmd)
```

- Diagram slug: `tool-routing-decision.mmd`
- Diagram path: `plans/module2/video_4/diagrams/tool-routing-decision.mmd`
- Description: A decision flowchart. A user question enters the agent; the model reads the tool MENU
  (two schemas: web_search "search the public web for current information", file_search "search
  MedAssist's local medical-textbook library"). A branch node shows three outcomes: call web_search
  (current/public question), call file_search (textbook/medical-library question), or answer directly
  (no tool needed). Each tool branch runs the real function, feeds the result back, and loops to the
  model; the direct branch returns the answer. A note marks that the model picks the branch ONLY from
  the tool names and descriptions.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us see the choice in isolation, with no app. We build a two-item tool registry and a scripted
model that asks for file_search, then watch the registry hand back the right function by name. The
point is that "the agent chooses" reduces to: the model returns a name, and we look that name up.

<!-- on camera: fill this live. Build the two-tool dict and resolve the model's chosen name to a function. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
registry = {"web_search": web_search, "file_search": file_search}
print("Menu:", list(registry.keys()))

# The model returns the NAME it chose; we resolve it to the real function.
chosen_name = "file_search"
chosen_fn = registry[chosen_name]
print("Model chose:", chosen_name)
print("Result:", chosen_fn(query="how insulin lowers blood glucose"))
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (uses TOOLS from loop.py)

```markdown
Now we do it for real in MedAssist. The loop from the last video already has a `TOOLS` dict with just
`web_search` and already iterates over the model's tool_calls. We add a `file_search` wrapper around
the Module 1 file_search function and drop it into the same `TOOLS` dict. That is the whole change:
once `TOOLS` has two entries, `_tool_specs()` sends both schemas and `run_loop` routes for free.

<!-- on camera: this is the after/app loop.py. We add the file_search wrapper and register it in the existing TOOLS dict; we do not touch run_loop's body. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app loop.py registry):

```python
from medassist.tools import file_search as file_search_mod
from medassist.tools import web_search as web_search_mod

def web_search(query: str) -> list:
    """Search the public web for current information and return top results."""
    return web_search_mod.web_search(query)

def file_search(query: str) -> list:
    """Search MedAssist's local medical-textbook library for relevant passages."""
    return file_search_mod.file_search(query)

# The model routes on these names and docstrings. Two entries now: web_search and file_search.
TOOLS = {
    "web_search": web_search,
    "file_search": file_search,
}
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (a name that does not exist)

```markdown
## Section 2 - Dispatch by name, and do not crash on a bad name

With two tools the loop now has to dispatch whichever name the model returns. But the model can
hallucinate a name, or return arguments that are not valid JSON. A naive dispatcher would raise a
KeyError or a JSON error and kill the whole run mid-answer. Watch a lookup with a bad name blow up.

<!-- on camera: run the naive lookup with a name not in the dict and let the KeyError land. That is the failure we are about to make safe. -->
```

## Cell 13 - Code: Concept B Beat 1 - the naive crash (RUNNABLE, not # None)

This is the felt-pain demo for dispatch, fully runnable in BOTH before and after (not a `# None`).
It shows the crash a naive dispatcher would cause.

```python
registry = {"web_search": web_search, "file_search": file_search}
try:
    fn = registry["does_not_exist"]   # the model hallucinated this name
    fn(query="anything")
except KeyError as err:
    print("Naive lookup crashed with:", repr(err))
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (dispatch by name)

```markdown
The safe dispatcher looks the name up instead of indexing, parses the arguments defensively, runs the
function, and returns a clean error string when the name is unknown. The loop keeps going either way,
so a hallucinated name turns into a short message the model can recover from rather than a crash.

<!-- DIAGRAM: see dispatch-by-name.mmd. Trace the found path and the unknown path; both keep the loop alive. -->

[View diagram](video_4/diagrams/dispatch-by-name.mmd)
```

- Diagram slug: `dispatch-by-name.mmd`
- Diagram path: `plans/module2/video_4/diagrams/dispatch-by-name.mmd`
- Description: A flowchart of `_run_tool(name, arguments)`. The model returns a tool_call with a name
  and a JSON arguments string. Lookup node: `TOOLS.get(name)`. If found, parse arguments (try-except
  on `json.loads`), call the function, return its result as a string. If NOT found, return a clean
  error string ("unknown tool 'name'") rather than crashing. A note: the loop keeps running either
  way, so a hallucinated tool name does not kill the run.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us write that safe dispatcher in isolation. It takes a name and a JSON arguments string, looks
the name up with `.get`, parses the arguments inside a try-except, runs the function, and returns a
plain error string when the name is not found. Try it with a real name and with a made-up one.

<!-- on camera: fill this live. The two return paths, found and unknown, are the whole lesson. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def run_tool(name, arguments, registry):
    fn = registry.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'."
    try:
        kwargs = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        kwargs = {}
    result = fn(**kwargs)
    return json.dumps(result) if not isinstance(result, str) else result

print(run_tool("file_search", '{"query": "insulin"}', registry))
print(run_tool("does_not_exist", "{}", registry))   # clean message, no crash
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (uses _run_tool from loop.py)

```markdown
Now the real `_run_tool` in MedAssist's loop. It is the same shape: `TOOLS.get(name)`, defensive
JSON parse, run the function, and a clean error string for an unknown name. `run_loop` already calls
`_run_tool` for every tool_call the model returns, so wiring this in means the two-tool agent routes
correctly AND survives a bad tool name. This is what makes the loop dispatch whichever tool the model
selects.

<!-- on camera: this is the after/app loop.py _run_tool. Point out it routes by name into the same TOOLS dict and never crashes the run. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app loop.py _run_tool):

```python
def _run_tool(name: str, arguments: str) -> str:
    """Execute a tool call by exact name and return a string result.

    An unknown tool is reported cleanly rather than crashing the loop (this matters now that the
    agent has more than one tool to choose from).
    """
    fn = TOOLS.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'."
    try:
        kwargs = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        kwargs = {}
    result = fn(**kwargs)
    return json.dumps(result) if not isinstance(result, str) else result
```

## Cell 19 - Code: See the agent route end to end (RUNNABLE, not # None)

A small runnable proof that ties it together: a scripted model picks a different tool for two
questions and answers a third directly. This mirrors `run_loop` over the two-tool `TOOLS` dict.

```python
TOOLS = {"web_search": web_search, "file_search": file_search}

def tiny_loop(script):
    model = scripted_model(script)
    for _ in range(4):
        msg = model(messages=[], tools=list(TOOLS))
        if not msg["tool_calls"]:
            return msg["content"]
        for call in msg["tool_calls"]:
            fn = TOOLS.get(call["name"])
            _ = fn(**json.loads(call["arguments"])) if fn else f"unknown tool {call['name']}"
    return "stopped at cap"

web_q = [
    {"content": "", "tool_calls": [{"name": "web_search", "arguments": '{"query": "latest flu guidance"}'}]},
    {"content": "Here is the latest guidance.", "tool_calls": []},
]
file_q = [
    {"content": "", "tool_calls": [{"name": "file_search", "arguments": '{"query": "insulin"}'}]},
    {"content": "From the textbooks: insulin lowers blood glucose.", "tool_calls": []},
]
direct_q = [{"content": "A normal resting heart rate is 60-100 bpm.", "tool_calls": []}]

print("Web question ->", tiny_loop(web_q))
print("File question ->", tiny_loop(file_q))
print("Direct question ->", tiny_loop(direct_q))
```

## Cell 20 - Markdown: Wrap-up and bridge to Video 5

```markdown
## Wrap-up

MedAssist now routes. We added a `file_search` wrapper to the loop, registered it in the same `TOOLS`
dict next to `web_search`, and confirmed `_run_tool` dispatches whichever name the model returns and
returns a clean error for an unknown one. The agent picks web_search for current questions,
file_search for medical-library questions, and answers directly when no tool is needed, all from the
tool names and descriptions.

A few things worth keeping in mind:
- Tool descriptions are the routing logic. If you cannot say in one sentence why the agent would pick
  one tool over the other, the model will not be able to either. Keep web_search and file_search
  descriptions clearly non-overlapping.
- Always return a clean string for an unknown tool name and wrap the JSON parse in a try-except. The
  model can hallucinate a name or malformed arguments; the loop must survive it.
- This hand-managed routing works, but every new tool adds more plumbing to parse, dispatch, and feed
  back by hand. That is the pain that motivates the next step.

Next video: the hand loop starts to feel clunky with all this manual tool plumbing, so we re-express
the exact same two-tool agent as a LangGraph react agent, where each function becomes a tool node and
the routing is handled by the graph.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (register a second tool; the model routes by name and description; dispatch handles an unknown tool cleanly)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`run_loop`, `TOOLS`, `_run_tool`, `_tool_specs`, `tool_spec`, new `file_search` wrapper)
- [ ] Colab setup: install + imports + LiteLLM model string + getpass, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`tool-routing-decision.mmd`, `dispatch-by-name.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and proof demos (cells 6, 13, 19) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (no MedAssist app); Beat 4 advances MedAssist (`TOOLS`, `_run_tool` in loop.py)
- [ ] Beat 4 references the prior app artifact by exact name (`TOOLS`, `_run_tool`, `run_loop` from video 3 loop.py)
- [ ] app_artifact_in / app_artifact_out stated (in = `run_loop` + `TOOLS={web_search}` + `_run_tool` + `tool_spec`; out = `run_loop` + `TOOLS={web_search, file_search}` + `_run_tool`)
- [ ] Slides outline present (two groups: a second tool and the choice; dispatch by name and clean unknown-tool)
- [ ] file_search reuses the Module 1 function and the shared corpus (assets/medical_textbooks/); the notebook mocks tools so it needs no live keys
- [ ] All library versions pinned to web-verified current stable (litellm 1.89.3; install line unpinned by design)
- [ ] Recording timing reasonable for one video (~33 min, within 20-40)
- [ ] Bridges to next video in wrap-up (langgraph-react-agent)
- [ ] before/app == video 3 after/app, byte-for-byte (the one-tool hand loop)
- [ ] after/app is a FULL runnable copy with file_search registered in TOOLS and _run_tool routing by name

# RESEARCH VALIDATED (June 2026)

1. https://developers.openai.com/api/docs/guides/function-calling - A model response can include zero, one, or many tool_calls; each call has an `id`, and a `function` with `name` and a JSON-encoded `arguments` string. With several tools provided, the model decides which to use from the request; `tool_choice` can force or forbid a tool. This is the multi-tool shape the loop routes over.
2. https://ofox.ai/blog/function-calling-tool-use-complete-guide-2026/ - The current tool schema is `{"type": "function", "function": {"name", "description", "parameters": <JSON schema>}}`; `strict: true` makes arguments adhere to the schema. Confirms `tool_spec` output shape used by the loop.
3. https://mbrenndoerfer.com/writing/tool-selection-llm-agents-routing-strategies - The relationship between an LLM and its tools is mediated entirely through descriptions; the model resolves which tool fits from the natural-language name and description. This is the core teaching point: routing lives in the tool descriptions, not in our code.
4. https://agenticcareers.co/blog/tool-use-function-calling-developer-guide - If the model names a tool that does not exist, return an error message rather than crashing; always wrap `json.loads` of the arguments in a try-except for invalid JSON. Validates `_run_tool`'s unknown-name guard and defensive parse.
5. https://medium.com/toward-next-ai/function-calling-best-practices-how-to-build-ai-agents-that-use-tools-reliably-3c93d8e9cef7 - Tool description quality is the single biggest factor in correct tool use; tools that overlap should be differentiated, and if you cannot say in one sentence why the agent picks tool A over tool B the boundary is unclear. Basis for the non-overlapping web_search vs file_search descriptions and the take-home note.
6. https://pypi.org/project/litellm/ - LiteLLM stable is 1.89.3 (Jun 20, 2026); `from litellm import completion`; `completion(model="openai/gpt-4o-mini", messages=..., tools=tools)` accepts OpenAI-format tools and returns the OpenAI tool-call shape across providers. Matches `chat_with_tools` and the `MODEL` string.

