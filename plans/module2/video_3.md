# Module 2 Video 3: Give the Agent Hands, the Web Search Tool - Build Plan

sub_folders: [app, notebooks, slides]
slug: web-search-tool

## Context

MedAssist is now an AGENT, but a blind one. Video 2 placed the model inside a plain Python loop:
`medassist/agent/loop.py` exposes `run_loop(user_message, max_steps=DEFAULT_MAX_STEPS) -> str`, which
seeds a conversation with `conversation.new_conversation()`, appends the user turn with
`conversation.add_user()`, then calls the model with `client.chat(messages)` step after step until it
emits a plain answer or hits the `DEFAULT_MAX_STEPS` cap. With no tools, the model can only talk to
itself: it cannot look anything up. Module 1 already wrote a real `web_search(query)` function in
`medassist/tools/web_search.py` (a serper.dev call), but nothing lets the model ASK for it.

This video gives the loop HANDS. We expose `web_search` to the model as a TOOL: a name, a description,
and a parameter schema the model can read. We teach the model-call to send those tool schemas, detect
when the model requests `web_search`, run the real Module 1 function in our own code, feed the result
back into the messages, and loop. Now the agent can reach the live web and answer current questions.

The key insight the learner leaves with: a tool is nothing magic. It is a plain Python function plus a
description the model can read, and OUR code (not the model) actually runs it. The model only asks; we
execute and hand back the result. "The model decides; your code does."

**Coordination with Video 2**: Video 2 hands forward `medassist/agent/loop.py` with a working bare
`run_loop()` that calls `client.chat(messages)` each step. So `before/app` of this video equals Video 2
`after/app` byte-for-byte. `app_artifact_in` of this video equals `app_artifact_out` of Video 2: the
`medassist/agent/` package, `run_loop`, and `DEFAULT_MAX_STEPS`, plus the Module 1 `web_search` and the
`conversation` helpers.

**Coordination with Video 4**: This video hands forward `medassist/tools/schemas.py` `tool_spec()`,
the upgraded `client.chat_with_tools()`, and a `run_loop` that registers and dispatches a SINGLE tool
(`web_search`). Video 4 (multi-tool-routing) reuses `tool_spec` unchanged and adds `file_search` as a
second registered tool, so the model must CHOOSE which tool to call. The single-tool dispatch built
here is the exact spine Video 4 extends to many tools.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini. In THIS video the notebook teaches tool-calling on the raw `openai`
  Python SDK (current 2.x, `client.chat.completions.create(..., tools=...)`), because LiteLLM does NOT
  arrive until Video 6. Do not introduce litellm in this video's notebook. (The reference app's
  `client.py` already routes through litellm because it is the FINISHED Module 2 app; the video-3
  teaching slice predates that swap, so Beat 4 names `client.chat_with_tools` as the app contract while
  the isolated demo uses the raw SDK.)
- **Library choices**: `openai` (2.x) and `httpx` (for the serper call inside `web_search`). No new
  heavyweight libraries this video (no langgraph, no litellm, no faiss).
- **Dataset / source choices**: none new. `web_search` queries the live web via serper.dev; the medical
  corpus under repo-root `assets/` is not touched this video (that is file_search, Video 4).
- **App artifact**: carried IN = `medassist.agent.loop.run_loop`, `medassist.agent.loop.DEFAULT_MAX_STEPS`,
  `medassist.tools.web_search.web_search`, `medassist.llm.client.chat`,
  `medassist.memory.conversation.new_conversation/add_user/add_assistant/SYSTEM_PROMPT` (all by exact
  name). Produced OUT = `medassist.tools.schemas.tool_spec`, `medassist.llm.client.chat_with_tools`, and
  a `run_loop` that exposes `web_search` as a tool, detects the tool call, runs it, and feeds the result
  back.
- **Diagram index**:
  - Diagram slug: `tool-schema-anatomy.mmd`
  - Diagram path: `plans/module2/video_3/diagrams/tool-schema-anatomy.mmd`
  - Description: anatomy of a tool. LEFT: a plain Python function `web_search(query: str)` with its
    docstring. An arrow through `tool_spec()` to the RIGHT: the schema the model actually sees,
    `{"type": "function", "function": {"name": "web_search", "description": <docstring first line>,
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required":
    ["query"]}}}`. Annotate that the name comes from `fn.__name__`, the description from the docstring,
    and the parameter types from the signature annotations (str -> string, no default -> required). The
    punchline: a tool is just a function the model is given a readable description of.
  - Diagram slug: `tool-call-loop.mmd`
  - Diagram path: `plans/module2/video_3/diagrams/tool-call-loop.mmd`
  - Description: the act-observe flow for one tool. Nodes: start (user message) -> "model call WITH tool
    schemas" -> decision diamond "did the model return tool_calls?". On NO -> return the plain answer
    (done). On YES -> "OUR code runs web_search(query)" -> "append the assistant tool request, then the
    observation, to messages" -> loop back to the model call. A bold `max_steps` guard wraps the loop to
    show termination is code-enforced. Emphasize visually that the box where the tool actually runs is in
    OUR code, not inside the model: the model only asks.

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/agent/__init__.py` and `medassist/agent/loop.py` -> `run_loop(user_message,
  max_steps=DEFAULT_MAX_STEPS) -> str` and `DEFAULT_MAX_STEPS = 6` (the bare loop: calls
  `client.chat(messages)` each step, no tools).
- `medassist/llm/client.py` -> `chat(messages) -> str` (the single model call).
- `medassist/memory/conversation.py` -> `SYSTEM_PROMPT`, `new_conversation()`, `add_user()`,
  `add_assistant()`.
- `medassist/tools/web_search.py` -> `web_search(query) -> list[dict]` (Module 1 serper.dev function,
  standalone; not yet exposed to the model) and `medassist/tools/file_search.py` ->`file_search(query)`.
- `medassist/config.py` -> `get_settings()`, `medassist/app.py` (the Gradio chat UI, still on Module 1
  `chat()`).

What `after/app/` must add this video:
- NEW module `medassist/tools/schemas.py` exposing `tool_spec(fn, description=None) -> dict`. It uses
  `inspect.signature(fn)` to read the parameters, maps annotations to JSON-schema types
  (`str->string, int->integer, float->number, bool->boolean`, default `string`), marks parameters with
  no default as `required`, and takes the description from the docstring first line when not given. It
  returns the OpenAI/LiteLLM tool shape `{"type": "function", "function": {"name", "description",
  "parameters": {"type": "object", "properties", "required"}}}`.
- UPGRADE `medassist/llm/client.py` with `chat_with_tools(messages, tools) -> dict`: it sends the
  messages PLUS the tool schemas to the model and returns `{"content": str, "tool_calls": [{"id",
  "name", "arguments"}, ...]}` so the loop can detect and dispatch tool calls. (In the notebook this is
  taught with `client.chat.completions.create(model=..., messages=..., tools=...)` on the raw openai
  SDK; the app's `chat()` signature is unchanged.)
- UPGRADE `medassist/agent/loop.py` to expose `web_search` as a tool and dispatch it:
  - a `TOOLS` registry mapping `"web_search"` to a wrapper that calls
    `medassist.tools.web_search.web_search(query)` by exact name (with a docstring the model reads).
  - `_tool_specs()` building `[tool_spec(fn) for fn in TOOLS.values()]`.
  - `_run_tool(name, arguments)`: look up the tool by name, `json.loads(arguments)` defensively
    (fallback to `{}` on bad JSON), run it, and return a string result (`json.dumps` non-strings).
    An unknown tool name returns a clean error string rather than crashing.
  - `run_loop` now calls `client.chat_with_tools(messages, _tool_specs())` each step. If the model
    returns no `tool_calls`, the plain answer is the final answer (done). If it returns tool_calls,
    record the assistant tool-request message, run each tool via `_run_tool`, append each observation
    to messages, and loop. The `max_steps` cap still guarantees termination.
- `app.py` is NOT repointed at the agent yet (that is Video 12); the Gradio UI keeps driving the
  Module 1 `chat()` so the app still runs unchanged for the learner.

Beat 4 builds on the Video 2 / Module 1 artifacts by exact name: `run_loop`, `DEFAULT_MAX_STEPS`,
`web_search` (`medassist.tools.web_search.web_search`), `client` (the model-call module),
`conversation.new_conversation/add_user/add_assistant`.

app_artifact_in: `medassist.agent.loop.run_loop`, `medassist.agent.loop.DEFAULT_MAX_STEPS`,
`medassist.tools.web_search.web_search`, `medassist.llm.client.chat`,
`medassist.memory.conversation.new_conversation`, `medassist.memory.conversation.add_user`,
`medassist.memory.conversation.add_assistant`, `medassist.memory.conversation.SYSTEM_PROMPT`
app_artifact_out: `medassist.tools.schemas.tool_spec`, `medassist.llm.client.chat_with_tools`,
`medassist.agent.loop.TOOLS` (with `web_search` registered), the tool-dispatching `run_loop`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(exposing a function as a tool and running it inside the loop):
- Slide 1: Title hook - "Give the Agent Hands, the Web Search Tool." Subtitle: the model decides, your
  code does.
- Slide 2: The problem felt - our looping agent is smart but blind. Ask it for the latest treatment
  guidance and it answers from stale training data or admits it cannot know. It already has a real
  `web_search` function sitting right there, but nothing lets the model ASK for it.
- Slide 3: The concept - a tool is a plain Python function plus a description the model can read. Show
  the tool schema shape (`type/function/{name, description, parameters}`). Present
  `tool-schema-anatomy.mmd`.
- Slide 4: The mechanic - the model does not run the function. It REQUESTS a call (a `tool_calls` entry
  with name and JSON-string arguments); our code parses the arguments, runs `web_search`, and feeds the
  result back into the loop. Present `tool-call-loop.mmd` with the max_steps guard highlighted.
- Slide 5: The risk and the bridge - web results are UNTRUSTED input (indirect prompt injection is the
  OWASP number-one risk for agents), so later we add guardrails. For now the agent can reach the web. We
  add `tools/schemas.py` `tool_spec`, upgrade the model call to `chat_with_tools`, and dispatch
  `web_search` inside `run_loop`. Next video adds a second tool and lets the model choose.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_3/before/notebooks/web_search_tool.ipynb`
- **After notebook (solved)**:    `module_2/video_3/after/notebooks/web_search_tool.ipynb`
- **Before app (full copy)**:     `module_2/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_2/video_3/after/app/`   (adds tools/schemas.py; upgrades
  client.chat_with_tools and agent/loop.py)
- **Before slides (HTML deck)**:  `module_2/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - a blind agent | 4 min | Problem markdown + naive no-tool demo (runnable) |
| Section 2: The tool schema diagram | 5 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - expose a function, see the tool_call | 8 min | Beat 3, live-fill # None |
| Section 4: App build - wire web_search into run_loop | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 4 | 2 min | Markdown |
| **Total** | **~31 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (expose a function as a tool, then run the tool call inside the loop), taught
with the full 4-beat arc. Setup cells are fully runnable in both before and after. Teaching code cells
are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Give the Agent Hands: the Web Search Tool 🛠️

In the last video we turned MedAssist into an agent by putting the model in a loop. But that agent is
BLIND: it can only talk to itself. It cannot look anything up, so it cannot answer anything current.

In this video you will:
- See WHY a looping agent with no tools falls short on fresh questions.
- Learn what a tool actually is: a plain Python function plus a description the model can read.
- Build `tool_spec()` to turn any function into the schema the model understands.
- Send those schemas to the model, detect when it asks to call `web_search`, run it in YOUR code, and
  feed the result back into the loop.

The big idea: the model decides; your code does. The model never runs the function itself. It only asks.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the OpenAI SDK (for tool-calling) and httpx (used by our web_search function), then load the
two keys we need: the OpenAI key for the model, and the serper.dev key for web search. These setup cells
are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q openai==2.43.0 httpx
```

## Cell 3 - Code: Imports + OpenAI client + getpass

```python
import os
import json
import getpass
import inspect

import httpx
from openai import OpenAI

# OpenAI key for the model; serper.dev key for the web_search tool.
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")
os.environ["SERPER_API_KEY"] = getpass.getpass("serper.dev API key: ")

client = OpenAI()
MODEL = "gpt-4o-mini"
print("client ready, model:", MODEL)
```

## Cell 4 - Code: The web_search function we already have (runnable setup)

```python
# This is MedAssist's Module 1 web_search function, reproduced here so the notebook is self-contained.
# In the app it lives at medassist/tools/web_search.py. It is a PLAIN function - nothing about it knows
# anything about agents or models yet.
SERPER_URL = "https://google.serper.dev/search"

def web_search(query: str) -> list:
    """Search the public web for current information and return top results."""
    response = httpx.post(
        SERPER_URL,
        headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
        json={"q": query},
        timeout=20.0,
    )
    response.raise_for_status()
    data = response.json()
    return [
        {"title": it.get("title", ""), "link": it.get("link", ""), "snippet": it.get("snippet", "")}
        for it in data.get("organic", [])
    ]

print(web_search("latest hypertension treatment guidelines")[0]["title"])
```

## Cell 5 - Markdown: Beat 1 - the problem (a blind agent)

```markdown
## Section 1: The problem - our agent is blind

Our agent loops, but with no tools it can only reason from what the model already memorized. Ask it
something current and it either guesses from stale training data or admits it cannot know. The
`web_search` function is sitting RIGHT THERE, but the model has no way to ask for it.

<!-- on camera: stress that the function exists and works, the model just cannot reach it. The gap is
not the function; it is that we never told the model the function exists. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# A single plain model call with NO tools. Ask something current and watch it hedge or go stale.
resp = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are MedAssist, an informational medical assistant."},
        {"role": "user", "content": "What did the latest 2026 hypertension guideline change about blood pressure targets?"},
    ],
)
print(resp.choices[0].message.content)
# Note how it cannot truly KNOW - it has no way to look anything up.
```

## Cell 7 - Markdown: Beat 2 - the tool schema diagram

```markdown
## Section 2: What a tool actually is (diagram first)

Before any code: a tool is a plain Python function PLUS a description the model can read. The model
never sees your function body. It sees a small JSON description: a name, a sentence about what it does,
and the parameters it takes. From that description the model decides whether to ask for it, and with
what arguments.

<!-- DIAGRAM: tool-schema-anatomy -->

The diagram shows how a plain `web_search(query)` function becomes the tool schema the model reads:
name from the function name, description from the docstring, parameter types from the signature.
```

## Cell 8 - Markdown: Beat 2 - the loop diagram

```markdown
The second diagram shows the mechanic at runtime: the model asks for a tool, OUR code runs it, and the
result returns to the loop. The model decides; your code does.

<!-- DIAGRAM: tool-call-loop -->

The diagram shows the act-observe loop: model call with tool schemas, then either a plain answer (done)
or a tool request that our code runs before looping back, all under a max_steps cap.
```

## Cell 9 - Markdown: Beat 3 - isolated demo lead-in (build the schema)

```markdown
## Section 3: Isolated demo - turn a function into a tool schema

Let's build the converter in isolation. `tool_spec(fn)` reads a function's signature and docstring and
returns the tool schema the model expects. We use Python's `inspect` module: the function name becomes
the tool name, the docstring first line becomes the description, and each parameter becomes a JSON
property (a parameter with no default is required).

<!-- on camera: walk through inspect.signature, the type map, and why no-default means required. Build
the dict shape live so the schema is not magic. -->
```

## Cell 10 - Code: Beat 3 - tool_spec (bare # None)

```python
# Build the OpenAI tool schema for a plain Python function.
# Return shape: {"type": "function", "function": {"name", "description", "parameters": <JSON schema>}}
# name <- fn.__name__ ; description <- docstring first line ; parameters <- from inspect.signature
# (map str->string, int->integer, float->number, bool->boolean; a param with no default is required)
# None
```

## Cell 11 - Markdown: Beat 3 - see the schema, then watch the model ask

```markdown
With `tool_spec` built, wrap our `web_search` function and look at the schema. Then send that schema to
the model with a question it cannot answer from memory, and inspect what comes back: the model does not
answer, it RETURNS a tool_call asking us to run web_search with a query.

<!-- on camera: print the schema dict, then show response.choices[0].message.tool_calls - point out the
id, the function name, and the arguments as a JSON STRING (not a dict). -->
```

## Cell 12 - Code: Beat 3 - send tools, inspect the tool_call (bare # None)

```python
# 1. Build the tool schema for web_search with tool_spec and print it.
# 2. Call client.chat.completions.create(model=MODEL, messages=[...a current question...], tools=[spec]).
# 3. Read response.choices[0].message.tool_calls and print the first call's .function.name and
#    .function.arguments (note arguments is a JSON string, e.g. '{"query": "..."}').
# None
```

## Cell 13 - Markdown: Beat 3 - run the tool and feed the result back

```markdown
The model asked; now WE act. Parse the JSON-string arguments, run `web_search`, then send the result
back to the model as a tool message (role "tool", with the matching tool_call_id) so it can write the
final answer. This is the full one-step round trip in isolation.

<!-- on camera: stress json.loads on the arguments string, role:"tool" + tool_call_id, then the second
model call that produces the natural-language answer grounded in the search result. -->
```

## Cell 14 - Code: Beat 3 - execute + second call (bare # None)

```python
# 1. call = response.choices[0].message.tool_calls[0]; args = json.loads(call.function.arguments)
# 2. result = web_search(args["query"])
# 3. append the assistant message (with tool_calls) and a {"role":"tool","tool_call_id":call.id,
#    "content": json.dumps(result)} message, then call the model again and print the final answer.
# None
```

## Cell 15 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Wire web_search into MedAssist's run_loop

Now we add this to MedAssist for real. In video 2 we built `medassist/agent/loop.py` with `run_loop()`
that called `client.chat(messages)` each step with no tools. We upgrade it: register `web_search` as a
tool, call the model WITH the tool schemas via a new `client.chat_with_tools`, detect a tool call,
run `web_search` by exact name, feed the observation back, and loop. The `DEFAULT_MAX_STEPS` cap from
video 2 still guarantees termination.

<!-- on camera: emphasize we are extending the SAME run_loop and the SAME Module 1 web_search by exact
name, not writing new ones. chat_with_tools returns {"content", "tool_calls"} so the loop can branch. -->
```

## Cell 16 - Code: Beat 4 - client.chat_with_tools (bare # None)

```python
# Upgrade the model-call layer: chat_with_tools(messages, tools) -> dict.
# Send messages PLUS tools to the model; normalize the reply to
#   {"content": <str>, "tool_calls": [{"id","name","arguments"}, ...]}
# so the loop can detect and dispatch tool calls. (Notebook teaches this on the raw openai SDK:
# client.chat.completions.create(model=MODEL, messages=messages, tools=tools).)
# None
```

## Cell 17 - Code: Beat 4 - TOOLS registry + dispatch (bare # None)

```python
# Register web_search as a tool the loop exposes, by exact Module 1 name, and dispatch it.
# TOOLS = {"web_search": <wrapper that calls web_search(query) with a clear docstring>}
# _tool_specs() -> [tool_spec(fn) for fn in TOOLS.values()]
# _run_tool(name, arguments): look up TOOLS[name]; json.loads(arguments) with a {} fallback on bad JSON;
#   run it; return a string (json.dumps non-strings); unknown name -> a clean error string, no crash.
# None
```

## Cell 18 - Code: Beat 4 - run_loop with tool dispatch (bare # None)

```python
# Upgrade run_loop(user_message, max_steps=DEFAULT_MAX_STEPS) from video 2 to use tools:
#   messages = conversation.new_conversation(); conversation.add_user(messages, user_message)
#   for _ in range(max_steps):
#     msg = chat_with_tools(messages, _tool_specs())
#     if not msg["tool_calls"]: add_assistant + return msg["content"]   # plain answer = done
#     append the assistant tool-request message, then for each call append the _run_tool observation
#   return the last content at the cap
# None
```

## Cell 19 - Markdown: Beat 4 - run it end to end

```markdown
Run the upgraded agent on a current medical question and watch it decide to search, run web_search, and
answer with fresh results. Then run it on something it already knows to confirm it still answers
directly without a needless search.

<!-- on camera: show both paths - tool used vs no tool used - so learners see the model is deciding, not
always searching. -->
```

## Cell 20 - Code: Beat 4 - exercise the agent (bare # None)

```python
# Call run_loop("What changed in the 2026 hypertension guideline targets?") and print the answer.
# Then call run_loop("What does the abbreviation BP stand for?") and print it (likely no tool call).
# None
```

## Cell 21 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the agent has hands now

You gave the agent its first tool. A tool is just a plain Python function plus a description the model
can read; `tool_spec` builds that description from the signature and docstring. The model REQUESTS a
call, your code runs it, and the result loops back. The model decides; your code does.

Production take-homes:
- Web results are UNTRUSTED input. A search snippet can carry hidden instructions (indirect prompt
  injection is the OWASP number-one risk for agents). Treat tool output as data, not commands. We add
  guardrails in a later video.
- Tool arguments arrive as a JSON STRING and the model can emit empty or malformed JSON. Parse
  defensively (we fall back to {}); production also validates arguments against the schema.
- web_search is read-only and idempotent, so it is safe to retry on a transient error (timeout, rate
  limit). Side-effecting tools need more care. We harden tools, retries, and the cap later.
- The growing messages list is re-sent every step, so cost grows fast over many steps. The max_steps
  cap is your backstop against a runaway "Ralph loop" that quietly burns money.
- Clear tool names and descriptions drive correct tool selection; that matters more once there is more
  than one tool, which is exactly the next video.

Next video: a SECOND tool (file_search) and letting the agent CHOOSE which one to call.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (expose a function as a tool, run the tool call in the loop)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 2 after/app recorded (byte-for-byte); app_artifact_in == Video 2 app_artifact_out
- [ ] Colab setup: install (openai 2.43.0 + httpx) + imports + OpenAI client + getpass, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (tool-schema-anatomy, tool-call-loop), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (tool_spec + a single tool_call round trip, no MedAssist app)
- [ ] Beat 4 advances MedAssist: upgrades run_loop, chat_with_tools, registers web_search
- [ ] Beat 4 references prior app artifacts by exact name (run_loop, DEFAULT_MAX_STEPS, web_search, conversation helpers)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] serper.dev endpoint + openai SDK tool-calling shape verified working
- [ ] Library versions pinned to web-verified current stable (openai 2.43.0)
- [ ] Recording timing reasonable for one video (~31 min)
- [ ] Bridges to Video 4 (second tool + the model chooses) in the wrap-up
- [ ] No litellm introduced in the notebook (litellm arrives Video 6)

# RESEARCH VALIDATED (June 2026)

1. https://developers.openai.com/api/docs/guides/function-calling - chat-completions tool schema is
   `{"type":"function","function":{"name","description","parameters":<JSON schema with type:object,
   properties, required>}}` (optional `strict:true`); the model returns `tool_calls` each with `id`,
   `type:"function"`, `function.name`, and `function.arguments` as a JSON-encoded STRING; results go
   back as a message `{"role":"tool","tool_call_id":<id>,"content":<result>}`.
2. https://docs.litellm.ai/docs/completion/function_call - LiteLLM uses the exact OpenAI tools format
   in and out across 100+ providers, so `chat_with_tools` drops in unchanged; current stable litellm
   is 1.89.3 (June 2026) - but it is NOT used in this video's notebook (arrives Video 6).
3. https://pypi.org/project/openai/ - current openai Python SDK stable is 2.43.0 (June 17 2026);
   `client.chat.completions.create(model=..., messages=..., tools=...)` is the tool-calling call.
4. https://amitness.com/posts/function-calling-schema/ - building a tool schema from a function via
   `inspect.signature` plus a python->JSON type map (str/int/float/bool), with required = parameters
   lacking a default, is the standard pattern - exactly what `tool_spec` does.
5. https://serper.dev/ - serper.dev: POST https://google.serper.dev/search with header X-API-KEY and
   JSON {"q": query}; results under "organic" with title/link/snippet; key in SERPER_API_KEY env var.
6. https://unit42.paloaltonetworks.com/ai-agent-prompt-injection/ - tool output (web results) is
   untrusted; indirect prompt injection is the OWASP number-one risk for agentic apps - motivates the
   later guardrails video and the "treat tool output as data" take-home.
7. https://www.augmentcode.com/guides/ai-agent-loop-token-cost-context-constraints - naive agent loops
   re-send the whole growing context every step, so input token cost grows quadratically; a hard
   iteration cap (max_steps) is the standard defense against runaway "Ralph loops".
8. https://www.motomtech.com/blog-post/ai-agent-retries-idempotency-tool-failures/ - read-only /
   idempotent tools (like web_search) are safe to auto-retry on transient errors; side-effecting tools
   need idempotency - supports the retry take-home and bridges to the hardening video.
9. https://codewithcaptain.com/llm-function-calling-best-practices/ - clear tool names and descriptions
   (the docstring) drive correct tool selection, which matters most once there is more than one tool.
