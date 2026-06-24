# Module 2 Video 8: Add a Few Small Tools for Practice - Build Plan

sub_folders: [app, notebooks, slides]
slug: small-tools

## Context

At the start of this video MedAssist is a full LangGraph react agent. Across Module 2 the chatbot
became an agent (`agent/loop.py`, then `agent/graph.py`), the call layer moved behind LiteLLM
(`llm/client.py` `chat()`), persistent memory arrived with mem0 (`memory/mem0_store.py`), and the
agent already carries two real tools: `web_search` and `file_search`. The video 7 (mem0-memory)
result is the carried-in spine: the agent `build_agent()` / `run_agent()` in
`medassist/agent/graph.py` with `DEFAULT_TOOLS` = `web_search`, `file_search`, the
`tool_spec()` schema helper in `medassist/tools/schemas.py`, and the Gradio front end
`medassist/app.py` whose `respond(message, history)` calls `graph.run_agent(message)` directly. The
MedAssist persona lives in `SYSTEM_PROMPT` (from `memory/conversation.py`).

The felt problem this video makes concrete is the inverse of every previous one: there is no pain
to fix, and that absence IS the lesson. We spent four videos earning a clean tool architecture
(`tool_spec()`, the loop dispatch, then the LangGraph react agent that takes plain functions). The
point of this video is to PROVE that architecture paid off by adding three more tools and feeling
how cheap it now is. A second, real pain motivates the choice of tools: an LLM does arithmetic and
date math by pattern-matching, not by computing, so it confidently gets unusual sums and "what is
today" wrong. The honest fix is not a better prompt, it is to hand those jobs to deterministic tools
the model calls. We add a `calculator` (safe arithmetic), a `now()` datetime helper, and a `bmi()`
helper (a common informational request for a medical assistant).

The key insight the learner leaves with: once the tool contract is right, a new capability is a
plain Python function plus one line in the tool list. Tools are how you make an agent reliable for
the things a language model is bad at (exact math, the current time, deterministic formulas). And a
quiet discipline lesson rides along: more tools is not automatically better, a tight, well-described
tool surface keeps the model choosing correctly.

**Coordination with Video 7**: `before/app/` of this video is byte-for-byte equal to video 7's
`after/app/` (the agent with mem0 memory, with `DEFAULT_TOOLS` = `web_search`, `file_search`, the
Gradio app calling `graph.run_agent`). This video does not rebuild the agent, the schema helper, or
memory; it adds a new tools module and extends the SAME `DEFAULT_TOOLS` list in the SAME
`graph.build_agent`. So `app_artifact_in` of video 8 equals `app_artifact_out` of video 7.

**Coordination with Video 9**: this video hands forward an agent with a richer toolset
(`web_search`, `file_search`, `calculator`, `now`, `bmi`) reachable through `graph.run_agent`. Video
9 (guardrails) wraps that same `graph.run_agent` inside `app.respond` with `check_input` /
`check_output`; it does not touch the tools this video adds, it screens the messages around them.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), routed through LiteLLM; used here so the agent is
  runnable and actually chooses the new tools. The tools themselves never call a model.
- **Library choices**: the three tools are pure Python standard library (`ast`, `operator`,
  `datetime`) - no new dependency. The notebook setup installs the agent stack so Beat 4 is
  runnable: `langgraph` (1.2.6), `langgraph-prebuilt` (1.1.0), `litellm` (1.89.3), `openai`
  (2.43.0). `calculator` evaluates a parsed AST over a whitelisted operator set, never `eval`.
- **Dataset / source choices**: none this video. The tools need no corpus; the probes are short
  hand-written questions (an arithmetic question, a "what is today" question, a BMI question).
- **App artifact**: carried IN = the agent `graph.run_agent` / `graph.build_agent` with
  `DEFAULT_TOOLS` = `web_search`, `file_search`, plus `tools/schemas.py` `tool_spec()`; produced OUT
  = `medassist/tools/utilities.py` (`calculator`, `now`, `bmi`) registered into the SAME
  `graph.DEFAULT_TOOLS` so the react agent can call all five.
- **Diagram index**:
  - Concept A (offload to deterministic tools): `why-tools-not-the-model.mmd`
    - Diagram slug: `why-tools-not-the-model.mmd`
    - Diagram path: `plans/module2/video_8/diagrams/why-tools-not-the-model.mmd`
    - Description: a two-lane comparison flowchart. Top lane "model answers alone": a question like
      `144.0 / 3.2 = ?` flows into the model box and out comes a plausible-but-wrong number, labeled
      "pattern match, not computation". Bottom lane "model calls a tool": the same question flows
      into the agent, the agent emits a `calculator(expr)` tool call, a deterministic tool box
      computes the exact value, the result flows back into the agent, and the correct answer comes
      out. The teaching point: for exact math and the current time, the right move is to delegate to
      a deterministic tool, not trust the model's guess.
  - Concept B (the tool list grows cheaply): `tool-list-grows.mmd`
    - Diagram slug: `tool-list-grows.mmd`
    - Diagram path: `plans/module2/video_8/diagrams/tool-list-grows.mmd`
    - Description: a registration-and-selection diagram. On the left, a stack of plain Python
      functions (`web_search`, `file_search`, then the three NEW ones `calculator`, `now`, `bmi`)
      each annotated "name + docstring + typed params". They feed into a single `DEFAULT_TOOLS` list
      passed to `create_react_agent`. On the right, a user question enters the agent, which reads the
      tool descriptions and routes to exactly one tool by its description. A side note marks the new
      tools in a different shade to show "this video added three by writing three functions and one
      list line". A caption warns: keep descriptions tight and the surface small, too many or vague
      tools degrade selection.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/agent/graph.py` with `build_agent(tools=None, prompt=SYSTEM_PROMPT)`,
  `run_agent(user_message, tools=None) -> str`, and `DEFAULT_TOOLS` = `web_search`, `file_search`
  (the two Module 1 functions wrapped as agent tools).
- `medassist/tools/schemas.py` with `tool_spec(fn, description=None) -> dict` (the OpenAI/LiteLLM
  tool shape from a plain function).
- `medassist/tools/web_search.py` and `medassist/tools/file_search.py` (the Module 1 functions).
- `medassist/memory/conversation.py` with `SYSTEM_PROMPT`; `medassist/memory/mem0_store.py`.
- `medassist/app.py` whose `respond(message, history)` calls `graph.run_agent(message)` directly and
  returns the answer; `demo = gr.ChatInterface(fn=respond, ...)`; `main()` launches under
  `__main__` only.
- No `medassist/tools/utilities.py` yet.

What `after/app/` must add this video (the delta over `before/app/`):
- Add `medassist/tools/utilities.py` exposing three plain functions, each with a one-line docstring
  (the docstring becomes the tool description the model selects on):
  - `calculator(expr: str) -> str`: evaluate a simple arithmetic expression by parsing it to an AST
    and walking it over a whitelisted operator map (`+ - * / ** % unary-minus`), never `eval`.
    Return the result as a string; on any bad input return a clean `"Error: could not evaluate
    '<expr>'."` string rather than raising.
  - `now() -> str`: return the current date and time as an ISO-8601 string (`isoformat`).
  - `bmi(weight_kg: float, height_m: float) -> float`: compute body mass index (`kg / m^2`), rounded
    to one decimal; return `-1.0` for a zero or invalid height (clean sentinel, no exception).
- Change `medassist/agent/graph.py`: import `from medassist.tools import utilities` and extend
  `DEFAULT_TOOLS` to include `utilities.calculator`, `utilities.now`, `utilities.bmi` alongside the
  existing `web_search` and `file_search`. `build_agent` / `run_agent` are unchanged in signature;
  they simply pass the longer list to `create_react_agent`. `after/app/` remains a FULL runnable
  copy of the whole package.
- Add `tests/unit/test_utilities.py`: `calculator` evaluates `"2 + 2 * 3"` to `"8"` and returns an
  `"Error"` string for non-arithmetic input; `now()` returns an ISO-8601 string; `bmi(70, 1.75)`
  is `22.9` and `bmi(70, 0)` is `-1.0` (V8.1, V8.2, V8.3).

This delta exactly realizes Beat 4 of both concepts: Concept A writes one deterministic tool
(`calculator`) in isolation; Concept B registers all three into the SAME `graph.DEFAULT_TOOLS` the
agent already uses. Both reference the prior `graph.DEFAULT_TOOLS`, `graph.build_agent`, and the
`tool_spec` contract by exact name.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Why tools, not the model (offload the deterministic jobs):
- Slide 1: "Ask the agent to multiply two awkward numbers" - the hook. It answers instantly and
  confidently, and it is wrong.
- Slide 2: The problem felt - a language model does arithmetic and date math by pattern-matching the
  next token, not by computing. Common sums look right; unusual ones quietly fail, and the model is
  just as confident either way. "What is today's date" has no answer inside a frozen model at all.
- Slide 3: The concept + diagram - the fix is not a better prompt, it is to delegate. Hand exact
  math and the current time to deterministic tools the agent calls. Presents
  `why-tools-not-the-model.mmd`.
- Slide 4: Bridge into the build - we write a `calculator` tool that parses and computes safely (no
  `eval`), so the agent gets the exact answer every time.

Group 2 - The tool list grows cheaply (the architecture pays off):
- Slide 5: "Adding a tool should be boring now" - the hook. We spent four videos earning a clean
  tool contract; this is where we cash it in.
- Slide 6: The problem felt - early on, wiring a tool meant a schema, a detector, and dispatch code.
  After LangGraph, a tool is just a plain Python function with a good docstring. Proving it is the
  point of this video.
- Slide 7: The concept + diagram - register a function by adding it to `DEFAULT_TOOLS`; the agent
  reads each docstring and routes by description. Presents `tool-list-grows.mmd`. Caption: more is
  not better, keep descriptions tight and the surface small.
- Slide 8: Bridge into the build - we add `now()` and a medical-flavored `bmi()` and drop all three
  into the same list, then watch the agent pick the right one. Then we name the discipline: a tool
  must be deterministic, return a clean string, and report errors instead of throwing.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_8/before/notebooks/small_tools.ipynb`
- **After notebook (solved)**:    `module_2/video_8/after/notebooks/small_tools.ipynb`
- **Before app (full copy)**:     `module_2/video_8/before/app/`  (== video 7 after/app)
- **After app (full copy)**:      `module_2/video_8/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_8/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, client, agent) | 4 min | Code (runnable) |
| Section 1: Concept A - Why tools, not the model (problem + diagram + 2 live-fill cells) | 11 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - The tool list grows cheaply (problem + diagram + 2 live-fill cells) | 11 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta) + wrap-up | 6 min | Live app code + bridge |
| **Total** | **~32 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `small_tools.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the before and
after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills
each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is
preceded by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Add a Few Small Tools for Practice 🧰

MedAssist is now a LangGraph react agent with two real tools (web search and file search) and
persistent memory. In this notebook we cash in the clean tool architecture we built: we add three
more tools and feel how cheap it has become. Along the way we make a real point: a language model is
bad at exact arithmetic and has no idea what today's date is, so the honest fix is to hand those
jobs to deterministic tools the agent calls.

What we cover:
1. Why tools, not the model: an LLM pattern-matches math and dates, so we offload them to a
   deterministic `calculator` and a `now()` helper that always return the exact answer.
2. The tool list grows cheaply: register new functions by dropping them into the agent's tool list;
   the model routes to the right one by its docstring. We add a medical-flavored `bmi()` too.

Learning objective: add new tools quickly to confirm the agent architecture scales, and understand
why deterministic tools make an agent reliable for the things a model gets wrong.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install the agent stack so we can run MedAssist live, import what we need, and load the OpenAI
key with getpass so it never shows up in the notebook. The three tools we build are plain Python
standard library (`ast`, `operator`, `datetime`), no extra package; the install is just so the agent
that calls them is runnable.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q langgraph langgraph-prebuilt litellm openai
```

## Cell 3 - Code: Imports + key + client (RUNNABLE in before and after)

```python
import os
import ast
import operator
import datetime as _dt
from getpass import getpass
from langgraph.prebuilt import create_react_agent

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

MODEL = "openai:gpt-4o-mini"
```

## Cell 4 - Code: A tiny stand-in agent builder so the demos are runnable (RUNNABLE in before and after)

```markdown
In the real app MedAssist is a LangGraph react agent built by `graph.build_agent`, whose
`DEFAULT_TOOLS` already holds `web_search` and `file_search`. To keep this notebook focused on the
new tools, we use the same `create_react_agent` call directly: we pass it a list of plain Python
functions and ask it questions. The wrapping is exactly the shape we add to the app.
```

```python
def run_with_tools(question, tools):
    agent = create_react_agent(MODEL, tools=tools)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (the model guesses at math)

```markdown
## Section 1 - Why tools, not the model

Let us ask a bare model (no tools) to do a piece of arithmetic that is not a "round" number, and to
tell us today's date. A language model produces the next likely token, it does not compute. Common
sums it has seen a lot it gets right; unusual ones it confidently gets wrong. And "what is today" has
no answer inside a model frozen at training time.

<!-- on camera: this is the felt pain. Run it live; if the math happens to be right, nudge the numbers until the model slips, and let the wrong-but-confident answer land before you explain why. -->
```

## Cell 6 - Code: Concept A Beat 1 - the model-guesses demo (RUNNABLE, not # None)

This is the felt-pain demo, so it is fully runnable in BOTH before and after (it is not a teaching
`# None`; it must run and show the model guessing on camera). We give the agent NO tools so it is
forced to answer from the model alone.

```python
print("Math, no tools:\n", run_with_tools("What is 144.0 divided by 3.2, then times 7? Give just the number.", tools=[]), "\n")
print("Date, no tools:\n", run_with_tools("What is today's date?", tools=[]))
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (offload to a deterministic tool)

```markdown
The fix is not a better prompt, it is to delegate. We give the agent a deterministic tool for the
job. When the question needs exact math, the agent emits a tool call, a plain Python function
computes the real value, and the result flows back. The model decides WHEN to compute; the tool
decides WHAT the number is.

<!-- DIAGRAM: model-alone vs model-calls-a-tool for exact math. -->

[View diagram](video_8/diagrams/why-tools-not-the-model.mmd)
```

- Diagram slug: `why-tools-not-the-model.mmd`
- Diagram path: `plans/module2/video_8/diagrams/why-tools-not-the-model.mmd`
- Description: a two-lane comparison flowchart. Top lane "model answers alone": a question
  `144.0 / 3.2 * 7 = ?` flows into a model box and out comes a plausible-but-wrong number, labeled
  "pattern match, not computation". Bottom lane "model calls a tool": the same question flows into
  the agent, the agent emits a `calculator(expr)` tool call, a deterministic tool box computes the
  exact value, the result flows back into the agent, and the correct answer comes out. A note marks
  the tool path as "exact, repeatable" and the bare-model path as "confident but unverified".

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us build the calculator tool in isolation, as a plain function with no agent attached. The
trick is to evaluate the expression safely: we never call `eval`, which would run arbitrary code.
Instead we parse the string into an AST and walk it, allowing only a small whitelist of arithmetic
operators. On bad input we return a clean error string rather than raising. We test it on a normal
expression and on something that is not arithmetic.

<!-- on camera: fill this live. Stress the no-eval point: parse, whitelist, walk. Returning an error STRING (not raising) is on purpose, the agent reads it. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod,
}

def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")

def calculator(expr: str) -> str:
    """Evaluate a simple arithmetic expression (e.g. '2 + 2 * 3') and return the result as a string."""
    try:
        value = _eval_node(ast.parse(expr, mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
        return f"Error: could not evaluate '{expr}'."
    return str(value)

print(calculator("144.0 / 3.2 * 7"))
print(calculator("import os"))
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (registers calculator into graph.DEFAULT_TOOLS)

```markdown
Now we give the tool to MedAssist. In the app, the agent is built by `graph.build_agent`, whose
`DEFAULT_TOOLS` list already holds `web_search` and `file_search`. We add `calculator` to that SAME
list and rebuild the agent. Ask the same math question and the agent now calls `calculator` and
returns the exact answer. This is the same react agent from the last videos; we only handed it one
more function.

<!-- on camera: this is the after/app delta for calculator. Same graph.DEFAULT_TOOLS, same create_react_agent; the agent now has a tool for the job it was guessing at. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this mirrors the after/app graph.DEFAULT_TOOLS extension):

```python
# In the app these are the existing tools in graph.DEFAULT_TOOLS; here we stand them in so the demo
# matches the app. We add calculator to the list and let the agent choose it.
def web_search(query: str) -> str:
    """Search the public web for current information."""
    return "web search is stubbed in this notebook"

def file_search(query: str) -> str:
    """Search MedAssist's local medical-textbook library for relevant passages."""
    return "file search is stubbed in this notebook"

DEFAULT_TOOLS = [web_search, file_search, calculator]
print(run_with_tools("What is 144.0 divided by 3.2, then times 7? Give just the number.", tools=DEFAULT_TOOLS))
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (each new tool used to be expensive)

```markdown
## Section 2 - The tool list grows cheaply

Think back to video 3: adding the FIRST tool meant a schema (`tool_spec`), a detector, and dispatch
code in the loop. That was real work. After we moved to a LangGraph react agent, a tool became just
a plain Python function with a good docstring. The promise was "the next tool is almost free". Let
us actually cash that in by adding two more, a current-time helper and a BMI helper, and watch the
agent route to the right one with no extra wiring.

<!-- on camera: frame this as proving a claim, not fixing a bug. The "pain" is the memory of how much work a tool used to be. -->
```

## Cell 13 - Code: Concept B Beat 1 - the cost-then was high demo (RUNNABLE, not # None)

This is the felt-pain framing cell, fully runnable in BOTH before and after (not a teaching
`# None`). We show that with the react agent, defining a tool is just writing a function: no schema,
no detector, no dispatch.

```python
def now() -> str:
    """Return the current date and time as an ISO-8601 string."""
    return _dt.datetime.now().isoformat(timespec="seconds")

# That is the whole tool. No schema object, no dispatch table. Compare to the video-3 plumbing.
print("now() returns:", now())
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the tool list grows; the agent routes by description)

```markdown
Here is the shape. Every tool is a plain function: a name, a docstring, and typed parameters. They
all go into one `DEFAULT_TOOLS` list handed to `create_react_agent`. When a question arrives, the
agent reads the descriptions and routes to exactly one tool. Adding a capability is: write a
function, add one line to the list. The caution: more is not better. Keep descriptions tight and the
surface small, or the model starts choosing the wrong tool.

<!-- DIAGRAM: plain functions registering into one tool list, agent routes by docstring. -->

[View diagram](video_8/diagrams/tool-list-grows.mmd)
```

- Diagram slug: `tool-list-grows.mmd`
- Diagram path: `plans/module2/video_8/diagrams/tool-list-grows.mmd`
- Description: a registration-and-selection diagram. On the left, a stack of plain Python functions
  (`web_search`, `file_search`, then the three NEW ones `calculator`, `now`, `bmi`) each annotated
  "name + docstring + typed params". They feed into a single `DEFAULT_TOOLS` list passed to
  `create_react_agent`. On the right, a user question enters the agent, which reads the tool
  descriptions and routes to exactly one tool by its description. The new tools are drawn in a
  different shade to show "this video added three by writing three functions and one list line". A
  caption warns: keep descriptions tight and the surface small, too many or vague tools degrade
  selection.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us write the last tool in isolation: a BMI helper. BMI is weight in kilograms divided by height
in meters squared. It is a common informational question for a medical assistant, so it is a natural
tool, and it shows the discipline of a good tool: it is deterministic, returns a clean value, and
handles bad input (a zero or negative height) by returning a sentinel instead of crashing. We test a
normal case and the zero-height case.

<!-- on camera: fill this live. Point out the sentinel return (-1.0) for bad height: a tool reports a problem, it does not raise into the agent. Note BMI is informational, not a diagnosis. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def bmi(weight_kg: float, height_m: float) -> float:
    """Compute body mass index (kg / m^2). Returns -1.0 for a zero or invalid height."""
    if height_m is None or height_m <= 0:
        return -1.0
    return round(weight_kg / (height_m * height_m), 1)

print(bmi(70, 1.75))   # 22.9
print(bmi(70, 0))      # -1.0, invalid height handled cleanly
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (all three into graph.DEFAULT_TOOLS)

```markdown
Now we finish the app delta. In `graph.py` we import the new `utilities` module and extend the SAME
`DEFAULT_TOOLS` list to hold all five tools: `web_search`, `file_search`, `utilities.calculator`,
`utilities.now`, `utilities.bmi`. `build_agent` and `run_agent` do not change; they just pass the
longer list. We ask three questions and watch the agent route each to the right tool.

<!-- on camera: this is the finished after/app DEFAULT_TOOLS. Show three questions routing to three different tools. The agent and its signature are untouched. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this mirrors the finished after/app graph.DEFAULT_TOOLS):

```python
DEFAULT_TOOLS = [web_search, file_search, calculator, now, bmi]

print(run_with_tools("What is 17 * 23?", tools=DEFAULT_TOOLS))
print(run_with_tools("What is the date and time right now?", tools=DEFAULT_TOOLS))
print(run_with_tools("My weight is 80 kg and my height is 1.8 m. What is my BMI?", tools=DEFAULT_TOOLS))
```

## Cell 19 - Markdown: Wrap-up and bridge to Video 9

```markdown
## Wrap-up

MedAssist now has five tools. We proved the architecture pays off: each new tool was a plain Python
function plus one line in `graph.DEFAULT_TOOLS`. More importantly, we used tools the right way: we
handed the model the jobs it is bad at (exact arithmetic, the current time, a fixed formula) so the
agent is reliable instead of confidently wrong.

A few things worth keeping in mind:
- Offload to deterministic tools for anything that must be exact. An LLM pattern-matches math and
  cannot know the current time; tools compute the real answer every run. Studies show tool access
  cuts arithmetic errors by several-fold.
- A tool's docstring IS its interface to the model. Keep it short and specific; the model picks the
  tool from the description. Vague or overlapping descriptions cause wrong-tool selection.
- More tools is not better. A large or redundant tool surface degrades selection accuracy. Add tools
  deliberately, and split into separate agents if the surface gets big (Module 6 does exactly this).
- Tools should be deterministic, return a clean string or value, and report errors as data, not as
  exceptions. `calculator` returns an "Error: ..." string and `bmi` returns -1.0 for bad height, so
  a bad call never crashes the run, the agent reads the problem and can recover.
- `bmi` is informational, not diagnostic. A number is fine; an interpretation ("you are obese") is
  the diagnosis line MedAssist must not cross. That is exactly what the next video defends.

Next video: the agent will happily attempt a diagnosis or follow a jailbreak. We add input and
output guardrails so MedAssist stays informational, not diagnostic, no matter what it is asked.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (add tools cheaply; offload deterministic jobs to tools)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`graph.DEFAULT_TOOLS`, `graph.build_agent`, `tool_spec`, new `tools/utilities.py` with `calculator`, `now`, `bmi`)
- [ ] Colab setup: install + imports + key/getpass + agent builder, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`why-tools-not-the-model.mmd`, `tool-list-grows.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain demos (cells 6, 13) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (plain functions, no app import); Beat 4 advances MedAssist (extends `graph.DEFAULT_TOOLS`)
- [ ] Beat 4 references the prior app artifact by exact name (`graph.DEFAULT_TOOLS`, `web_search`, `file_search`)
- [ ] app_artifact_in / app_artifact_out stated (in = agent `graph.run_agent` + `DEFAULT_TOOLS` = web_search, file_search + `tool_spec`; out = `tools/utilities.py` registered into the same `DEFAULT_TOOLS`)
- [ ] Slides outline present (two groups: why tools not the model, the tool list grows cheaply)
- [ ] No dataset this video (the tools need no corpus; probes are hand-written questions)
- [ ] All library versions pinned to web-verified current stable (langgraph 1.2.6, langgraph-prebuilt 1.1.0, litellm 1.89.3, openai 2.43.0; install line unpinned by design)
- [ ] Recording timing reasonable for one video (~32 min, within 20-40)
- [ ] Bridges to next video in wrap-up (guardrails)
- [ ] before/app == video 7 after/app, byte-for-byte (the agent with mem0, DEFAULT_TOOLS = web_search + file_search)
- [ ] after/app is a FULL runnable copy adding `tools/utilities.py` + the extended `DEFAULT_TOOLS`
- [ ] Stack alignment: OpenAI via LiteLLM, LangGraph react agent; no Bedrock/SageMaker on the main path
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent - create_react_agent (from langgraph.prebuilt) builds a full ReAct agent graph; tools are passed as a list and the agent loops calling tools until a stop condition. Confirms the import path and the plain-function tool list this video extends.
2. https://docs.langchain.com/oss/python/langchain/tools - A LangChain/LangGraph tool can be a plain Python function; the function name, docstring, parameters, and return value are what the LLM uses to decide WHEN to call the tool and HOW. This is why each utility needs a tight one-line docstring.
3. https://pypi.org/project/langgraph/ - langgraph current stable is 1.2.6 (uploaded June 18 2026); langgraph-prebuilt is 1.1.0 (May 12 2026). create_react_agent from langgraph.prebuilt is still the prebuilt helper.
4. https://pypi.org/project/litellm/ - litellm current stable is 1.89.3 (June 2026); unified OpenAI-format interface, used as MedAssist's call layer from Module 2.
5. https://pypi.org/project/openai/ - openai current stable is 2.43.0 (June 2026); from openai import OpenAI is the client entry point.
6. https://www.codiga.io/blog/python-eval/ - eval() is unsafe for arbitrary input; the recommended safe alternative for arithmetic is parsing to an AST and walking it over a whitelist of allowed operators, never executing the raw string. This is exactly the calculator implementation.
7. https://lmfit.github.io/asteval/ - asteval and the AST-walk pattern are designed to evaluate user-supplied expressions safely, preventing arbitrary code execution; for a basic calculator a small operator whitelist over ast nodes is the minimal safe form.
8. https://www.nature.com/articles/s41746-025-01475-8 - npj Digital Medicine: LLM agents using tools for clinical calculations are far more accurate than the model alone; tool access produced a 5.5-fold and 13-fold reduction in incorrect responses (LLaMa and GPT). Grounds the medical-domain case for a BMI/calculator tool.
9. https://moveo.ai/blog/why-llm-struggle - LLMs are pattern matchers, not calculators; they predict the next token rather than compute, so they confidently fail unusual arithmetic. Motivates offloading exact math to a deterministic tool.
10. https://tinyfn.io/blog/prevent-llm-hallucinations-mcp - Deterministic tools solve a class of hallucinations by performing actual computation instead of prediction, returning the same correct result every time. Supports the "delegate the exact jobs" framing.
11. https://machinelearningmastery.com/ai-agent-tool-design-what-works-and-what-doesnt/ - Reliable agent tools are single-responsibility with tight schemas and structured error returns; a tool should return an error designed for LLM consumption rather than raising. Supports calculator's error-string and bmi's sentinel return.
12. https://arxiv.org/pdf/2401.06201 - EASYTOOL: overly long or verbose tool documentation hinders an LLM from retrieving and selecting the right tool; concise, clear tool instructions improve selection. Supports the "tight descriptions, small surface" discipline note.
13. https://www.confident-ai.com/blog/llm-agent-evaluation-complete-guide - Tool-selection accuracy (fraction of turns the agent picks the right tool) is driven by tool documentation quality; many tools with poor docs degrade performance. Supports "more is not better".
