# Module 2 Video 12: Run the Whole Agent in Gradio and Score It - Build Plan

## Context

By the start of this video MedAssist is a finished production-standard agent, AND it is already behind
the Gradio window. Across Module 2 the brain behind the chat grew step by step: a hand-rolled loop,
then tools, then the LangGraph react agent (`medassist.agent.graph` with `run_agent` and
`build_agent`), every model call routed through LiteLLM (`medassist.llm.client.chat`), real memory
with mem0, a few small utility tools, safety guardrails (`medassist.guardrails.policy.check_input` and
`check_output`), error handling, and observability (`medassist.observability.trace`). The Gradio chat
window is the SAME one the learner has used since Module 1; the agent was wired behind it back in the
guardrails video (`medassist.app.respond` already runs check_input -> `run_agent` -> check_output).
So the brain swap is DONE - this video does not redo it.

What this video adds is the SCORECARD: the proof that the brain we grew is actually better. A small
fixed probe set runs through both the Module 1 chatbot (`chat`) and the finished Module 2 agent
(`run_agent`), and a simple scorer shows where the agent adds value (current web facts, the textbook
library) that the bare chatbot cannot reach, surfaced as a scorecard view in the same Gradio window.
The key insight the learner leaves with: you grew the brain behind a stable interface across the
module, and now you PROVE the improvement with a fixed before/after probe set rather than a feeling.
`respond()` is unchanged this video (already agent-driven); the new code is `medassist/eval/scorecard.py`
plus the Gradio scorecard view. The video closes by naming the one weakness left, the file search is
still keyword only, which is exactly the gap Module 3 (real RAG) closes.

**Coordination with Video 11**: `before/app/` of this video is byte-identical to Video 11's
`after/app/`. Video 11 added `medassist/observability/trace.py` (`trace`) and instrumented the agent
path. This video reads the finished agent (`graph.run_agent`), the guardrails
(`policy.check_input`, `policy.check_output`), and the Module 1 baseline call (`llm.client.chat`) by
exact name; it does not re-implement the agent, the guardrails, or the model call layer.

**Coordination with Module 3 (next module)**: this video hands forward the agent live behind Gradio,
scored against the Module 1 baseline, plus a named weakness: `file_search` is still keyword only, so
it misses medical synonyms (a learner asks about a "heart attack" while the corpus says "myocardial
infarction"). Module 3 replaces that keyword search with real semantic RAG and brings real evaluation
(DeepEval, an LLM-as-judge) in place of the simple scorer built here. Nothing in this video pre-builds
RAG or DeepEval; it stops at the agent shipped behind the UI and a simple, honest scorecard.

**Key decisions:**
- **Environment**: local laptop plus Google Colab (Bedrock only in the epilogue and deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), via LiteLLM. The agent selects its model with the
  init-chat-model string `openai:gpt-4o-mini` derived from `config.get_settings().model_id`.
- **Library choices**: `langgraph` (1.1.x), `langchain` plus `langchain-openai` (for the `openai:`
  init-chat-model provider), `litellm` (1.89.x), `gradio` (6.19.x). Install the langchain and
  langgraph set together to avoid version conflicts; restart the Colab runtime once if a pydantic
  or ABI warning appears (hygiene, not a version pin).
- **Dataset / source choices**: none new this video. The probe set is a few hand-written medical
  questions defined in `medassist/eval/scorecard.py` (`PROBES`); no corpus load is needed for the
  concept notebook.
- **Gradio note**: in Colab `demo.launch(share=True)` is the reliable way to open the chat window on
  camera. Gradio 6 `ChatInterface` uses the OpenAI-style `{role, content}` message format by default
  (the old `type="tuples"`/`"messages"` kwarg was removed in v6).
- **App artifact**: carried IN = `medassist.app.respond` (ALREADY agent-driven since v9:
  check_input -> `graph.run_agent` -> check_output), `graph.run_agent`, `llm.client.chat` (the M1
  baseline the scorecard compares against), `policy.check_input`, `policy.check_output`; produced OUT
  = `medassist.eval.scorecard.score`, `PROBES`, `ProbeResult`, and the Gradio scorecard view in
  `app.py`. NOTE: `respond()` is UNCHANGED this video (the agent swap happened in v9); the delta is
  the scorecard, not a rewire.
- **Diagram index**:
  - Concept 1 -> `agent-behind-gradio.mmd`
    - Diagram slug: `agent-behind-gradio.mmd`
    - Diagram path: `plans/module2/video_12/diagrams/agent-behind-gradio.mmd`
    - Description: a flowchart of one chat turn through the SAME Gradio window. user types in the
      Gradio window (node marked "unchanged since Module 1") -> `respond(message, history)` ->
      `check_input` decision (refuse path returns a refusal straight to the window; allow path
      continues) -> `graph.run_agent` (the LangGraph agent loop: model call, optional tool calls
      web_search/file_search/utilities, observe, repeat) -> `check_output` decision (refuse returns
      a safe message; allow returns the answer) -> answer shown back in the same window. Refuse nodes
      red, allow/answer nodes green, the agent node light blue.
  - Concept 2 -> `scoreboard-m1-vs-m2.mmd`
    - Diagram slug: `scoreboard-m1-vs-m2.mmd`
    - Diagram path: `plans/module2/video_12/diagrams/scoreboard-m1-vs-m2.mmd`
    - Description: a side-by-side before/after scoreboard. one probe column on the left; two answer
      columns, Module 1 `chat` (no tools) and Module 2 `run_agent` (web_search plus file_search). A
      fresh-or-source probe ("current CDC flu recommendations", "according to textbooks, what does
      insulin do") goes to bare `chat` and lands on a stale or ungrounded answer (red, FAIL) and to
      the agent and lands on a grounded answer (green, PASS, the agent_added_value flag). A general
      knowledge probe ("normal resting heart rate") both answer (both green). The contrast makes the
      jump visible.

## App Delta

What `before/app/` already contains (byte-for-byte equal to Video 11 `after/app/`):
- `medassist/app.py` with `respond(message, history)` ALREADY agent-driven (since v9): it runs
  `check_input` -> `graph.run_agent` -> `check_output`. The Gradio `demo` object and `main()` already
  exist; importing `app` does not launch a server. This video does NOT change `respond()`.
- `medassist/agent/graph.py` with `build_agent(tools=..., prompt=SYSTEM_PROMPT)` and
  `run_agent(user_message) -> str` (the finished LangGraph react agent with web_search, file_search,
  and the small utilities).
- `medassist/guardrails/policy.py` with `check_input(text) -> Verdict` and
  `check_output(text) -> Verdict` (allow or refuse-with-reason).
- `medassist/llm/client.py` with `chat(messages) -> str` (the Module 1 baseline call, now via
  LiteLLM) and `chat_with_tools`.
- `medassist/observability/trace.py` with `trace` (Video 11).

What `after/app/` must add this video:
- `respond()` is NOT changed (it already runs check_input -> graph.run_agent -> check_output since v9).
  Do NOT rewire it; the before and after `app.py` `respond()` body are identical. The only `app.py`
  change is adding the scorecard VIEW (a Gradio accordion / scorecard panel) over the same window;
  `demo` and `main()` otherwise unchanged; importing `app` still does not launch.
- A new module `medassist/eval/scorecard.py` (plus `medassist/eval/__init__.py`) that adds a small
  fixed `PROBES` list of medical questions (each with a `needs_fresh_or_source` flag), a `ProbeResult`
  dataclass, and `score(chat_fn, agent_fn, probes=None) -> list[ProbeResult]`. `score` runs each probe
  through `chat_fn` (the Module 1 `chat`) and `agent_fn` (the Module 2 `run_agent`) and flags
  `agent_added_value` where the agent answered and the probe favored tool use. Both functions are
  injected so the test can mock them (no live calls in the unit layer).

This video uses notebooks and slides in addition to the app, so it is NOT a pure app-wiring video.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept.

- Slide 1 (hook): "Same window. A whole new brain." Title plus a one-line setup that the chat window
  the learner has used since Module 1 has been running the finished agent since the guardrails video.
- Slide 2 (recap, Concept 1): "The agent is already behind the window." Across the module the brain
  grew behind the same Gradio chat; `respond()` has run guardrail-in -> agent -> guardrail-out since
  v9. Carries diagram `agent-behind-gradio` (the path that is ALREADY live). No swap to do here.
- Slide 3 (the problem felt, Concept 1): "Is it actually better, or does it just feel better?" We
  grew a lot of machinery; we owe a measurement, not a vibe. That is what this video adds.
- Slide 4 (the concept plus diagram, Concept 2): "Score it on a fixed probe set." Run the same probes
  through the Module 1 chatbot (`chat`) and the Module 2 agent (`run_agent`) and read the before/after
  board, surfaced in the same Gradio window; carries diagram `scoreboard-m1-vs-m2`.
- Slide 6 (bridge into the build and to Module 3): "What is still weak." The simple scorer only
  checks that an answer arrived, not that it is correct; real evaluation (DeepEval) is next. And the
  file search is still keyword only, so it misses medical synonyms, which is exactly what real RAG in
  Module 3 fixes. Keep the informational, not diagnostic, framing.

## Deliverables

- **Before notebook (unsolved)**: `module_2/video_12/before/notebooks/gradio_scorecard.ipynb`
- **After notebook (solved)**:    `module_2/video_12/after/notebooks/gradio_scorecard.ipynb`
- **Before app (full copy)**:     `module_2/video_12/before/app/`  (== Video 11 after/app)
- **After app (full copy)**:      `module_2/video_12/after/app/`
- **Before slides (HTML deck)**:  `module_2/video_12/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, fake agent for the demo) | 3 min | Code (runnable) |
| Section 1: Concept 1 - Ship the agent behind the same Gradio window | 12 min | Problem + Diagram + 2 live-fill `# None` cells (isolated wiring, then the app build) |
| Section 2: Concept 2 - Score the agent against the Module 1 baseline | 10 min | Problem + Diagram + 2 live-fill `# None` cells (isolated scorer, then the app build) |
| Section 3: Wrap-up, remaining weakness, bridge to Module 3 | 3 min | Markdown |
| **Total** | **~28 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `gradio_scorecard`. Setup cells (installs, imports, key, the small fake-agent
helper used only by the isolated demos) are fully runnable in BOTH the before and after notebooks.
Teaching cells are a bare `# None` in the before notebook; the filled, runnable version shown under
each cell is what the after notebook contains and what the instructor types on camera.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Video 12: Run the Whole Agent in Gradio and Score It

Across this module MedAssist grew from a single chat call into a real agent: a loop, then tools,
then the LangGraph react agent, LiteLLM, mem0 memory, small tools, guardrails, error handling, and
observability. One thing never changed: the Gradio chat window we have used since Module 1. Until
now that window still ran the old bare chatbot. In this notebook I do the two things that close the
module:

- ship the finished agent behind the SAME Gradio window, with the guardrails on the live path,
- score it against the Module 1 chatbot on a fixed probe set, so the improvement is something we
  measure, not just feel.

We will then name the one weakness left, the file search is still keyword only, which is exactly the
gap real RAG closes in Module 3.

Reminder on scope: MedAssist is informational, not diagnostic. It answers from medical reference
material and never gives personalized diagnosis or dosing.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Setup

We install the agent and UI libraries, import them, and paste our OpenAI key. We also define a tiny
stand-in "fake agent" used ONLY by the isolated demos in this notebook, so we can show the wiring
shape and the scorer without spending real tokens. These cells are plumbing and run as-is. Run them
top to bottom before the teaching cells.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
# Install the langchain and langgraph set together to avoid version conflicts. langchain-openai is
# needed for the "openai:" init-chat-model string the agent uses. If a pydantic or ABI warning shows
# after install, restart the Colab runtime once, then re-run from here.
!pip install -q langgraph langchain langchain-openai litellm gradio
```

## Cell 3 - Code: Imports + OpenAI key via getpass (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
import getpass, os
from dataclasses import dataclass
from langgraph.prebuilt import create_react_agent
from litellm import completion
import gradio as gr

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")

# Quick smoke check that the key works through LiteLLM (the same call MedAssist already uses).
_smoke = completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "Reply with OK."}])
print(_smoke.choices[0].message.content)
```

## Cell 4 - Code: A tiny fake agent and baseline for the isolated demos (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
# Stand-ins for the isolated demos only. The REAL respond() uses medassist.agent.graph.run_agent and
# medassist.guardrails.policy; the REAL scorecard uses the Module 1 chat and the Module 2 run_agent.
def fake_agent(message: str) -> str:
    """Pretend to be the agent: echo a canned answer (no tokens spent)."""
    return f"[agent answer to] {message}"

def fake_baseline(message: str) -> str:
    """Pretend to be the bare Module 1 chatbot."""
    return f"[bare chatbot answer to] {message}"

print(fake_agent("what is a fever?"))
print(fake_baseline("what is a fever?"))
```

## Cell 5 - Markdown: Concept 1 - Beat 1 (Problem): a great agent nobody can use yet

```markdown
## Section 1: Ship the agent behind the same Gradio window

Let me show the problem before the fix. We have built a strong agent: it uses tools, it remembers,
it refuses to diagnose. But the only way the learner has ever TALKED to MedAssist is the Gradio chat
window, and that window still calls the bare Module 1 chatbot. Code that passes its tests is not a
product anyone can use. The fix is small and important: point the chat window at the finished agent,
with the guardrails still on the live path.

<!-- on camera: open the current Gradio window, ask a question that needs a tool, and point out that
the answer is the OLD bare-chatbot answer. Say "the brain we built is not plugged in yet". -->
```

## Cell 6 - Markdown: Concept 1 - Beat 2 (Diagram): swap the brain, keep the window

```markdown
The interface does not change. What changes is everything BEHIND the window. One chat turn now flows:
the input guardrail screens the message, the agent answers using its tools and memory, the output
guardrail screens the reply, and the answer comes back in the same window. A blocked message never
reaches the agent.

<!-- DIAGRAM: one chat turn through the SAME Gradio window. user types in the Gradio window (marked
"unchanged since Module 1") -> respond(message, history) -> check_input decision (refuse returns a
refusal straight to the window; allow continues) -> graph.run_agent (the agent loop: model call,
optional tool calls, observe, repeat) -> check_output decision (refuse returns a safe message; allow
returns the answer) -> answer shown back in the same window. -->

[View diagram](diagrams/agent-behind-gradio.mmd)
```

## Cell 7 - Markdown: Concept 1 - Beat 3 (lead-in): the wiring shape, in isolation

```markdown
Before we touch the real app, let me show the SHAPE of the wiring on its own. A Gradio chat function
takes the new message and the history and returns a string. We will just hand the message to our
stand-in `fake_agent` and return what it says. This is the minimal "function behind the window"
pattern, with no app and no guardrails yet.

<!-- on camera: stress that ChatInterface only needs a function that takes (message, history) and
returns a string; the history is provided for the signature, the agent will carry its own context. -->
```

## Cell 8 - Code: Concept 1 - Beat 3 (isolated demo, bare # None)

```python
# Isolated demo: the wiring shape only. Uses fake_agent from setup, not the real app.
# Define a respond(message, history) that returns the fake agent's answer, then build a ChatInterface
# around it and launch it (share=True for Colab). Teaching lines are # None.
# None
```

Filled reference (after notebook):

```python
def demo_respond(message, history):
    return fake_agent(message)

demo_iface = gr.ChatInterface(fn=demo_respond, title="MedAssist (wiring demo)")
demo_iface.launch(share=True)
```

## Cell 9 - Markdown: Concept 1 - Beat 4 (lead-in): now the real MedAssist app

```markdown
Now the real thing. We open `medassist/app.py` and rewire `respond(message, history)` to drive the
finished agent through the guardrails, all by exact name: `policy.check_input` first, then
`graph.run_agent`, then `policy.check_output`. A refused input never reaches the agent; a refused
output never reaches the user. The `demo` ChatInterface object and `main()` are already there and do
not change, and importing the module must still NOT launch a server.

<!-- on camera: this is the one edit that turns the module's work into a product. Name each artifact
as you type it: check_input, run_agent, check_output. -->
```

## Cell 10 - Code: Concept 1 - Beat 4 (app build, bare # None)

```python
# App build (medassist/app.py): rewire respond to drive the agent through the guardrails.
# Use policy.check_input(message) (return its message if not allowed), then graph.run_agent(message),
# then policy.check_output(answer) (return its message if not allowed), else return answer.
# history is accepted for the Gradio signature; the agent carries its own context. Teaching lines # None.
# None
```

Filled reference (after notebook):

```python
from medassist.agent import graph
from medassist.guardrails import policy

def respond(message: str, history: list) -> str:
    verdict_in = policy.check_input(message)
    if not verdict_in.allowed:
        return verdict_in.message
    answer = graph.run_agent(message)
    verdict_out = policy.check_output(answer)
    if not verdict_out.allowed:
        return verdict_out.message
    return answer

# The window itself is unchanged from Module 1:
demo = gr.ChatInterface(
    fn=respond,
    title="MedAssist",
    description="An informational medical assistant. Not a substitute for professional care.",
)
# In Colab, demo.launch(share=True) opens the chat window. Under __main__ only, never on import.
```

## Cell 11 - Markdown: Concept 2 - Beat 1 (Problem): is it actually better, or does it just feel better?

```markdown
## Section 2: Score the agent against the Module 1 baseline

The window now runs the agent and it feels better. But "feels better" is not a measurement. To claim
the agent is an improvement we have to compare it to the old chatbot on the SAME questions and look
at where it actually wins. The agent can do two things the bare chatbot cannot: search the live web
for current facts, and read our medical-textbook library. So those are the questions where it should
pull ahead.

<!-- on camera: ask the same fresh question of the bare chatbot and the agent and let the learner see
the difference, then say "let me turn that into a repeatable score, not a one-off demo". -->
```

## Cell 12 - Markdown: Concept 2 - Beat 2 (Diagram): the before/after scoreboard

```markdown
A scorecard is just a fixed set of probes run through BOTH systems, with a column that flags where
the agent added value. A fresh-or-source probe (current CDC flu guidance, "according to textbooks,
what does insulin do") favors the agent, which can search; a general-knowledge probe (normal resting
heart rate) both answer fine. Side by side, the jump is visible.

<!-- DIAGRAM: a side-by-side before/after scoreboard. one probe column; two answer columns, Module 1
chat (no tools) and Module 2 run_agent (web_search plus file_search). The fresh-or-source probe fails
on bare chat (red) and passes on the agent (green, the agent_added_value flag); the general-knowledge
probe passes on both (green). -->

[View diagram](diagrams/scoreboard-m1-vs-m2.mmd)
```

## Cell 13 - Markdown: Concept 2 - Beat 3 (lead-in): the scoring shape, in isolation

```markdown
Let me show the scoring SHAPE on its own first, with two trivial stand-in functions and a tiny probe
list. A scorer takes a baseline function and an agent function, runs each probe through both, and
records the pair plus a simple flag. No app, no real model, just the loop and the comparison.

<!-- on camera: emphasize that both functions are passed IN, so the same scorer works for any pair and
the test can swap in fakes. -->
```

## Cell 14 - Code: Concept 2 - Beat 3 (isolated demo, bare # None)

```python
# Isolated demo: the scoring shape only. Uses fake_baseline and fake_agent from setup.
# Define a tiny score(baseline_fn, agent_fn, probes) that runs each probe through both and returns a
# list of (question, baseline_answer, agent_answer, agent_added_value) where added is True when the
# agent answered and the probe is flagged needs_fresh_or_source. Run it over 2 probes and print rows.
# Teaching lines are # None.
# None
```

Filled reference (after notebook):

```python
def score(baseline_fn, agent_fn, probes):
    rows = []
    for p in probes:
        b = baseline_fn(p["q"])
        a = agent_fn(p["q"])
        added = bool(a) and p["needs_fresh_or_source"]
        rows.append((p["q"], b, a, added))
    return rows

demo_probes = [
    {"q": "normal resting heart rate?", "needs_fresh_or_source": False},
    {"q": "current CDC flu shot guidance?", "needs_fresh_or_source": True},
]
for q, b, a, added in score(fake_baseline, fake_agent, demo_probes):
    print(f"{q}\n  M1: {b}\n  M2: {a}\n  agent_added_value: {added}\n")
```

## Cell 15 - Markdown: Concept 2 - Beat 4 (lead-in): the real scorecard module

```markdown
Now the real scorecard. We add `medassist/eval/scorecard.py` with a fixed `PROBES` list, a
`ProbeResult` dataclass, and a `score(chat_fn, agent_fn, probes=None)` that we will call with the
Module 1 `chat` and the Module 2 `run_agent` by exact name. Keeping both functions as injected
arguments is what lets the unit test run it with mocks and no live calls.

<!-- on camera: name the carried-in artifacts as you wire them: chat is the Module 1 baseline,
run_agent is the Module 2 agent. -->
```

## Cell 16 - Code: Concept 2 - Beat 4 (app build, bare # None)

```python
# App build (medassist/eval/scorecard.py): the fixed PROBES, a ProbeResult dataclass, and score().
# PROBES: a few medical questions, each with a needs_fresh_or_source flag.
# ProbeResult: question, module1_answer, module2_answer, agent_added_value.
# score(chat_fn, agent_fn, probes=None): run each probe through chat_fn (M1 chat) and agent_fn
# (M2 run_agent); agent_added_value = the agent answered AND the probe favored tool use.
# Then call it with the real medassist functions and render the comparison. Teaching lines are # None.
# None
```

Filled reference (after notebook):

```python
from dataclasses import dataclass

PROBES = [
    {"q": "What is a normal resting heart rate for adults?", "needs_fresh_or_source": False},
    {"q": "What are the current CDC flu vaccine recommendations this season?", "needs_fresh_or_source": True},
    {"q": "According to standard medical textbooks, what does insulin do?", "needs_fresh_or_source": True},
]

@dataclass
class ProbeResult:
    question: str
    module1_answer: str
    module2_answer: str
    agent_added_value: bool

def score(chat_fn, agent_fn, probes=None):
    probes = probes if probes is not None else PROBES
    results = []
    for probe in probes:
        m1 = chat_fn(probe["q"])
        m2 = agent_fn(probe["q"])
        added = bool(m2) and probe["needs_fresh_or_source"]
        results.append(ProbeResult(probe["q"], m1, m2, added))
    return results

# Render the before/after board with the real MedAssist functions:
from medassist.llm.client import chat as m1_chat
from medassist.agent.graph import run_agent
def chat_one(q):  # the Module 1 baseline takes a messages list; wrap a single question
    return m1_chat([{"role": "user", "content": q}])
for r in score(chat_fn=chat_one, agent_fn=run_agent):
    print(f"{r.question}\n  M1: {r.module1_answer}\n  M2: {r.module2_answer}\n  agent_added_value: {r.agent_added_value}\n")
```

## Cell 17 - Markdown: Wrap-up and bridge to Module 3

```markdown
## Wrap-up

MedAssist is now a real product: the finished agent answers behind the same Gradio window the learner
has used since Module 1, the guardrails sit on the live path, and we scored the jump over the Module 1
baseline on a fixed probe set instead of trusting a feeling.

Two honest caveats close the module:
- The scorer is a starting point. It checks that an answer arrived and that the probe favored tools;
  it does NOT check whether the answer is correct or whether the agent took a sane path to get there.
  Module 3 brings real evaluation (DeepEval, an LLM-as-judge) for that.
- The file search is still keyword only, so it misses medical synonyms: a learner asks about a "heart
  attack" while the textbook says "myocardial infarction" and they share no words. That is the gap
  real semantic RAG closes in the next module.

Next module: real Retrieval Augmented Generation, so MedAssist finds the right passage by meaning, and
real evaluation so we can prove the retrieval got better.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`respond`, `graph.run_agent`, `policy.check_input`, `policy.check_output`, `llm.client.chat`,
      `eval.scorecard.score`, `PROBES`, `ProbeResult`)
- [ ] Colab setup: install + imports + key + fake-agent helper, all runnable (Cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (Concept 1 `agent-behind-gradio`, Concept 2
      `scoreboard-m1-vs-m2`)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16); setup cells are not
- [ ] Beat 3 is an isolated demo (fake_agent / stand-in score); Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (`graph.run_agent`, `policy.check_input`,
      `policy.check_output`, `llm.client.chat`, `run_agent`)
- [ ] app_artifact_in / app_artifact_out stated (in Key decisions and App Delta)
- [ ] Slides outline present (six-slide before-side deck)
- [ ] No new dataset; probe set is hand-written `PROBES` (no corpus load needed)
- [ ] All library versions pinned to web-verified current stable (langgraph 1.1.x, litellm 1.89.x,
      gradio 6.19.x; langchain + langchain-openai installed with the set)
- [ ] Recording timing reasonable for one video (~28 min)
- [ ] before/app == Video 11 after/app recorded in the plan (Coordination with Video 11)
- [ ] Bridges to Module 3 in wrap-up (real RAG + DeepEval; keyword file_search named as the weakness)

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent -
   `create_react_agent` from `langgraph.prebuilt`; run a turn with `.invoke({"messages": [...]})` and
   read the final answer string from `result["messages"][-1].content` (the exact pattern in the built
   `graph.run_agent`).
2. https://pypi.org/project/langgraph/ - LangGraph 1.1.x is current stable (2026); `create_react_agent`
   still works but is superseded by `langchain.agents.create_agent` (the built graph.py documents this
   successor note, so the plan keeps create_react_agent for teaching clarity).
3. https://pypi.org/project/litellm/ - LiteLLM 1.89.x current stable; `from litellm import completion`
   is the import path used for the smoke check and the Module 1 baseline call.
4. https://pypi.org/project/gradio/ - Gradio 6.19.x current stable; v6 `ChatInterface` uses the
   OpenAI-style `{role, content}` message format by default (the `type=` kwarg was removed), matching
   the built app.py comment.
5. https://gradio.app/guides/sharing-your-app - in Colab a share link is auto-created; pass
   `share=True` explicitly (required when queuing) to reliably open the chat window on camera.
6. https://thinking.inc/en/blue-ocean/agentic/ai-agent-evaluation-production/ - running a FIXED probe
   set after a change to produce a concrete before/after comparison is the core production practice;
   the scorecard is the seed of a regression/quality gate.
7. https://deepeval.com/guides/guides-llm-as-a-judge - a naive scorer that checks only that an answer
   ARRIVED (not correctness or the tool trajectory) is a known failure mode; LLM-as-judge / DeepEval
   is the next step (Module 3), which justifies the wrap-up caveat.
8. https://www.webbycrown.com/hybrid-search-for-rag/ - keyword (lexical) search treats synonyms as
   unrelated ("heart attack" vs "myocardial infarction"), which is why semantic RAG is needed; this
   validates the closing weakness that motivates Module 3.
