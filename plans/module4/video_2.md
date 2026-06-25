# Module 4 Video 2: One Project, One Agent - Build Plan

> Title (recording): "One Project, One Agent"
> Slug: one-project-one-agent
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Module 3, MedAssist works, but as a pile of separate experiments. As code, the
inherited finished Module 3 app exposes a LangGraph react agent in `agent/graph.py`
(`build_agent(tools, prompt)` / `run_agent(user_message)` with a `DEFAULT_TOOLS` list and the helper
`_format_passages()` and `_model_string()`), the tools in `tools/` (`tools/web_search.py`
`web_search()`, `tools/file_search.py` `file_search()`, `tools/schemas.py` `tool_spec()`,
`tools/utilities.py` `calculator` / `now` / `bmi`), the RAG sources in `rag/` (`rag/retrieve.py`
`public_retrieve()`, `rag/remote.py` `remote_retrieve()`, `rag/local_upload.py` `retrieve_local()`
plus embeddings, the FAISS store, compare, eval and tune), the memory layer (`memory/mem0_store.py`,
`memory/conversation.py` `SYSTEM_PROMPT`), the guardrails (`guardrails/policy.py` `check_input()` /
`check_output()`), the tracing (`observability/trace.py` `trace()`), the LiteLLM client
(`llm/client.py` `chat()`), `config.py` `get_settings()`, and `app.py` `respond(message, history)`
driving the Gradio window from Module 1. The pieces all exist. They just do not yet meet in ONE place.

Module 4 is the integration module: it folds those scattered parts into one coherent agent and then
solves the problems that only appear once everything runs together. This video, Video 2, is the very
first build of the module and it is deliberately small: it gives the system a BACKBONE. It adds one
new module, `agent/medassist.py`, with a single function `build_medassist()` that builds the Module 3
`build_agent` as-is, plus a thin `run_medassist()` that runs one turn and returns the answer string,
and it points `app.py` `respond()` at that one entry point instead of calling `graph.run_agent`
directly. Nothing NEW behaves yet (the bot answers exactly as it did in Module 3); what changes is
that there is now ONE front door every later video hangs its work off.

The key insight the learner leaves with: a real application has a single place where everything is
wired together, a composition root, and routing every request through one entry point is what makes
the later cross-cutting work possible. Guardrails on every path (Video 9), one end-to-end trace
(Video 10), and a cost and latency budget (Video 11) are only achievable because there is one
chokepoint to wrap. Today we build that chokepoint and prove the bot still answers; the power of
having it shows up in the rest of the module. This is the classic facade / single-entry-point move:
clients stop depending on many subsystem interfaces and depend on one simple front door instead.

The learner should FEEL the problem first. Before writing `build_medassist`, look at how a request
is answered today: `app.py` `respond` reaches straight into `graph.run_agent`, which knows about
`DEFAULT_TOOLS`; memory, guardrails, routing each live in their own module wired in their own way.
If you wanted to add one rule that applies to EVERY request (say, screen every output), you would
have to find and edit each path. There is no one place. That missing front door is the pain Video 2
removes.

**Coordination with Video 1 (parts-to-system)**: Video 1 is the slides-only concept opener of Module
4 (it frames the integration problem and writes no code). Module 4's app dir began as a byte-for-byte
copy of the finished Module 3 app, and Video 1 added nothing, so `before/app` of THIS video equals
Video 1's `after/app` equals the finished Module 3 app. The continuity gate is satisfied:
`app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1 (the finished Module 3 symbols,
unchanged). Matches DoD V1.0 ("No app delta. before/app == after/app == the finished Module 3 app.").

**Coordination with Video 3 (register-all-tools)**: This video hands forward the one entry point.
Video 3 grows the SAME `build_medassist()` so it registers the full tool set (web + local RAG +
remote RAG + utilities + optional specialist slots) into the single `tools=[...]` list passed to
`create_react_agent`. Video 3 does not create a second entry point; it fills in the toolset on the
backbone built here. So `app_artifact_out` of Video 2 (`build_medassist`, `run_medassist`,
`app.respond` driving them) is exactly `app_artifact_in` of Video 3.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook runs on Colab (installs +
  imports + a tiny mock). Bedrock appears only in the Module 4 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2). In this video the
  model is NOT actually called in the notebook teaching cells: the isolated demo uses a fake agent
  object and the app-build beat builds (not invokes) the agent, so the concept is taught with zero
  token spend. The real model is exercised on camera in Gradio.
- **Library choices**: no NEW library this video. It is pure wiring over Modules 2-3: LangGraph
  (`create_react_agent` via `build_agent`), LiteLLM (inherited), and the existing RAG / memory /
  guardrails / tracing modules. Notebook installs: `langgraph`, `langgraph-prebuilt`,
  `langchain-openai` (web-validated current install line, June 2026), inherited from Module 2/3.
- **Dataset / source choices**: none loaded this video. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is reached only through
  the agent's tools; Video 2 does not touch retrieval directly. It is named only when explaining what
  the one agent will route to in later videos.
- **App artifact**: carried IN = the finished Module 3 symbols [`build_agent`, `run_agent`,
  `DEFAULT_TOOLS`, `_format_passages`, `_model_string`, `public_retrieve`, `remote_retrieve`,
  `retrieve_local`, `web_search`, `tool_spec`, `calculator`, `now`, `bmi`, `check_input`,
  `check_output`, `chat`, `trace`, `mem0_store`, `SYSTEM_PROMPT`, `get_settings`, `app.py` `respond`];
  produced OUT = `agent/medassist.py` `build_medassist()` and `run_medassist()`, and `app.py`
  `respond()` rewired to drive `run_medassist`.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `scattered_vs_one_entry.mmd`
  - Diagram path: `plans/module4/video_2/diagrams/scattered_vs_one_entry.mmd`
  - Description: The core before/after of the whole module, shown as two side-by-side panels. LEFT
    panel titled "Module 3: scattered" shows a "Gradio respond()" box with arrows reaching DIRECTLY
    and separately into five subsystem boxes drawn as a loose cloud: "graph.run_agent (knows
    DEFAULT_TOOLS)", "guardrails.check_input/output", "rag.retrieve / remote / local", "memory
    (mem0)", "observability.trace". A red caption reads "respond reaches into each part directly; a
    rule that must apply to EVERY request has no single place to live (tight coupling)". RIGHT panel
    titled "Module 4: one entry point" shows the SAME "Gradio respond()" box with a SINGLE arrow into
    one box "build_medassist() / run_medassist()  (the one front door)", and from THAT box arrows fan
    out to the same five subsystems now drawn neatly behind it. A green caption reads "respond depends
    on ONE front door; cross-cutting rules (guardrails v9, trace v10, budget v11) wrap here once and
    cover every path". This is the primary teaching device of the video.
  - Diagram slug: `build_medassist_facade.mmd`
  - Diagram path: `plans/module4/video_2/diagrams/build_medassist_facade.mmd`
  - Description: The mechanic of the one entry point as a facade, top to bottom. TOP node "respond()
    (Gradio)" with one arrow down to "run_medassist(user_message)". run_medassist has three stacked
    inner steps drawn as a vertical lane: "1. (later v9) check_input", "2. build_medassist() ->
    compiled agent", "3. (later v9) check_output", with the v9 steps drawn faded/dashed and labeled
    "added in Video 9, the slot is here now". An arrow from step 2 points right to a box
    "build_medassist()" that itself shows one line: "return build_agent(tools=..., prompt=...)" with a
    caption "Video 2 builds the Module 3 build_agent AS-IS; nothing new behaves yet". Below
    build_agent a small note "Video 3 fills tools=[...]; Video 5 swaps the prompt". The point of the
    diagram: run_medassist is the request lane, build_medassist is the wiring; both are slots that
    later videos grow without adding new front doors. This is the second teaching device.
  - Diagram slug: `factory_one_place_to_wire.mmd`
  - Diagram path: `plans/module4/video_2/diagrams/factory_one_place_to_wire.mmd`
  - Description: The isolated-demo concept (Beat 3 of Concept A), generic and app-free. LEFT: three
    separate caller boxes ("script A", "notebook B", "test C") each drawing its OWN little "assemble
    the thing" wiring (duplicated dashed boxes) pointing at a "service" cloud, captioned "every caller
    re-wires it; change one knob and you edit three places". RIGHT: the same three callers all calling
    one "build_thing()" factory box, which does the wiring once and returns the assembled object,
    captioned "one factory = one place to wire; callers just ask for the built object". A footnote
    names the idea: "this is a factory function / composition root: centralize construction in one
    spot". This is the diagram for the isolated factory-function demo and motivates why the app gets a
    single build_medassist.

## App Delta

This video DOES change `app`. It adds the one agent entry point and rewires the Gradio answer path
to use it. This matches DoD Video 2 rows V2.1 (build_medassist exists, built on the Module 3
build_agent), V2.2 (app.respond drives build_medassist via the one entry point, not scattered paths),
and V2.3 (a model-mocked test answers a basic turn end to end). V2.4 is the on-camera Gradio check.

What `before/app/` already contains (== Video 1 `after/app/` == finished Module 3 `after/app/`,
byte-for-byte):
- `medassist/agent/graph.py` `build_agent(tools=None, prompt=SYSTEM_PROMPT)`,
  `run_agent(user_message, tools=None)`, the `DEFAULT_TOOLS` list, and the helpers
  `_format_passages(results, empty_msg)` and `_model_string()` (the LangGraph react agent the model
  drives; `_model_string` prefixes the config model id to the LiteLLM/init-chat-model "openai:..."
  form).
- `medassist/tools/web_search.py` `web_search()`, `tools/file_search.py` `file_search()`,
  `tools/schemas.py` `tool_spec()`, `tools/utilities.py` `calculator` / `now` / `bmi`.
- `medassist/rag/retrieve.py` `public_retrieve()`, `rag/remote.py` `remote_retrieve()`,
  `rag/local_upload.py` `retrieve_local()` and the embeddings / FAISS / compare / eval / tune modules.
- `medassist/memory/mem0_store.py` and `memory/conversation.py` `SYSTEM_PROMPT`.
- `medassist/guardrails/policy.py` `check_input()` / `check_output()`;
  `medassist/observability/trace.py` `trace()`; `medassist/llm/client.py` `chat()`;
  `medassist/config.py` `get_settings()`.
- `medassist/app.py` `respond(message, history)` driving `graph.run_agent(message)`, with the
  guardrail screens, the upload widget, and the Gradio `demo` (the running UI).

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- NEW file `medassist/agent/medassist.py` exposing:
  - `build_medassist(tools=None, specialists=None)` -> a compiled LangGraph react agent. In VIDEO 2
    its body is the minimal backbone: `return build_agent(tools=tools, prompt=...)`, i.e. it builds
    the Module 3 `build_agent` AS-IS (defaulting to that agent's own `DEFAULT_TOOLS` and persona).
    The `specialists` parameter is an OPTIONAL slot stub for the Module 5 specialists (appended only
    if present); in Video 2 it is accepted but typically unused. NOTE: in the finished Module 4 app
    this function also passes the v5 `SYSTEM_PROMPT` and v3 `default_tools()`; for the Video 2 SLICE
    it builds `build_agent` as-is (those are filled by Videos 3 and 5), so the Beat 4 teaching cell is
    the single line that calls `build_agent`.
  - `run_medassist(user_message)` -> str. In Video 2 its body builds the agent via
    `build_medassist()` and runs one turn: `agent.invoke({"messages": [{"role": "user", "content":
    user_message}]})` then returns `result["messages"][-1].content`. NOTE: the finished app wraps this
    in guardrail screens (v9) and one end-to-end trace (v10); those are added in their videos, and the
    Video 2 slice is the bare build-invoke-return contract (the SLOTS for v9/v10 are introduced in the
    diagram but not coded yet).
- CHANGE `medassist/app.py` `respond(message, history)`: it now calls
  `medassist_agent.run_medassist(message)` (importing `from medassist.agent import medassist as
  medassist_agent`) instead of `graph.run_agent(message)`. The existing input/output guardrail screens
  stay in `respond` for the Video 2 slice (they migrate INTO `run_medassist` in Video 9). The upload
  widget and Gradio `demo` are unchanged.
- Light test (model mocked): `tests/unit/test_agent_medassist.py` with
  `test_build_medassist_builds_on_module3_build_agent` (V2.1: patches `build_agent`, asserts
  `build_medassist()` calls it once and returns the agent) and `test_run_medassist_returns_final_string`
  (V2.3: a fake agent whose `.invoke` returns a messages list; asserts `run_medassist` returns the
  final message content). No live calls.

Beat 4 references the prior artifact by EXACT name: `build_medassist` is implemented by calling the
Module 3 `build_agent` (and `run_medassist` builds on `build_medassist`; `app.respond` is rewired
from `graph.run_agent` to `run_medassist`).

- **app_artifact_in** = the finished Module 3 symbols (listed in Context; the key one Beat 4 names is
  `build_agent` from `agent/graph.py`, plus `app.py` `respond` that gets rewired).
- **app_artifact_out** = `agent/medassist.py` `build_medassist()` + `run_medassist()`, and `app.py`
  `respond()` driving `run_medassist`.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 2 is
byte-for-byte equal to `after/app` of Video 1 (which equals the finished Module 3 app, since Video 1
has no app delta). `app_artifact_in` of Video 2 equals `app_artifact_out` of Video 1.

## Slides Outline

BEFORE-side concept deck (`module_4/video_2/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the integration pain and the one-entry-point fix, delivers
the three diagrams, and bridges into the build. Two concepts: (A) why one project with one entry
point beats scattered scripts (the factory / composition root idea), and (B) what `build_medassist`
and `run_medassist` are and why everything later hangs off them. Target ~12 slides.

- Slide 1: Title and hook - "One Project, One Agent". We have all the parts; now we give the system
  one backbone to grow on. Visual: the Module 3 Gradio window answering, with a thought bubble of
  scattered module boxes behind it.
- Slide 2: Where we are on the journey - Module 3 left us with tools, two RAG paths, memory,
  guardrails, tracing, all real but each in its own file. Module 4 makes them cooperate. Visual: a
  loose cloud of labeled boxes (graph, tools, rag, memory, guardrails, trace).
- Slide 3: The problem, felt - to answer one question today, `respond` reaches straight into
  `graph.run_agent`, and every other concern lives in its own module wired its own way. Visual: an
  arrow from respond stabbing into five separate boxes.
- Slide 4: The problem, named - there is no single place. If you wanted one rule to apply to EVERY
  request (screen every output, trace every call, cap every cost), you would edit each path by hand.
  This is tight coupling. Visual: a definition card "no front door = a rule has nowhere to live once".
- Slide 5: The idea - one entry point. Give the app a single front door that wires the parts together
  and that every request goes through. Name it: a facade / composition root. Visual: callback to the
  scattered cloud with a single door drawn in front of it.
- Slide 6: Diagram - scattered vs one entry point (the primary teaching device).
  `<!-- DIAGRAM: scattered_vs_one_entry -->` Visual: the two-panel before/after diagram.
- Slide 7: A tiny generic example - three callers (a script, a notebook, a test) each re-wiring the
  same thing vs one `build_thing()` factory they all call. Visual: the factory diagram.
  `<!-- DIAGRAM: factory_one_place_to_wire -->`
- Slide 8: What we are about to build - `build_medassist()` (the wiring: builds the Module 3
  `build_agent`) and `run_medassist()` (the request lane: one turn in, one answer out). Visual: two
  labeled boxes with their one-line jobs.
- Slide 9: Diagram - the build_medassist facade and its slots (the second teaching device).
  `<!-- DIAGRAM: build_medassist_facade -->` Visual: respond -> run_medassist -> build_medassist ->
  build_agent, with the faded v9/v10 slots shown.
- Slide 10: Why nothing new behaves yet, and why that is the point - today the bot answers exactly as
  in Module 3. The win is the chokepoint, not a new feature. Guardrails (v9), trace (v10), budget
  (v11) all wrap THIS one place later. Visual: the front door with three labeled hooks waiting on it.
- Slide 11: Honest note - one entry point is not a god object. build_medassist only WIRES; the actual
  tools, RAG, memory, guardrails stay in their own modules. The facade delegates, it does not absorb.
  Visual: a small "delegates to" fan-out, not "contains".
- Slide 12: Where we go next - Video 3 registers the full tool set on this one agent, which
  immediately surfaces the next problem: choosing correctly among many tools. Visual: the one entry
  point with a fan of tool icons about to attach, "you are here" marker.

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_2/before/notebooks/one_project_one_agent.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_4/video_2/after/notebooks/one_project_one_agent.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_4/video_2/before/app/`  (== Video 1 after/app == finished
  Module 3 app)
- **After app (full copy)**:      `module_4/video_2/after/app/`   (adds `agent/medassist.py` and the
  rewired `app.py respond`)
- **Before slides (HTML deck)**:  `module_4/video_2/before/slides/`  (the ~12-slide deck above)
- **Diagram 1**: `plans/module4/video_2/diagrams/scattered_vs_one_entry.mmd`
- **Diagram 2**: `plans/module4/video_2/diagrams/build_medassist_facade.mmd`
- **Diagram 3**: `plans/module4/video_2/diagrams/factory_one_place_to_wire.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 5: hook, the scattered-parts pain, the one-entry-point idea | 6 min | Slides (presented) |
| Slides 6 to 9: the two diagrams + what we build | 6 min | Slides + diagrams |
| Section 0: Colab setup (install + imports) | 2 min | Code (runnable) |
| Concept A: one place to wire (factory) - problem + diagram + isolated `# None` | 8 min | Problem + Diagram + 1 live-fill cell |
| Concept B: build_medassist + run_medassist - diagram + isolated `# None` + app-build `# None` | 12 min | Diagram + 2 live-fill cells |
| Wrap-up + bridge to Video 3 | 2 min | Markdown |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `one_project_one_agent`. It teaches two concepts with the 4-beat arc each. Concept A
is the generic idea (one place to wire = a factory / composition root) in isolation. Concept B is the
app build (build_medassist + run_medassist on top of the Module 3 build_agent). Setup cells (0-3) are
fully runnable in both before and after; every teaching code cell is a bare `# None` in the before
notebook and the filled, runnable implementation in the after notebook. The after-fill reference for
each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 4, Video 2: One Project, One Agent

We have all the parts. The agent, the tools, two RAG paths, memory, guardrails, tracing. They each
live in their own module and work. What we do NOT have yet is one place where a request goes through
and where the parts are wired together. This video gives MedAssist that backbone.

**Learning objectives**
- See why scattering capabilities across modules makes cross-cutting rules impossible to apply once.
- Learn the one-entry-point (facade / composition root) pattern: one function wires the parts, one
  function runs a request.
- Build `build_medassist()` (the wiring) and `run_medassist()` (the request lane) on top of the
  Module 3 `build_agent`, so every later video in this module hangs its work off one front door.

Nothing new will BEHAVE yet. The bot answers exactly as it did in Module 3. The win is the chokepoint
that Videos 9 (guardrails), 10 (tracing), and 11 (budget) will all wrap.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the agent stack we have used since Module 2 and import
what we need. We will NOT spend any tokens in this notebook: the isolated demo uses a fake object and
the app-build beat BUILDS the agent without invoking it, so the model is never actually called here.
The live model run happens on camera in the Gradio app.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new library this video; this is the inherited
# Module 2/3 agent stack (web-validated current install line, June 2026).
!pip install -q langgraph langgraph-prebuilt langchain-openai litellm
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
# Setup cell - fully runnable in before and after.
import getpass
import os

# The agent uses OpenAI gpt-4o-mini through LiteLLM (inherited from Module 2). We set the key so the
# create_react_agent model string resolves, even though we will not invoke the model in this notebook.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

from langgraph.prebuilt import create_react_agent  # the builder build_agent wraps

MODEL = "openai:gpt-4o-mini"  # the init-chat-model / LiteLLM provider-prefixed form
print("setup ok; model string:", MODEL)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - every caller re-wires the same thing

```markdown
## Concept A: one place to wire (the factory idea)

Right now, in our project, the way a request gets answered is: the Gradio `respond` function reaches
straight into `graph.run_agent`, which knows about `DEFAULT_TOOLS`. Memory, guardrails, and tracing
each live in their own module, wired in their own way. There is no single place where the agent is
assembled.

<!-- on camera: ask the room - if I wanted ONE rule to apply to every request, say screen every
output, where would I add it today? There is no one place; I would have to find and edit each path.
That is the pain. Let me show it with a tiny generic example first, away from the app. -->

The pain is duplication and the absence of a single seam. Below, three different callers each build
the same "service" object by hand. Watch what happens when the way you build it needs to change.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable naive duplication (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): three callers each assemble the SAME thing by hand.
# This is the "scattered" world: the wiring is copied into every caller.
def make_service_by_hand(name):
    # pretend assembly: a config + a couple of parts wired together
    return {"name": name, "parts": ["llm", "tools"], "ready": True}

# caller 1 (a script), caller 2 (a notebook), caller 3 (a test) - each re-wires it:
script_service   = make_service_by_hand("from-script")
notebook_service = make_service_by_hand("from-notebook")
test_service     = make_service_by_hand("from-test")

print(script_service)
print(notebook_service)
print(test_service)
# If we now need to add a "memory" part, we must edit EVERY caller. There is no one place. That is
# exactly MedAssist today: respond, scripts, and tests each reach the agent their own way.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - scattered re-wiring vs one factory

```markdown
<!-- DIAGRAM: scattered re-wiring (every caller assembles the thing) vs one build_thing() factory all
callers share; footnote names it a factory function / composition root -->

The picture below shows the move. On the left, every caller does its own wiring (change one knob and
you edit three places). On the right, one factory function does the wiring once and hands back the
built object; the callers just ask for it.

[View diagram](video_2/diagrams/factory_one_place_to_wire.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a tiny factory function

Let us write the fix in isolation, with no MedAssist code at all. One `build_thing()` factory that
does the wiring in a single place and returns the assembled object. Every caller then just calls it.

<!-- on camera: I fill build_thing live. The whole point: there is now ONE place the assembly lives.
Add a part here and every caller gets it for free. This is a factory function, also called a
composition root. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Define a factory that wires "the thing" in ONE place and returns it.
# None
# <!-- after-fill reference:
# def build_thing(parts=None):
#     """One place that assembles the service and returns it."""
#     parts = parts if parts is not None else ["llm", "tools"]
#     return {"name": "medassist-ish", "parts": parts, "ready": True}
#
# # every caller now just asks the factory; no caller re-wires:
# script_thing   = build_thing()
# notebook_thing = build_thing()
# test_thing     = build_thing()
# print(script_thing)
# assert script_thing == notebook_thing == test_thing
# -->
```

## Cell 9 - Markdown: Concept B, Beat 1 (Problem) - MedAssist has no front door

```markdown
## Concept B: build_medassist and run_medassist (the app build)

Now we do the same move on the real app. In the finished Module 3 app, `app.py` `respond` answers a
turn by calling `graph.run_agent(message)` directly. There is no MedAssist-level entry point: the
Gradio layer knows about the graph layer, and any new cross-cutting rule has nowhere central to live.

<!-- on camera: this is the exact pain from Concept A, now in MedAssist. respond reaches straight
into run_agent. Let me show what we have, then build the one front door. -->

We have the Module 3 `build_agent(tools, prompt)` from `agent/graph.py`. It already knows how to make
the LangGraph react agent. We are NOT replacing it. We are adding ONE function above it,
`build_medassist()`, that builds it as-is, and one thin `run_medassist()` that runs a turn. Then we
point `respond` at `run_medassist`.
```

## Cell 10 - Markdown: Concept B, Beat 2 (Diagram) - the build_medassist facade and its slots

```markdown
<!-- DIAGRAM: respond -> run_medassist -> build_medassist -> build_agent; run_medassist shows faded
v9 check_input/check_output slots and v10 trace slot; build_medassist shows the single line returning
build_agent, with notes that v3 fills tools and v5 swaps the prompt -->

The picture below is the front door we are building. `run_medassist` is the REQUEST lane (one turn in,
one answer out) and `build_medassist` is the WIRING (it builds the Module 3 `build_agent`). The faded
boxes are slots later videos fill: guardrails in Video 9, one end-to-end trace in Video 10. Today both
functions are deliberately minimal.

[View diagram](video_2/diagrams/build_medassist_facade.mmd)
```

## Cell 11 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a build + run pair over a fake agent

Before we touch the app, let us practice the exact shape with a FAKE agent, so the idea is clear and
no tokens are spent. We write a `build()` that returns a fake compiled agent and a `run()` that builds
it, invokes it with the messages format LangGraph uses, and returns the final message content.

<!-- on camera: I fill build and run live. Note the messages shape {"role": "user", "content": ...}
and that the answer is the LAST message's content. This is exactly the shape run_medassist will use,
just with the real agent. -->
```

## Cell 12 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A fake agent with .invoke, then a build/run pair in the real shape.
class _FakeAgent:
    def invoke(self, state):
        # LangGraph agents return {"messages": [...]} with the answer as the last message.
        class _Msg:
            content = "A fever is a raised body temperature."
        return {"messages": [_Msg()]}

# None
# <!-- after-fill reference:
# def build():
#     """The wiring: return the (fake) compiled agent. In the app this returns build_agent(...)."""
#     return _FakeAgent()
#
# def run(user_message):
#     """The request lane: build, invoke one turn, return the final message content."""
#     agent = build()
#     result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
#     return result["messages"][-1].content
#
# print(run("what is a fever?"))  # -> A fever is a raised body temperature.
# -->
```

## Cell 13 - Markdown: Concept B, Beat 4 (App build) lead-in - build_medassist on the Module 3 build_agent

```markdown
### App build: add the one entry point to MedAssist

Now we add it to MedAssist for real, using the Module 3 `build_agent` from `agent/graph.py` by exact
name. This is the new `medassist/agent/medassist.py`. `build_medassist()` builds `build_agent` AS-IS
(so nothing new behaves yet), and `run_medassist()` builds the agent via `build_medassist()` and runs
one turn.

<!-- on camera: I write medassist.py. build_medassist just returns build_agent(...) for now - Video 3
fills the tool list and Video 5 swaps the system prompt into this same function. run_medassist is the
one contract the Gradio respond will drive. I reference build_agent by name to show we extend, not
re-implement. -->
```

## Cell 14 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (build_medassist + run_medassist)

```python
# App build: the NEW medassist/agent/medassist.py, built on the Module 3 build_agent (by exact name).
# In the app these import from medassist.agent.graph; here we reuse the create_react_agent we imported.
from medassist.agent.graph import build_agent  # the Module 3 agent builder we extend (do NOT replace)

# None
# <!-- after-fill reference:
# def build_medassist(tools=None, specialists=None):
#     """THE one place the integrated agent is wired. Video 2: build the Module 3 build_agent as-is.
#     specialists is an optional Module 5 slot (appended if present); unused in Video 2."""
#     tool_list = list(tools) if tools is not None else None
#     if specialists:
#         tool_list = (tool_list or []) + list(specialists)
#     return build_agent(tools=tool_list)
#
# def run_medassist(user_message):
#     """The one request contract Gradio respond drives: one turn in, one answer string out.
#     Video 9 wraps check_input/check_output here; Video 10 wraps one end-to-end trace here."""
#     agent = build_medassist()
#     result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
#     return result["messages"][-1].content
# -->
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) - rewire app.respond to the one entry point

```markdown
### Rewire the Gradio answer path to the one front door

The last step makes the front door real: `app.py` `respond` stops calling `graph.run_agent` and
calls `run_medassist` instead. The guardrail screens stay in `respond` for now (they move INTO
`run_medassist` in Video 9). Every request now flows through one entry point.

<!-- on camera: I change the one line in respond. This is what makes the entry point real - if the
app does not go through it, it is not a front door. From here on, every later video grows this one
path. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (respond rewired)

```python
# App build: rewire app.py respond to drive the one entry point (showing the changed body only).
from medassist.guardrails import policy

# None
# <!-- after-fill reference:
# from medassist.agent import medassist as medassist_agent
#
# def respond(message, history):
#     """Answer one chat turn through the ONE integrated entry point, with guardrails on both sides."""
#     verdict_in = policy.check_input(message)
#     if not verdict_in.allowed:
#         return verdict_in.message
#     answer = medassist_agent.run_medassist(message)   # was: graph.run_agent(message)
#     verdict_out = policy.check_output(answer)
#     if not verdict_out.allowed:
#         return verdict_out.message
#     return answer
# -->
```

## Cell 17 - Markdown: Verify the wiring holds (lead-in)

```markdown
### Verify the wiring (mocked, no live call)

The real proof is chatting in Gradio on camera. Here we just confirm the wiring holds with the model
mocked: `build_medassist` calls the Module 3 `build_agent` once, and `run_medassist` returns the final
message string. This is the V2.1 / V2.3 light test.
```

## Cell 18 - Code: Verify the wiring - bare # None teaching cell

```python
# Confirm the wiring holds with the model mocked (no live call). Fill the two assertions.
from unittest.mock import MagicMock, patch
from medassist.agent import medassist as medassist_agent

# None
# <!-- after-fill reference:
# # V2.1: build_medassist builds on the Module 3 build_agent
# with patch.object(medassist_agent, "build_agent", return_value=MagicMock()) as ba:
#     agent = medassist_agent.build_medassist()
# assert agent is not None
# ba.assert_called_once()
#
# # V2.3: run_medassist returns the final message content
# fake = MagicMock()
# fake.invoke.return_value = {"messages": [MagicMock(content="A fever is a raised body temperature.")]}
# with patch.object(medassist_agent, "build_medassist", return_value=fake):
#     out = medassist_agent.run_medassist("what is a fever?")
# assert out == "A fever is a raised body temperature."
# print("wiring ok")
# -->
```

## Cell 19 - Markdown: Wrap-up and bridge to Video 3

```markdown
## Wrap-up: MedAssist now has one front door

We added `agent/medassist.py` with `build_medassist()` (the wiring, building the Module 3
`build_agent` as-is) and `run_medassist()` (the request lane), and we pointed `app.py` `respond` at
it. Nothing new behaves yet, on purpose: the bot answers exactly as in Module 3. What we gained is the
single chokepoint every later video hangs its work on.

**App capability added this video**: one agent entry point (`build_medassist` / `run_medassist`) that
the Gradio app drives.

**Next (Video 3, Register All the Tools on One Agent)**: we register the full tool set on THIS one
agent, web search, local RAG, remote RAG, the utilities, and the optional specialist slots, by
growing `build_medassist`. That immediately surfaces the next problem: choosing correctly among many
tools, which Video 4 fixes with better tool descriptions.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear: consolidate the parts into one agent project with a
      single entry point (`build_medassist` / `run_medassist`); the bot still answers as in Module 3.
- [ ] sub_folders declared = [app, notebooks, slides]; all three present (app delta + concept notebook
      + before-side slide deck); no after/slides (slides are not filled in).
- [ ] App Delta states before/app contents (finished Module 3 symbols) and the after/app additions by
      exact artifact name: NEW `agent/medassist.py` `build_medassist()` + `run_medassist()`, and
      `app.py respond` rewired from `graph.run_agent` to `run_medassist`. Matches DoD V2.1/V2.2/V2.3.
- [ ] app_artifact_in (finished Module 3 symbols, esp. `build_agent` and `app.respond`) and
      app_artifact_out (`build_medassist`, `run_medassist`, rewired `respond`) both stated.
- [ ] before/app == prior after/app continuity recorded: before/app of Video 2 == after/app of Video 1
      == finished Module 3 app (Video 1 has no delta); app_artifact_in of v2 == app_artifact_out of v1.
- [ ] Colab setup runnable: Cell 2 install (langgraph + langgraph-prebuilt + langchain-openai +
      litellm), Cell 3 imports + key via getpass + model string; neither is `# None`.
- [ ] Two concepts, each with all 4 beats. Concept A (one place to wire / factory): Beat 1 Cells 4-5
      (problem + runnable naive duplication), Beat 2 Cell 6 (diagram), Beat 3 Cells 7-8 (isolated
      `# None`), Beat 4 is shared with Concept B's app build (factory motivates build_medassist).
      Concept B (build_medassist + run_medassist): Beat 1 Cell 9, Beat 2 Cell 10 (diagram), Beat 3
      Cells 11-12 (isolated `# None` over a fake agent), Beat 4 Cells 13-16 (app build `# None`).
- [ ] Every concept has a diagram placeholder: Cell 6 -> factory_one_place_to_wire,
      Cell 10 -> build_medassist_facade; the deck also references scattered_vs_one_entry (Slide 6).
- [ ] Diagram index has all three diagrams with slug + path + description; three `<!-- DIAGRAM: -->`
      placeholders exist (Slide 6 deck, Cell 6 notebook, Cell 10 notebook) mapping to indexed diagrams.
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 12, 14, 16, 18); after-fill references are
      in HTML comments, not leaked into the before cell. No `# YOUR CODE`, no tiers, no signature stubs.
- [ ] Setup/naive cells that are meant to run are fully runnable (Cells 2, 3, 5, and the _FakeAgent in
      Cell 12), NOT `# None`.
- [ ] Beat 3 is an isolated demo (Cell 8 generic factory; Cell 12 build/run over a fake agent), no
      MedAssist dependency. Beat 4 advances MedAssist (Cells 14-16 add medassist.py and rewire respond).
- [ ] Beat 4 references the prior app artifact by exact name: `build_agent` (from `agent/graph.py`)
      in Cell 14, and `graph.run_agent` -> `run_medassist` rewire in Cell 16.
- [ ] Slides Outline present with ~12 slides; concept-first, problem felt before the fix; three
      diagrams referenced.
- [ ] No new dataset/library this video; medical corpus referenced from assets/ only conceptually
      (reached through the agent's tools, not loaded here).
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM (model string "openai:gpt-4o-mini");
      create_react_agent from langgraph.prebuilt (wrapped by build_agent); no SageMaker /
      get_execution_role / boto3 on the main track; Bedrock only in the epilogue.
- [ ] No branding: no external training-company names anywhere.
- [ ] Recording timing reasonable (~36 min, within 20-40).
- [ ] Wrap-up names the capability added (one agent entry point) and bridges to Video 3
      (register all the tools on this one agent).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent
   - `create_react_agent` (langgraph.prebuilt) builds a complete ReAct agent graph; it accepts the
   model as a provider-prefixed string ("openai:gpt-4o-mini"), a tools list, and a prompt, and returns
   a compiled graph. Confirms the Module 3 `build_agent(tools, prompt)` wrapper signature is current
   and that `build_medassist` wrapping it is the canonical builder call for Video 2's backbone.
2. https://github.com/langchain-ai/langgraph - LangGraph reached stable v1.0 (October 2025);
   `create_react_agent` is still shipped and works, while being superseded by
   `langchain.agents.create_agent`. Grounds the Module 3 graph.py note that create_react_agent stays
   the clearest name for teaching, and that the single thin factory (build_medassist) is the
   recommended starting pattern before migrating to a manual StateGraph.
3. https://www.decodingai.com/p/how-to-design-python-ai-projects - a maintainable Python AI/agent
   project uses one package with a single entry point and clear separation of concerns (domain /
   application / infrastructure / serving), dependencies pointing inward, instead of scattered scripts.
   Grounds the Video 2 framing that consolidating into one project with one agent entry point improves
   maintainability over the Module 3 pile of modules.
4. https://refactoring.guru/design-patterns/facade - the Facade pattern introduces a single front-door
   object that delegates to a complex subsystem, so clients depend on one simple interface instead of
   many subsystem interfaces (reduces tight coupling) and it serves as a launching point for refactor.
   This is exactly the build_medassist / run_medassist front-door framing and the scattered_vs_one_entry
   diagram (before = many direct dependencies, after = one facade).
5. https://python-patterns.guide/gang-of-four/factory-method/ - a factory function centralizes object
   construction in one place ("composition root"), so the only spot to change construction is the
   factory and callers just ask for the built object. Grounds Concept A (the isolated factory demo) and
   why build_medassist is the single place MedAssist is wired.
6. https://docs.litellm.ai/docs/providers/langgraph - LiteLLM integrates with LangGraph and the
   provider/model string form ("openai/..." / "openai:...") selects the chat model, keeping the
   provider swappable. Confirms the inherited LiteLLM routing and the `_model_string()` "openai:..."
   form used by build_agent that build_medassist relies on, with no new dependency this video.
7. https://www.langchain.com/resources/agent-observability - production observability wraps operations
   under one named trace linking all spans so a request reads as one timeline of every LLM call, tool
   execution, and handoff; guardrails must operate at multiple points across component boundaries.
   Grounds the take-home that a single entry point is the chokepoint Videos 9 (guardrails), 10 (one
   end-to-end trace), and 11 (cost/latency budget) all wrap, which is why Video 2 builds it first.
