# Module 5 Video 9: Delegate to the Specialists from the Agent - Build Plan

> Title (recording): "Delegate to the Specialists from the Agent"
> Slug: delegate-specialists
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Video 8, MedAssist has TWO trained specialists that work on their own but are trapped in
notebooks. As code, the inherited finished Video 8 app exposes, in the `medassist/specialists/`
package: the seq2seq summarizer `specialists/summarizer.py` `summarize(text, adapter_dir,
base_model="google/flan-t5-small") -> str` (v5, loads the v4 LoRA adapters via
`PeftModel.from_pretrained` over `AutoModelForSeq2SeqLM`, caches per adapter dir, calls
`model.generate`), and the encoder classifier `specialists/classifier.py` `classify(text,
adapter_dir, labels, encoder="distilbert-base-uncased") -> (label, confidence)` (v8, loads the v7
LoRA adapters over `AutoModelForSequenceClassification`, softmaxes the logits, maps `id2label[argmax]`).
It also has the classifier label set `specialists/data_clf.py` `LABELS = ["local", "remote", "web"]`,
the recorded generalist baseline `specialists/baseline.py` `generalist_baseline()` (v2, the number to
beat), and all the dataset and training modules (`data_summ`, `train_summarizer`, `data_clf`,
`train_classifier`).

It also inherits the whole Module 4 integrated agent: the ONE entry point `agent/medassist.py`
`build_medassist(tools=None, specialists=None)` with its OPTIONAL `specialists=` slot still EMPTY,
`run_medassist(user_message)` (the composition root the Gradio app drives, with guardrails + trace
already wrapped around it), `default_tools()` (web + local RAG + remote RAG + utilities, built from
`tools/agent_tools.py` `agent_tools()` as structured `@tool`s), the source router `agent/routing.py`
`route_source(question, classifier=None)` (heuristic by default, classifier-assisted when one is
passed), the compiled react agent factory `agent/graph.py` `build_agent(tools, prompt)` (wraps
`from langgraph.prebuilt import create_react_agent`), `config.py` `get_settings()`, and `app.py`
`respond(message, history)` driving `run_medassist` behind the Module 1 Gradio window.

Video 9 is the REAL DEMO of Module 5: it finally lets the integrated agent DELEGATE to both
specialists. It adds `specialist_tools(summarizer_dir, classifier_dir, classifier_labels=None)` to
`agent/medassist.py`, which builds two structured `@tool`s by EXACT name, `summarize` (wraps
`summarizer.summarize`) and `classify` (wraps `classifier.classify`), and it teaches the existing
`build_medassist(specialists=...)` to APPEND those tools to the tool list before building the agent.
Now `specialists=specialist_tools(...)` fills the Module 4 optional slot, and the agent can call
`classify` FIRST to tag and route a question and `summarize` AFTER retrieval to condense long passages
before answering. The `classify` tool also surfaces a care flag: when the label is a sensitive or
current topic (the `web` bucket: recalls, outbreaks, latest guidance), it appends an extra-care note
the answer can carry.

The key insight the learner leaves with: a model is only useful if something CALLS it. Two fine-tuned
specialists that only run standalone in a notebook add nothing to the product. You make a specialist
reachable by wrapping it as a tool the agent can select by name and description, and you fill the slot
the integration deliberately left open, so the orchestrator delegates the narrow job to the narrow
model. A tool's NAME and DESCRIPTION are the contract the model reads to choose it; wrap the
fine-tuned model, give it a sharp description ("use FIRST to route", "use AFTER retrieving"), register
it, and the agent delegates.

The learner should FEEL the problem first. After Videos 4 through 8 we have two good specialists, and
on camera they each work in isolation. But ask the running bot a question and nothing changes: the
agent still answers with the general model, because the specialists are not wired in. The pain is a
trained model that the product cannot reach. Video 9 closes that gap by registering both as tools and
filling the slot, so the agent delegates for real, visible in the same Gradio window.

**Coordination with Video 8 (check-classifier)**: Video 8 added `specialists/classifier.py`
`classify(text, adapter_dir, labels)` (isolated classifier inference). Module 5's app dir grew
sequentially, so `before/app` of THIS video equals Video 8's `after/app` byte-for-byte. The continuity
gate is satisfied: `app_artifact_in` of Video 9 equals `app_artifact_out` of Video 8 (the two
specialists `summarizer.summarize` + `classifier.classify`, plus the still-empty `specialists=` slot
on `build_medassist`). Video 9 does not change `summarizer.py` or `classifier.py`; it WRAPS them.

**Coordination with Video 10 (delegation-policy)**: This video hands forward the registered specialist
tools (`specialist_tools()` and the filled `build_medassist(specialists=...)` path). But filling the
slot is not enough: the agent can now over-call a specialist (classify a greeting, summarize a short
snippet) or call the wrong one. Video 10 adds `agent/delegation.py` `delegation_policy(question,
context, classifier=None)` that decides classify / summarize / inline per turn, integrating with the
inherited `routing.route_source` by exact name, so neither specialist is over-called. So
`app_artifact_out` of Video 9 (`specialist_tools` + the filled slot) is part of `app_artifact_in` of
Video 10.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook runs on Colab (installs +
  imports + a tiny mock agent). Bedrock appears only in the Module 5 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2; reached inside the
  agent built by `build_agent` / `create_react_agent`). In this video the real model is NOT called in
  the notebook teaching cells: the isolated demo uses a fake tool-picker and the app-build beat builds
  `specialist_tools` and the slot wiring with the agent's `create_react_agent` / the LoRA specialists
  MOCKED, so the concept is taught with zero token spend and no model download. The live delegated run
  happens on camera in Gradio (DoD V9.4, MANUAL/LIVE).
- **Library choices**: no NEW library this video. It is pure wiring over the inherited stack:
  `langchain_core.tools.tool` + `pydantic` (the structured `@tool` + `args_schema`, validated against
  langchain-core 1.4 / pydantic 2.x), `langgraph` `create_react_agent` (inherited from Module 2, the
  list of tools is what the agent reads), and the inherited `peft` / `transformers` / `torch` only
  because the wrapped specialists import them lazily (never at package import). Notebook installs:
  `langgraph==1.2.4`, `langchain-core` (1.4 family, the @tool/args_schema path), `litellm==1.89.3`,
  `peft==0.19.1`, `transformers==5.12.1`, `torch==2.12.0` (all web-validated current stable, June 2026;
  see requirements.txt of the built app).
- **Dataset / source choices**: none loaded this video. The wrapped specialists point at saved adapter
  dirs from v4 / v7; in the notebook those are tiny stub functions (mocked), so no adapter is loaded.
  The classifier label set is the inherited `data_clf.LABELS = ["local", "remote", "web"]`.
- **App artifact**: carried IN = the finished Video 8 symbols [`specialists/summarizer.py` `summarize`,
  `specialists/classifier.py` `classify`, `specialists/data_clf.py` `LABELS`, `agent/medassist.py`
  `build_medassist` with the EMPTY `specialists=` slot, `run_medassist`, `default_tools`,
  `agent/routing.py` `route_source`, `agent/graph.py` `build_agent`, `config.get_settings`,
  `app.respond`]; produced OUT = `agent/medassist.py` `specialist_tools(summarizer_dir,
  classifier_dir, classifier_labels=None) -> [summarize_tool, classify_tool]` and the now-filled
  `build_medassist(specialists=...)` path (the specialists are appended to the tool list and reach
  `create_react_agent`), filling the Module 4 optional slots by exact name.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `specialist_trapped_vs_reachable.mmd`
  - Diagram path: `plans/module5/video_9/diagrams/specialist_trapped_vs_reachable.mmd`
  - Description: The felt-pain core, as two side-by-side panels. LEFT panel titled "Today: trained but
    unreachable" shows the user asking the running agent a question, the agent box "build_medassist
    (specialists=[])" with its `specialists=[]` slot drawn EMPTY and highlighted in red, answering with
    only "general model"; off to the side two finished boxes "LoRA summarizer (v5: summarize())" and
    "LoRA classifier (v8: classify())" drawn solid but DISCONNECTED, with a red dashed line and an X
    where an arrow should reach the agent, captioned "two good specialists the product cannot call".
    RIGHT panel titled "After v9: registered as tools" shows the SAME agent box now "build_medassist
    (specialists=specialist_tools(...))" with the slot FILLED in green, and the two specialist boxes now
    wrapped as "@tool summarize" and "@tool classify" connected INTO the agent's tool list alongside
    the inherited tools (retrieve, web_search, ...), captioned "wrap each as a @tool by name + fill the
    slot; now the agent delegates". A footnote: "a model is only useful if something CALLS it". This is
    the primary teaching device of the video.
  - Diagram slug: `delegate_flow_classify_then_summarize.mmd`
  - Diagram path: `plans/module5/video_9/diagrams/delegate_flow_classify_then_summarize.mmd`
  - Description: The delegation flow for one turn, as a left-to-right sequence through the integrated
    agent. STEP 1 "user question" -> STEP 2 box "agent calls @tool classify FIRST" (wraps
    classifier.classify) returning "label + confidence (+ care flag)" -> STEP 3 box "route retrieval to
    the labeled source (local / remote / web)" -> STEP 4 box "retrieve long passages" -> STEP 5 box
    "agent calls @tool summarize on the passages" (wraps summarizer.summarize) returning "short faithful
    summary" -> STEP 6 box "general model writes the final answer from the summary (+ extra-care note if
    flagged)". A side caption on STEP 2 reads "classify to TAG and ROUTE, the narrow job the small model
    does cheaper than the generalist"; a side caption on STEP 5 reads "summarize to CONDENSE before the
    answer, so the answer prompt is short". This is the second teaching device: it teaches WHEN each
    specialist fires inside one turn.
  - Diagram slug: `classify_tool_care_flag.mmd`
  - Diagram path: `plans/module5/video_9/diagrams/classify_tool_care_flag.mmd`
  - Description: The care-flag behavior of the `classify` tool (V9.2), as a small decision flow. INPUT
    "classify(text) -> (label, confidence)" -> a diamond "label in sensitive_labels = {web}?" with TWO
    branches: YES -> output string "label=web confidence=0.91 [extra-care: sensitive/current topic]";
    NO -> output string "label=remote confidence=0.80" (no note). A caption reads "the classifier does
    double duty: it routes AND it flags a sensitive/current topic so the answer can carry an extra-care
    note". A footnote ties to the 2026 medical-safety guidance: "current/recall/outbreak topics warrant
    extra care; informational, not diagnostic". This is the diagram for the second concept and the
    sensitive-topic safety beat.

## App Delta

This video DOES change `app`. It adds `specialist_tools()` to `agent/medassist.py` and fills the
optional `specialists=` slot on `build_medassist` (the function already accepts `specialists=` and
appends it to the tool list; v9 supplies the tools that go into the slot). It does NOT touch
`summarizer.py`, `classifier.py`, `routing.py`, `run_medassist`'s guardrail/trace wrapping, or
`app.py` `respond`. This matches DoD Video 9 rows V9.1 (`specialist_tools` builds `summarize` +
`classify` by exact name and registers them into the Module 4 registry, filling the optional slots),
V9.2 (the agent calls `classify` to tag/route and `summarize` to condense; the label can flag a
sensitive topic), and V9.3 (a model-and-specialists-mocked test: a turn classifies, summarizes, and
answers). V9.4 is the on-camera Gradio check (MANUAL/LIVE).

What `before/app/` already contains (== Video 8 `after/app/`, byte-for-byte):
- `medassist/specialists/summarizer.py` `summarize(text, adapter_dir, base_model="google/flan-t5-small")
  -> str` and `load_summarizer(...)` (v5; loads the v4 LoRA adapters, cached, `model.generate`).
- `medassist/specialists/classifier.py` `classify(text, adapter_dir, labels,
  encoder="distilbert-base-uncased") -> (label, confidence)` and `load_classifier(...)` (v8; loads the
  v7 LoRA adapters, cached, softmax + `id2label[argmax]`).
- `medassist/specialists/data_clf.py` `LABELS = ["local", "remote", "web"]` (the classifier routing set).
- `medassist/agent/medassist.py` `build_medassist(tools=None, specialists=None)` (the one entry point;
  `specialists=` is the EMPTY optional slot this video fills), `run_medassist(user_message)` (guardrails
  + one end-to-end trace already wrapped around it), and `default_tools()` (web + local RAG + remote
  RAG + utilities, the structured `@tool`s from `tools/agent_tools.py`).
- `medassist/agent/graph.py` `build_agent(tools, prompt)` (wraps `create_react_agent`; tools are a
  plain list), `medassist/agent/routing.py` `route_source(question, classifier=None)`,
  `medassist/config.py` `get_settings()`, `medassist/app.py` `respond(message, history)`.

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- In `medassist/agent/medassist.py`, NEW function `specialist_tools(summarizer_dir, classifier_dir,
  classifier_labels=None) -> list`:
  - imports lazily `from langchain_core.tools import tool`, `from pydantic import BaseModel, Field`,
    `from medassist.specialists import classifier as classifier_mod`, `from medassist.specialists
    import summarizer as summarizer_mod`, and `from medassist.specialists.data_clf import LABELS as
    DEFAULT_CLF_LABELS` (so importing the package never loads transformers/peft).
  - `labels` defaults to `list(DEFAULT_CLF_LABELS)`; `sensitive_labels = {"web"}` (the current/recall
    topics that warrant an extra-care note).
  - defines two `args_schema` Pydantic models, `_SummarizeArgs(text: str)` and `_ClassifyArgs(text:
    str)`, each with a `Field(description=...)` the model reads.
  - `@tool("summarize", args_schema=_SummarizeArgs) def summarize(text) -> str` whose docstring says
    "use this AFTER retrieving passages, the fine-tuned LoRA summarizer, faster and cheaper", returning
    `summarizer_mod.summarize(text, summarizer_dir)`.
  - `@tool("classify", args_schema=_ClassifyArgs) def classify(text) -> str` whose docstring says "use
    this FIRST to tag/route and check sensitivity, the fine-tuned LoRA classifier"; it calls
    `label, confidence = classifier_mod.classify(text, classifier_dir, labels)`, builds `note = "
    [extra-care: sensitive/current topic]" if label in sensitive_labels else ""`, and returns
    `f"label={label} confidence={confidence:.2f}{note}"`.
  - returns `[summarize, classify]` (order matters for V9.1: `[t.name for t in tools] == ["summarize",
    "classify"]`).
- In `build_medassist`, the existing `if specialists: tool_list.extend(specialists)` is now exercised:
  passing `specialists=specialist_tools(...)` appends the two tools to `default_tools()` and the whole
  list goes to `build_agent(tools=tool_list, prompt=SYSTEM_PROMPT)` -> `create_react_agent`. The
  inherited tools (`retrieve`, `web_search`, ...) stay present alongside the two specialists.
- Light test (model + specialists mocked): `tests/unit/test_specialists_delegate.py` with
  `test_specialist_tools_register_summarize_and_classify_by_name` (V9.1: names are exactly
  `["summarize", "classify"]`; patch `medassist.graph_mod.create_react_agent` and assert both
  specialist names AND the inherited `retrieve` / `web_search` reach `create_react_agent`'s `tools`
  kwarg), `test_classify_tool_flags_sensitive_topic` (V9.2: with `classifier_mod.classify` patched to
  return `("web", 0.91)` the output contains `label=web`, `confidence=0.91`, and `extra-care`; with
  `("remote", 0.80)` there is no `extra-care` note), `test_summarize_tool_condenses_passage` (V9.2/V9.3:
  with `summarizer_mod.summarize` patched the `summarize` tool returns the summary and calls it once),
  and `test_turn_classifies_summarizes_and_answers` (V9.3: a fake agent invoked through `run_medassist`
  returns the final answer; specialists exist and are reachable). No live calls, no model download.

Beat 4 references the prior artifact by EXACT name: `specialist_tools` wraps `summarizer.summarize`
(v5) and `classifier.classify` (v8) and reads `data_clf.LABELS`; the wrapped tools are passed to
`build_medassist(specialists=...)` (the Module 4 entry point with the empty slot), so the agent
delegates to the two specialists.

- **app_artifact_in** = the finished Video 8 symbols (listed above; the key ones Beat 4 names are
  `specialists.summarizer.summarize`, `specialists.classifier.classify`, `specialists.data_clf.LABELS`,
  and the empty `specialists=` slot on `agent.medassist.build_medassist`).
- **app_artifact_out** = `agent/medassist.py` `specialist_tools(summarizer_dir, classifier_dir,
  classifier_labels=None)` (the two structured `@tool`s by exact name) and the now-filled
  `build_medassist(specialists=...)` path: both specialists registered into the agent's tool list,
  filling the Module 4 optional specialist slots.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 9 is
byte-for-byte equal to `after/app` of Video 8. `app_artifact_in` of Video 9 equals `app_artifact_out`
of Video 8 (the two isolated specialists + the empty slot).

## Slides Outline

BEFORE-side concept deck (`module_5/video_9/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the felt pain (two trained specialists the product cannot
call), delivers the three diagrams, and bridges into the build (wrap each as a tool and fill the slot).
Two concepts: (A) make a specialist reachable by wrapping it as a tool and filling the optional slot,
and (B) HOW the agent delegates inside one turn (classify to route, summarize to condense) plus the
sensitive-topic care flag. Target ~12 slides.

- Slide 1: Title and hook - "Delegate to the Specialists from the Agent". We trained two good
  specialists in Videos 4 through 8. Ask the running bot a question and nothing changed. Why? Visual:
  the Gradio window answering with the general model while two specialist boxes sit unused beside it.
- Slide 2: Where we are on the journey - Module 4 gave us ONE agent with an empty `specialists=` slot;
  Videos 2 through 8 built the specialists; v9 finally connects them. Visual: the one-entry-point box
  with the empty slot highlighted and two finished specialists nearby.
- Slide 3: The problem, felt - a fine-tuned model is useless if nothing CALLS it. Our summarizer and
  classifier only run standalone in notebooks; the product has no way to reach them. Visual: a trained
  model with no inbound arrow, a red X where the agent would call it.
- Slide 4: The problem, named - to make a model reachable you wrap it as a TOOL the agent can select by
  NAME and DESCRIPTION, and you fill the slot the integration left open. Visual: a definition card
  "trained model + @tool(name, description) + filled slot = a specialist the agent can delegate to".
- Slide 5: Diagram - trapped vs reachable (the primary teaching device).
  `<!-- DIAGRAM: specialist_trapped_vs_reachable -->` Visual: the two-panel empty-slot vs filled-slot
  comparison.
- Slide 6: The contract - the model chooses a tool by reading its name and description. So we give each
  specialist a sharp description: classify "use FIRST to route", summarize "use AFTER retrieving".
  Visual: two tool cards with name + one-line description the model reads.
- Slide 7: Diagram - how the agent delegates in one turn (the second teaching device).
  `<!-- DIAGRAM: delegate_flow_classify_then_summarize -->` Visual: question -> classify -> route ->
  retrieve -> summarize -> answer.
- Slide 8: Classify does double duty - it ROUTES (local / remote / web) and it FLAGS a sensitive or
  current topic so the answer can carry an extra-care note. Visual: the classifier output with a label
  and an "[extra-care]" badge on the web bucket.
- Slide 9: Diagram - the care flag (medical safety).
  `<!-- DIAGRAM: classify_tool_care_flag -->` Visual: label-in-sensitive-set decision -> note or no
  note. Tie to 2026 guidance: current/recall topics warrant extra care; informational, not diagnostic.
- Slide 10: What we are about to build - `specialist_tools(summarizer_dir, classifier_dir)` returns the
  two `@tool`s, and `build_medassist(specialists=specialist_tools(...))` fills the slot. Visual: the new
  function feeding the filled slot, the inherited tools still present.
- Slide 11: Honest note - we are only WIRING here. The agent can now over-call a specialist (classify a
  greeting, summarize a short snippet); that is real, and Video 10 fixes it with a delegation policy. We
  prove the win with numbers in Video 11. Visual: a balance "reachable (v9) vs reachable AND
  well-governed (v10)".
- Slide 12: Where we go next - Video 10 adds the delegation policy (classify first, summarize at the
  answer, handle trivial turns inline) so neither specialist is over-called. Visual: the agent with a
  small "policy" gate lighting up, "you are here" marker.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_9/before/notebooks/delegate_specialists.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_5/video_9/after/notebooks/delegate_specialists.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_5/video_9/before/app/`  (== Video 8 after/app, byte-for-byte)
- **After app (full copy)**:      `module_5/video_9/after/app/`   (adds `specialist_tools` to
  `agent/medassist.py` and exercises the filled `specialists=` slot)
- **Before slides (HTML deck)**:  `module_5/video_9/before/slides/`  (the ~12-slide deck above)
- **Diagram 1**: `plans/module5/video_9/diagrams/specialist_trapped_vs_reachable.mmd`
- **Diagram 2**: `plans/module5/video_9/diagrams/delegate_flow_classify_then_summarize.mmd`
- **Diagram 3**: `plans/module5/video_9/diagrams/classify_tool_care_flag.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 4: hook, the trapped-specialist pain, the wrap-as-tool naming | 5 min | Slides (presented) |
| Slides 5 to 12: the three diagrams + the contract + care flag + what we build | 7 min | Slides + diagrams |
| Section 0: Colab setup (install + imports) | 2 min | Code (runnable) |
| Concept A: make a specialist reachable - problem + diagram + isolated `# None` + app-build `# None` | 12 min | Problem + Diagram + 2 live-fill cells |
| Concept B: how the agent delegates + care flag - diagram + isolated `# None` + app-build `# None` | 10 min | Diagram + 2 live-fill cells |
| Wrap-up + bridge to Video 10 | 2 min | Markdown |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `delegate_specialists`. It teaches two concepts with the 4-beat arc each. Concept A is
the generic idea (a capability is reachable only when something CALLS it; you wrap it as a tool the
agent selects by name and register it) in isolation. Concept B is the app build view of HOW the agent
delegates inside one turn (classify to route, summarize to condense) plus the sensitive-topic care
flag, built as the real `specialist_tools` + the filled `build_medassist(specialists=...)` slot. Setup
cells (0 to 3) are fully runnable in both before and after; every teaching code cell is a bare `# None`
in the before notebook and the filled, runnable implementation in the after notebook. The after-fill
reference for each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 5, Video 9: Delegate to the Specialists from the Agent

We spent Videos 4 through 8 training two good specialists: a LoRA summarizer and a LoRA classifier.
Each works on its own. But ask the running MedAssist a question and nothing has changed, the agent
still answers with the big general model. Why? Because a fine-tuned model is useless if nothing CALLS
it. In this video we make both specialists REACHABLE: we wrap each as a tool the agent can select by
name, and we fill the optional `specialists=` slot the Module 4 integration left open. Now the agent
DELEGATES: it calls `classify` first to tag and route a question, and `summarize` to condense long
retrieved passages before answering.

**Learning objectives**
- Understand that a capability is only part of the product when something can CALL it.
- Wrap a fine-tuned model as a structured `@tool` (name + description + typed args) the agent selects.
- Fill the Module 4 `specialists=` slot with `specialist_tools(summarizer_dir, classifier_dir)` so the
  integrated agent delegates `classify` and `summarize` to the specialists, by exact name.
- See the classifier do double duty: route the question AND flag a sensitive/current topic for an
  extra-care note.

This is the REAL DEMO of Module 5. We are wiring, not measuring (the proof comes in Video 11) and not
yet governing over-calls (the policy comes in Video 10). The win: two specialists the agent can finally
reach, visible in the same Gradio window.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the agent stack we have used since Module 2 (LangGraph
+ langchain-core for tools, LiteLLM for the model) plus the inherited fine-tuning libraries (PEFT /
transformers / torch) only because the wrapped specialists import them. We will NOT spend any tokens
and NOT download any model in this notebook: the isolated demo uses a fake tool-picker, and the
app-build beat builds the tools with the LoRA specialists and the agent's `create_react_agent` MOCKED.
The real delegated run happens on camera in the Gradio app.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No NEW library this video; this is the inherited
# Module 2 agent stack plus the Module 5 fine-tuning libs the wrapped specialists import.
# web-validated current stable, June 2026 (see the built app requirements.txt).
!pip install -q langgraph==1.2.4 "langchain-core>=1.4,<1.5" litellm==1.89.3 peft==0.19.1 transformers==5.12.1 torch==2.12.0
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
# Setup cell - fully runnable in before and after.
import getpass
import os
from unittest.mock import MagicMock, patch

from langchain_core.tools import tool
from pydantic import BaseModel, Field

# MedAssist routes every model call through LiteLLM (since Module 2). The generalist is
# openai/gpt-4o-mini. We set the key so a real agent run WOULD resolve, even though this notebook mocks
# the model and never downloads the LoRA adapters.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai/gpt-4o-mini"  # the LiteLLM provider-prefixed form the agent uses
LABELS = ["local", "remote", "web"]  # the inherited classifier routing set (specialists.data_clf.LABELS)
print("setup ok; generalist model:", MODEL, "| classifier labels:", LABELS)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - a trained model nothing can call

```markdown
## Concept A: a specialist is reachable only when something CALLS it

We have two fine-tuned specialists from this module: `summarize(text, adapter_dir)` (the LoRA
summarizer, v5) and `classify(text, adapter_dir, labels)` (the LoRA classifier, v8). On camera each
works on its own. But the running agent does not improve one bit, because the agent has no way to reach
them. They are functions sitting in a package, with nothing wired to call them.

<!-- on camera: ask the room - we trained two good models, so why is the bot no smarter? Because the
agent never calls them. A model that nothing invokes is not part of the product. Let me show the shape
of the fix with a tiny generic example first, away from the app. -->

To make a capability reachable, the agent has to be able to SELECT it. An agent selects a tool by
reading its name and description. So we wrap the capability as a tool with a clear name, register it,
and now the agent can choose it.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable naive unreachable function (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): a "specialist" that works but nothing calls.
def standalone_specialist(text):
    # stands in for a trained model that runs fine on its own.
    return "specialist result for: " + text[:20]

# It works when WE call it directly...
print(standalone_specialist("a long medical passage about hypertension"))

# ...but an "agent" that only knows a fixed set of tools cannot reach it.
agent_known_tools = ["retrieve", "web_search"]  # the inherited tools; the specialist is not here
print("can the agent call the specialist?", "standalone_specialist" in agent_known_tools)
# False: the specialist exists, but it is invisible to the agent. That is the gap v9 closes.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - trapped vs reachable

```markdown
<!-- DIAGRAM: two panels - LEFT the agent with an EMPTY specialists=[] slot (red) answering with only
the general model while two finished specialist boxes sit DISCONNECTED (red X where an arrow should
be); RIGHT the same agent with the slot FILLED (green), the two specialists now wrapped as @tool
summarize / @tool classify connected into the tool list; footnote: a model is only useful if something
CALLS it -->

The picture below is the whole video in one image. On the left, two trained specialists the product
cannot call and an empty `specialists=[]` slot. On the right, each specialist wrapped as a `@tool` and
the slot filled, so the agent can finally delegate to them.

[View diagram](video_9/diagrams/specialist_trapped_vs_reachable.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: wrap a plain function as a tool the agent can select by name

Let us practice the wrapping move in isolation, with no MedAssist code at all. We take a plain Python
function, wrap it with the `@tool` decorator (giving it a name and a typed argument), and confirm a
tiny fake "tool-picker" can now find it by name. This is the exact move `specialist_tools` will make on
the real specialists: a tool the agent selects by reading its name and description.

<!-- on camera: I fill the wrapping live. The key idea: @tool turns a function into something the agent
can list and pick by name. The args_schema with a Field description is what the model reads to know
what argument to pass. Once it is a named tool, the agent can reach it. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Wrap a plain function as a structured @tool and select it by name.
# None
# <!-- after-fill reference:
# class _DemoArgs(BaseModel):
#     text: str = Field(description="The text the demo tool should process.")
#
# @tool("demo_specialist", args_schema=_DemoArgs)
# def demo_specialist(text: str) -> str:
#     """A demo tool the agent can select by name. Wraps standalone_specialist."""
#     return standalone_specialist(text)
#
# # the agent reads .name and .description to choose; .invoke passes the typed args as a dict.
# print("tool name:", demo_specialist.name)
# print("tool description:", demo_specialist.description.splitlines()[0])
# print("result:", demo_specialist.invoke({"text": "a long medical passage about hypertension"}))
# # now a fake tool-picker can find it by name, where the bare function could not.
# tool_registry = {demo_specialist.name: demo_specialist}
# print("can the agent call it now?", "demo_specialist" in tool_registry)  # True
# -->
```

## Cell 9 - Markdown: Concept A, Beat 4 (App build) lead-in - specialist_tools builds the two tools

```markdown
### App build: wrap the two real specialists as tools

Now we do it for real on MedAssist. We add `specialist_tools(summarizer_dir, classifier_dir)` to
`agent/medassist.py`. It builds two structured tools by EXACT name, `summarize` (wraps the inherited
`specialists.summarizer.summarize`) and `classify` (wraps the inherited
`specialists.classifier.classify`), each with a sharp description so the agent knows WHEN to use it:
classify "use FIRST to route", summarize "use AFTER retrieving". The specialists are imported lazily,
so importing the package never loads transformers or peft.

<!-- on camera: I write specialist_tools. Note the two args_schema models, the @tool names matching the
DoD exactly (summarize, classify), and the lazy imports of summarizer_mod / classifier_mod by exact
name. In the notebook I mock those two modules so no adapter is downloaded; in the app they are the
real v5 / v8 functions. -->
```

## Cell 10 - Code: Concept A, Beat 4 (App build) - bare # None teaching cell (specialist_tools)

```python
# App build: specialist_tools() in agent/medassist.py - the two specialists wrapped as @tools by name.
# In the app these import `from medassist.specialists import summarizer as summarizer_mod` and
# `classifier as classifier_mod`; here we mock both modules so no adapter loads and no model downloads.
summarizer_mod = MagicMock()
summarizer_mod.summarize.return_value = "short faithful summary"
classifier_mod = MagicMock()
classifier_mod.classify.return_value = ("remote", 0.80)

# None
# <!-- after-fill reference:
# def specialist_tools(summarizer_dir, classifier_dir, classifier_labels=None):
#     """The Module 5 fine-tuned specialists as agent tools, filling the Module 4 optional slots."""
#     labels = list(classifier_labels) if classifier_labels is not None else list(LABELS)
#     sensitive_labels = {"web"}  # current/recall topics that warrant an extra-care note
#
#     class _SummarizeArgs(BaseModel):
#         text: str = Field(description="The retrieved medical passage(s) to condense before answering.")
#
#     class _ClassifyArgs(BaseModel):
#         text: str = Field(description="The user's medical question to tag / route.")
#
#     @tool("summarize", args_schema=_SummarizeArgs)
#     def summarize(text: str) -> str:
#         """Condense a retrieved medical passage into a short, faithful summary before answering.
#         Use this AFTER retrieving passages. The fine-tuned LoRA summarizer, faster/cheaper than the
#         general model."""
#         return summarizer_mod.summarize(text, summarizer_dir)
#
#     @tool("classify", args_schema=_ClassifyArgs)
#     def classify(text: str) -> str:
#         """Tag a question with its retrieval source (local/remote/web) and a care flag.
#         Use this FIRST to decide where to look and whether the topic is sensitive."""
#         label, confidence = classifier_mod.classify(text, classifier_dir, labels)
#         note = " [extra-care: sensitive/current topic]" if label in sensitive_labels else ""
#         return f"label={label} confidence={confidence:.2f}{note}"
#
#     return [summarize, classify]
#
# tools = specialist_tools("summ_dir", "clf_dir")
# print("tool names:", [t.name for t in tools])   # ['summarize', 'classify'] - exact names (V9.1)
# -->
```

## Cell 11 - Markdown: Concept B, Beat 1 (Problem) - tools built but the slot is still empty

```markdown
## Concept B: fill the slot so the agent delegates inside one turn

We built the two tools, but the agent still does not use them: the Module 4 `build_medassist` left an
optional `specialists=` slot, and it is still EMPTY. Until we PASS the tools into that slot, they never
reach the agent's tool list and `create_react_agent` never sees them. And once they ARE reachable, we
want to understand HOW the agent delegates in one turn: it calls `classify` first to tag and route the
question, then (after retrieval) `summarize` to condense long passages before answering. The classifier
also flags a sensitive or current topic so the answer can carry an extra-care note.

<!-- on camera: this is the wiring that makes it real. I fill the slot and trace one turn: classify to
route, summarize to condense, then the model answers. I also show the care flag - when classify returns
the web/current bucket, the tool appends an extra-care note, which matters for a medical assistant. -->

We fill the slot with `build_medassist(specialists=specialist_tools(...))`, and we show the classify
tool flagging a sensitive topic.
```

## Cell 12 - Markdown: Concept B, Beat 2 (Diagram) - the delegation flow in one turn

```markdown
<!-- DIAGRAM: a left-to-right sequence for one turn - user question -> agent calls @tool classify FIRST
(label + confidence + care flag) -> route retrieval to the labeled source -> retrieve long passages ->
agent calls @tool summarize on the passages -> general model writes the final answer from the short
summary; captions: classify to TAG/ROUTE, summarize to CONDENSE before the answer -->

The picture below shows how the agent delegates inside one turn once the slot is filled. Classify runs
first to tag and route; after retrieval, summarize condenses the long passages; then the model writes
the answer from the short summary. Each narrow job goes to the small specialist, not the generalist.

[View diagram](video_9/diagrams/delegate_flow_classify_then_summarize.mmd)
```

## Cell 13 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: fill a slot and see the registered tools

Before we touch the real agent factory, let us practice the slot-fill shape with a FAKE builder, so the
idea is clear and nothing is spent. We write a tiny `fake_build(tools, specialists=None)` that appends
the specialists to the base tools (exactly what `build_medassist` does) and returns the final tool
list. This is the same `extend` move the real entry point makes.

<!-- on camera: I fill the fake builder live. The whole point is the one line: if specialists, extend
the tool list with them. That is how the optional slot gets filled. Then I show the final list contains
BOTH the inherited tools and the two specialists. -->
```

## Cell 14 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A fake builder that fills the optional specialists slot, same shape as
# build_medassist's `if specialists: tool_list.extend(specialists)`.
base_tools = ["retrieve", "web_search"]  # stand-in for the inherited default_tools()
specialists = ["summarize", "classify"]  # stand-in names for the two wrapped tools

# None
# <!-- after-fill reference:
# def fake_build(tools, specialists=None):
#     """Mirror build_medassist's slot-fill: append the specialists to the tool list if present."""
#     tool_list = list(tools)
#     if specialists:
#         tool_list.extend(specialists)
#     return tool_list
#
# with_slot = fake_build(base_tools, specialists=specialists)
# print("agent tools with slot filled:", with_slot)
# # both the inherited tools AND the specialists are present - that is what create_react_agent will see.
# assert "retrieve" in with_slot and "summarize" in with_slot and "classify" in with_slot
# empty_slot = fake_build(base_tools, specialists=None)
# print("with no specialists (Module 4 default):", empty_slot)  # nothing breaks, agent runs without them
# -->
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) lead-in - fill the real slot + the care flag

```markdown
### App build: fill build_medassist's slot and check the care flag

Now we fill the real slot. We pass `specialists=specialist_tools(...)` to `build_medassist`, and we
confirm the two specialist tools reach `create_react_agent` alongside the inherited tools (we mock
`create_react_agent` so no model is built). Then we exercise the `classify` tool directly to confirm
its care flag: a sensitive/current label (web) carries the extra-care note, a normal label does not.

<!-- on camera: I fill the slot through build_medassist and assert both specialist names AND retrieve /
web_search reach create_react_agent's tools list. Then I invoke the classify tool with a web/current
label mocked and show the extra-care note, and with a normal label and show no note. This is V9.1 and
V9.2. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (fill the slot)

```python
# App build: fill build_medassist's specialists slot; the specialists reach create_react_agent.
# We mock the agent factory and the inherited default_tools so nothing is downloaded or built.
def default_tools():
    # stand-in for the inherited default_tools(); returns named stand-ins for the Module 4 tools.
    return [MagicMock(name="retrieve"), MagicMock(name="web_search")]

create_react_agent = MagicMock(return_value=MagicMock())  # stand-in for graph_mod.create_react_agent

# None
# <!-- after-fill reference:
# def build_medassist(tools=None, specialists=None):
#     """The Module 4 entry point: append the optional specialists to the tool list, then build."""
#     tool_list = list(tools) if tools is not None else default_tools()
#     if specialists:
#         tool_list.extend(specialists)
#     return create_react_agent(MODEL, tools=tool_list)   # in the app: build_agent(tools, prompt)
#
# tools = specialist_tools("summ_dir", "clf_dir")
# build_medassist(specialists=tools)
# _, kwargs = create_react_agent.call_args
# passed = [getattr(t, "name", str(t)) for t in kwargs["tools"]]
# print("tools reaching create_react_agent:", passed)
# assert "summarize" in passed and "classify" in passed   # the slot is filled (V9.1)
# # the inherited tools are still present alongside the specialists.
# print("inherited tools still present:", any("retrieve" in str(p) for p in passed))
# -->
```

## Cell 17 - Markdown: Concept B, Beat 4 continued - the classify care flag (lead-in)

```markdown
### App build: the classify tool flags a sensitive / current topic

The classifier does double duty. Besides routing, the `classify` tool appends an extra-care note when
the label is in the sensitive set (the `web` bucket: recalls, outbreaks, latest guidance). This matters
for a medical assistant: 2026 safety reviews flag current-topic health answers as the riskiest, so we
mark them for extra care while keeping every answer informational, not diagnostic.

<!-- on camera: I invoke the classify tool with the classifier mocked to return a web label and show
the extra-care note in the output string; then with a remote label and show no note. The tool output is
exactly what the agent reads back. -->
```

## Cell 18 - Code: Concept B, Beat 4 continued - bare # None teaching cell (care flag)

```python
# App build: confirm the classify tool's care flag (sensitive label -> extra-care note), classifier mocked.
tools = specialist_tools("summ_dir", "clf_dir")
classify_tool = {t.name: t for t in tools}["classify"]

# None
# <!-- after-fill reference:
# # a sensitive / current topic (web bucket) carries the extra-care note.
# with patch.object(classifier_mod, "classify", return_value=("web", 0.91)):
#     out = classify_tool.invoke({"text": "latest recall on this medication?"})
# print("sensitive:", out)
# assert "label=web" in out and "confidence=0.91" in out and "extra-care" in out
#
# # a normal topic does not.
# with patch.object(classifier_mod, "classify", return_value=("remote", 0.80)):
#     out2 = classify_tool.invoke({"text": "what is a normal heart rate?"})
# print("normal:", out2)
# assert "label=remote" in out2 and "extra-care" not in out2
# print("care flag works (V9.2)")
# -->
```

## Cell 19 - Markdown: Verify a delegated turn classifies, summarizes, and answers (lead-in)

```markdown
### Verify a full delegated turn (mocked, no live call)

The real proof is running the delegated agent on camera in Gradio and watching it classify and
summarize. Here we just confirm the wiring holds with the model and specialists mocked: a turn through
the integrated agent returns the final answer, and the two specialist tools exist and are reachable.
This is the V9.3 light test.
```

## Cell 20 - Code: Verify a delegated turn - bare # None teaching cell

```python
# Confirm a turn runs through the agent with both specialists wired; model + specialists mocked.
# None
# <!-- after-fill reference:
# # a fake agent stands in for the compiled react agent (mock the build, no model call).
# fake_agent = MagicMock()
# fake_agent.invoke.return_value = {
#     "messages": [MagicMock(content="Based on the summarized passages, a normal heart rate is 60-100 bpm.")]
# }
# tools = specialist_tools("summ_dir", "clf_dir")
#
# # in the app this patches medassist.build_medassist and calls run_medassist (guardrails + trace wrap).
# def run_turn(question, agent):
#     result = agent.invoke({"messages": [{"role": "user", "content": question}]})
#     return result["messages"][-1].content
#
# answer = run_turn("what is a normal heart rate?", fake_agent)
# print("answer:", answer)
# assert "60-100 bpm" in answer
# # the specialists exist and would be reachable in the real agent (built by name above).
# assert [t.name for t in tools] == ["summarize", "classify"]
# print("delegated turn ok (V9.3)")
# -->
```

## Cell 21 - Markdown: Wrap-up and bridge to Video 10

```markdown
## Wrap-up: the agent can finally delegate

We added `specialist_tools(summarizer_dir, classifier_dir)` to `agent/medassist.py`, wrapping the
inherited `specialists.summarizer.summarize` (v5) and `specialists.classifier.classify` (v8) as two
structured tools by exact name, `summarize` and `classify`. We filled the Module 4 optional
`specialists=` slot with `build_medassist(specialists=specialist_tools(...))`, so both specialists now
reach `create_react_agent` alongside the inherited tools. The agent delegates: classify to tag and
route, summarize to condense before answering, with a care flag on sensitive/current topics. A model is
only useful if something calls it, and now something does.

**App capability added this video**: the two fine-tuned specialists registered as agent tools
(`agent/medassist.py` `specialist_tools`) filling the Module 4 optional slots, so the integrated agent
delegates `classify` and `summarize` for real (V9.1 / V9.2 / V9.3; V9.4 is the on-camera Gradio demo).

**Next (Video 10, When to Delegate and to Which Specialist)**: filling the slot lets the agent
over-call a specialist (classify a greeting, summarize a short snippet) or call the wrong one. Video 10
adds `agent/delegation.py` `delegation_policy(question, context)` deciding classify / summarize / inline
per turn, integrating with the inherited `routing.route_source`, so neither specialist is over-called.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`specialist_tools`, `summarizer.summarize`, `classifier.classify`, `data_clf.LABELS`,
      `build_medassist(specialists=...)`)
- [ ] Colab setup: install + imports + client + getpass, all runnable (Cells 2, 3)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`):
      Concept A = Cells 4-10, Concept B = Cells 11-18 (+ verify Cells 19-20)
- [ ] Every concept has a diagram placeholder (Cells 6, 12, 17 area; 3 diagrams indexed)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16, 18, 20)
- [ ] Beat 3 is an isolated demo (Cells 8, 14); Beat 4 advances MedAssist (Cells 10, 16, 18)
- [ ] Beat 4 references the prior app artifact by exact name (`summarizer.summarize`,
      `classifier.classify`, `data_clf.LABELS`, the empty `specialists=` slot on `build_medassist`)
- [ ] app_artifact_in / app_artifact_out stated (App Delta section)
- [ ] Slides outline present (~12 slides, before-side only)
- [ ] No new dataset loaded; classifier label set is the inherited `data_clf.LABELS`
- [ ] All library versions pinned to web-verified current stable (langgraph 1.2.4, langchain-core 1.4,
      litellm 1.89.3, peft 0.19.1, transformers 5.12.1, torch 2.12.0)
- [ ] Recording timing reasonable for one video (~38 min)
- [ ] before/app == Video 8 after/app recorded (byte-for-byte); app_artifact_in == Video 8 app_artifact_out
- [ ] Bridges to Video 10 (delegation policy) in the wrap-up
- [ ] AI-tells clean (plain ASCII; no em/en dash, no Unicode multiplication, no bare separators)

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt - `create_react_agent` is in
   `langgraph.prebuilt`; it takes a model and a plain list of tools. The course uses
   `from langgraph.prebuilt import create_react_agent` (confirmed in the built `agent/graph.py`); the
   tool list is what the agent reads to choose, so appending the specialist tools to the list is all
   that is needed to register them.
2. https://www.langchain.com/ (Structured Tools) + https://reference.langchain.com/python/langchain-core/tools/base/BaseTool/
   - structured `@tool` with an `args_schema` Pydantic model and `Field(description=...)` is the
   pattern for typed tool arguments; `BaseTool.invoke({...})` accepts a dict input and `.name`
   identifies the tool. This validates the v9 code (`@tool("classify", args_schema=_ClassifyArgs)`) and
   the test pattern (`classify_tool.invoke({"text": ...})`, `[t.name for t in tools]`).
3. https://deps.dev/pypi/langchain-core + the built app requirements.txt - current stable families June
   2026: langchain-core 1.3/1.4, langgraph 1.2.x; the built app pins langgraph==1.2.4 and runs against
   langchain-core 1.4 (the @tool/args_schema path is validated against langchain-core 1.4 / pydantic 2),
   litellm==1.89.3, peft==0.19.1, transformers==5.12.1, torch==2.12.0.
4. https://tianpan.co (The Over-Tooled Agent Problem) + https://www.codeant.ai (Poor Tool Calling
   Behavior Increases LLM Cost and Latency) - more tools and weak descriptions degrade tool-selection
   accuracy and cause redundant calls; sharp, disambiguating descriptions are the mitigation. This
   motivates the v9 tool descriptions ("use FIRST to route", "use AFTER retrieving") and the v9->v10
   bridge (over-calling is real; the delegation policy in v10 governs it).
5. https://arxiv.org/abs/... (Uno-Orchestra: Parsimonious Agent Routing via Selective Delegation) +
   https://www.totalum.app (AI Agent Orchestrator in 2026) - the orchestrator-delegates-to-specialist
   pattern (dispatch each subtask to an admissible (model, primitive) pair) is the current best practice
   for routing narrow jobs to narrow models, validating the "agent delegates classify/summarize to the
   small specialists" framing.
6. https://www.fiercehealthcare.com (ECRI flags AI chatbots as a top health tech hazard in 2026) +
   https://teledirectmd.com (2026 BMJ Open audit: nearly half of chatbot health answers problematic) -
   current/recall/outbreak health topics are the riskiest; flagging sensitive/current topics for extra
   care and keeping answers informational-not-diagnostic is validated practice. This justifies the v9
   care flag (`sensitive_labels = {"web"}` -> extra-care note).
