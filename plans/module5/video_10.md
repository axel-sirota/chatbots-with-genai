# Module 5 Video 10: When to Delegate and to Which Specialist - Build Plan

> Title (recording): "When to Delegate and to Which Specialist"
> Slug: delegation-policy
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Video 9, MedAssist has both fine-tuned specialists wired in as agent tools. As code,
the inherited Video 9 app exposes the integrated agent entry point `agent/medassist.py`
`build_medassist(tools=None, specialists=None)` and `run_medassist(user_message)` (the composition
root the Gradio app drives), plus the helper `agent/medassist.py` `specialist_tools(summarizer_dir,
classifier_dir, classifier_labels=None)` that returns the two structured `@tool` functions
`summarize` and `classify` (the LoRA summarizer and classifier, registered by EXACT name into the
optional `specialists=` slot Module 4 left open). It also has the Module 4 source router
`agent/routing.py` `route_source(question, classifier=None)` and `dispatch_retrieval(question,
classifier=None)`, the two specialist inference functions `specialists/summarizer.py` `summarize(text,
adapter_dir)` and `specialists/classifier.py` `classify(text, adapter_dir, labels)`, the classifier
label set `specialists/data_clf.py` `LABELS = ["local", "remote", "web"]`, the DeepEval harness
`rag/eval.py` `run_eval()` (from Module 3), the model layer `llm/client.py` `chat(messages)` (LiteLLM
since Module 2, default `openai/gpt-4o-mini`), `config.py` `get_settings()`, and `app.py`
`respond(message, history)` driving `run_medassist` behind the Module 1 Gradio window.

Video 9 filled the slots. But filling the slots is not the same as knowing WHEN to use each one.
Right now the specialists are available to the agent, but nothing says a trivial greeting should call
NEITHER, a routing decision wants the CLASSIFIER, and a long retrieved passage wants the SUMMARIZER
before the answer. Left to its own judgment the agent can over-call: it can classify a "hello", it can
summarize a one-line note, it can spend a specialist call on a job that did not need one. Video 10
adds the missing piece: a small, deterministic DELEGATION POLICY that decides, per turn, which
specialists to use, so neither specialist is over-called.

The key insight the learner leaves with: having a specialist is not the same as knowing when to call
it. A good agent does not reach for every tool every turn; it follows a cheap, predictable policy that
says classify-first to route, summarize-only-when-the-context-is-long, and handle trivial turns
inline with no specialist at all. A tiny deterministic gate in front of expensive tool calls is
cheaper and more reliable than asking the model to decide every time, and it integrates with the
Module 4 router by EXACT name so the fine-tuned classifier assists routing instead of the heuristic.

The learner should FEEL the problem first. With both specialists wired in (v9), the agent will happily
classify a greeting and summarize a short note, because the tools are right there. On camera that
looks like the agent "working hard", but it is wasted latency and cost on turns that needed neither
specialist, and it is exactly the over-calling the tool-calling literature warns about. Video 10 makes
that pain visible (the agent over-reaching), then fixes it with one small policy function.

**Coordination with Video 9 (delegate-specialists)**: Video 9 registered both specialists as agent
tools via `agent/medassist.py` `specialist_tools()`, filling the optional `specialists=` slot on
`build_medassist`. Module 5's app grew video by video, so `before/app` of THIS video is byte-for-byte
equal to Video 9's `after/app`. The continuity gate is satisfied: `app_artifact_in` of Video 10
equals `app_artifact_out` of Video 9 (the `specialist_tools` helper, the `summarize` / `classify`
tools, the inherited `route_source`, all unchanged). Video 10 does not change `specialist_tools` or
`build_medassist`; it adds a NEW module `agent/delegation.py` that decides WHEN those tools fire.

**Coordination with Video 11 (measure-specialist-vs-generalist)**: This video hands forward the
`agent/delegation.py` `delegation_policy()` function and its `DelegationPlan` decision object. Video
11 is the automated DeepEval comparison: it runs `specialists/compare_eval.py` `compare_specialists()`
to measure specialist-backed answers against the generalist on quality and cost. The delegation
policy is what makes the specialist-backed path honest in v11 (specialists are called only when the
policy says so, not on every turn), so the v10 policy is part of `app_artifact_in` for v11.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook runs on Colab (installs +
  imports + small mocks). Bedrock appears only in the Module 5 epilogue, never here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2; `llm.client.chat`).
  The delegation policy itself does NOT call the model: it is a small deterministic function over the
  question text and the retrieved-context length, integrating with `route_source`. In the notebook
  the classifier specialist is a tiny fake function (a lambda returning a label) so the policy is
  taught with zero token spend and no adapter load. The real specialists run on camera in Gradio
  (DoD V10.3, MANUAL/LIVE).
- **Library choices**: no NEW library this video. The policy is pure Python (`dataclasses` for the
  `DelegationPlan`, plain string checks for triviality, `len()` for context length) over the
  inherited Module 4 `agent.routing.route_source`. LangGraph / LiteLLM / PEFT are inherited and not
  re-installed for the teaching cells beyond the Module 2 model stack. Notebook installs: `litellm`
  and `langgraph` (web-validated current stable, June 2026), inherited from Modules 2 and 3.
- **Dataset / source choices**: none loaded this video. The questions used to teach the policy are a
  few short medical strings written inline (a routing question, a long-context answer, a trivial
  greeting); the real datasets and adapters arrived in videos 3 to 8 and are not reloaded here.
- **App artifact**: carried IN = the Video 9 symbols [`build_medassist`, `run_medassist`,
  `specialist_tools`, the filled `summarize` / `classify` tools, `agent/routing.py` `route_source`,
  `specialists/summarizer.py` `summarize`, `specialists/classifier.py` `classify`,
  `specialists/data_clf.py` `LABELS`, `llm/client.py` `chat`, `rag/eval.py` `run_eval`, `config.py`
  `get_settings`, `app.py` `respond`]; produced OUT = NEW `medassist/agent/delegation.py`
  `delegation_policy(question, context=None, classifier=None) -> DelegationPlan` (with the
  `DelegationPlan` dataclass), the per-turn policy that says which specialists to use.
- **Diagram index** (three concepts, three diagrams):
  - Diagram slug: `over_calling_pain.mmd`
  - Diagram path: `plans/module5/video_10/diagrams/over_calling_pain.mmd`
  - Description: The felt-pain core of the video, as two side-by-side panels showing the SAME three
    turns handled two ways. LEFT panel titled "v9: specialists wired, no policy" shows three inbound
    turns drawn as small boxes ("hi" / "what are pneumonia symptoms?" / "explain hypertension [+600
    chars retrieved]") each pointing at BOTH specialist tools ("classify" and "summarize") lit up, so
    every turn fires every tool; outbound a tall red cost bar "specialist calls: 6" and a tall red
    clock bar "wasted latency", caption "tools are right there, so the agent over-calls: it classifies
    a greeting and summarizes a one-line note". RIGHT panel titled "v10: a delegation policy decides"
    shows the same three turns each routed by a small green diamond "delegation_policy" to ONLY the
    tools it needs ("hi" -> inline, no tool; "what are pneumonia symptoms?" -> classify only;
    "explain hypertension [+600 chars]" -> classify + summarize), with a SHORT green cost bar
    "specialist calls: 3" and a short clock bar; caption "classify-first to route, summarize-only-when-
    long, trivial turns inline; neither specialist over-called". Footnote: "v10 adds the gate in front
    of the v9 tools". This is the primary teaching device of the video.
  - Diagram slug: `delegation_decision_flow.mmd`
  - Diagram path: `plans/module5/video_10/diagrams/delegation_decision_flow.mmd`
  - Description: The delegation_policy decision as a top-to-bottom flowchart (a decision tree). START
    "delegation_policy(question, context, classifier)". First decision diamond "is the turn trivial?
    (short greeting / thanks, <= 4 words)" -> YES branch to a green terminal "inline = True; no
    specialist" with note "no retrieval, no classify, no summarize". NO branch flows down to the box
    "use_classify = True" with a side note "tag and route the question". From there an arrow to
    "source = route_source(question, classifier=classifier)" with a note "when a classifier specialist
    is provided it drives routing; otherwise the Module 4 heuristic stands". Then a second decision
    diamond "is the retrieved context long? (>= 400 chars)" -> YES branch to "use_summarize = True"
    note "condense before answering", NO branch to "answer without summarizing". Both merge at a
    terminal "return DelegationPlan(use_classify, use_summarize, inline, source, reasons)". A caption
    reads "one cheap deterministic gate in front of expensive tool calls; predictable, not a per-turn
    model guess". This is the second teaching device: it teaches the exact policy logic.
  - Diagram slug: `policy_meets_router.mmd`
  - Diagram path: `plans/module5/video_10/diagrams/policy_meets_router.mmd`
  - Description: The app-level view (Beat 4 motivation), showing how delegation_policy integrates with
    the Module 4 router by EXACT name. CENTER box "agent/delegation.py delegation_policy()" (new this
    video). An arrow from it labeled "calls by exact name" to the inherited box "agent/routing.py
    route_source(question, classifier=)" (Module 4 v7). Below route_source, two outcomes: with a
    classifier present "the Module 5 classifier specialist drives the source (local / remote / web)",
    with it absent "the Module 4 heuristic stands, nothing breaks". To the right, two faded boxes the
    plan FEEDS but does not call directly: "specialists.classify (v8/v9 tool)" labeled "used when
    use_classify" and "specialists.summarize (v5/v9 tool)" labeled "used when use_summarize". A
    footnote: "the policy DECIDES; build_medassist / run_medassist still EXECUTE the tools; v10 only
    adds the decision, it does not re-wire the agent". This is the diagram for the app-build beat and
    shows the exact-name integration point.

## App Delta

This video DOES change `app`. It adds a NEW module `medassist/agent/delegation.py` whose
`delegation_policy()` decides, per turn, which specialists to use. It does NOT touch
`specialist_tools`, `build_medassist`, `run_medassist`, or `app.py` `respond` (the tools are already
wired; this video only adds the decision in front of them). It integrates with the inherited Module 4
`agent/routing.py` `route_source()` by EXACT name. This matches DoD Video 10 rows V10.1
(`delegation_policy(question, context) -> plan` deciding classify / summarize / inline, integrating
with `route_source`) and V10.2 (a mocked test: a routing question classifies, a long-passage answer
summarizes, a trivial question is handled inline with no specialist over-call). V10.3 is the on-camera
Gradio check (MANUAL/LIVE).

What `before/app/` already contains (== Video 9 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` `build_medassist(tools=None, specialists=None)`,
  `run_medassist(user_message)`, `default_tools()`, and `specialist_tools(summarizer_dir,
  classifier_dir, classifier_labels=None)` returning the structured `summarize` / `classify` tools
  (the filled Module 4 optional specialist slots).
- `medassist/agent/routing.py` `route_source(question, classifier=None)` (the Module 4 v7 source
  router: heuristic by wording, or classifier-driven when a classifier specialist is passed) and
  `dispatch_retrieval(question, classifier=None)`.
- `medassist/specialists/summarizer.py` `summarize(text, adapter_dir)`, `specialists/classifier.py`
  `classify(text, adapter_dir, labels)`, `specialists/data_clf.py` `LABELS = ["local", "remote",
  "web"]`.
- `medassist/llm/client.py` `chat(messages) -> str`, `rag/eval.py` `run_eval()`, `config.py`
  `get_settings()`, `app.py` `respond(message, history)` driving `run_medassist` behind the Gradio
  `demo`.

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- NEW file `medassist/agent/delegation.py` exposing:
  - module constants `_SUMMARIZE_MIN_CHARS = 400` (a passage long enough to be worth condensing) and
    `_INLINE_CUES = ("hello", "hi", "thanks", "thank you", "good morning", "good evening")` (short
    self-contained utterances that need no specialist).
  - a `DelegationPlan` dataclass: `use_classify` (bool), `use_summarize` (bool), `inline` (bool),
    `source` (str | None, the routed retrieval source when classification ran), `reasons`
    (list[str], short human-readable notes for the trace / on-camera read). All default to the
    no-specialist values so an empty plan is a valid "did nothing yet" state.
  - a private helper `_is_trivial(question) -> bool`: lowercases and strips the question and returns
    True for a short greeting/thanks (an inline cue inside a <= 12-char message, or a message equal to
    or starting with a cue and <= 4 words). This is the trivial-turn gate.
  - a private helper `_context_length(context) -> int`: total character length of the retrieved
    context, handling a string, a list of strings, or a list of passage dicts (summing
    `len(str(item.get("text", "")))` for dicts). This is what decides whether to summarize.
  - the public `delegation_policy(question, context=None, classifier=None) -> DelegationPlan`: if the
    turn is trivial, return a plan with `inline = True` and no specialist. Otherwise set
    `use_classify = True` and compute `source = routing.route_source(question, classifier=classifier)`
    (by EXACT name, so a provided classifier specialist drives routing and an absent one falls back to
    the heuristic). Then, when `_context_length(context) >= _SUMMARIZE_MIN_CHARS`, set
    `use_summarize = True`; otherwise leave summarization off. Each branch appends a short note to
    `plan.reasons` for the trace / on-camera read.
- Light test (mocked): `tests/unit/test_agent_delegation.py` with
  `test_routing_question_classifies` (V10.2: a normal medical question sets `use_classify`, not
  `inline`, and `source` is one of `local` / `remote` / `web`),
  `test_classifier_specialist_assists_routing` (V10.1: a provided classifier specialist drives
  `route_source`, its label wins over the heuristic), `test_long_context_answer_summarizes` (V10.2: a
  600-char context sets `use_summarize`; a short context does NOT, no over-call),
  `test_trivial_question_handled_inline` (V10.2: "hi" is `inline` with no classify and no summarize),
  and `test_context_length_counts_passage_dicts` (V10.2: a list of passage dicts is measured by their
  text so a long retrieval summarizes). No live calls, no adapter loads.

Beat 4 references the prior artifact by EXACT name: `delegation_policy` calls
`routing.route_source(question, classifier=classifier)` (the inherited Module 4 v7 source router) and
its `DelegationPlan` flags (`use_classify`, `use_summarize`) gate the inherited Video 9 `classify` /
`summarize` tools that `build_medassist(specialists=...)` already wired. The policy decides; the agent
still executes.

- **app_artifact_in** = the Video 9 symbols (listed in Context; the key ones Beat 4 names are
  `agent/routing.py` `route_source`, the Video 9 `specialist_tools` and its `summarize` / `classify`
  tools, and `specialists/data_clf.py` `LABELS`).
- **app_artifact_out** = NEW `medassist/agent/delegation.py` `delegation_policy()` (+ the
  `DelegationPlan` dataclass and the `_is_trivial` / `_context_length` helpers): the per-turn policy
  that decides which specialists to use without over-calling either.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 10 is
byte-for-byte equal to `after/app` of Video 9. `app_artifact_in` of Video 10 equals
`app_artifact_out` of Video 9.

## Slides Outline

BEFORE-side concept deck (`module_5/video_10/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the felt pain (specialists are wired but the agent
over-calls them), delivers the three diagrams, and bridges into the build (one small deterministic
delegation policy). Three concepts: (A) why having a tool is not the same as knowing when to call it
(the over-calling pain), (B) the delegation policy as a cheap deterministic decision tree
(classify-first / summarize-when-long / inline), and (C) how the policy integrates with the Module 4
router by exact name. Target ~12 slides.

- Slide 1: Title and hook - "When to Delegate and to Which Specialist". Last video we wired both
  specialists into the agent. So are we done? Visual: the Gradio window with two new tool chips
  ("classify", "summarize") glowing.
- Slide 2: Where we are on the journey - v9 filled the optional `specialists=` slot; the agent CAN
  call classify and summarize. But CAN is not SHOULD. Visual: the one-entry-point box with the slot
  now full, a question mark over "when?".
- Slide 3: The problem, felt - with the tools right there, the agent over-reaches: it classifies a
  greeting and summarizes a one-line note. Every turn fires every specialist. Visual: three turns
  each lighting up both tools.
- Slide 4: The problem, named - over-calling tools burns tokens and adds latency for jobs that did
  not need them. Having a specialist is not knowing when to call it. Visual: a definition card
  "tool available + no policy = over-call (wasted cost and latency)".
- Slide 5: Diagram - the over-calling pain, no-policy vs with-policy (the primary teaching device).
  `<!-- DIAGRAM: over_calling_pain -->` Visual: the two-panel six-calls vs three-calls comparison.
- Slide 6: The fix, in one idea - a small deterministic policy in front of the expensive tool calls:
  classify-first to route, summarize-only-when-the-context-is-long, trivial turns inline. Visual: a
  green gate icon labeled "delegation_policy" sitting before the two tools.
- Slide 7: Diagram - the delegation decision tree (the second teaching device).
  `<!-- DIAGRAM: delegation_decision_flow -->` Visual: trivial? -> inline; else classify + route;
  long context? -> summarize.
- Slide 8: Why deterministic, not a model guess - a cheap, predictable gate is more reliable and
  cheaper than asking the model to decide every turn; the policy is the same every time. Visual: a
  balance "deterministic gate (predictable, cheap) vs per-turn LLM choice (flexible, less
  predictable)".
- Slide 9: Integration - the policy does not re-route by itself; it calls the Module 4
  `route_source` by EXACT name, so the fine-tuned classifier assists routing and, with no classifier,
  the heuristic still stands. Visual: an arrow from the policy to the existing route_source box.
- Slide 10: Diagram - the policy meets the router (the app view, the third teaching device).
  `<!-- DIAGRAM: policy_meets_router -->` Visual: delegation_policy -> route_source, feeding the v9
  classify / summarize tools.
- Slide 11: No over-call rule - the policy NEVER summarizes a short context and NEVER calls a
  specialist on a trivial turn; that is what keeps the v11 comparison honest. Visual: a "no over-call"
  stamp over the short-context and greeting cases.
- Slide 12: Where we go next - Video 11 MEASURES it: a DeepEval comparison of specialist-backed
  answers (gated by this policy) against the generalist, on quality and cost. Visual: the policy gate
  feeding a measurement dial, "you are here" marker.

## Deliverables

- **Before notebook (unsolved)**: `module_5/video_10/before/notebooks/delegation_policy.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_5/video_10/after/notebooks/delegation_policy.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_5/video_10/before/app/`  (== Video 9 after/app)
- **After app (full copy)**:      `module_5/video_10/after/app/`   (adds `agent/delegation.py`)
- **Before slides (HTML deck)**:  `module_5/video_10/before/slides/`  (the ~12-slide deck above)
- **Diagram 1**: `plans/module5/video_10/diagrams/over_calling_pain.mmd`
- **Diagram 2**: `plans/module5/video_10/diagrams/delegation_decision_flow.mmd`
- **Diagram 3**: `plans/module5/video_10/diagrams/policy_meets_router.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 4: hook, the over-calling pain, the wrong-when naming | 5 min | Slides (presented) |
| Slides 5 to 11: the three diagrams + deterministic-gate + integration | 7 min | Slides + diagrams |
| Section 0: Colab setup (install + imports) | 2 min | Code (runnable) |
| Concept A: a tool you over-call is wasted - problem + diagram + isolated `# None` | 7 min | Problem + Diagram + 1 live-fill cell |
| Concept B: the delegation decision tree - diagram + isolated `# None` | 6 min | Diagram + 1 live-fill cell |
| Concept C: delegation_policy in MedAssist (the app build) - diagram + isolated `# None` + app-build `# None` | 11 min | Diagram + 2 live-fill cells |
| Wrap-up + bridge to Video 11 | 2 min | Markdown |
| **Total** | **~40 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `delegation_policy`. It teaches three concepts with the 4-beat arc each. Concept A is
the generic idea (a tool you call on every turn is wasted; you need a cheap gate that decides when to
call it) in isolation. Concept B is the decision-tree shape of the policy (trivial -> inline; else
classify and route; long context -> summarize) in isolation. Concept C is the app build (the new
`agent/delegation.py` `delegation_policy()` integrating with the inherited `routing.route_source`).
Setup cells (0-3) are fully runnable in both before and after; every teaching code cell is a bare
`# None` in the before notebook and the filled, runnable implementation in the after notebook. The
after-fill reference for each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 5, Video 10: When to Delegate and to Which Specialist

Last video we wired both fine-tuned specialists into MedAssist as agent tools: `classify` to tag and
route a question, `summarize` to condense retrieved passages. The tools are right there now. But
having a tool is not the same as knowing WHEN to call it. Left alone, the agent will classify a
greeting and summarize a one-line note, firing expensive specialist calls on turns that needed
neither. In this video we add a small, deterministic DELEGATION POLICY that decides, per turn, which
specialists to use: classify-first to route, summarize-only-when-the-context-is-long, and handle
trivial turns inline with no specialist at all.

**Learning objectives**
- See why having a specialist wired in is not the same as knowing when to call it (the over-calling
  pain: wasted cost and latency).
- Learn the delegation policy as a cheap, deterministic decision tree (trivial -> inline; else
  classify and route; long context -> summarize), and why a deterministic gate beats a per-turn model
  guess for reliability and cost.
- Build `agent/delegation.py` `delegation_policy()` that returns a `DelegationPlan` and integrates
  with the inherited Module 4 `agent.routing.route_source` by EXACT name.

The agent's wiring does not change this video; the v9 `summarize` / `classify` tools stay as they are.
The win is the DECISION in front of them: neither specialist is over-called, which is also what keeps
the v11 specialist-vs-generalist comparison honest.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the inherited model and agent stack (LiteLLM from
Module 2, LangGraph from Module 3) and import what we need. We will NOT spend any tokens and we will
NOT load any LoRA adapters in this notebook: the delegation policy is a small deterministic function,
and we teach it with a tiny FAKE classifier (a lambda returning a label) and inline strings. The real
specialists run on camera in the Gradio app.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new library this video; this is the inherited
# Module 2 model stack (LiteLLM) and Module 3 agent stack (LangGraph). web-validated stable, June 2026.
!pip install -q litellm==1.89.3 langgraph==0.6.7
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
# Setup cell - fully runnable in before and after.
import getpass
import os
from dataclasses import dataclass, field

# MedAssist routes every model call through LiteLLM (since Module 2). The delegation policy itself
# does not call the model, but we set the key so the surrounding app would resolve a real call.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL = "openai/gpt-4o-mini"  # the LiteLLM provider-prefixed form llm.client.chat uses
# The classifier's label set, mirroring specialists/data_clf.py LABELS in the app.
LABELS = ["local", "remote", "web"]
print("setup ok; routing labels:", LABELS)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - a tool you call every turn is wasted

```markdown
## Concept A: a tool you over-call is wasted

After video 9 the agent has both specialists available. The trap is that "available" quietly becomes
"called every turn": the model sees a `classify` tool and a `summarize` tool, so it tends to use them
even when the turn did not need them. Classifying a greeting and summarizing a one-line note both look
like the agent doing work, but they are wasted specialist calls: extra latency, extra cost, no benefit.

<!-- on camera: ask the room - we just gave the agent two new tools, isn't more tools always better?
No. A tool you call when you did not need it is pure waste. Let me show the shape of the over-call
pain with a tiny generic example first, away from the app. -->

To SEE the pain you have to count the calls. Below is a stand-in for "an agent that calls every tool
on every turn": it fires both specialists no matter what the turn is, and we count how many calls that
costs across a few turns.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable naive over-caller (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): an "agent" with no policy that calls BOTH specialists
# on EVERY turn, even a greeting. We just count the specialist calls to make the waste visible.
calls = {"classify": 0, "summarize": 0}

def fake_classify(text):
    calls["classify"] += 1
    return "remote"

def fake_summarize(text):
    calls["summarize"] += 1
    return "summary"

def no_policy_turn(question, context):
    # No gate: always classify and always summarize, regardless of the turn.
    fake_classify(question)
    fake_summarize(context)
    return "answer"

turns = [("hi", ""), ("what are pneumonia symptoms?", ""), ("explain hypertension", "x" * 600)]
for q, ctx in turns:
    no_policy_turn(q, ctx)
print("specialist calls with NO policy:", calls)  # 3 + 3 = 6 calls; the greeting needed neither
# Six specialist calls for three turns; the greeting needed zero. That is the over-call pain.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - the over-calling pain

```markdown
<!-- DIAGRAM: two panels - LEFT v9 specialists wired but no policy: three turns each firing BOTH
classify and summarize (6 specialist calls, tall red cost/latency bars); RIGHT v10 a delegation_policy
gate routes each turn to only the tools it needs (hi -> inline, question -> classify only, long
context -> classify + summarize; 3 calls, short green bars); footnote: v10 adds the gate in front of
the v9 tools -->

The picture below is the whole video in one image. On the left, the v9 agent with no policy fires both
specialists on every turn, six calls for three turns. On the right, a small `delegation_policy` gate
sends each turn to ONLY the tools it needs: a greeting inline, a question classify-only, a long-context
answer classify plus summarize. Same three turns, half the calls, no waste.

[View diagram](video_10/diagrams/over_calling_pain.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a gate that decides whether to call a tool

Let us write the gating discipline in isolation, with no MedAssist code at all. We add ONE check in
front of the tool calls: skip a tool when the turn does not need it. This is the exact move the
delegation policy will make: a cheap decision BEFORE the expensive call, so we stop over-calling.

<!-- on camera: I fill the gate live. The whole point: one cheap if-check before the costly tool. A
greeting needs neither specialist, so we skip both and count zero. Once there is a gate, the waste
disappears. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Add a gate so a trivial turn skips both specialists. Reuse the counters.
calls = {"classify": 0, "summarize": 0}

# None
# <!-- after-fill reference:
# def gated_turn(question, context):
#     """One cheap gate before the costly tools: skip both specialists on a trivial greeting turn."""
#     trivial = question.strip().lower() in ("hi", "hello", "thanks")
#     if trivial:
#         return "answer"                      # no specialist call at all
#     fake_classify(question)                  # non-trivial: classify to route
#     if len(context) >= 400:                  # only summarize a long context
#         fake_summarize(context)
#     return "answer"
#
# for q, ctx in [("hi", ""), ("what are pneumonia symptoms?", ""), ("explain hypertension", "x" * 600)]:
#     gated_turn(q, ctx)
# print("specialist calls WITH the gate:", calls)   # 2 classify + 1 summarize = 3, no waste
# -->
```

## Cell 9 - Markdown: Concept B, Beat 1 (Problem) - the gate has three outcomes, not one

```markdown
## Concept B: the delegation decision tree

The single if-check from Concept A was a start, but the real decision has THREE outcomes, not two. A
turn can be (1) trivial, so handle it inline with no specialist; (2) a real question, so classify it
first to decide where to look; and (3) a real question whose retrieved context is long, so ALSO
summarize that context before answering. We need a small decision tree that returns all of that, not a
single boolean.

<!-- on camera: the gate has to say more than yes/no. It has to say WHICH specialists and WHY. Trivial
turn? Inline. Real question? Classify and route. Long context on top of that? Summarize too. Let me
draw the tree, then write it as a plain function that returns a small plan object. -->

So instead of returning "answer", the policy returns a small PLAN: which specialists to use, the
routed source, and short reasons. The agent then executes exactly that plan.
```

## Cell 10 - Markdown: Concept B, Beat 2 (Diagram) - the delegation decision tree

```markdown
<!-- DIAGRAM: a top-to-bottom flowchart - START delegation_policy(question, context, classifier);
diamond "trivial turn?" YES -> inline=True (no specialist); NO -> use_classify=True ->
source=route_source(question, classifier); diamond "context >= 400 chars?" YES -> use_summarize=True,
NO -> answer without summarizing; both merge at return DelegationPlan(...); caption: one cheap
deterministic gate in front of expensive tool calls -->

The picture below is the policy as a decision tree. Trivial turn goes straight to inline. A real
question turns on classification and routes via `route_source`. If the retrieved context is long, it
also turns on summarization. Everything merges into one `DelegationPlan`. It is deterministic: the
same question gives the same plan every time.

[View diagram](video_10/diagrams/delegation_decision_flow.mmd)
```

## Cell 11 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a decision-tree function returning a small plan

Before we touch the app, let us practice the exact shape with a plain dataclass and a fake router, so
the three-way decision is clear and nothing is loaded. We write a small `decide()` that returns a plan
with `use_classify` / `use_summarize` / `inline`. This is exactly the shape `delegation_policy` will
use, just with a fake router instead of the real `route_source`.

<!-- on camera: I fill the decision tree live. Note the order: trivial first (early return, no
specialist), then classify + route, then summarize only when the context is long. The return is a
plan object, not a string, so the agent knows exactly what to do. -->
```

## Cell 12 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A small decision tree returning a plan, over a FAKE router. No app code.
@dataclass
class Plan:
    use_classify: bool = False
    use_summarize: bool = False
    inline: bool = False
    source: str | None = None

def fake_route(question, classifier=None):
    # stands in for routing.route_source; a provided classifier label wins, else a default.
    if classifier is not None:
        return classifier(question)
    return "remote"

# None
# <!-- after-fill reference:
# def decide(question, context="", classifier=None):
#     """Trivial -> inline; else classify and route; long context -> also summarize. Returns a Plan."""
#     plan = Plan()
#     if question.strip().lower() in ("hi", "hello", "thanks"):
#         plan.inline = True
#         return plan
#     plan.use_classify = True
#     plan.source = fake_route(question, classifier=classifier)
#     if len(context) >= 400:
#         plan.use_summarize = True
#     return plan
#
# print(decide("hi"))                                   # inline, no specialist
# print(decide("what are pneumonia symptoms?"))         # classify + source, no summarize
# print(decide("explain hypertension", context="x" * 600))  # classify + summarize
# print(decide("any of my files?", classifier=lambda q: "local"))  # classifier drives source -> local
# -->
```

## Cell 13 - Markdown: Concept C, Beat 1 (Problem) - MedAssist has no policy yet, only wired tools

```markdown
## Concept C: delegation_policy in MedAssist (the app build)

Now we do the real thing. MedAssist already has the v9 `summarize` / `classify` tools wired onto the
agent and the Module 4 source router `agent/routing.py` `route_source(question, classifier=None)`. What
it does NOT have is a policy that decides when to use each tool, so the agent over-calls them. We add a
new module `medassist/agent/delegation.py` whose `delegation_policy()` returns a `DelegationPlan`, and
it integrates with the existing router by calling `routing.route_source(...)` by EXACT name: when a
classifier specialist is provided it drives the routed source; with none, the Module 4 heuristic
stands and nothing breaks.

<!-- on camera: this is the decision tree from Concept B, now on the real app. The key line is the
call to routing.route_source by exact name - the SAME router from Module 4 video 7, so the fine-tuned
classifier assists routing and, with no classifier, the heuristic still works. I do NOT touch
build_medassist or specialist_tools; I only add the decision in front of the tools they already wired. -->

We also harden the trivial check (real greetings, short utterances) and the context-length check (a
string, a list of strings, or a list of passage dicts), then return the `DelegationPlan`.
```

## Cell 14 - Markdown: Concept C, Beat 2 (Diagram) - the policy meets the router

```markdown
<!-- DIAGRAM: delegation_policy() (new this video) -> calls routing.route_source(question, classifier=)
by exact name (Module 4 v7); with a classifier the Module 5 classifier drives source (local/remote/web),
without one the heuristic stands; two faded boxes specialists.classify (used when use_classify) and
specialists.summarize (used when use_summarize); footnote: the policy DECIDES, build_medassist /
run_medassist still EXECUTE the tools -->

The picture below shows where this lives in the app. The new `delegation_policy` calls the inherited
`route_source` by exact name to get the routed source, and its plan flags decide whether the v9
`classify` / `summarize` tools fire. The policy only DECIDES; the agent still EXECUTES. We add the
decision, we do not re-wire the agent.

[View diagram](video_10/diagrams/policy_meets_router.mmd)
```

## Cell 15 - Markdown: Concept C, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: the trivial check and the context-length check

Before the full app function, let us nail the two helper checks in isolation, because they are where
over-calling is actually prevented. `_is_trivial` decides a short greeting needs no specialist;
`_context_length` measures the retrieved context (a string, a list of strings, or passage dicts) so we
only summarize when it is genuinely long. Get these two right and the policy never over-calls.

<!-- on camera: I fill the two checks live. Triviality is a short greeting, not just any short string.
Context length sums passage text, including dicts, so a list of retrieved passages is measured
correctly. These two checks are the whole anti-over-call story. -->
```

## Cell 16 - Code: Concept C, Beat 3 (Isolated demo) - bare # None teaching cell (the two helpers)

```python
# Isolated demo (NOT the app yet). The exact two helpers delegation.py uses, written standalone.
_SUMMARIZE_MIN_CHARS = 400
_INLINE_CUES = ("hello", "hi", "thanks", "thank you", "good morning", "good evening")

# None
# <!-- after-fill reference:
# def _is_trivial(question):
#     """A short, self-contained greeting/thanks turn that needs no retrieval and no specialist."""
#     q = question.strip().lower()
#     if len(q) <= 12 and any(cue in q for cue in _INLINE_CUES):
#         return True
#     return any(q == cue or q.startswith(cue + " ") for cue in _INLINE_CUES) and len(q.split()) <= 4
#
# def _context_length(context):
#     """Total chars of the retrieved context: a string, a list of strings, or passage dicts."""
#     if not context:
#         return 0
#     if isinstance(context, str):
#         return len(context)
#     total = 0
#     for item in context:
#         if isinstance(item, str):
#             total += len(item)
#         elif isinstance(item, dict):
#             total += len(str(item.get("text", "")))
#     return total
#
# print(_is_trivial("hi"), _is_trivial("what are pneumonia symptoms?"))   # True False
# print(_context_length("x" * 600), _context_length([{"text": "y" * 250}, {"text": "z" * 250}]))  # 600 500
# -->
```

## Cell 17 - Markdown: Concept C, Beat 4 (App build) lead-in - DelegationPlan and delegation_policy

```markdown
### App build: delegation_policy over the inherited route_source

Now we write the real module `medassist/agent/delegation.py`. First the `DelegationPlan` dataclass
(which specialists to use, the routed source, and reasons for the trace), then `delegation_policy`,
which uses the two helpers and calls the inherited `routing.route_source` by EXACT name. This is the
function the agent consults before deciding whether to call `classify` or `summarize`.

<!-- on camera: I import the real router - from medassist.agent import routing - and call
routing.route_source(question, classifier=classifier) by name. Trivial turn returns an inline plan
early. Otherwise classify and route, then summarize only when _context_length is past the threshold.
Every branch appends a short reason so the trace reads as one story. -->
```

## Cell 18 - Code: Concept C, Beat 4 (App build) - bare # None teaching cell (DelegationPlan)

```python
# App build: the DelegationPlan dataclass for medassist/agent/delegation.py. In the app this module
# does `from medassist.agent import routing`; here we reuse the fake_route as the router stand-in.
class routing:  # stands in for medassist.agent.routing in the notebook (the real module is the import)
    route_source = staticmethod(fake_route)

# None
# <!-- after-fill reference:
# @dataclass
# class DelegationPlan:
#     """The decision for one turn: which specialists to use and why."""
#     use_classify: bool = False
#     use_summarize: bool = False
#     inline: bool = False
#     source: str | None = None
#     reasons: list = field(default_factory=list)
#
# p = DelegationPlan()
# print(p)   # an empty plan: no specialist used yet, a valid "did nothing" state
# -->
```

## Cell 19 - Markdown: Concept C, Beat 4 (App build) - delegation_policy putting it together

```markdown
### App build: the public delegation_policy

Now the public function. `delegation_policy(question, context=None, classifier=None)` returns a
`DelegationPlan`: a trivial turn is inline with no specialist; otherwise it classifies, routes via
`routing.route_source(question, classifier=classifier)`, and summarizes only when the context is long.
This is the per-turn policy the agent follows so neither specialist is over-called, and it is what
keeps the v11 comparison honest.

<!-- on camera: I write delegation_policy. Trivial -> inline, early return. Else use_classify True,
source from route_source by exact name, then use_summarize only when _context_length is past
_SUMMARIZE_MIN_CHARS. I append a short reason each step. This is the v10 app delta. -->
```

## Cell 20 - Code: Concept C, Beat 4 (App build) - bare # None teaching cell (delegation_policy)

```python
# App build: the public delegation_policy (the v10 app delta), over the inherited routing.route_source.

# None
# <!-- after-fill reference:
# def delegation_policy(question, context=None, classifier=None):
#     """Decide which specialists this turn uses: classify, summarize, or inline (no over-calling)."""
#     plan = DelegationPlan()
#     if _is_trivial(question):
#         plan.inline = True
#         plan.reasons.append("trivial turn: no specialist needed")
#         return plan
#     plan.use_classify = True
#     plan.source = routing.route_source(question, classifier=classifier)
#     plan.reasons.append(f"classify to route -> {plan.source}")
#     context_len = _context_length(context)
#     if context_len >= _SUMMARIZE_MIN_CHARS:
#         plan.use_summarize = True
#         plan.reasons.append(f"summarize long context ({context_len} chars)")
#     else:
#         plan.reasons.append("context short: answer without summarizing")
#     return plan
#
# print(delegation_policy("hi"))                                      # inline
# print(delegation_policy("what are pneumonia symptoms?"))           # classify only
# print(delegation_policy("explain hypertension", context="x" * 600))  # classify + summarize
# print(delegation_policy("any of my files?", classifier=lambda q: "local").source)  # local
# -->
```

## Cell 21 - Markdown: Verify the policy never over-calls (lead-in)

```markdown
### Verify the policy (mocked, no live call)

The real proof is watching MedAssist in Gradio on camera: a greeting answered inline, a question
classified and routed, a long-context answer summarized. Here we just confirm the policy holds with a
fake router: a routing question classifies, a long context summarizes, a short context does NOT, and a
trivial turn calls neither specialist. This is the V10.1 / V10.2 light test.
```

## Cell 22 - Code: Verify the policy - bare # None teaching cell

```python
# Confirm delegation_policy classifies, summarizes-only-when-long, and stays inline on trivial turns.

# None
# <!-- after-fill reference:
# # routing question -> classify, not inline, a valid source
# p = delegation_policy("What are the symptoms of pneumonia?")
# assert p.use_classify is True and p.inline is False and p.source in ("local", "remote", "web")
#
# # classifier specialist drives the source (classifier-assisted routing)
# p = delegation_policy("Anything about my chest x-ray?", classifier=lambda q: "local")
# assert p.use_classify is True and p.source == "local"
#
# # long context summarizes; short context does NOT (no over-call)
# assert delegation_policy("How does insulin work?", context="x" * 600).use_summarize is True
# assert delegation_policy("How does insulin work?", context="brief note").use_summarize is False
#
# # trivial turn: inline, neither specialist
# p = delegation_policy("hi")
# assert p.inline is True and p.use_classify is False and p.use_summarize is False
#
# # a list of passage dicts is measured by their text so a long retrieval summarizes
# passages = [{"text": "y" * 250}, {"text": "z" * 250}]
# assert delegation_policy("explain hypertension", context=passages).use_summarize is True
# print("delegation policy: no over-call, integrates with route_source - ok")
# -->
```

## Cell 23 - Markdown: Wrap-up and bridge to Video 11

```markdown
## Wrap-up: the agent now knows when to delegate

We added `medassist/agent/delegation.py` `delegation_policy()` (and the `DelegationPlan` decision
object), a small deterministic policy that decides, per turn, which specialists to use: a trivial turn
inline with no specialist, a real question classified and routed via the inherited
`routing.route_source` by EXACT name, and a long retrieved context summarized before answering.
Neither specialist is over-called. The v9 `summarize` / `classify` tools and `build_medassist` are
unchanged; we added only the decision in front of them.

**App capability added this video**: the per-turn delegation policy (`agent/delegation.py`
`delegation_policy`), the cheap deterministic gate that says when to delegate and to which specialist.

**Next (Video 11, Did It Help? Measure Specialist vs Generalist)**: now that the specialists are wired
and gated, we MEASURE them. Video 11 reuses the Module 3 DeepEval harness (`rag/eval.py` `run_eval`)
in `specialists/compare_eval.py` `compare_specialists()` to compare specialist-backed answers (gated
by this policy) against the generalist doing the same jobs, on quality and cost, the automated proof
that the specialists earned their place.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`agent/delegation.py` `delegation_policy`, integrating `routing.route_source`)
- [ ] Colab setup: install (litellm + langgraph) + imports + getpass, all runnable (Cells 2-3)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`):
      Concept A (cells 4-8), Concept B (cells 9-12), Concept C (cells 13-22)
- [ ] Every concept has a diagram placeholder (over_calling_pain, delegation_decision_flow,
      policy_meets_router)
- [ ] Every teaching code cell is a bare `# None` (cells 8, 12, 16, 18, 20, 22); setup and naive
      cells (2, 3, 5) are fully runnable
- [ ] Beat 3 is an isolated demo (no app dependency); Beat 4 advances MedAssist (`delegation_policy`)
- [ ] Beat 4 references the prior app artifact by exact name (`routing.route_source`, the v9
      `summarize` / `classify` tools, `data_clf.LABELS`)
- [ ] app_artifact_in (Video 9 symbols) / app_artifact_out (`delegation.py` `delegation_policy` +
      `DelegationPlan`) stated
- [ ] before/app == Video 9 after/app continuity recorded
- [ ] Slides outline present (~12 slides, three concepts)
- [ ] No dataset loaded this video (inline strings only); no adapter load in teaching cells
- [ ] All library versions pinned to web-verified current stable (litellm 1.89.3, langgraph 0.6.7)
- [ ] Recording timing reasonable for one video (~40 min)
- [ ] Bridges to Video 11 (DeepEval specialist-vs-generalist comparison) in wrap-up
- [ ] AI-tells clean (plain ASCII; no em/en dash, no Unicode multiplication, no bare separators)

# RESEARCH VALIDATED (June 2026)

1. https://www.codeant.ai/ (How Poor Tool Calling Behavior Increases LLM Cost and Latency) - over-
   calling tools is a real production failure mode: an agent making many API calls for a job that
   needed few burns tokens and adds latency on every unnecessary call. Validates the felt-pain framing
   of Concept A (the v9 agent over-calls the wired specialists) and the cost/latency bars in the
   over_calling_pain diagram.
2. https://lilywenglab.github.io/ and https://arxiv.org/ (LLM Agents Already Know When to Call Tools /
   When2Tool) - the goal is to reduce unnecessary tool calls without hurting accuracy on tasks that
   genuinely need tools; tool necessity spans knowledge boundaries and execution reliability.
   Validates the policy's "no over-call" rule: skip specialists on trivial turns, summarize only when
   the context is genuinely long.
3. https://data443.com/ (Deterministic Policy vs LLM-Based Filters for AI Agents) and
   https://augusto.digital/ (Deterministic vs Non-Deterministic Agents) - a deterministic policy gives
   consistent, predictable outcomes while an LLM-based decision is flexible but less predictable;
   choose deterministic for reliability. Validates the take-home that a cheap deterministic gate in
   front of expensive tool calls beats a per-turn model guess (Concept B, Slide 8).
4. https://openreview.net/ (Route Before Retrieve: Activating Latent Routing Abilities of LLMs for RAG)
   and learn.microsoft.com (Optimizing RAG: Dynamic Query Routing) - classifier-first / intent routing
   BEFORE retrieval improves precision and resource use; intent-classification routing is a standard
   query-routing method. Validates classify-first to route via `route_source` (Concept C and the
   delegation_decision_flow diagram).
5. https://medium.com/ (Contextual Compression for RAG) and apxml.com (Managing LLM Context Length in
   RAG) - summarizing retrieved chunks before injecting them shrinks the context to the key facts and
   manages context length; it is a recognized trade-off applied when the retrieved context is large.
   Validates summarize-only-when-the-context-is-long (the `_SUMMARIZE_MIN_CHARS = 400` threshold) in
   the policy.
6. https://pypi.org/project/litellm/ - the LiteLLM PyPI page confirms active June 2026 releases (the
   secure post-incident line is v1.83.0+); the course pins the sibling-consistent litellm==1.89.3 for
   the inherited Module 2 model stack in the install cell.
