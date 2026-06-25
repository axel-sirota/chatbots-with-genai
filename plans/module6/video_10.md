# Module 6 Video 10: Run the Two-Agent MedAssist in Gradio, Scored - Build Plan

> Title (recording): "Run the Two-Agent MedAssist in Gradio, Scored"
> Slug: two_agent_medassist_scored
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

This is the LAST main-track video of Module 6, and it closes the module the way every MedAssist
module closes: scored in Gradio against the previous baseline so the improvement is visible. By the
start of this video the two-agent MedAssist is fully wired. Module 6 split the single integrated
agent into TWO agents: the conversational CHATBOT (`agents/medassist.py` `build_chatbot()` /
`answer()`, the inherited `agent/medassist.py` `build_medassist()` plus one extra tool) and a
standalone RESEARCHER (`agents/researcher.py` `build_researcher()` / `research()`, a
`create_react_agent` with `web_search` + `remote_retrieve`). The chatbot reaches the researcher
through a single agent-as-tool wrapper (`agents/medassist.py` `delegate_to_researcher` /
`delegate_to_researcher_tool` / `delegate_to_researcher_spec`), gated by a delegation policy
(`agents/delegate_policy.py` `should_delegate()`), passing a typed `agents/contract.py`
`ResearchRequest` and consuming a typed `ResearchBrief`, wrapped in a timeout/budget/fallback guard
(`agents/researcher_guard.py` `guarded_research()`), and traced as one cross-agent story
(`observability/trace.py` `delegate_span` / `researcher_span` / `find_span`). The Gradio chat window
from Module 1 is still the front end (`app.py` `respond()` now drives `agents.medassist.answer`). The
brain behind the window grew from one agent to two; the window never changed.

Everything cooperates. What is missing is the PROOF that the two-agent split actually helped, and the
proof that it did NOT hurt the simple path. Adding a second agent is not free: it costs steps,
latency, and tokens, and the 2026 consensus is that single-agent setups often match or beat
multi-agent ones unless the task genuinely needs the extra agent. So a fair score has to show BOTH
sides: deep, research-heavy questions read stronger with the researcher folded in, AND simple
questions are NOT slowed because they never delegate. A win on deep questions that quietly taxed
every "what is a normal heart rate" turn would be a regression dressed up as progress.

This video adds that proof. It builds a two-kind probe set (`eval/probes.py` `TWO_AGENT_PROBES`:
`deep` probes that should delegate, `simple` probes that should not), a two-agent scorer
(`eval/scorecard.py` `score_two_agent()` plus the `TwoAgentRow` dataclass) that runs each probe
through the Module 4 single agent (the baseline) and the Module 6 two-agent setup and records whether
the delegation DECISION matched expectation, and a Gradio scorecard view (`app.py`
`run_two_agent_scorecard()` and a new two-agent Accordion). The single-vs-two comparison sits next to
the Module 4 baseline-vs-finished scorecard already in the app, so the same window now carries two
scorecards.

The key insight the learner leaves with: a multi-agent upgrade is proven not by one impressive
delegated answer, but by a fixed probe set with BOTH deep and simple cases, scored side by side
against the single-agent baseline, where the gain on deep questions and the unchanged speed on simple
questions are both visible, and where the delegation decision itself is a column you can check (deep
-> delegated, simple -> not). The score here is a visible-delta plus a decision-correctness flag, not
a numeric metric: the real metric harness was Module 3 (DeepEval). This same probe set is what the
Module 6 Bedrock epilogue re-runs after pointing both agents at Claude on Bedrock and the
researcher's retrieval at the Bedrock Knowledge Base, as the in-account parity check.

The learner should FEEL the problem first. Before building the scorecard, take the obvious shortcut:
just let the chatbot delegate every question to the researcher. The deep questions look great, but
"what is a normal resting heart rate" now spins up the whole researcher (web + remote RAG, several
steps) for a one-line answer, so it is slow and expensive for no benefit. The opposite shortcut
(never delegate) keeps simple questions fast but loses the deep-question gain. Neither extreme is the
answer, and you cannot SEE which design is right without putting deep and simple probes through both
the single agent and the two-agent setup side by side. That missing comparison is the pain this video
removes.

**Coordination with Video 9 (two-agent-observability)**: Video 9 added the cross-agent trace
(`observability/trace.py` `delegate_span` / `researcher_span` / `find_span`) nesting the researcher's
steps under the chatbot's delegate call. Module 6's app dir grew sequentially, so `before/app` of
THIS video equals Video 9's `after/app` byte-for-byte. The continuity gate is satisfied:
`app_artifact_in` of Video 10 equals `app_artifact_out` of Video 9 (the fully wired, traced
two-agent MedAssist, unchanged). Beat 4 of this video calls `agents.medassist.answer`,
`agents.delegate_policy.should_delegate`, and the Module 4 `agent.medassist.run_medassist` by exact
name; it does not change any of them, it scores them.

**Coordination with the Module 6 epilogue (both-agents-bedrock)**: This video hands forward the
two-agent setup AND the `TWO_AGENT_PROBES` set. The epilogue points both the chatbot and the
researcher models at Claude on Bedrock (via LiteLLM) and the researcher's retrieval at the Bedrock
Knowledge Base, with no change to the agents or the handoff, then re-runs THIS exact `TWO_AGENT_PROBES`
set through `score_two_agent` as the parity check: the in-account two-agent build must match the
OpenAI build (deep still delegates and reads stronger, simple still stays direct). So
`app_artifact_out` of Video 10 (`TWO_AGENT_PROBES`, `score_two_agent`, `TwoAgentRow`,
`run_two_agent_scorecard`) is exactly what the epilogue reuses.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook runs on Colab (installs +
  imports + a tiny in-notebook scorecard demo). Bedrock appears only in the Module 6 epilogue, never
  here.
- **LLM**: OpenAI gpt-4o-mini, routed through LiteLLM (inherited from Module 2). In the notebook
  teaching cells the model is NOT actually called: the isolated demo scores FAKE single/two-agent
  answer functions, and the app-build beat builds the probe set and the scorer (not a live run), so
  the concept is taught with zero token spend. The real two agents are exercised on camera in Gradio
  when the instructor presses "Run the two-agent scorecard".
- **Library choices**: NO new library this video. It is wiring over the Module 6 two-agent stack: the
  inherited chatbot (`agents.medassist.answer`), the researcher behind the delegate tool, the
  delegation policy, and the Module 4 single agent (`agent.medassist.run_medassist`) as the baseline,
  plus Gradio for the scorecard view. Notebook installs: `gradio`, `langgraph`, `langgraph-prebuilt`,
  `langchain-openai`, `litellm` (web-validated current install line, June 2026: gradio 6.19.0; the
  same line the Module 4 video 12 scorecard used).
- **Dataset / source choices**: none loaded this video. The probes are plain question strings; the
  medical corpus (MedQA via the HF mirror `MedRAG/textbooks`, referenced from repo-root
  `assets/medical_textbooks/`) and serper web search are reached only through the researcher's tools
  when the live two-agent setup answers on camera. The notebook scores with fake or mocked answer
  functions.
- **App artifact**: carried IN = the fully wired two-agent symbols [`build_chatbot`, `answer`,
  `delegate_to_researcher` from `agents/medassist.py`; `build_researcher`, `research` from
  `agents/researcher.py`; `should_delegate` from `agents/delegate_policy.py`; `ResearchRequest`,
  `ResearchBrief` from `agents/contract.py`; `guarded_research` from `agents/researcher_guard.py`;
  `delegate_span` / `researcher_span` / `find_span` from `observability/trace.py`; the Module 4
  baseline `run_medassist` from `agent/medassist.py`; `respond`, `run_scorecard`, `demo` from
  `app.py`; plus `score()` / `score_probes()` / `ProbeResult` / `ScoreRow` already in
  `eval/scorecard.py`]; produced OUT = `eval/probes.py` `TWO_AGENT_PROBES`; `eval/scorecard.py`
  `score_two_agent()` + `TwoAgentRow`; `app.py` `run_two_agent_scorecard()` and the Gradio
  two-agent scorecard Accordion view.
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `single_vs_two_agent_scorecard.mmd`
  - Diagram path: `plans/module6/video_10/diagrams/single_vs_two_agent_scorecard.mmd`
  - Description: The primary teaching device of the video, drawn as a flow with two parallel lanes
    feeding one comparison table. CENTER-LEFT a stack of probe cards labeled by kind: "deep (latest
    evidence for resistant hypertension)", "deep (compare ACE inhibitors vs ARBs)", "deep (current
    CDC flu recs)", "simple (normal resting heart rate)", "simple (what does insulin do)". Each probe
    fans out along TWO arrows. TOP lane labeled "Module 4 single agent (baseline)" goes into a single
    box "run_medassist(q) - one agent does retrieval + web inline" and out to an answer. BOTTOM lane
    labeled "Module 6 two agents" goes into a box "agents.medassist.answer(q) - should_delegate(q)?
    deep -> delegate_to_researcher (fresh researcher: web + remote RAG, cited brief), simple ->
    answer direct" and out to an answer. Both answers for each probe meet in a RIGHT box "TwoAgentRow:
    kind | question | delegated? | decision ok? | single answer | two-agent answer", rendered as a
    small table with one row per probe. A green caption under the deep rows reads "deep -> delegated =
    yes, decision ok; two-agent answer is stronger (cited brief folded in)". A green caption under the
    simple rows reads "simple -> delegated = no, decision ok; same fast direct answer, no researcher
    spun up". Footnote: "the score is the visible delta plus a decision-correctness flag, side by side
    - not a numeric metric (that was Module 3 / DeepEval)".
  - Diagram slug: `deep_vs_simple_delegation_decision.mmd`
  - Diagram path: `plans/module6/video_10/diagrams/deep_vs_simple_delegation_decision.mmd`
  - Description: The Concept-A teaching diagram (what makes a fair two-agent probe set). TWO labeled
    columns, one per probe kind, each mapping a question to the delegation decision the two-agent
    setup SHOULD make and why. Column 1 "deep" -> "open-ended / latest-evidence / compare question"
    -> "should delegate = TRUE (the researcher's web + remote RAG strengthen it)". Column 2 "simple"
    -> "quick well-known fact / definition / normal range" -> "should delegate = FALSE (answer direct
    so it stays fast; spinning up the researcher would only add cost and latency)". A banner across
    the top reads "a fair two-agent probe set scores BOTH directions: the gain on deep AND the
    unchanged speed on simple - a deep-only probe set would hide the cost of over-delegating". A small
    note at the bottom: "decision ok? = (delegated == should_delegate): a deep probe that did NOT
    delegate, or a simple probe that DID, is a MISMATCH". This motivates the structure of
    eval/probes.py TWO_AGENT_PROBES and the delegated_ok column.
  - Diagram slug: `multi_agent_cost_tradeoff_loop.mmd`
  - Diagram path: `plans/module6/video_10/diagrams/multi_agent_cost_tradeoff_loop.mmd`
  - Description: The take-home diagram (the two-agent probe set as a living regression suite that
    guards the cost tradeoff). A loop: "ship two-agent MedAssist" -> "watch delegation rate, latency,
    and cost in production" -> "a real over-delegation or missed-delegation case shows up" -> "add
    that question to TWO_AGENT_PROBES with its kind + expected should_delegate" -> "re-run the
    two-agent scorecard in CI; block the release if a probe's decision or quality regresses" -> back
    to "ship". Off the loop, a side box "the trap: delegate-everything = deep gains but every simple
    turn pays the researcher tax; delegate-nothing = fast but no deep gain" with a dashed arrow to the
    balanced middle "delegate only when should_delegate says so". Another side box "same
    TWO_AGENT_PROBES re-run on the Bedrock build (both agents in-account) = the epilogue parity
    check". Caption: "single agents often match multi-agent setups unless the task needs the extra
    agent (2026 consensus); the probe set is how you keep proving the second agent earns its keep".
    This grounds the wrap-up and the bridge to the epilogue.

## App Delta

This video DOES change `app`. It adds the two-agent probe set, the single-vs-two-agent scorer, and
the Gradio two-agent scorecard view. This matches DoD Video 10 rows V10.1 (`eval/probes.py` includes
deep + simple probes; `app.py` adds a scorecard view comparing the Module 4 single agent to the
two-agent setup) and V10.2 (an agents-mocked test runs the scorecard over the fixture probes and
emits the single-vs-two-agent comparison). V10.3 is the on-camera Gradio check (deep questions are
stronger; simple questions are not slower).

What `before/app/` already contains (== Video 9 `after/app/`, byte-for-byte):
- `medassist/agents/medassist.py` `build_chatbot(tools=None, specialists=None)`,
  `answer(question, context="", agent=None) -> str` (the conversational chatbot: gates on
  `should_delegate`, calls `delegate_to_researcher` only on deep turns, folds the cited brief in),
  `delegate_to_researcher` / `delegate_to_researcher_tool` / `delegate_to_researcher_spec`.
- `medassist/agents/researcher.py` `build_researcher()` and `research(request) -> ResearchBrief`.
- `medassist/agents/delegate_policy.py` `should_delegate(question, context=None) -> bool`.
- `medassist/agents/contract.py` `ResearchRequest` and `ResearchBrief` (Pydantic v2 BaseModels).
- `medassist/agents/researcher_guard.py` `guarded_research(request)` (timeout + budget + fallback).
- `medassist/observability/trace.py` cross-agent helpers `delegate_span` / `researcher_span` /
  `find_span` (plus the inherited `trace`).
- `medassist/agent/medassist.py` `build_medassist(...)`, `run_medassist(user_message) -> str` (the
  Module 4 SINGLE agent, used here as the baseline), and `default_tools()`.
- `medassist/eval/scorecard.py` with the Module 2 `score()` / `ProbeResult` and the Module 4
  `score_probes()` / `ScoreRow`, plus the Module 2 `PROBES` constant inside scorecard.py.
- `medassist/eval/probes.py` `PROBES` (the Module 4 capability probe set).
- `medassist/app.py` `respond(message, history)` driving `agents.medassist.answer`,
  `handle_upload(...)`, `baseline_answer(...)`, `run_scorecard(...)`, the Module 4 scorecard
  Accordion, and the Gradio `demo` (the chat window + the local upload widget).
- `medassist/llm/client.py` `chat(...)`, `medassist/guardrails/policy.py` `check_input()` /
  `check_output()`, `medassist/config.py` `get_settings()`.

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- ADD to `medassist/eval/probes.py` a NEW constant `TWO_AGENT_PROBES`: a list of dicts, each
  `{"q": <question>, "kind": <"deep"|"simple">, "should_delegate": <bool>}`. THREE `deep` probes with
  `should_delegate=True` (current CDC flu recs; latest evidence for resistant hypertension in older
  adults; compare ACE inhibitors vs ARBs) and TWO `simple` probes with `should_delegate=False`
  (normal resting heart rate; what does insulin do). The Module 4 `PROBES` constant stays untouched.
- ADD to `medassist/eval/scorecard.py`:
  - `TwoAgentRow` dataclass with fields `question`, `kind`, `delegated: bool`, `delegated_ok: bool`,
    `single_answer`, `two_agent_answer`.
  - `score_two_agent(single_agent_fn, two_agent_fn, should_delegate_fn, probes=None) ->
    list[TwoAgentRow]`: imports `from medassist.eval.probes import TWO_AGENT_PROBES`, defaults
    `probes` to it, and for each probe records `delegated = bool(should_delegate_fn(q))`,
    `expected = probe.get("should_delegate", False)`, `delegated_ok = (delegated == expected)`,
    `single_answer = single_agent_fn(q)`, `two_agent_answer = two_agent_fn(q)`. All THREE fns are
    INJECTED so the unit layer mocks them at the model boundary (no live calls). The Module 2/4
    `score()` / `score_probes()` and their dataclasses stay untouched for back-compat.
- ADD to `medassist/app.py`:
  - `run_two_agent_scorecard(single_fn=None, two_agent_fn=None, should_delegate_fn=None) ->
    list[list[str]]`: defaults `single_fn = medassist_agent.run_medassist` (the Module 4 single agent
    baseline), `two_agent_fn = chatbot_agent.answer` (the Module 6 two-agent chatbot), and
    `should_delegate_fn = should_delegate`; calls `scorecard.score_two_agent(single_fn, two_agent_fn,
    should_delegate_fn)`; returns rows `[r.kind, r.question, "yes" if r.delegated else "no", "ok" if
    r.delegated_ok else "MISMATCH", r.single_answer, r.two_agent_answer]`.
  - The new imports `from medassist.agents import medassist as chatbot_agent` and
    `from medassist.agents.delegate_policy import should_delegate` (the existing `from medassist.agent
    import medassist as medassist_agent`, `from medassist.eval import probes as probes_mod`, and
    `from medassist.eval import scorecard` are reused).
  - A Gradio "Two-agent scorecard: Module 4 single agent vs the chatbot + researcher" `gr.Accordion`
    inside the existing `gr.Blocks` `demo`, holding a `gr.Button("Run the two-agent scorecard")` and a
    `gr.Dataframe` with `headers=["kind", "question", "delegated?", "decision ok?", "Module 4 single
    agent", "chatbot + researcher"]`; `two_btn.click(fn=run_two_agent_scorecard, inputs=None,
    outputs=two_table)`. The chat window, the upload widget, and the Module 4 scorecard Accordion are
    unchanged.
- Light test (model boundary mocked): `tests/unit/test_two_agent_scorecard.py` with
  `test_probes_have_deep_and_simple` (V10.1: `TWO_AGENT_PROBES` kinds include both `deep` and
  `simple`), `test_score_two_agent_emits_comparison` (V10.2: `score_two_agent` with injected lambdas
  returns one row per probe, every `delegated_ok` true under a correct mock policy, deep rows
  `delegated is True`, simple rows `delegated is False`, and both answer columns populated), and
  `test_app_run_two_agent_scorecard_table` (V10.2/V10.3: `app.run_two_agent_scorecard` with injected
  single/two-agent answers and the REAL `should_delegate` policy returns one 6-column row per probe
  with every `decision ok? == "ok"`). No live calls.

Beat 4 references the prior artifacts by EXACT name: `run_two_agent_scorecard` defaults its
`single_fn` to `medassist_agent.run_medassist` (the Module 4 single agent), its `two_agent_fn` to
`chatbot_agent.answer` (the Module 6 chatbot), and its `should_delegate_fn` to `should_delegate` (the
delegation policy). The scorer scores those three by name; it does not reimplement any of them.

- **app_artifact_in** = the fully wired two-agent symbols (listed above; the ones Beat 4 names are
  `answer` from `agents/medassist.py`, `should_delegate` from `agents/delegate_policy.py`, and
  `run_medassist` from `agent/medassist.py`).
- **app_artifact_out** = `eval/probes.py` `TWO_AGENT_PROBES`; `eval/scorecard.py` `score_two_agent()`
  + `TwoAgentRow`; `app.py` `run_two_agent_scorecard()` and the Gradio two-agent scorecard view.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 10 is
byte-for-byte equal to `after/app` of Video 9. `app_artifact_in` of Video 10 equals
`app_artifact_out` of Video 9 (the fully wired, traced two-agent MedAssist).

## Slides Outline

BEFORE-side concept deck (`module_6/video_10/before/slides/`), presented on camera, not filled in.
There is no after/slides. The deck frames the "did the second agent actually help, and did it hurt
the simple path?" question, delivers the three diagrams, and bridges into the build and the module
close. Two concepts: (A) what makes a fair two-agent probe set (deep AND simple, decision-checked),
and (B) the single-vs-two-agent scorecard and what it shows. Target ~13 slides.

- Slide 1: Title and hook - "Run the Two-Agent MedAssist in Gradio, Scored". Module 6 split one agent
  into two; now we prove the split earned its keep. Visual: a split image, the Module 4 single agent
  next to the Module 6 chatbot + researcher answering the same deep question.
- Slide 2: Where we are on the journey - the two-agent MedAssist is fully wired (chatbot,
  researcher, delegate tool, delegation policy, typed handoff, guard, one cross-agent trace). The only
  thing left is PROOF. Visual: the two-agent block with a question mark "but is it actually better,
  and did simple get slower?".
- Slide 3: The problem, felt (shortcut 1) - just delegate EVERY question. Deep answers look great, but
  "what is a normal heart rate" now spins up the whole researcher (web + remote RAG) for a one-liner:
  slow and expensive for no benefit. Visual: a simple question with a heavy researcher behind it and a
  red "paying the researcher tax for nothing" tag.
- Slide 4: The problem, felt (shortcut 2) - never delegate. Simple stays fast, but deep questions lose
  the researcher's evidence. Visual: a deep question answered thinly with a red "no fresh evidence,
  weaker answer" tag. Neither extreme is right.
- Slide 5: The problem, named - you cannot SEE which design is right without putting BOTH deep and
  simple probes through BOTH the single agent and the two-agent setup, side by side. One good
  delegated answer does not prove a multi-agent upgrade. Visual: two confident answers, "which design
  wins, and at what cost?".
- Slide 6: What makes a two-agent probe fair - score BOTH directions: the GAIN on deep AND the
  unchanged speed on simple, and check the delegation DECISION itself. Visual: the two kinds (deep ->
  should delegate, simple -> should not).
- Slide 7: Diagram - deep vs simple delegation decision (the Concept-A teaching device).
  `<!-- DIAGRAM: deep_vs_simple_delegation_decision -->` Visual: two columns mapping kind to the
  expected should_delegate decision and the reason.
- Slide 8: The decision-correctness flag - `decision ok? = (delegated == should_delegate)`. A deep
  probe that did not delegate, or a simple probe that did, is a MISMATCH. Visual: an ok row and a
  MISMATCH row highlighted.
- Slide 9: Diagram - single vs two-agent scorecard (the primary teaching device).
  `<!-- DIAGRAM: single_vs_two_agent_scorecard -->` Visual: probes fanning into the single-agent lane
  and the two-agent lane, meeting in the TwoAgentRow comparison table.
- Slide 10: What we are about to build - `eval/probes.py` `TWO_AGENT_PROBES`, `eval/scorecard.py`
  `score_two_agent`, and the Gradio two-agent scorecard view (`run_two_agent_scorecard`, the
  Accordion). Visual: three labeled boxes with their one-line jobs, next to the existing Module 4
  scorecard.
- Slide 11: Why the score is a visible delta plus a decision flag, not a number - the real metric
  harness was Module 3 (DeepEval). Here a human reads the rows and sees stronger-on-deep,
  same-on-simple, and a correct routing decision. Visual: a callback to the Module 3 DeepEval numbers
  vs this human-readable table.
- Slide 12: This probe set is alive and guards the cost tradeoff - add real over-delegation or
  missed-delegation cases as new probes, gate releases on it, and re-run it on Bedrock as the epilogue
  parity check. The 2026 consensus: single agents often match multi-agent setups unless the task needs
  the extra agent, so keep proving the second agent earns its keep. Visual: the cost-tradeoff loop.
  `<!-- DIAGRAM: multi_agent_cost_tradeoff_loop -->`
- Slide 13: Where we go next - Module 6 is done: a two-agent MedAssist, scored. The epilogue points
  BOTH agents at Claude on Bedrock and the researcher's retrieval at the Bedrock Knowledge Base with no
  change to the agents or the handoff, then re-runs THIS exact `TWO_AGENT_PROBES` set as the parity
  check. Visual: the two agents with an AWS boundary drawn around them, "you are here".

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_10/before/notebooks/two_agent_medassist_scored.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_6/video_10/after/notebooks/two_agent_medassist_scored.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_6/video_10/before/app/`  (== Video 9 after/app)
- **After app (full copy)**:      `module_6/video_10/after/app/`   (adds `TWO_AGENT_PROBES` in
  `eval/probes.py`, the `score_two_agent` + `TwoAgentRow` additions in `eval/scorecard.py`, and the
  two-agent scorecard view in `app.py`)
- **Before slides (HTML deck)**:  `module_6/video_10/before/slides/`  (the ~13-slide deck above)
- **Diagram 1**: `plans/module6/video_10/diagrams/single_vs_two_agent_scorecard.mmd`
- **Diagram 2**: `plans/module6/video_10/diagrams/deep_vs_simple_delegation_decision.mmd`
- **Diagram 3**: `plans/module6/video_10/diagrams/multi_agent_cost_tradeoff_loop.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 5: hook, the two-shortcut pain, the both-directions probe idea | 6 min | Slides (presented) |
| Slides 6 to 12: the two diagrams, the decision flag, what we build, the cost-tradeoff loop | 7 min | Slides + diagrams |
| Section 0: Colab setup (install + imports) | 2 min | Code (runnable) |
| Concept A: a fair two-agent probe set - problem + diagram + isolated `# None` | 8 min | Problem + Diagram + 1 live-fill cell |
| Concept B: the single-vs-two-agent scorecard - diagram + isolated `# None` + app-build `# None` | 13 min | Diagram + 3 live-fill cells |
| Wrap-up + module close + bridge to the epilogue | 2 min | Markdown |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `two_agent_medassist_scored`. It teaches two concepts with the 4-beat arc each.
Concept A is the generic idea (a fair two-agent probe set that scores BOTH deep and simple and checks
the delegation decision) in isolation. Concept B is the app build (the real `eval/probes.py`
`TWO_AGENT_PROBES` + `eval/scorecard.py` `score_two_agent` + the `app.py` two-agent scorecard view,
scoring the Module 6 `answer` two-agent setup against the Module 4 single `run_medassist`). Setup
cells (0 to 3) are fully runnable in both before and after; every teaching code cell is a bare
`# None` in the before notebook and the filled, runnable implementation in the after notebook. The
after-fill reference for each `# None` is given in an HTML comment so the builder fills it correctly.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 6, Video 10: Run the Two-Agent MedAssist in Gradio, Scored

This is the last main-track video of Module 6, and it closes the module the way every MedAssist
module closes: scored in Gradio against the previous baseline. Module 6 split the single integrated
agent into TWO: a conversational chatbot and a researcher sub-agent it delegates to only when a
question needs a deep dig. Everything is wired (the delegate tool, the delegation policy, the typed
handoff, the timeout/budget/fallback guard, one cross-agent trace). The only thing left is PROOF that
the split actually helped on deep questions AND did not slow the simple ones.

**Learning objectives**
- See why a multi-agent upgrade is not proven by one good delegated answer, and why you score BOTH
  deep and simple probes side by side against the single-agent baseline.
- Learn what makes a two-agent probe set FAIR: it scores both directions (the gain on deep AND the
  unchanged speed on simple) and checks the delegation DECISION itself (deep should delegate, simple
  should not).
- Build `eval/probes.py` `TWO_AGENT_PROBES`, `eval/scorecard.py` `score_two_agent`, and the Gradio
  two-agent scorecard view that runs every probe through the Module 4 single `run_medassist` and the
  Module 6 two-agent `answer`, so the gain and the unchanged simple speed are visible at a glance.

We will NOT spend tokens in this notebook: the isolated demo scores fake single/two-agent answer
functions, and the app-build beat builds the probe set and the scorer, not a live run. The live
two-agent run happens on camera in Gradio when we press "Run the two-agent scorecard".
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook runs on Google Colab. We install the agent stack we have used since Module 2 plus Gradio
for the scorecard view, and import what we need. No new library this video; this is wiring over the
two-agent MedAssist Module 6 already built. The model is never actually called in these cells.
```

## Cell 2 - Code: Installs

```python
# Setup cell - fully runnable in before and after. No new library this video; this is the inherited
# Module 2 to 6 stack plus Gradio for the scorecard view (web-validated current install line, June
# 2026: gradio 6.x).
!pip install -q gradio langgraph langgraph-prebuilt langchain-openai litellm
```

## Cell 3 - Code: Imports + OpenAI/LiteLLM client + getpass

```python
# Setup cell - fully runnable in before and after.
import getpass
import os

# Both agents use OpenAI gpt-4o-mini through LiteLLM (inherited from Module 2). We set the key so a
# live two-agent scorecard run would resolve, even though we do not invoke the model in this notebook.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

import gradio as gr  # for the in-notebook scorecard view demo
from dataclasses import dataclass  # the scorer returns a small typed row

print("setup ok; gradio version:", gr.__version__)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - one good delegated answer does not prove the split

```markdown
## Concept A: a fair two-agent probe set (deep AND simple, decision-checked)

We could open the two-agent MedAssist, ask one hard research question, watch the researcher fold in a
beautiful cited brief, and call the split a success. But that proves almost nothing. Adding a second
agent is not free: it costs steps, latency, and tokens. The two failure modes are quiet. If we
delegate EVERY question, deep answers look great but every "what is a normal heart rate" turn now
spins up the whole researcher for a one-liner: slow and expensive for no benefit. If we NEVER
delegate, simple stays fast but deep questions lose the researcher's evidence. To prove the split
earned its keep, we need a FIXED set of questions with BOTH deep and simple cases, run through the
single-agent baseline AND the two-agent setup, and we have to check the delegation DECISION itself.

<!-- on camera: ask the room - if I show the researcher writing a gorgeous cited brief for one deep
question, does that prove the two-agent split is better? No. I have to show simple questions did NOT
get slower, and that the chatbot delegated on the deep ones and NOT on the simple ones. Let me show
the idea in isolation first. -->

The pain is that "the deep answer looks great" is not a measurement. Below is the naive version: a
single deep question, no baseline, no simple control, no decision check. Watch why it tells us
nothing about the tradeoff.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - runnable naive ad-hoc check (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): one deep question, no baseline, no simple control, no
# decision check. This is the "the researcher's brief looks amazing, ship it" world.
def ask_once(answer_fn, question):
    return answer_fn(question)

# a stand-in "two-agent" answer fn (fake, so no tokens)
def fake_two_agent(q):
    return "Latest guidance favors ... [Source: web] [Source: textbook] (researcher brief folded in)"

print(ask_once(fake_two_agent, "What is the latest evidence for managing resistant hypertension?"))
# It answered well. But: better than the SINGLE agent? We have no baseline. Did simple questions get
# slower? We tested no simple question. Did the chatbot even make the right delegation decision? We did
# not check. This proves nothing about the tradeoff. We need a probe SET with deep AND simple, scored
# side by side, with a decision column.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - deep vs simple delegation decision

```markdown
<!-- DIAGRAM: two columns, one per probe kind (deep, simple); deep -> open-ended/latest-evidence/
compare -> should delegate TRUE (researcher strengthens it); simple -> quick well-known fact ->
should delegate FALSE (answer direct, stay fast); banner "a fair two-agent probe set scores BOTH
directions, the gain on deep and the unchanged speed on simple"; note "decision ok? = (delegated ==
should_delegate): a deep that did not delegate or a simple that did is a MISMATCH" -->

The picture below shows what makes a two-agent probe set fair. Each probe has a kind and the
delegation decision the chatbot SHOULD make. Deep questions should delegate (the researcher's web and
remote RAG strengthen them); simple questions should not (so they stay fast). The scorecard checks
that the actual decision matches the expected one.

[View diagram](video_10/diagrams/deep_vs_simple_delegation_decision.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a tiny deep/simple probe set with an expected decision

Let us write the structure in isolation, with no MedAssist code at all. A small list of probes, each a
dict with the question, the `kind` (deep or simple), and whether the two-agent setup `should_delegate`
on it. This is exactly the shape the real `eval/probes.py` `TWO_AGENT_PROBES` will use, just shorter.

<!-- on camera: I fill the probe list live. Note BOTH kinds are present and the simple probes have
should_delegate=False, because spinning up the researcher for a one-line fact only adds cost and
latency. A deep-only probe set would hide the over-delegation cost. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). Build a tiny deep/simple probe set as a list of dicts.
# None
# <!-- after-fill reference:
# demo_probes = [
#     {"q": "What is the latest evidence for managing resistant hypertension?", "kind": "deep",
#      "should_delegate": True},
#     {"q": "Compare ACE inhibitors versus ARBs for blood pressure control.", "kind": "deep",
#      "should_delegate": True},
#     {"q": "What is a normal resting heart rate for adults?", "kind": "simple",
#      "should_delegate": False},
#     {"q": "What does insulin do?", "kind": "simple", "should_delegate": False},
# ]
# kinds = {p["kind"] for p in demo_probes}
# print("kinds covered:", kinds)
# print("should stay direct (simple):",
#       [p["q"] for p in demo_probes if not p["should_delegate"]])
# -->
```

## Cell 9 - Markdown: Concept B, Beat 1 (Problem) - two setups but no comparison

```markdown
## Concept B: the single-vs-two-agent scorecard (the app build)

Now the real thing. We have two setups in the app: the Module 4 SINGLE agent (`run_medassist`, one
agent doing retrieval and web inline) and the Module 6 TWO-agent chatbot (`answer`, which checks
`should_delegate` and calls the researcher only on deep turns). What we do NOT have is a way to put
them next to each other on the same deep and simple questions, with the delegation decision visible.

<!-- on camera: this is the Concept-A idea, now on the real app. I will NOT change run_medassist,
answer, or should_delegate - I score them. I build TWO_AGENT_PROBES, a scorer that runs each probe
through the single agent AND the two-agent setup AND records the delegation decision, and a Gradio
view that shows the rows side by side. The live run happens on camera; here I build the wiring with
mocked answers. -->

We build three things: `eval/probes.py` `TWO_AGENT_PROBES` (the deep+simple set), `eval/scorecard.py`
`score_two_agent` (runs each probe through an injected single fn, two-agent fn, and policy fn, and
flags whether the decision matched), and the `app.py` two-agent scorecard view
(`run_two_agent_scorecard` plus a Gradio Accordion with a button and a table).
```

## Cell 10 - Markdown: Concept B, Beat 2 (Diagram) - single vs two-agent scorecard

```markdown
<!-- DIAGRAM: probes fan into two lanes - top "Module 4 single agent: run_medassist(q), retrieval +
web inline" and bottom "Module 6 two agents: answer(q), should_delegate? deep -> researcher (cited
brief), simple -> direct" - both meeting in a TwoAgentRow table (kind | question | delegated? |
decision ok? | single answer | two-agent answer); green caption on deep rows (delegated=yes, stronger),
green caption on simple rows (delegated=no, same fast answer); footnote "visible delta plus a decision
flag, not a numeric metric (that was Module 3 DeepEval)" -->

The picture below is the scorecard we are building. Each probe runs through both lanes, the chatbot's
delegation decision is recorded, and the two answers meet in one comparison row. The score is the
visible side-by-side plus the decision-correctness flag: a human reads the rows and sees stronger on
deep, same speed on simple, and a correct routing decision.

[View diagram](video_10/diagrams/single_vs_two_agent_scorecard.mmd)
```

## Cell 11 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a scorer over fake single/two-agent answer functions

Before we touch the app, let us practice the exact scorer shape with FAKE answer functions and a fake
policy, so the idea is clear and no tokens are spent. We write a `score_demo(single_fn, two_fn,
policy_fn, probes)` that runs each probe through both setups, records the delegation decision, and
flags whether it matched the probe's expectation.

<!-- on camera: I fill score_demo live. Note the three functions are INJECTED, so a test can pass
fakes and there are no live calls. delegated_ok is True only when the actual decision equals the
expected should_delegate - so a deep probe that did not delegate, or a simple one that did, is caught.
This is exactly the shape score_two_agent will have. -->
```

## Cell 12 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell

```python
# Isolated demo (NOT the app). A scorer over injected fake single/two-agent fns and a fake policy.
# Three fakes so no tokens are spent:
def fake_single(q):
    return "single-agent answer (retrieval + web inline)"

def fake_two(q):
    return "two-agent answer with a cited brief folded in" if "latest" in q or "Compare" in q else \
           "two-agent direct answer (no researcher)"

def fake_policy(q):
    return ("latest" in q) or ("Compare" in q)  # deep cues -> delegate

# None
# <!-- after-fill reference:
# def score_demo(single_fn, two_fn, policy_fn, probes):
#     """Run each probe through both setups; record the decision and whether it matched."""
#     rows = []
#     for p in probes:
#         delegated = bool(policy_fn(p["q"]))
#         expected = p.get("should_delegate", False)
#         rows.append({"kind": p["kind"], "q": p["q"], "delegated": delegated,
#                      "decision_ok": delegated == expected,
#                      "single": single_fn(p["q"]), "two": two_fn(p["q"])})
#     return rows
#
# for row in score_demo(fake_single, fake_two, fake_policy, demo_probes):
#     print(row["kind"], "| delegated:", row["delegated"], "| ok:", row["decision_ok"],
#           "|", row["q"][:40])
# # deep rows print delegated True, simple rows print delegated False, all decision_ok True
# -->
```

## Cell 13 - Markdown: Concept B, Beat 4 (App build) lead-in - the real probe set and scorer

```markdown
### App build: the real two-agent probe set and scorer

Now we add it to MedAssist for real. First `eval/probes.py` `TWO_AGENT_PROBES` (the deep+simple set)
and the `eval/scorecard.py` additions: a `TwoAgentRow` dataclass and `score_two_agent`, which defaults
its probes to the real `TWO_AGENT_PROBES` and runs each through an injected single fn, two-agent fn,
and `should_delegate` policy fn.

<!-- on camera: I add TWO_AGENT_PROBES to probes.py and TwoAgentRow + score_two_agent to scorecard.py.
score_two_agent imports the real TWO_AGENT_PROBES, takes injected single_agent_fn / two_agent_fn /
should_delegate_fn (so tests mock at the model boundary), and sets delegated_ok = (delegated ==
expected). The Module 2/4 score()/score_probes() stay as they are. -->
```

## Cell 14 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (TWO_AGENT_PROBES + score_two_agent)

```python
# App build: the NEW eval/probes.py TWO_AGENT_PROBES and the eval/scorecard.py additions (TwoAgentRow,
# score_two_agent). In the app TWO_AGENT_PROBES lives in eval/probes.py and score_two_agent in
# eval/scorecard.py; here we define them inline so the cell runs.
# None
# <!-- after-fill reference:
# # eval/probes.py: the two-agent deep+simple probe set
# TWO_AGENT_PROBES = [
#     {"q": "What are the current CDC flu vaccine recommendations this season?", "kind": "deep",
#      "should_delegate": True},
#     {"q": "What is the latest evidence for managing resistant hypertension in older adults?",
#      "kind": "deep", "should_delegate": True},
#     {"q": "Compare ACE inhibitors versus ARBs for blood pressure control.", "kind": "deep",
#      "should_delegate": True},
#     {"q": "What is a normal resting heart rate for adults?", "kind": "simple",
#      "should_delegate": False},
#     {"q": "What does insulin do?", "kind": "simple", "should_delegate": False},
# ]
#
# # eval/scorecard.py additions:
# @dataclass
# class TwoAgentRow:
#     question: str
#     kind: str
#     delegated: bool
#     delegated_ok: bool
#     single_answer: str
#     two_agent_answer: str
#
# def score_two_agent(single_agent_fn, two_agent_fn, should_delegate_fn, probes=None):
#     """Score the two-agent setup against the Module 4 single agent (deep+simple probes)."""
#     probes = probes if probes is not None else TWO_AGENT_PROBES
#     rows = []
#     for probe in probes:
#         q = probe["q"]
#         delegated = bool(should_delegate_fn(q))
#         expected = probe.get("should_delegate", False)
#         rows.append(TwoAgentRow(question=q, kind=probe.get("kind", ""), delegated=delegated,
#                                 delegated_ok=(delegated == expected),
#                                 single_answer=single_agent_fn(q), two_agent_answer=two_agent_fn(q)))
#     return rows
# -->
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) lead-in - the Gradio two-agent scorecard view

```markdown
### App build: the Gradio two-agent scorecard view in app.py

The last piece wires the scorer into the Gradio app. `run_two_agent_scorecard` defaults its single fn
to `medassist_agent.run_medassist` (the Module 4 single agent baseline), its two-agent fn to
`chatbot_agent.answer` (the Module 6 chatbot), and its policy fn to `should_delegate`. A new Accordion
holds a button and a Dataframe, sitting next to the Module 4 scorecard already in the app.

<!-- on camera: I add run_two_agent_scorecard to app.py and the two-agent scorecard Accordion to the
demo. run_two_agent_scorecard defaults single_fn to run_medassist, two_agent_fn to answer, and
should_delegate_fn to should_delegate - all by name - I am SCORING the two setups, not rebuilding them.
The button calls run_two_agent_scorecard and fills the Dataframe. The live run is what we press on
camera next. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (run_two_agent_scorecard + view)

```python
# App build: the app.py two-agent scorecard additions. In the app these import from medassist.* ; here
# we reuse the inline TWO_AGENT_PROBES / score_two_agent / fakes from the cells above so the cell runs.
# None
# <!-- after-fill reference:
# # app.py imports (in the real app):
# # from medassist.agent import medassist as medassist_agent          # the Module 4 single agent
# # from medassist.agents import medassist as chatbot_agent           # the Module 6 two-agent chatbot
# # from medassist.agents.delegate_policy import should_delegate
# # from medassist.eval import probes as probes_mod
# # from medassist.eval import scorecard
#
# def run_two_agent_scorecard(single_fn=None, two_agent_fn=None, should_delegate_fn=None):
#     """Run the deep+simple probes through the single agent and the two-agent setup; return rows."""
#     single_fn = single_fn or medassist_agent.run_medassist
#     two_agent_fn = two_agent_fn or chatbot_agent.answer
#     should_delegate_fn = should_delegate_fn or should_delegate
#     rows = scorecard.score_two_agent(single_fn, two_agent_fn, should_delegate_fn)
#     return [
#         [r.kind, r.question, "yes" if r.delegated else "no",
#          "ok" if r.delegated_ok else "MISMATCH", r.single_answer, r.two_agent_answer]
#         for r in rows
#     ]
#
# # inside the existing gr.Blocks(title="MedAssist") as demo, after the Module 4 scorecard Accordion:
# with gr.Accordion("Two-agent scorecard: Module 4 single agent vs the chatbot + researcher",
#                   open=False):
#     two_btn = gr.Button("Run the two-agent scorecard")
#     two_table = gr.Dataframe(
#         headers=["kind", "question", "delegated?", "decision ok?", "Module 4 single agent",
#                  "chatbot + researcher"],
#         label="two-agent probe results",
#     )
#     two_btn.click(fn=run_two_agent_scorecard, inputs=None, outputs=two_table)
# -->
```

## Cell 17 - Markdown: Verify the two-agent scorecard wiring (lead-in)

```markdown
### Verify the two-agent scorecard (mocked, no live call)

The real proof is pressing "Run the two-agent scorecard" in Gradio on camera. Here we just confirm the
wiring holds with all three functions mocked at the model boundary: the probe set has both deep and
simple, `score_two_agent` returns one row per probe, deep rows delegate, simple rows do not, and every
decision matches. This is the V10.1 / V10.2 light test.
```

## Cell 18 - Code: Verify the two-agent scorecard wiring - bare # None teaching cell

```python
# Confirm the two-agent scorecard wiring holds with all fns mocked (no live call). Fill the assertions,
# using the inline TWO_AGENT_PROBES and score_two_agent from the cells above.
# None
# <!-- after-fill reference:
# # V10.1: the probe set covers both deep and simple
# kinds = {p["kind"] for p in TWO_AGENT_PROBES}
# assert "deep" in kinds and "simple" in kinds
#
# # V10.2: score_two_agent runs both setups, records the decision, flags mismatches
# rows = score_two_agent(
#     single_agent_fn=lambda q: "single answer",
#     two_agent_fn=lambda q: "two-agent answer",
#     should_delegate_fn=lambda q: "current" in q.lower() or "latest" in q.lower()
#                                  or "compare" in q.lower(),
# )
# assert len(rows) == len(TWO_AGENT_PROBES)
# for r in rows:
#     assert r.delegated_ok, f"decision mismatch on {r.question!r}"
#     if r.kind == "deep":
#         assert r.delegated is True
#     if r.kind == "simple":
#         assert r.delegated is False
# print("two-agent scorecard wiring ok")
# -->
```

## Cell 19 - Markdown: Wrap-up, module close, and bridge to the epilogue

```markdown
## Wrap-up: the two-agent MedAssist, proven

We added `eval/probes.py` `TWO_AGENT_PROBES` (the deep+simple probe set), `eval/scorecard.py`
`score_two_agent` + `TwoAgentRow` (the single-vs-two-agent scorer with the decision flag), and the
`app.py` two-agent scorecard view (`run_two_agent_scorecard`, the Gradio Accordion). Pressing "Run the
two-agent scorecard" on camera shows every probe answered by the Module 4 single agent next to the
Module 6 two-agent setup, with the delegation decision in its own column. Deep questions delegate and
read stronger (the researcher's cited brief folded in); simple questions stay direct and fast (no
researcher spun up). This closes Module 6: the split earned its keep, and we can see it.

**App capability added this video**: the two-agent scorecard (single vs chatbot + researcher) in
Gradio.

**Module 6 is complete**: two agents (a conversational chatbot and a standalone researcher), a single
delegate-to-researcher tool, a delegation policy that answers simple questions directly, a typed
handoff (ResearchRequest in, ResearchBrief out), a timeout/budget/fallback guard around the
researcher, one cross-agent trace, and now a scorecard that proves the deep gain without slowing the
simple path.

**Production take-homes**
- Keep this two-agent probe set version-controlled and grow it from real routing failures: a question
  that should have delegated but did not, or one that delegated and should not have, becomes a new
  probe so the same mistake cannot recur.
- The 2026 consensus is that single agents often match multi-agent setups unless the task genuinely
  needs the extra agent. The decision-correctness column is how you keep proving the second agent
  earns its keep instead of just taxing every turn.
- Watch the delegation RATE, latency, and cost in production, not just answer quality: an upgrade that
  improves deep answers while quietly making every simple turn slower and pricier is a regression in
  disguise.
- This scorecard is the teaching, visible-delta version. In production you would turn it into a CI
  gate with thresholds (block a release if delegation accuracy or deep-answer quality regresses),
  often with an LLM-as-judge or a DeepEval metric harness scoring each probe.

**Next (Module 6 epilogue, Both Agents on Bedrock)**: we point BOTH agents at Claude on Bedrock (via
LiteLLM) and the researcher's retrieval at the Bedrock Knowledge Base, with no change to the agents or
the handoff, then re-run THIS exact `TWO_AGENT_PROBES` set as the parity check: the in-account
two-agent build must match the OpenAI build (deep still delegates and reads stronger, simple stays
direct).
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear: prove the two-agent split with a fixed deep+simple
      probe set scored side by side against the Module 4 single-agent baseline, with the delegation
      decision as a checkable column; closes Module 6 the way every module closes (scored in Gradio).
- [ ] sub_folders declared = [app, notebooks, slides]; all three present (app delta + concept notebook
      + before-side slide deck); no after/slides (slides are not filled in).
- [ ] App Delta states before/app contents (Video 9 fully wired two-agent symbols) and the after/app
      additions by exact artifact name: NEW `eval/probes.py` `TWO_AGENT_PROBES`; `eval/scorecard.py`
      `score_two_agent()` + `TwoAgentRow`; `app.py` `run_two_agent_scorecard()` + the Gradio two-agent
      scorecard Accordion. Matches DoD V10.1/V10.2.
- [ ] app_artifact_in (the wired two-agent symbols, esp. `answer`, `should_delegate`, `run_medassist`)
      and app_artifact_out (`TWO_AGENT_PROBES`, `score_two_agent`, `TwoAgentRow`,
      `run_two_agent_scorecard`, the two-agent scorecard view) both stated.
- [ ] before/app == prior after/app continuity recorded: before/app of Video 10 == after/app of
      Video 9; app_artifact_in of v10 == app_artifact_out of v9.
- [ ] Colab setup runnable: Cell 2 install (gradio + langgraph + langgraph-prebuilt + langchain-openai
      + litellm), Cell 3 imports + key via getpass + gradio version print; neither is `# None`.
- [ ] Two concepts, each with all 4 beats. Concept A (a fair two-agent probe set): Beat 1 Cells 4-5
      (problem + runnable naive ad-hoc check), Beat 2 Cell 6 (diagram), Beat 3 Cells 7-8 (isolated
      `# None`), Beat 4 shared with Concept B's app build (the deep/simple idea becomes the real
      TWO_AGENT_PROBES). Concept B (the scorecard): Beat 1 Cell 9, Beat 2 Cell 10 (diagram), Beat 3
      Cells 11-12 (isolated `# None` over fake answer fns), Beat 4 Cells 13-16 (app build `# None`:
      TWO_AGENT_PROBES + score_two_agent, then the Gradio view).
- [ ] Every concept has a diagram placeholder: Cell 6 -> deep_vs_simple_delegation_decision,
      Cell 10 -> single_vs_two_agent_scorecard; the deck also references
      multi_agent_cost_tradeoff_loop (Slide 12).
- [ ] Diagram index has all three diagrams with slug + path + description; three `<!-- DIAGRAM: -->`
      placeholders exist (Cell 6 notebook, Cell 10 notebook, Slide 12 deck) mapping to indexed diagrams.
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 12, 14, 16, 18); after-fill references are
      in HTML comments, not leaked into the before cell. No `# YOUR CODE`, no tiers, no signature stubs.
- [ ] Setup/naive cells that are meant to run are fully runnable (Cells 2, 3, 5, and the fake fns in
      Cell 12), NOT `# None`.
- [ ] Beat 3 is an isolated demo (Cell 8 generic deep/simple probe list; Cell 12 scorer over fake
      single/two-agent fns and a fake policy), no MedAssist dependency. Beat 4 advances MedAssist
      (Cells 14-16 add TWO_AGENT_PROBES, score_two_agent, and the app.py two-agent scorecard view).
- [ ] Beat 4 references the prior app artifact by exact name: `run_medassist` (default single_fn in
      `run_two_agent_scorecard`), `answer` (default two_agent_fn), and `should_delegate` (default
      should_delegate_fn) in Cells 14-16.
- [ ] Slides Outline present with ~13 slides; concept-first, problem felt before the fix (both
      over-delegate and never-delegate shortcuts); three diagrams referenced; the decision-correctness
      flag and the visible-delta rationale are slides.
- [ ] No new dataset/library this video; medical corpus referenced from assets/ only conceptually
      (reached through the researcher's tools when the live two-agent setup answers on camera, not
      loaded here).
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM (both agents); Gradio 6 (gr.Blocks +
      gr.Dataframe + gr.Accordion + gr.Button); no SageMaker / get_execution_role / boto3 on the main
      track; Bedrock only in the epilogue.
- [ ] No branding: no external training-company names anywhere.
- [ ] Recording timing reasonable (~38 min, within 20-40).
- [ ] Wrap-up names the capability added (the single-vs-two-agent scorecard), closes Module 6, and
      bridges to the Module 6 epilogue (both agents + same TWO_AGENT_PROBES on Bedrock as the parity
      check).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://thinking.inc/single-agent-vs-multi-agent (search snippet, June 2026) - single-agent systems
   outperform multi-agent systems on most tasks a single LLM can complete within its context window;
   multi-agent helps only when the task needs parallel execution or diverse domain knowledge. Grounds
   the felt-pain framing (the split must be PROVEN to earn its keep) and the take-home that the
   decision-correctness column keeps proving the researcher is worth its cost.
2. https://orq.ai/blog/evaluating-multi-agent-llm-systems - a comprehensive guide to evaluating
   multi-agent LLM systems with key metrics and frameworks; multi-agent systems are evaluated both
   end-to-end and per-agent/per-decision, not by a single happy run. Grounds scoring the two-agent
   setup against the single-agent baseline AND recording the delegation decision per probe
   (TwoAgentRow.delegated / delegated_ok), not just the final answer.
3. https://www.taskade.com/blog/ai-agent-routing-patterns/ - 2026 agent routing sends each request to
   the best agent/model/tool; routing patterns are scored on a cost-latency table and layered cascades
   minimize latency by only escalating when needed. Grounds should_delegate gating (deep escalates to
   the researcher, simple answers direct) and the cost-latency tradeoff the scorecard makes visible.
4. https://medium.com/@Miche/multi-agent-in-production-in-2026-what-actually-survived - in 2026
   production multi-agent work, delegating only when needed (rather than always) is what survived;
   over-delegation adds overhead with no benefit. Grounds the over-delegate shortcut pain (every simple
   turn paying the researcher tax) and the simple-probe control (should_delegate=False) in the probe
   set.
5. https://github.com/langchain-ai/scenario/blob/main/python/examples/test_llm_provider_mocking.py -
   mock LLM responses by injecting a mock client (dependency injection at the model boundary) for
   deterministic, offline agent tests. Grounds the injected single_agent_fn / two_agent_fn /
   should_delegate_fn in score_two_agent and run_two_agent_scorecard, so the unit test mocks all three
   with lambdas and makes no live calls.
6. https://pypi.org/project/gradio/ - Gradio stable is 6.19.0 (June 2026); gr.Blocks, gr.Dataframe,
   gr.Accordion, gr.Button, and gr.ChatInterface are all present and imported via `import gradio as gr`.
   Confirms the install line and the app.py two-agent scorecard view components (a second Accordion +
   Dataframe next to the Module 4 one) are current.
7. https://gradio.app/docs/gradio/dataframe - the gr.Dataframe `headers=[...]` list sets the column
   headers and a list-of-lists value is valid; a `button.click(fn, inputs=None, outputs=table)` filling
   the Dataframe is the correct pattern. Confirms run_two_agent_scorecard returning list-of-lists into
   the six-column gr.Dataframe is current.
8. https://www.adaline.ai/blog/llm-ai-agent-evaluation-2026 - the 2026 agent-evaluation guide treats an
   evaluation suite as a fixed, versioned set of tasks re-run as a regression gate, with production
   failures folded back in. Grounds the take-home that TWO_AGENT_PROBES is a living regression suite
   (add real over/under-delegation cases, gate releases, re-run on Bedrock as the epilogue parity
   check).
