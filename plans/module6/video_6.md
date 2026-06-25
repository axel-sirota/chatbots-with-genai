# Module 6 Video 6: Deciding When to Delegate to the Researcher - Build Plan

## Context

By the end of Video 5 MedAssist is TWO agents. The conversational CHATBOT
(`agents/medassist.py` `build_chatbot()`) is the inherited integrated agent
(`agent/medassist.py` `build_medassist`) given ONE extra tool, `delegate_to_researcher_tool`. That
tool's body (`agents/medassist.py` `delegate_to_researcher`) calls the standalone RESEARCHER
(`agents/researcher.py` `build_researcher()` / `research()`), which runs stateless per call with web
search and remote RAG and hands back a typed, cited brief. The contract types live in
`agents/contract.py` (`ResearchRequest`, `ResearchBrief`, `Citation`). The Gradio chat window from
Module 1 is still the live front end (`app.py` `respond()`).

The problem this video fixes: in Video 5 the chatbot has the delegate tool, but nothing decides WHEN
to use it. Leave it to the model alone and you get one of two failure modes. It either never reaches
for the researcher (deep questions get a thin, ungrounded answer) or it reaches for it constantly
(a greeting, a normal-range lookup, a thank-you all spin up the full research agent, adding seconds
of latency and a pile of tokens to turns that never needed them). Delegating everything is as wrong
as delegating nothing.

The key insight the learner leaves with: delegation is not free, so the chatbot needs a cheap, fast
TRIGGER that runs BEFORE the expensive researcher. Quick, well-known questions (a definition, a
normal range, a greeting) are answered DIRECTLY by the chatbot; only genuinely open-ended, current,
or comparative questions go to the researcher. We encode that trigger as one deterministic function,
`should_delegate(question, context) -> bool`, a lightweight heuristic with NO model call, and we gate
the delegate path on it in `answer()`. Simple chats stay fast; deep questions still get the dig.

**Coordination with Video 5**: `before/app` of Video 6 equals `after/app` of Video 5 byte-for-byte.
Carried in: `agents/medassist.py` `build_chatbot()`, `delegate_to_researcher()`,
`delegate_to_researcher_tool`, `answer()`; `agents/researcher.py` `research()`;
`agents/contract.py` `ResearchRequest` / `ResearchBrief`; `agents/researcher_guard.py`
`guarded_research()`; the inherited `agent/medassist.py` `build_medassist`; the Gradio `respond()`
path. `app_artifact_in` of Video 6 equals `app_artifact_out` of Video 5.

**Coordination with Video 7**: this video hands forward the gated delegate path: `answer()` now calls
`should_delegate(question, context)` first and only delegates when it returns True. Video 7 makes the
handoff itself TYPED end to end, constructing a `ResearchRequest` (serialized with `model_dump()`
across the boundary) and parsing the returned `ResearchBrief` with `model_validate()`, so the two
agents exchange structured data, not loose prose, on the path this video learned to gate.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM, behind LangGraph `create_react_agent`
  (the inherited chatbot agent). The policy itself makes NO model call.
- **Library choices**: langgraph + langchain + langchain-openai (the inherited `create_react_agent`
  chatbot), litellm, openai (the inherited stack). No NEW library this video: `should_delegate` is
  plain Python string matching over the existing `agents/medassist.py` `answer()` path. Versions
  reuse the Module 2 to 5 pins.
- **Dataset / source choices**: no dataset this video. The policy reads only the user's question
  text. The shared corpus stays referenced from repo-root `assets/` by the researcher when it is
  actually called.
- **App artifact**: carried IN = `build_chatbot`, `delegate_to_researcher`, `answer`, `research`,
  `ResearchRequest`, `ResearchBrief`, `guarded_research`; produced OUT =
  `agents/delegate_policy.py` (`should_delegate`, `_is_trivial`, `_TRIVIAL_CUES`, `_DEEP_CUES`,
  `_LONG_QUESTION_WORDS`) plus the gate added to `agents/medassist.py` `answer()`.
- **Diagram index**:
  - Diagram slug: `delegate_decision_flow.mmd`
    Diagram path: `plans/module6/video_6/diagrams/delegate_decision_flow.mmd`
    Description: a decision flowchart for `should_delegate(question)`. Start at the incoming user
    question; first decision node "trivial / greeting (short, in _TRIVIAL_CUES)?"; YES branches to
    "answer DIRECT (return False), no researcher"; NO flows to a second decision node "matches a
    _DEEP_CUES signal (latest / current / guideline / compare / versus / evidence / best approach
    ...)?"; YES branches to "DELEGATE (return True)"; NO flows to a third decision node "question is
    long / open-ended (word count >= 25)?"; YES branches to "DELEGATE (return True)"; NO branches to
    "quick well-known lookup: answer DIRECT (return False)". The point: cheap heuristic, deep
    questions delegate, everything else stays fast.
  - Diagram slug: `gated_answer_path.mmd`
    Diagram path: `plans/module6/video_6/diagrams/gated_answer_path.mmd`
    Description: a sequence/flow of one turn through `agents/medassist.py` `answer(question)`. The
    user message enters answer(); answer() calls should_delegate(question, context) FIRST. On False
    (the cheap path) the chatbot agent answers directly with .invoke({"messages": [...]}), no
    researcher spun up, low latency, low cost. On True (the deep path) answer() calls
    delegate_to_researcher, which runs the stateless researcher and folds the cited brief into the
    reply. A side note contrasts the two paths' latency/token cost so the learner SEES why the gate
    matters. The point: the gate sits in front of the expensive branch so simple chats never pay for
    the researcher.

## App Delta

What `before/app/` already contains (== Video 5 `after/app/`, byte-for-byte):
- `medassist/agents/medassist.py` -> `build_chatbot()`, `delegate_to_researcher()`,
  `delegate_to_researcher_tool`, `delegate_to_researcher_spec()`, `answer()`, `_format_brief()`
- `medassist/agents/researcher.py` -> `build_researcher()`, `research()`
- `medassist/agents/researcher_guard.py` -> `guarded_research()`
- `medassist/agents/contract.py` -> `ResearchRequest`, `ResearchBrief`, `Citation`
- `medassist/agents/struggle_probe.py` -> `deep_probe()`
- `medassist/agent/medassist.py` -> `build_medassist`, `default_tools` (the inherited integrated agent)
- `medassist/observability/trace.py` -> `trace`, `delegate_span`
- `medassist/app.py` -> `respond`, the `gr.Blocks` `demo`, `main`
- `medassist/config.py` -> the inherited settings

What `after/app/` must add this video:
- NEW `medassist/agents/delegate_policy.py`:
  - `_TRIVIAL_CUES` tuple: greeting / courtesy cues ("hello", "hi", "thanks", "thank you",
    "good morning", "good evening") that never need the researcher.
  - `_DEEP_CUES` tuple: signals of a deep dig ("latest", "current", "recent", "this season",
    "guideline(s)", "guidance", "evidence", "studies", "study", "research", "compare", "versus",
    " vs ", "trade-off", "tradeoff", "pros and cons", "best approach", "how should",
    "what is the best", "conflicting", "controversial", "outbreak", "recall").
  - `_LONG_QUESTION_WORDS = 25`: the word-count threshold above which an open-ended question
    delegates even without an explicit deep cue.
  - `_is_trivial(question) -> bool`: a short greeting / thanks turn (short text containing a trivial
    cue, or a question that is/starts-with a trivial cue and is <= 4 words). Mirrors the inherited
    `delegation._is_trivial` style so the two policies read consistently.
  - `should_delegate(question, context=None) -> bool`: the trigger. Empty / trivial -> False; any
    `_DEEP_CUES` match -> True; otherwise long question (>= `_LONG_QUESTION_WORDS` words) -> True;
    else (a quick well-known lookup) -> False. `context` is accepted for the contract and future
    tuning, unused by today's heuristic. No model call.
- CHANGE `medassist/agents/medassist.py` `answer()`: before invoking `delegate_to_researcher`, call
  `should_delegate(question, context)` (imported from `medassist.agents.delegate_policy`). If True,
  delegate; if False, answer directly through the chatbot agent's `.invoke({"messages": [...]})`. The
  chatbot still owns the final call; the policy only GATES the expensive branch. This is V6.1 and
  V6.2 in the Module 6 DoD.

(`build_chatbot`, `delegate_to_researcher`, and the researcher are unchanged this video: the only
new code is the cheap trigger plus the one-line gate in `answer()`. Wiring the typed handoff end to
end is Video 7's job; the WHEN-to-delegate decision is what this video adds.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept.

Group 1 - Delegating everything is as wrong as delegating nothing:
- Slide 1: Title - "When should the chatbot call the researcher?"
- Slide 2: The problem felt - Video 5 gave the chatbot the delegate tool, but no rule for WHEN. Two
  failure modes: it never delegates (deep questions get a thin answer) or it always delegates (a
  greeting spins up the full researcher, adding seconds and tokens to a turn that needed none)
- Slide 3: The concept - delegation is not free, so put a cheap, fast trigger IN FRONT of the
  expensive researcher: trivial / quick-lookup -> answer direct; deep / current / open-ended ->
  delegate. Show `delegate_decision_flow.mmd`
- Slide 4: Bridge into the build - one small function, `agents/delegate_policy.py`
  `should_delegate()`, a heuristic with no model call

Group 2 - Gate the expensive path so simple chats stay fast:
- Slide 5: Title - "Gate the delegate, not the conversation"
- Slide 6: The problem felt - even a correct trigger does nothing if the chatbot does not consult it
  first; the gate has to sit in `answer()` before `delegate_to_researcher`, or the researcher still
  runs on every turn
- Slide 7: The concept - `answer()` calls `should_delegate(question, context)` FIRST; False takes the
  cheap direct-answer path, True takes the deep delegate path. Two paths, two very different
  latency/token costs. Show `gated_answer_path.mmd`
- Slide 8: Bridge - the gate decides WHEN to hand off; next video makes the handoff itself TYPED end
  to end (a structured `ResearchRequest` in, a structured `ResearchBrief` out)

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_6/before/notebooks/when_to_delegate.ipynb`
- **After notebook (solved)**:    `module_6/video_6/after/notebooks/when_to_delegate.ipynb`
- **Before app (full copy)**:     `module_6/video_6/before/app/`  (== Video 5 after/app)
- **After app (full copy)**:      `module_6/video_6/after/app/`
- **Before slides (HTML deck)**:  `module_6/video_6/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The trigger - direct vs delegate (Concept A) | 14 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2: Gate the answer path (Concept B) | 12 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to Video 7 | 2 min | Markdown |
| **Total** | **~31 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 🧭 MedAssist Video 6: Deciding When to Delegate to the Researcher

In Video 5 we gave the chatbot a single `delegate_to_researcher` tool, so it CAN hand a deep question
to the research specialist. But nothing decides WHEN. If we leave that entirely to the model we get
one of two bad outcomes: it never delegates and deep questions get a thin, ungrounded answer, or it
delegates constantly and a simple greeting spins up the whole research agent, adding seconds of
latency and a pile of tokens to a turn that needed none. Delegating everything is as wrong as
delegating nothing.

In this notebook we add the missing trigger:
1. A cheap, fast policy, `should_delegate(question, context)`, that decides direct-answer vs delegate
   with NO model call: trivial and quick-lookup questions answer direct; deep, current, or
   open-ended ones delegate.
2. The gate itself: the chatbot consults `should_delegate` FIRST in `answer()`, so the expensive
   researcher only runs when the question earns it and simple chats stay fast.

By the end, MedAssist has `agents/delegate_policy.py` `should_delegate()` and an `answer()` path that
gates the delegate on it.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same two-agent stack we have used through Module 6. No new library this video: the
delegation policy is plain Python over the question text, and the gate is one extra line in the
chatbot's `answer()` path. These setup cells are fully runnable. If Colab asks, use
Runtime > Restart session after the install, then run the imports cell.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph langchain langchain-openai litellm openai pydantic
# Same stack as Modules 2 to 6: langgraph v1 create_react_agent (the inherited chatbot agent),
# litellm + openai (gpt-4o-mini), pydantic v2 for the inherited contract types. No new dependency
# this video: should_delegate is plain Python string matching. If Colab reports a numpy /
# typing_extensions conflict, Runtime > Restart session, then continue from the imports cell.
```

## Cell 3 - Code: Imports + LiteLLM/OpenAI key (getpass)

```python
import os, getpass
from typing import Callable

from litellm import completion

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL_ID = "gpt-4o-mini"  # OpenAI via LiteLLM, per the course manifest
```

# Concept A: The trigger - direct answer vs delegate

## Cell 4 - Markdown: Beat 1 Problem - no trigger means always or never

```markdown
## The problem: a tool with no trigger

After Video 5 the chatbot owns a `delegate_to_researcher` tool, but the only thing deciding whether
to use it is the model's mood on that turn. In practice that lands in one of two ditches. Either the
model rarely reaches for the researcher and a genuinely deep question ("what is the latest guidance
this season?") gets a quick, ungrounded answer from memory. Or it reaches for it almost always, and
"hello" or "what is a normal resting heart rate?" each spin up the full multi-step research agent,
costing seconds of latency and a stack of tokens for a turn that never needed it. We need a cheap,
explicit rule for WHEN to delegate.

<!-- on camera: show two turns through the Video 5 chatbot - a greeting that needlessly triggers the researcher (slow, expensive) and a deep question that gets answered directly without it (thin); stress that "let the model decide" is not a policy -->
```

## Cell 5 - Code: Beat 1 (runnable naive) - the cost of delegating a trivial turn

```python
# Show why "delegate everything" is wrong: time a trivial turn answered DIRECTLY by the model vs the
# same turn if it had to run several research-style steps first. (We simulate the researcher cost with
# extra round-trips; in the app it is the real multi-step researcher.)
import time

def direct_answer(q):
    return completion(model=MODEL_ID, messages=[{"role": "user", "content": q}])

def pretend_delegated(q):
    # stand-in for the researcher: a few extra model round-trips before the final answer
    for _ in range(3):
        completion(model=MODEL_ID, messages=[{"role": "user", "content": f"research step for: {q}"}])
    return direct_answer(q)

t0 = time.time(); direct_answer("hello"); direct = time.time() - t0
t0 = time.time(); pretend_delegated("hello"); delegated = time.time() - t0
print(f"direct: {direct:.1f}s   delegated: {delegated:.1f}s")
# A greeting routed through the researcher pays the deep-research cost for nothing.
```

## Cell 6 - Markdown: Beat 2 Diagram - the delegate decision flow

```markdown
## The picture: trivial, then deep cue, then long, else direct

The trigger is a small decision flow with no model call. Is the turn trivial (a greeting, a
thank-you)? Answer direct. Does it carry a deep-dig signal (latest, current, guideline, compare,
versus, evidence, best approach)? Delegate. Is it a long, open-ended question even without an explicit
cue? Delegate. Otherwise it is a quick, well-known lookup: answer direct.

<!-- DIAGRAM: decision flowchart for should_delegate(question): question -> "trivial/greeting?" YES -> answer DIRECT (return False); NO -> "matches a _DEEP_CUES signal (latest/current/guideline/compare/versus/evidence/best approach)?" YES -> DELEGATE (return True); NO -> "long/open-ended (>= 25 words)?" YES -> DELEGATE (return True); NO -> quick well-known lookup: answer DIRECT (return False) -->

[View diagram](diagrams/delegate_decision_flow.mmd)

This is the cheap heuristic we will enforce in code, run before the expensive researcher.
```

## Cell 7 - Markdown: Beat 3 lead-in - isolated demo of a cue-based router

```markdown
## Isolated demo: a tiny cue-based router

Forget the app for a moment. Write a small function that takes a question string and returns True
(delegate) or False (direct) using only two ideas: a set of "trivial" cues that always answer direct,
and a set of "deep" cues that delegate, plus a length fallback for long open-ended questions. Try it
on a greeting, a quick lookup, and a current-guidance question. This is the whole trigger mechanic in
miniature, with no MedAssist parts.

<!-- on camera: fill the router live; trivial cue -> False; any deep cue -> True; long question -> True; else False; call it on "hi", "what is a normal heart rate?", and "what is the latest flu guidance this season?" -->
```

## Cell 8 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny router: given a question, return True (delegate) / False (direct) using a trivial-cue set,
# a deep-cue set, and a length fallback (>= 25 words). Then call it on a greeting, a quick lookup,
# and a current-guidance question to show both branches. (isolated, no MedAssist app)
# None
```

## Cell 9 - Markdown: Beat 4 lead-in - add this to MedAssist as agents/delegate_policy.py

```markdown
## Now we add this to MedAssist: agents/delegate_policy.py should_delegate()

We turn the router into the real module. `should_delegate(question, context=None)` lives in
`agents/delegate_policy.py` and makes NO model call. It defines `_TRIVIAL_CUES`, `_DEEP_CUES`, and a
`_LONG_QUESTION_WORDS` threshold, plus a small `_is_trivial(question)` helper that mirrors the
inherited `delegation._is_trivial` style so the two policies read consistently. The order is exactly
the diagram: empty or trivial -> False; any deep cue -> True; long open-ended question -> True; else
(a quick well-known lookup) -> False. `context` is accepted for the contract and future tuning but
unused by today's heuristic. This is the trigger the chatbot will check before delegating.

<!-- on camera: fill _TRIVIAL_CUES, _DEEP_CUES, _LONG_QUESTION_WORDS, _is_trivial, and should_delegate live; keep it pure-Python, no model call; match the inherited _is_trivial shape by name -->
```

## Cell 10 - Code: Beat 4 app build - delegate_policy.py should_delegate (bare # None)

```python
# medassist/agents/delegate_policy.py : _TRIVIAL_CUES, _DEEP_CUES, _LONG_QUESTION_WORDS = 25,
# _is_trivial(question) -> bool, and should_delegate(question, context=None) -> bool.
# Order: empty/trivial -> False; any _DEEP_CUES match -> True; len(words) >= _LONG_QUESTION_WORDS
# -> True; else False. No model call; mirror the inherited delegation._is_trivial style.
# None
```

## Cell 11 - Markdown: Beat 4 check - drive both branches with sample questions

```markdown
## Quick check: simple questions answer direct, deep questions delegate

We call `should_delegate` on a handful of questions and confirm the routing: "hello" and "thanks" and
"What is a normal resting heart rate?" return False (answer direct); "What are the current CDC flu
guidelines this season?" and "Compare ACE inhibitors versus ARBs for resistant hypertension" and a
long open-ended question return True (delegate). No live calls; the policy reads only the text.

<!-- on camera: print should_delegate(...) for each sample; show the trivial and quick-lookup ones are False and the current/compare/long ones are True -->
```

## Cell 12 - Code: Beat 4 check (bare # None)

```python
# Call should_delegate on simple turns ("hello", "thanks", "What is a normal resting heart rate?")
# and deep turns (current guidance, a compare/versus question, a long open-ended question);
# print the True/False routing for each.
# None
```

# Concept B: Gate the answer path so simple chats stay fast

## Cell 13 - Markdown: Beat 1 Problem - a trigger nobody checks does nothing

```markdown
## The problem: the trigger only helps if answer() consults it FIRST

We have a good trigger now, but it is inert until the chatbot actually uses it. If `answer()` still
calls `delegate_to_researcher` unconditionally, the researcher runs on every turn and `should_delegate`
changes nothing. The decision has to sit at the top of `answer()`, BEFORE the expensive branch: check
the policy, take the cheap direct path on False, take the delegate path only on True. The gate is what
turns the policy into real latency and cost savings on simple chats.

<!-- on camera: show the Video 5 answer() path that delegates without checking; point out that adding should_delegate as a module is useless unless answer() gates on it -->
```

## Cell 14 - Markdown: Beat 2 Diagram - the gated answer path

```markdown
## The picture: gate the delegate inside answer()

One turn enters `answer(question)`. It calls `should_delegate(question, context)` first. False takes
the cheap path: the chatbot agent answers directly with `.invoke({"messages": [...]})`, no researcher,
low latency, low cost. True takes the deep path: `delegate_to_researcher` runs the stateless
researcher and folds the cited brief into the reply. Same window, two very different costs.

<!-- DIAGRAM: flow of answer(question): question -> should_delegate(question, context)? False -> chatbot agent .invoke direct answer (cheap, fast); True -> delegate_to_researcher -> stateless researcher -> cited brief folded into reply (deep, costly); side note contrasts the two paths' latency/token cost -->

[View diagram](diagrams/gated_answer_path.mmd)

The gate sits in front of the expensive branch, so a greeting never pays for the researcher.
```

## Cell 15 - Markdown: Beat 3 lead-in - isolated demo of gating a costly call

```markdown
## Isolated demo: gate an expensive call behind a cheap predicate

Outside the app, write a tiny `handle(question)` that takes a cheap predicate and a (pretend)
expensive function. If the predicate says "simple", return a quick direct answer; if it says
"complex", call the expensive function. Time both paths so the saving is visible. This is the gate
mechanic on its own, with no MedAssist parts.

<!-- on camera: fill handle() live; if not should-delegate predicate -> quick path; else -> expensive path; time a simple call vs a delegated call to show the gate saves the cost -->
```

## Cell 16 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny gate: handle(question) takes a cheap predicate and an expensive_fn. If the predicate says
# simple -> quick direct answer; else -> call expensive_fn. Time a simple vs a delegated call to show
# the saving. (isolated, no MedAssist app)
# None
```

## Cell 17 - Markdown: Beat 4 lead-in - wire should_delegate into answer()

```markdown
## Now we add this to MedAssist: gate answer() on should_delegate

In `agents/medassist.py` `answer(question, context="", agent=None)` we import `should_delegate` from
`medassist.agents.delegate_policy` and check it FIRST. On True we call `delegate_to_researcher(question,
context=context)` (the Video 5 path) and weave its cited brief into the reply. On False we answer
directly through the chatbot agent's `.invoke({"messages": [...]})` (defaulting `agent` to
`build_chatbot()`). The chatbot still owns the final call; the policy only gates the expensive branch,
so a trivial or quick-lookup question never spins up the researcher.

<!-- on camera: fill the gate in answer(): if should_delegate(question, context) -> delegate_to_researcher; else -> agent.invoke direct; reference build_chatbot and delegate_to_researcher by exact name -->
```

## Cell 18 - Code: Beat 4 app build - gate answer() on should_delegate (bare # None)

```python
# medassist/agents/medassist.py answer(question, context="", agent=None): import should_delegate from
# medassist.agents.delegate_policy; if should_delegate(question, context) -> return
# delegate_to_researcher(question, context=context); else answer directly via the chatbot agent
# (default agent = build_chatbot()) with .invoke({"messages": [{"role":"user","content":question}]}).
# None
```

## Cell 19 - Markdown: Beat 4 check - mock the agent and confirm the gate routes

```markdown
## Quick check: the gate delegates only for deep questions

We mock the chatbot agent (so no live call) and call `answer()` twice. A simple question
("What is a normal resting heart rate?") must NOT call `delegate_to_researcher` and returns the
agent's direct answer. A deep question ("What is the latest CDC flu guidance this season?") must take
the delegate path. We patch `delegate_to_researcher` to assert it is called only on the deep turn.

<!-- on camera: patch delegate_to_researcher; call answer() with a simple question (assert_not_called, direct answer) then a deep question (assert_called_once, brief returned) -->
```

## Cell 20 - Code: Beat 4 check (bare # None)

```python
# With a MagicMock chatbot agent and delegate_to_researcher patched: answer() on a simple question
# does NOT delegate and returns the agent's direct reply; answer() on a deep question delegates once.
# Assert both with assert_not_called / assert_called_once. (no live calls)
# None
```

## Cell 21 - Markdown: Wrap-up, take-homes, and bridge to Video 7

```markdown
## Wrap-up: the chatbot now delegates only when the question warrants it

We added `agents/delegate_policy.py` `should_delegate()` (with `_TRIVIAL_CUES`, `_DEEP_CUES`,
`_LONG_QUESTION_WORDS`, and `_is_trivial`) and gated `agents/medassist.py` `answer()` on it. A
greeting or a quick lookup is answered directly and stays fast; a current, comparative, or long
open-ended question delegates to the researcher and comes back cited. The trigger is a cheap heuristic
with no model call, so the gate itself adds no measurable latency.

Production take-homes (we kept the teaching version a simple heuristic on purpose):
- Keyword cues have false negatives: a deep question phrased without any of our deep words ("my mother
  keeps fainting after her new pills, what now?") slips through to a direct answer. Production routers
  back the keyword rule with a small intent classifier or an embedding-similarity score on query
  complexity, so meaning, not just words, drives the route.
- Cost- and latency-aware routing: real systems predict each path's expected quality, latency, and
  token cost per request and route to the cheap path unless the expected quality gain clears a
  threshold (a "call-performance threshold"), rather than a fixed keyword list.
- Confidence and escalation: let the chatbot answer directly first, then escalate to the researcher
  only if its own confidence (or a self-check) is low, so borderline questions are not pre-judged.
- Watch for over-delegation drift: log the delegate rate and the cost per turn; if the rate creeps up
  the policy is too eager and the bill grows. Observability on WHEN you delegate is as important as
  the trigger itself.
- Context-aware tuning: `should_delegate` already accepts `context`; a stronger policy uses the
  conversation so far (a follow-up to a deep thread may delegate even when the new turn looks simple).

Next (Video 7): the gate decides WHEN to hand off; the handoff itself is still a bit loose. Video 7
makes it TYPED end to end, building a structured `ResearchRequest` (serialized with `model_dump()`
across the boundary) and parsing the returned `ResearchBrief` with `model_validate()`, so the two
agents exchange structured, validated data, not prose, on the path this video learned to gate.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`agents/delegate_policy.py` should_delegate / _is_trivial / _TRIVIAL_CUES / _DEEP_CUES /
      _LONG_QUESTION_WORDS; the gate in `agents/medassist.py` answer())
- [ ] Colab setup: install + imports + LiteLLM client + getpass, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem 4/5, diagram 6, isolated # None 8, app-build # None 10)
- [ ] Concept B has all 4 beats (problem 13, diagram 14, isolated # None 16, app-build # None 18)
- [ ] Every concept has a diagram placeholder (delegate_decision_flow, gated_answer_path)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12, 16, 18, 20)
- [ ] Beat 3 is an isolated demo (stub router / pretend expensive fn); Beat 4 advances MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (answer, delegate_to_researcher,
      build_chatbot, the inherited delegation._is_trivial style)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 5 after/app recorded
- [ ] Slides outline present (two groups, one per concept)
- [ ] No dataset this video; shared corpus referenced from assets/ only when the researcher runs
- [ ] All library versions reuse the web-verified Module 2 to 6 pins (no new library this video:
      langgraph v1 create_react_agent, litellm + openai gpt-4o-mini, pydantic v2)
- [ ] Recording timing reasonable for one video (~31 min)
- [ ] Bridges to Video 7 (typed handoff: ResearchRequest model_dump / ResearchBrief model_validate)
      in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://www.langchain.com/langsmith - LangChain's multi-agent guidance frames a conversational
   agent that delegates specialized work to sub-agents and stresses that a second agent adds
   coordination and cost, so you split (and delegate) only when the single agent visibly struggles.
   Justifies the felt-pain framing (delegating everything is as wrong as delegating nothing) and the
   gate that delegates only when the question warrants it.
2. https://www.truefoundry.com - intelligent routing decides whether to call an expensive path based
   on cost, latency, and quality, often with a lightweight predictor in front of the costly model.
   Justifies should_delegate as a cheap, fast trigger run BEFORE the expensive researcher
   (gated_answer_path) rather than letting every turn pay the deep cost.
3. https://minlanyu.seas.harvard.edu - cost- and latency-constrained routing (the SCORE work) predicts
   per-request quality and length and selects the cheaper option when it meets the cost/latency target.
   Backs the cost/latency take-home: route to the cheap direct path unless the expected quality gain
   clears a threshold, instead of a fixed keyword list.
4. https://www.clickrank.ai - semantic intent detection notes that keyword-only matching misses
   meaning and produces false negatives, while hybrid LLM + rule classification captures intent.
   Backs the take-home that our keyword heuristic has false negatives and production routers add an
   intent classifier / embedding-similarity signal so meaning, not just words, drives the route.
5. https://www.linkedin.com (Multi-Agent Orchestration in Production 2026 playbook) - to avoid
   over-delegation, monitor resource usage and the handoff rate and start small, scaling gradually
   with observability on agent interactions. Backs the over-delegation-drift take-home (log the
   delegate rate and cost per turn; an eager policy grows the bill).
6. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent -
   the inherited chatbot is a create_react_agent in a tool-calling loop; the policy sits OUTSIDE that
   loop as a deterministic gate in answer(), since "when to delegate" is enforced in code, not left to
   the model's per-turn choice. Confirms the no-model-call heuristic gating an agent built on the
   pinned langgraph create_react_agent.
