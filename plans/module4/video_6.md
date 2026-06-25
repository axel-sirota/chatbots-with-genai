# Module 4 Video 6: A Grounding First, Cited Answer Policy - Build Plan

## Context

By the end of Video 5 MedAssist is ONE integrated LangGraph react agent. `agent/medassist.py`
exposes `build_medassist()` (the single entry point) which calls the inherited Module 3
`build_agent(tools=..., prompt=SYSTEM_PROMPT)`, with the full tool set from
`tools/agent_tools.py` `agent_tools()` (web search, local RAG, remote RAG, calculator, now, bmi)
and the ONE structured `agent/system_prompt.py` `SYSTEM_PROMPT` (PERSONA, SCOPE, TOOL POLICY,
REFUSALS). The Gradio chat window from Module 1 is still the live front end, driven by `app.py`
`respond()` through `run_medassist()`. Retrieval is reachable two ways already:
`rag/retrieve.py` `public_retrieve(query)` (the public medical-textbook corpus, local FAISS or
remote-routed) and `tools/web_search.py` `web_search(query)` (serper-backed current info).

The key insight the learner leaves with: a system prompt that SAYS "ground every answer in
retrieval first and cite the source" is not a guarantee. The model can ignore the retrieved
passages and answer off the top of its head, and in a medical bot that is dangerous. So we encode
the policy as a deterministic function the tests can drive: try retrieval first, fall back to the
web only when retrieval finds nothing, and REFUSE when neither grounds the answer. Every grounded
answer carries citations back to the exact sources it used. The prompt states the policy in words;
the policy function makes it true.

**Coordination with Video 5**: `before/app` of Video 6 equals `after/app` of Video 5
byte-for-byte. Carried in: `agent/medassist.py` `build_medassist()` / `run_medassist()`,
`agent/system_prompt.py` `SYSTEM_PROMPT` (and its `TOOL_POLICY` section that already states the
grounding rule in words), `tools/agent_tools.py` `agent_tools()`, `rag/retrieve.py`
`public_retrieve`, `tools/web_search.py` `web_search`, the Gradio `respond()` path.
`app_artifact_in` of Video 6 equals `app_artifact_out` of Video 5.

**Coordination with Video 7**: this video hands forward a single deterministic policy,
`agent/policy.py` `grounding_policy()`, that grounds-first across the corpus and the web. Video 7
builds `agent/routing.py` `route_source(question)` to choose WHICH retrieval source (local /
remote / web) a question should reach before the grounding policy runs, so grounding-first becomes
grounding-from-the-right-source.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM, behind LangGraph `create_react_agent`
- **Library choices**: langgraph + langchain + langchain-openai (create_react_agent), litellm,
  openai, faiss-cpu, sentence-transformers (the inherited RAG stack); no NEW library this video
  (the policy is plain Python over the existing retrieve and web_search). Versions per the Module
  2/3 pins.
- **Dataset / source choices**: the public medical corpus stays referenced from repo-root
  `assets/medical_textbooks/` (MedRAG/textbooks mirror); web results come from serper at run time.
  Nothing is copied into the app.
- **App artifact**: carried IN = `build_medassist`, `run_medassist`, `SYSTEM_PROMPT` (+
  `TOOL_POLICY`), `agent_tools`, `public_retrieve`, `web_search`; produced OUT =
  `agent/policy.py` (`grounding_policy`, `GroundedAnswer`, `UNGROUNDED_REFUSAL`,
  `_format_passages`).
- **Diagram index**:
  - Diagram slug: `grounding_decision_flow.mmd`
    Diagram path: `plans/module4/video_6/diagrams/grounding_decision_flow.mmd`
    Description: a decision flowchart for `grounding_policy(question)`. Start at the question; first
    decision node "retrieval returns passages?"; YES branches to "answer from passages, grounded_by
    = retrieval, attach source citations"; NO branches to a second decision node "web returns
    results?"; YES branches to "answer from web, grounded_by = web, cite the links"; NO branches to
    "REFUSE: UNGROUNDED_REFUSAL, grounded_by = none, no citations". Labels show this is the
    retrieve-first then web-fallback then refuse order, enforced in code, not just suggested in the
    prompt.
  - Diagram slug: `citation_assembly.mmd`
    Diagram path: `plans/module4/video_6/diagrams/citation_assembly.mmd`
    Description: a flow showing how an answer gets its citations. A list of retrieved passages, each
    a record {source, text, score}, flows into `_format_passages`; it emits two things: the answer
    TEXT (each line prefixed with its `[source]` tag) and a CITATIONS list (the distinct sources, in
    first-seen order, deduplicated). Both are packed into the `GroundedAnswer` dataclass
    (grounded_by, text, citations). A side note shows the web branch builds citations from result
    links instead. The point: citations are derived from the sources actually used, never invented.

## App Delta

What `before/app/` already contains (== Video 5 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` -> `build_medassist()`, `run_medassist()`, `default_tools()`,
  `remote_retrieve()` (the one integrated entry point)
- `medassist/agent/system_prompt.py` -> `SYSTEM_PROMPT`, `PERSONA`, `SCOPE`, `TOOL_POLICY`,
  `REFUSALS` (the TOOL_POLICY already states grounding-first + cite in words)
- `medassist/tools/agent_tools.py` -> `agent_tools()` (the tightened structured tool set)
- `medassist/rag/retrieve.py` -> `retrieve`, `public_retrieve`, `get_index`, `set_index`
- `medassist/tools/web_search.py` -> `web_search(query) -> list[dict]`
- `medassist/agent/graph.py` -> `build_agent`, `run_agent`, `_format_passages`
- `medassist/app.py` -> `respond`, the `gr.Blocks` `demo`, `main`
- `medassist/config.py` -> `get_settings`, `retrieval_source`, `model_id`

What `after/app/` must add this video:
- NEW `medassist/agent/policy.py`:
  - `UNGROUNDED_REFUSAL` constant: the message MedAssist returns when nothing grounds the answer
    (could not find it in the medical library or a reliable current source; consult a professional).
  - `GroundedAnswer` dataclass with fields `grounded_by` ("retrieval" | "web" | "none"), `text`,
    and `citations: list[str]` (default empty).
  - `_format_passages(results) -> (text, citations)`: builds the cited answer text (each line
    `[source] text`) and the deduplicated citation list (distinct sources, first-seen order).
  - `grounding_policy(question, retrieve_fn=None, web_fn=None) -> GroundedAnswer`: applies
    retrieve-first then web-fallback then refuse, always cites. `retrieve_fn` defaults to the
    inherited `rag/retrieve.py` `public_retrieve`; `web_fn` defaults to `tools/web_search.py`
    `web_search`; both are INJECTED so the unit layer mocks them (no live calls). Order: if
    `retrieve_fn(question)` returns passages, answer from them with source citations; else if
    `web_fn(question)` returns results, answer from the web and cite the links; else return
    `UNGROUNDED_REFUSAL` with `grounded_by="none"` and no citations.
- This is the concrete code behind V6.1 and V6.2 in the Module 4 DoD. It builds directly on the
  inherited `public_retrieve` and `web_search` by exact name and codifies, as one testable
  function, the grounding rule that `SYSTEM_PROMPT.TOOL_POLICY` only states in words.

(`build_medassist` is unchanged this video: the policy is added as a standalone, test-driven
module that captures the rule the prompt states. Wiring the source routing in front of it is Video
7's job; the grounding/citation guarantee itself is what this video adds.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept.

Group 1 - A prompt is not a guarantee (grounding-first, then refuse):
- Slide 1: Title - "Ground it first, or do not answer"
- Slide 2: The problem felt - the prompt SAYS retrieve first and cite, but the agent answers a
  corpus question off the top of its head, with a confident citation to a study that does not exist
- Slide 3: The concept - encode the policy in code: retrieve first, fall back to web only when
  retrieval is empty, refuse when neither grounds it. Show `grounding_decision_flow.mmd`
- Slide 4: Bridge into the build - one small module, `agent/policy.py` `grounding_policy()`, the
  rule made true and testable

Group 2 - Every grounded answer carries its sources:
- Slide 5: Title - "Cite what you used, nothing more"
- Slide 6: The problem felt - an answer with no sources is unverifiable; a fabricated citation is
  worse than none, especially in medicine
- Slide 7: The concept - derive citations from the passages actually used: tag each line `[source]`,
  dedup the source list, pack into a `GroundedAnswer`. Show `citation_assembly.mmd`
- Slide 8: Bridge - the web branch cites links instead; next video routes WHICH source a question
  reaches before grounding runs

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_6/before/notebooks/grounding_citation_policy.ipynb`
- **After notebook (solved)**:    `module_4/video_6/after/notebooks/grounding_citation_policy.ipynb`
- **Before app (full copy)**:     `module_4/video_6/before/app/`  (== Video 5 after/app)
- **After app (full copy)**:      `module_4/video_6/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_6/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Ground first, else web, else refuse (Concept A) | 14 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2: Every grounded answer cites its sources (Concept B) | 12 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to Video 7 | 2 min | Markdown |
| **Total** | **~31 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 📚 MedAssist Video 6: A Grounding First, Cited Answer Policy

MedAssist is now ONE agent with a clear system prompt that SAYS "ground every medical answer in
retrieval first, and cite the source". But a prompt is a request, not a guarantee. The model can
still answer a corpus question from its own memory, sometimes with a confident citation to a study
that does not exist. In a medical bot that is dangerous.

In this notebook we make the policy TRUE in code:
1. Encode the grounding policy as one function: retrieve first, fall back to the web only when
   retrieval finds nothing, and refuse when neither grounds the answer.
2. Make every grounded answer carry CITATIONS to the exact sources it used, never invented ones.

By the end, MedAssist has `agent/policy.py` `grounding_policy()`: a single deterministic, testable
function that turns the words in the system prompt into an enforced guarantee.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same agent + RAG stack we have used through Modules 2 to 4. No new library this
video: the grounding policy is plain Python over the retrieval and web-search tools we already have.
These setup cells are fully runnable. If Colab asks, use Runtime > Restart session after the
install, then run the imports cell.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph langchain langchain-openai litellm openai faiss-cpu sentence-transformers
# Same stack as Modules 2 to 4: langgraph v1 create_react_agent, litellm + openai (gpt-4o-mini),
# faiss-cpu for the local corpus index, sentence-transformers (all-MiniLM-L6-v2, 384-dim).
# No new dependency this video. If Colab reports a numpy/typing_extensions conflict,
# Runtime > Restart session, then continue from the imports cell.
```

## Cell 3 - Code: Imports + LiteLLM/OpenAI key (getpass)

```python
import os, getpass
from dataclasses import dataclass, field
from typing import Callable

from litellm import completion

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL_ID = "gpt-4o-mini"  # OpenAI via LiteLLM, per the course manifest
```

# Concept A: Ground first, else web, else refuse

## Cell 4 - Markdown: Beat 1 Problem - the prompt asks, the model answers anyway

```markdown
## The problem: a prompt is not a guarantee

Our system prompt already tells MedAssist to ground every medical answer in retrieval first. But
that is a polite request. Faced with a corpus question, the model can still answer from its own
parametric memory, and it can do so with a fabricated citation to a study that does not exist. The
trace might even show the correct, citable passage was available and ignored. We cannot ship that
in a medical bot.

<!-- on camera: read out the system prompt's grounding line, then show the model answering a corpus question off the top of its head with a made-up citation; stress that the prompt did not prevent it -->
```

## Cell 5 - Code: Beat 1 (runnable naive) - the model answers ungrounded despite the instruction

```python
# Ask the model a corpus-style question with ONLY a prompt instruction to ground answers in
# retrieval. No retrieval is actually wired here, so watch it answer from memory anyway.
naive_messages = [
    {"role": "system", "content": "Ground every medical answer in the retrieved library and cite the source."},
    {"role": "user", "content": "What does insulin do in the body?"},
]
naive = completion(model=MODEL_ID, messages=naive_messages)
print(naive["choices"][0]["message"]["content"])
# The instruction said "ground in retrieval", but nothing retrieved; the model answered from memory.
# A prompt alone does not enforce the policy.
```

## Cell 6 - Markdown: Beat 2 Diagram - the grounding decision flow

```markdown
## The picture: retrieve first, then web, then refuse

The policy is a small decision flow. Try retrieval; if it returns passages, answer from them. If
not, try the web; if it returns results, answer from them. If neither grounds the answer, refuse.

<!-- DIAGRAM: decision flowchart for grounding_policy: question -> "retrieval returns passages?" YES -> answer grounded_by=retrieval + cite sources; NO -> "web returns results?" YES -> answer grounded_by=web + cite links; NO -> refuse with UNGROUNDED_REFUSAL, grounded_by=none, no citations -->

[View diagram](diagrams/grounding_decision_flow.mmd)

This is the order we will enforce in code, not just suggest in the prompt.
```

## Cell 7 - Markdown: Beat 3 lead-in - isolated demo of the policy ladder

```markdown
## Isolated demo: the retrieve-then-web-then-refuse ladder

Forget the app for a moment. Write a tiny function that takes a question and two stub callables (a
fake retriever and a fake web search) and returns which source grounded the answer. Try it three
ways: retriever has a hit, retriever empty but web has a hit, both empty. This is the whole policy
mechanic in miniature, with no MedAssist parts.

<!-- on camera: fill the ladder live; if retrieve returns, use it; elif web returns, use it; else "refuse"; call it three times to show all three branches -->
```

## Cell 8 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny grounding ladder: try retrieve_fn(question); elif web_fn(question); else refuse.
# Return a label "retrieval" / "web" / "none". Then call it three times to show every branch.
# (isolated, no MedAssist app)
# None
```

## Cell 9 - Markdown: Beat 4 lead-in - add this to MedAssist as agent/policy.py

```markdown
## Now we add this to MedAssist: agent/policy.py grounding_policy()

We turn the ladder into the real module. `grounding_policy(question, retrieve_fn=None, web_fn=None)`
defaults `retrieve_fn` to the inherited `rag.retrieve.public_retrieve` and `web_fn` to
`tools.web_search.web_search`, but both are INJECTED so tests mock them with no live calls. It
returns a `GroundedAnswer` dataclass (`grounded_by`, `text`, `citations`). The order is exactly the
diagram: retrieval first, web fallback, then the `UNGROUNDED_REFUSAL` constant when neither grounds
it. This is the policy the `SYSTEM_PROMPT.TOOL_POLICY` only stated in words, now made true.

<!-- on camera: fill GroundedAnswer, UNGROUNDED_REFUSAL, and grounding_policy live; default retrieve_fn to public_retrieve and web_fn to web_search by exact name; leave _format_passages for Concept B -->
```

## Cell 10 - Code: Beat 4 app build - GroundedAnswer + grounding_policy (bare # None)

```python
# medassist/agent/policy.py : GroundedAnswer dataclass (grounded_by, text, citations),
# UNGROUNDED_REFUSAL constant, and grounding_policy(question, retrieve_fn=None, web_fn=None).
# Default retrieve_fn to rag.retrieve.public_retrieve and web_fn to tools.web_search.web_search.
# Order: retrieval passages -> grounded_by="retrieval"; else web results -> grounded_by="web";
# else UNGROUNDED_REFUSAL with grounded_by="none" and no citations. (citation building in Concept B)
# None
```

## Cell 11 - Markdown: Beat 4 check - drive all three branches with mocked sources

```markdown
## Quick check: drive the policy with mocked retrieve and web

We call `grounding_policy` three times with injected stubs: a question the retriever answers, a
current-events question the retriever misses but the web answers, and an out-of-scope question
neither answers. We confirm `grounded_by` is "retrieval", "web", and "none" in turn, and that the
refusal text comes back for the last one. No live calls.

<!-- on camera: pass retrieve_fn / web_fn stubs and assert grounded_by for each of the three branches; show the refusal message on the none branch -->
```

## Cell 12 - Code: Beat 4 check (bare # None)

```python
# Call grounding_policy three times with mocked retrieve_fn / web_fn to exercise retrieval, web,
# and refuse. Print grounded_by for each; show UNGROUNDED_REFUSAL on the none branch.
# None
```

# Concept B: Every grounded answer cites its sources

## Cell 13 - Markdown: Beat 1 Problem - an answer with no (or fake) sources is unverifiable

```markdown
## The problem: an answer without real sources cannot be trusted

Grounding-first decides WHERE the answer comes from, but the user still needs to SEE the sources to
trust it, and those sources must be the ones actually used. An answer with no citations is
unverifiable; an answer with a fabricated citation is worse than none, especially in medicine. We
need the citations to be derived from the retrieved passages themselves, not written by the model.

<!-- on camera: show a grounded answer with no source list, and a fabricated citation; point out the user cannot tell real from invented -->
```

## Cell 14 - Markdown: Beat 2 Diagram - citation assembly from the passages used

```markdown
## The picture: citations come from the passages, not the model

Each retrieved passage is a record with a `source`. We tag every answer line with its `[source]`
and collect the distinct sources into a deduplicated citation list, then pack both into the
`GroundedAnswer`. The web branch builds its citation list from the result links instead.

<!-- DIAGRAM: citation assembly flow: list of {source,text,score} passages -> _format_passages -> (answer text with each line prefixed [source]) + (deduped distinct sources list) -> GroundedAnswer(grounded_by, text, citations); side note: web branch cites links -->

[View diagram](diagrams/citation_assembly.mmd)

This shows the citations are derived from the sources actually used, never invented.
```

## Cell 15 - Markdown: Beat 3 lead-in - isolated demo of building a citation list

```markdown
## Isolated demo: turn passages into cited text + a deduped source list

Outside the app, take a small list of passage records (each with a `source` and `text`), build an
answer string where each line is prefixed with its `[source]`, and build a citation list of the
distinct sources in first-seen order (so a source that appears twice is listed once). This is the
citation mechanic on its own.

<!-- on camera: fill the loop live; prefix each line with [source]; dedup sources preserving order; show two passages from the same source collapse to one citation -->
```

## Cell 16 - Code: Beat 3 isolated demo (bare # None)

```python
# Given passages = [{"source","text","score"}, ...], build cited answer text (each line "[source] text")
# and a deduped citation list (distinct sources, first-seen order). (isolated, no MedAssist app)
# None
```

## Cell 17 - Markdown: Beat 4 lead-in - add _format_passages and wire citations into the policy

```markdown
## Now we add this to MedAssist: _format_passages and citations in grounding_policy

In `agent/policy.py` we add `_format_passages(results)` returning `(text, citations)`: the cited
answer text and the deduplicated source list, exactly as the isolated demo. Then we wire it into the
retrieval branch of `grounding_policy` so a retrieval-grounded `GroundedAnswer` carries its source
citations; the web branch fills `citations` from the result links. The refuse branch keeps an empty
citation list. Same function we built in Concept A, now returning real citations.

<!-- on camera: fill _format_passages, then call it inside grounding_policy's retrieval branch; build web citations from links; by exact name reuse public_retrieve / web_search result shapes -->
```

## Cell 18 - Code: Beat 4 app build - _format_passages + citations wired in (bare # None)

```python
# medassist/agent/policy.py : _format_passages(results) -> (text, citations) with each line
# "[source] text" and deduped distinct sources (first-seen order). Use it in grounding_policy's
# retrieval branch; build the web branch citations from result links; refuse branch has no citations.
# None
```

## Cell 19 - Markdown: Beat 4 check - a corpus answer that carries its citations

```markdown
## Quick check: a retrieval-grounded answer with real citations

We call `grounding_policy` with a mocked retriever returning two passages from the same source. The
returned `GroundedAnswer` is grounded_by "retrieval", its text shows the `[source]` tags, and its
`citations` list has that one source exactly once (deduped). Then we show the web branch citing the
result link. No live calls.

<!-- on camera: mock retrieve_fn with two same-source passages; assert citations has one entry; then mock web_fn and show the link in citations -->
```

## Cell 20 - Code: Beat 4 check (bare # None)

```python
# Mock retrieve_fn (two same-source passages) and confirm GroundedAnswer.citations dedups to one
# source and the text carries [source] tags. Then mock web_fn and show the link cited.
# None
```

## Cell 21 - Markdown: Wrap-up, take-homes, and bridge to Video 7

```markdown
## Wrap-up: the grounding policy is now true, not just stated

We added `agent/policy.py` `grounding_policy()` (with `GroundedAnswer`, `UNGROUNDED_REFUSAL`, and
`_format_passages`). It enforces retrieve-first, then web-fallback, then refuse, and every grounded
answer carries citations derived from the sources actually used. The system prompt states the
policy in words; this function makes it true and testable. The retrieve and web tools are injected,
so the unit layer drives all three branches with no live calls.

Production take-homes (we kept the teaching version simple on purpose):
- Document-level vs per-claim citations: we cite the source filename per passage; production systems
  attribute each CLAIM in the answer to its supporting span (doc_id + version + content hash) so a
  user can check the exact sentence, not just the document.
- A faithfulness gate, not just an order: a stronger policy scores whether the drafted answer is
  actually supported by the retrieved passages and re-retrieves or refuses below a threshold, rather
  than trusting that "retrieval returned something" means "the answer is grounded".
- Refuse honestly: the refusal should point to a professional and never guess; abstention ("know
  when not to answer") is a feature in a medical bot, not a failure.
- Stable provenance: when the index is rebuilt, citation ids should stay stable (hash the span),
  so an answer's sources remain checkable over time.
- Confidence thresholds: a low-similarity retrieval hit can be worse than none; production gates on
  the retrieval score before treating passages as grounding.

Next (Video 7): grounding-first is not enough with three sources. `agent/routing.py`
`route_source(question)` will decide WHICH source a question should reach (local private files,
the remote public corpus, or the web) BEFORE the grounding policy runs, so grounding-first becomes
grounding-from-the-right-source.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`agent/policy.py` grounding_policy/GroundedAnswer/UNGROUNDED_REFUSAL/_format_passages)
- [ ] Colab setup: install + imports + LiteLLM client + getpass, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem 4/5, diagram 6, isolated # None 8, app-build # None 10)
- [ ] Concept B has all 4 beats (problem 13, diagram 14, isolated # None 16, app-build # None 18)
- [ ] Every concept has a diagram placeholder (grounding_decision_flow, citation_assembly)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12, 16, 18, 20)
- [ ] Beat 3 is an isolated demo (stub callables / plain passage list); Beat 4 advances MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (public_retrieve, web_search,
      SYSTEM_PROMPT.TOOL_POLICY, the GroundedAnswer carried from Concept A into Concept B)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 5 after/app recorded
- [ ] Slides outline present (two groups, one per concept)
- [ ] Public corpus referenced from assets/ (not copied); web results from serper at run time
- [ ] All library versions reuse the web-verified Module 2/3 pins (no new library this video:
      langgraph v1, litellm + openai gpt-4o-mini, faiss-cpu, sentence-transformers all-MiniLM-L6-v2)
- [ ] Recording timing reasonable for one video (~31 min)
- [ ] Bridges to Video 7 (agent/routing.py route_source) in wrap-up

# RESEARCH VALIDATED (June 2026)

Re-validated via kryla wsk (tavily backend), 5 search cycles, June 2026.

1. https://www.linkedin.com/ (LangGraph vs Others: System Prompt Placement in AI Agents) and
   https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent -
   in a LangGraph create_react_agent the system prompt guides behavior but is a request set on the
   model, not an enforced rule; the github issue create_react_agent #4756 shows the model can omit or
   alter raw output despite the system prompt. This justifies encoding grounding in BOTH the
   SYSTEM_PROMPT (words) and a deterministic policy.grounding_policy() (the enforced guarantee) -
   "a prompt is not a guarantee" is the felt-pain framing of Concept A.
2. https://futureagi.com/blog (LLM Hallucination 2026: Causes and Detection) and
   https://teledirectmd.com (Hallucination Rates in Medical AI: Citation Fabrication Data) - models
   fabricate or misattribute citations as a distinct failure mode, and peer-reviewed studies now
   quantify how often medical AI fabricates references. This is the Beat 1 felt-pain for Concept B
   (a confident citation to a study that does not exist) and the UNGROUNDED_REFUSAL /
   grounded_by="none" branch.
3. https://www.emergentmind.com (Citation Hallucinations) and
   https://www.inra.ai (How to Prevent AI Citation Hallucinations 2026) - citation hallucinations
   are fabricated or misattributed references; prevention relies on source-link validation and
   citing only verified sources. Justifies _format_passages building citations from the passages
   actually used (prefix each line with its [source] tag; dedup distinct sources), never invented.
4. https://techcommunity.microsoft.com/blog/azuredevcommunityblog/confidence-aware-rag-teaching-your-ai-pipeline-to-acknowledge-uncertainty/4515061 -
   confidence-aware RAG returns a status, a confidence judgement, and the sources used, and
   explicitly acknowledges "some aspects of your question were not covered in available documents":
   a reliable AI must know when not to answer. Justifies the refuse branch and the confidence /
   faithfulness-gate take-homes.
5. https://www.codebrains.co.in (Corrective RAG: The Self-Healing Retrieval Layer) and
   https://pub.towardsai.net (Corrective RAG (CRAG): When Your Retriever Gets It Wrong) -
   corrective RAG detects when the knowledge base lacks a clear answer and switches to a fallback
   (web search or human). Confirms the retrieve-first then web-fallback ordering of grounding_policy.
6. https://www.mdpi.com (Evaluating RAG Variants for Clinical Decision Support) and
   https://medinform.jmir.org (Ethical Imperatives for RAG in Clinical Nursing) - clinical RAG
   evaluations and ethical-imperative viewpoints make traceable, retrieval-grounded answers the
   primary hallucination-mitigation lever where precision is paramount. Supports the grounding-first
   stance for a medical informational bot.
7. https://techplustrends.com (Defensible RAG: 2026 Enterprise Implementation) and
   https://arxiv.org (CHARM: Cascading Hallucination in Agentic RAG) - 2026 defensible/agentic RAG
   carries provenance and a structured audit trail so every claim cites a checkable source, and
   multi-step agentic pipelines can cascade hallucinations without it. Confirms the GroundedAnswer
   carrying (grounded_by, text, citations) as the answer contract and motivates the per-claim
   provenance take-home.
