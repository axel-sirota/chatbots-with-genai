# Module 6 Video 7: Passing Context and Returning a Structured Brief - Build Plan

sub_folders: [app, notebooks, slides]
slug: typed-handoff

## Context

By this point MedAssist is TWO agents. The conversational CHATBOT
(`medassist/agents/medassist.py` `build_chatbot()`, the inherited integrated
`medassist.agent.medassist.build_medassist` plus one extra tool) talks to the user; a standalone
RESEARCHER (`medassist/agents/researcher.py` `build_researcher()` / `research()`, its own
`create_react_agent` with `web_search` + `remote_retrieve`) digs deeply when asked. Video 5 wired the
chatbot to call the researcher through `delegate_to_researcher` / `delegate_to_researcher_tool`. Video
6 added the gate `medassist/agents/delegate_policy.py` `should_delegate(question, context)` so simple
questions answer directly and only deep ones delegate. The two typed objects that define the boundary,
`medassist/agents/contract.py` `ResearchRequest` and `ResearchBrief` (plus `Citation`), were DESIGNED
in video 3 as Pydantic v2 `BaseModel` subclasses.

This video makes that boundary REAL. Until now the delegate path could have passed loose prose back and
forth, and a researcher could hand back anything. The felt pain: in a two-agent system, the most common
failure is the handoff itself. The chatbot asks for one thing, the researcher returns another shape,
and the chatbot reads a field that is not there or trusts a brief that is actually broken. Video 7
enforces the typed contract IN the delegate path: the chatbot constructs a `ResearchRequest`, serializes
it across the agent boundary with `model_dump()`, and the researcher's return is parsed back with
`ResearchBrief.model_validate(...)`. A malformed brief (missing the required `summary`, a wrong type)
raises `pydantic.ValidationError` and is REJECTED, not silently woven into a medical answer.

The key insight the learner leaves with: a typed contract is what keeps a multi-agent system reliable.
Two agents exchange STRUCTURED DATA, not free text, so each side knows exactly what it gets and a bad
handoff is caught at the boundary instead of surfacing as a wrong answer three steps later. In Pydantic
v2 the contract enforces itself: required fields (no default) must be present, optional fields (with a
default) may be omitted, and `model_validate` raises on anything that does not fit.

**Coordination with Video 6**: Video 6 hands forward `medassist/agents/delegate_policy.py`
`should_delegate(question, context)` and the chatbot's `answer(...)` that gates the delegate behind it.
So `before/app` of this video equals Video 6 `after/app` byte-for-byte. `app_artifact_in` of this video
equals `app_artifact_out` of Video 6: `medassist.agents.delegate_policy.should_delegate`, plus the
inherited `medassist.agents.medassist.delegate_to_researcher` / `delegate_to_researcher_tool` /
`build_chatbot`, `medassist.agents.researcher.research`, and the contract types
`medassist.agents.contract.ResearchRequest` / `ResearchBrief` / `Citation` from video 3. This video
does NOT add a new module; it ENFORCES the contract inside the existing `delegate_to_researcher` path.

**Coordination with Video 8**: This video hands forward a delegate path that REJECTS a malformed brief
by raising `pydantic.ValidationError` at the boundary (`ResearchBrief.model_validate(...)`). Video 8
(errors-timeouts-cost) wraps the researcher in `medassist/agents/researcher_guard.py`
`guarded_research(request)`, which CATCHES that rejection (and timeouts / over-budget / exceptions) and
degrades to a `_fallback_brief` so the chatbot never hangs or crashes. The typed enforcement here is
exactly what gives video 8 a clean failure to catch. So this video's `app_artifact_out` is video 8's
`app_artifact_in`.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). The notebook can run
  the contract round-trip OFFLINE (pure Pydantic, no model call); the live two-agent delegate is shown
  with the model boundary mocked so the lesson is fast and deterministic.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (inherited from Module 2 on); both agents already sit behind
  LiteLLM so the provider stays swappable. This video makes NO new LLM call of its own; the concept is
  the TYPED BOUNDARY, which is pure Pydantic.
- **Library choices** (web-verified, June 2026): Pydantic v2 (2.13.x line; the built app pins 2.13.4)
  for `BaseModel`, `Field`, `model_dump()`, `model_dump(mode="json")`, `model_validate()`, and
  `ValidationError`. LangGraph / langchain-core inherited (the agent-as-tool delegate is unchanged
  here). No new third-party library this video.
- **Dataset / source choices**: no dataset load this video; the medical corpus stays referenced from
  repo-root `assets/` through the inherited `remote_retrieve`. The notebook uses a tiny fixture
  `ResearchBrief` (a diabetes / insulin example) so the round-trip is concrete and offline.
- **App artifact**: carried IN = `medassist.agents.delegate_policy.should_delegate`,
  `medassist.agents.medassist.delegate_to_researcher`, `medassist.agents.researcher.research`,
  `medassist.agents.contract.ResearchRequest` / `ResearchBrief` / `Citation`. Produced OUT = the
  ENFORCED typed round-trip inside `medassist.agents.medassist.delegate_to_researcher` (build
  `ResearchRequest`, `model_dump()` across the boundary, `ResearchBrief.model_validate(...)` on return,
  reject a malformed brief via `pydantic.ValidationError`).
- **Diagram index**:
  - Diagram slug: `typed-handoff-contract.mmd`
  - Diagram path: `plans/module6/video_7/diagrams/typed-handoff-contract.mmd`
  - Description: a left-to-right cross-agent handoff diagram contrasting a LOOSE prose handoff with the
    TYPED contract. TOP lane (faded / crossed-out, "the problem"): a CHATBOT box sends a free-text
    string "look into the latest insulin guidance" to a RESEARCHER box, which returns a free-text blob;
    a red callout "the chatbot guesses the shape; a missing or wrong field surfaces as a wrong answer
    later". BOTTOM lane ("the fix", solid): the CHATBOT box builds a typed ResearchRequest object drawn
    as a small record with fields {question (required), context, focus, max_sources=5}; an arrow labeled
    "model_dump() -> dict" crosses the AGENT BOUNDARY (a vertical dashed line marked "serialize across
    the boundary") into the RESEARCHER box; the researcher returns a typed ResearchBrief drawn as a
    record with fields {question (required), summary (required), citations: list[Citation], confidence};
    an arrow labeled "ResearchBrief.model_validate(...)" passes through a VALIDATION GATE diamond
    "valid?" with two exits: YES -> "fold the cited brief into the reply" (green), NO ->
    "pydantic.ValidationError -> reject, do NOT use (v8 guard falls back)" (red). A side note marks
    required vs optional: "no default = required (question, summary); has default = optional (context,
    focus, citations, confidence)". Caption the punchline: the two agents exchange a typed object, not
    prose; a malformed brief is caught at the boundary, not three steps later.

## App Delta

What `before/app/` already contains (== Video 6 `after/app/`, byte-for-byte):
- `medassist/agents/contract.py` -> `Citation`, `ResearchRequest`, `ResearchBrief` (Pydantic v2
  `BaseModel` subclasses, designed in video 3). `ResearchRequest`: `question` (required), `context`,
  `focus`, `max_sources=5`. `ResearchBrief`: `question` (required), `summary` (required),
  `citations: list[Citation]` (default empty), `confidence=0.5`, and `cited_sources()`.
- `medassist/agents/researcher.py` -> `build_researcher()`, `research(request: ResearchRequest) ->
  ResearchBrief` (the standalone researcher, video 4).
- `medassist/agents/medassist.py` -> `build_chatbot()`, `delegate_to_researcher(...)`,
  `delegate_to_researcher_tool`, `delegate_to_researcher_spec()`, `answer(...)` (video 5).
- `medassist/agents/delegate_policy.py` -> `should_delegate(question, context)` and the chatbot's
  `answer(...)` gating on it (video 6).
- The inherited Module 2-5 spine: `medassist/agent/medassist.py` `build_medassist`, `agent/graph.py`
  `build_agent` / `web_search`, `tools/web_search.py` `web_search`, `rag/remote.py` `remote_retrieve`,
  `tools/schemas.py` `tool_spec`, `observability/trace.py` `trace`, `agent/budget.py` `budget_guard`,
  `app.py` `respond()`, the Gradio UI, `config`.

What `after/app/` must add this video (ENFORCE the typed round-trip inside the existing delegate path;
no new module):
- In `medassist/agents/medassist.py` `delegate_to_researcher(question, context="", focus="")`:
  - build a typed `ResearchRequest(question=question, context=context, focus=focus)`,
  - serialize it ACROSS THE AGENT BOUNDARY with `payload = request.model_dump()` and rebuild the typed
    request on the other side with `typed_request = ResearchRequest.model_validate(payload)` (the two
    agents exchange typed data through a dict, not loose prose),
  - call the researcher with the typed request (in the built app this goes through the v8 guard added
    later; for v7 the path calls the researcher and consumes its return),
  - ENFORCE the return contract: `brief = ResearchBrief.model_validate(brief)` so a malformed brief
    raises `pydantic.ValidationError` and is REJECTED here, not silently used; the v8 guard (next video)
    catches that and degrades to a fallback,
  - weave the validated brief into the reply via `_format_brief(brief)` (summary + a Sources block from
    `brief.citations`), so the structured citations survive the handoff (V7.3).
- No change to the contract types themselves, the researcher, the delegate policy, the agent spine, RAG,
  memory, guardrails, tracing, budget, config, or the Gradio UI. The UI keeps running unchanged; this
  video hardens the data that crosses between the two agents.

Beat 4 builds on the prior artifacts by exact name: it constructs the video-3 `ResearchRequest`,
serializes with `model_dump()`, calls the video-4 `research`, and validates the returned video-3
`ResearchBrief` with `model_validate` inside the video-5 `delegate_to_researcher`, behind the video-6
`should_delegate` gate. Nothing is reimplemented; the contract is ENFORCED in the existing path.

app_artifact_in: `medassist.agents.delegate_policy.should_delegate`,
`medassist.agents.medassist.delegate_to_researcher`, `medassist.agents.researcher.research`,
`medassist.agents.contract.ResearchRequest`, `medassist.agents.contract.ResearchBrief`,
`medassist.agents.contract.Citation`
app_artifact_out: the enforced typed round-trip inside
`medassist.agents.medassist.delegate_to_researcher` (`ResearchRequest` built and `model_dump()`-ed
across the boundary; `ResearchBrief.model_validate(...)` on return; malformed brief rejected via
`pydantic.ValidationError`)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(typed handoff: a structured request in, a structured cited brief out, enforced):
- Slide 1: Title hook - "Passing Context and Returning a Structured Brief." Subtitle: a typed contract
  is what keeps a two-agent system reliable.
- Slide 2: The problem felt - our two agents could pass loose prose. The chatbot says "look into the
  latest insulin guidance"; the researcher hands back a blob. The chatbot then guesses where the
  summary is and whether there are citations. In multi-agent systems, most failures ARE handoff
  failures: a missing or mis-shaped field surfaces as a wrong medical answer three steps later, not at
  the boundary where it happened.
- Slide 3: The concept and the contract - the two typed objects from video 3. `ResearchRequest`
  (question required; context, focus, max_sources optional) is what the chatbot passes IN.
  `ResearchBrief` (question + summary required; citations, confidence optional) is what the researcher
  returns OUT. Present `typed-handoff-contract.mmd` (loose lane vs typed lane, with the validation gate).
- Slide 4: How Pydantic enforces it - across the agent boundary the chatbot does `request.model_dump()`
  (a plain dict; `model_dump(mode="json")` for a JSON-safe payload) and the researcher's return is
  parsed with `ResearchBrief.model_validate(...)`. Required fields (no default) must be present; a
  missing `summary` or a wrong type raises `pydantic.ValidationError`. The contract enforces itself.
- Slide 5: The bridge into the build - we ENFORCE this inside the existing `delegate_to_researcher`: a
  malformed brief is rejected at the boundary, not woven into the answer. Next video wraps the call in a
  timeout + budget + fallback so that rejection (and slow / failing researchers) degrades gracefully.

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_7/before/notebooks/typed_handoff.ipynb`
- **After notebook (solved)**:    `module_6/video_7/after/notebooks/typed_handoff.ipynb`
- **Before app (full copy)**:     `module_6/video_7/before/app/`  (== Video 6 after/app, byte-for-byte)
- **After app (full copy)**:      `module_6/video_7/after/app/`   (enforces the typed round-trip in delegate_to_researcher)
- **Before slides (HTML deck)**:  `module_6/video_7/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - a loose prose handoff is unreliable | 6 min | Problem markdown + naive "parse the blob" demo (runnable) |
| Section 2: The typed-contract diagram (loose lane vs typed lane + validation gate) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - model_dump / model_validate round-trip and a rejected brief | 9 min | Beat 3, live-fill # None |
| Section 4: App build - enforce the round-trip in delegate_to_researcher | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 8 | 3 min | Markdown |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (the typed handoff: a structured request in, a structured cited brief out,
enforced at the boundary), taught with the full 4-beat arc. Setup cells are fully runnable in both
before and after. Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Passing Context and Returning a Structured Brief 🤝

MedAssist is now TWO agents: a conversational chatbot that talks to you, and a researcher that digs
deeply when a question warrants it. The chatbot decides when to delegate (last video) and calls the
researcher as a tool. But what actually CROSSES between them? Right now it could be loose prose: the
chatbot asks in plain text, the researcher answers in plain text, and the chatbot guesses where the
summary is and whether there are any sources.

In a multi-agent system, that handoff is where things break. The most common failure is not a bad
model; it is a mis-shaped handoff: a field the chatbot expected is missing, or the brief is malformed,
and it surfaces as a wrong medical answer three steps later instead of being caught at the boundary.

In this video you will:
- Feel why a loose, free-text handoff between the two agents is unreliable.
- Learn the TYPED CONTRACT: the chatbot passes a `ResearchRequest` and the researcher returns a
  `ResearchBrief` (both Pydantic v2 models we designed in video 3). Across the boundary the chatbot
  serializes the request with `model_dump()`, and the return is parsed back with
  `ResearchBrief.model_validate(...)` so a malformed brief is REJECTED, not silently used.
- Enforce that round-trip inside the existing `delegate_to_researcher` in MedAssist, so the two agents
  exchange structured data and a bad brief raises `pydantic.ValidationError` at the boundary.

The big idea: a typed contract is what keeps a multi-agent system reliable. Two agents exchange a
structured object, not prose, and the contract enforces itself.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

The concept here is the TYPED BOUNDARY, which is pure Pydantic, so the round-trip runs offline with no
model call. We install Pydantic v2 (the contract types), and the inherited LangGraph / langchain-core
stack so we can import the MedAssist agents package. We do not need a live OpenAI key to learn the
contract; when we run the live delegate at the end we mock the model boundary so the lesson stays fast
and deterministic. These setup cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q "pydantic>=2.13,<3" langgraph langchain-core litellm
```

## Cell 3 - Code: Imports + the contract types (runnable setup)

```python
import os

# Quiet the tokenizers fork warning; no model call is needed to learn the typed contract.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pydantic import BaseModel, Field, ValidationError

# The two typed objects that define the boundary between the chatbot and the researcher. These are the
# SAME contracts we designed in video 3 (medassist/agents/contract.py); shown here so the notebook is
# self-contained. Required fields have NO default; optional fields have a default.
class Citation(BaseModel):
    source: str = Field(description="The source label: a textbook name, a URL, or a retrieval tag.")
    snippet: str = Field(default="", description="The supporting passage text (kept short).")

class ResearchRequest(BaseModel):
    question: str = Field(description="The user's question to research (required).")
    context: str = Field(default="", description="Relevant conversation context for the researcher.")
    focus: str = Field(default="", description="An optional narrowing of the research focus.")
    max_sources: int = Field(default=5, description="A soft target for how many sources to cite.")

class ResearchBrief(BaseModel):
    question: str = Field(description="The question that was researched (echoed back).")
    summary: str = Field(description="The researcher's synthesized answer (required).")
    citations: list[Citation] = Field(default_factory=list, description="The sources backing the summary.")
    confidence: float = Field(default=0.5, description="The researcher's confidence, 0.0 to 1.0.")

print("contract ready:", ResearchRequest.__name__, "->", ResearchBrief.__name__)
```

## Cell 4 - Code: A tiny fixture brief (runnable setup)

```python
# A small, well-formed ResearchBrief standing in for what the researcher would return, so the round-trip
# is concrete and offline. The SHAPE is the point: a question, a summary, and a list of typed citations.
FIXTURE_BRIEF = ResearchBrief(
    question="What does the latest guidance say about insulin for type 2 diabetes?",
    summary=("Current guidance reserves insulin for type 2 diabetes when lifestyle measures and oral "
             "agents like metformin do not reach glycemic targets; it is informational, not a dosing "
             "recommendation."),
    citations=[
        Citation(source="Endocrine_Tiny.txt", snippet="insulin lowers blood glucose"),
        Citation(source="https://example.org/t2dm-guidance", snippet="stepwise therapy escalation"),
    ],
    confidence=0.8,
)
print("fixture summary:", FIXTURE_BRIEF.summary[:48], "...")
print("fixture sources:", FIXTURE_BRIEF.cited_sources())
```

## Cell 5 - Markdown: Beat 1 - the problem (a loose prose handoff is unreliable)

```markdown
## Section 1: The problem - a loose prose handoff

Imagine the two agents pass plain strings. The chatbot sends "look into the latest insulin guidance"
and the researcher hands back a free-text blob. To use it, the chatbot must PARSE that blob: find the
summary, hunt for sources, decide if it is even complete. There is no guarantee the brief has a summary
at all, and a missing or mis-shaped field is not caught here; it shows up later as a wrong or unsourced
medical answer. That is the classic multi-agent failure: the handoff, not the model, is what broke.

<!-- on camera: stress that "the two agents just talk in text" is the unreliable default. Show parsing a
free-text blob to pull out a summary and sources, and show that a blob with no real summary slips
through silently - nothing catches it at the boundary. That is the pain a typed contract removes. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# A loose prose handoff: the researcher returns a free-text blob and the chatbot has to guess the shape.
researcher_blob = "Summary: insulin is used when oral agents fail. (sources unclear)"
# The chatbot tries to fish out the parts by hand - brittle string parsing.
summary_guess = researcher_blob.split("Summary:", 1)[-1].strip() if "Summary:" in researcher_blob else ""
has_sources = "http" in researcher_blob or ".txt" in researcher_blob
print("guessed summary:", summary_guess[:50])
print("found any sources?", has_sources)        # False - we cannot tell, and nothing flags it

# A worse case: a blob with no real answer still "parses" to an empty string and slips through silently.
broken_blob = "I could not find much."
print("broken summary:", broken_blob.split("Summary:", 1)[-1].strip())   # the whole blob; no error raised
# Nothing here REJECTS a bad handoff. We need a typed contract that catches it at the boundary.
```

## Cell 7 - Markdown: Beat 2 - the typed-contract diagram

```markdown
## Section 2: The typed contract (diagram first)

Before any code: here is the boundary. The TOP lane is the loose prose handoff we just felt - the
chatbot guesses the shape and a bad brief surfaces later. The BOTTOM lane is the fix: the chatbot builds
a typed `ResearchRequest`, serializes it across the agent boundary with `model_dump()`, the researcher
returns a typed `ResearchBrief`, and the chatbot parses it back with `ResearchBrief.model_validate(...)`
through a validation gate. Valid briefs are folded into the reply with their citations; a malformed brief
raises `pydantic.ValidationError` and is rejected at the boundary.

<!-- DIAGRAM: typed-handoff-contract -->

The diagram shows the two lanes so the contrast is unmistakable: prose in / blob out (unreliable) versus
a typed ResearchRequest in / a validated ResearchBrief out. The validation gate is the punchline: a bad
brief is caught HERE, not three steps later. Note which fields are required (no default: question,
summary) versus optional (with a default: context, focus, citations, confidence).
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (the round-trip)

```markdown
## Section 3: Isolated demo - serialize, validate, and reject

Let's run the typed round-trip on its own, with no MedAssist app involved. We will: build a
`ResearchRequest`, serialize it with `model_dump()` (the dict that crosses the boundary) and rebuild it
with `model_validate(...)`; then parse a well-formed brief with `ResearchBrief.model_validate(...)`; and
finally try to validate a MALFORMED brief (missing the required `summary`) and watch Pydantic raise
`ValidationError`. This is just the Pydantic contract mechanic in isolation.

<!-- on camera: show model_dump() producing a plain dict and model_validate rebuilding the typed object
(the boundary round-trip); show a good brief validating; then show a brief missing the required summary
raising pydantic.ValidationError - the bad handoff is REJECTED, not used. Decode the error so it is
concrete. -->
```

## Cell 9 - Code: Beat 3 - serialize the request across the boundary (bare # None)

```python
# Build a typed ResearchRequest and serialize it across the agent boundary, then rebuild it.
# 1. request = ResearchRequest(question="latest insulin guidance for type 2 diabetes", context="diabetes chat")
# 2. payload = request.model_dump()                 # a plain dict - what crosses the boundary
# 3. print("payload type:", type(payload).__name__, "keys:", sorted(payload))
# 4. rebuilt = ResearchRequest.model_validate(payload)   # rebuild the typed request on the other side
# 5. print("round-tripped question:", rebuilt.question, "| max_sources default:", rebuilt.max_sources)
# None
```

## Cell 10 - Code: Beat 3 - validate a well-formed brief (bare # None)

```python
# Parse a well-formed researcher return back into the typed ResearchBrief contract.
# 1. brief = ResearchBrief.model_validate(FIXTURE_BRIEF.model_dump())   # dict -> typed brief
# 2. print("valid brief summary:", brief.summary[:50])
# 3. print("citations survived the handoff:", brief.cited_sources())    # structured citations intact
# None
```

## Cell 11 - Markdown: Beat 3 - reject a malformed brief

```markdown
Now the important half: a MALFORMED brief. The researcher hands back a dict that is missing the required
`summary` field. Because `summary` has no default, it is required, and `ResearchBrief.model_validate(...)`
raises `pydantic.ValidationError`. We catch it to show the message - the point is that the bad brief is
REJECTED at the boundary and never reaches the user as a medical answer.

<!-- on camera: build a dict missing the required summary, call model_validate, and show it raises
ValidationError; print the error so the missing-field message is visible. Contrast with the silent
slip-through in Beat 1 - the typed contract catches what the prose handoff did not. -->
```

## Cell 12 - Code: Beat 3 - the malformed brief raises ValidationError (bare # None)

```python
# A malformed brief (missing the required summary) is rejected by the contract.
# 1. bad = {"question": "q"}                         # no summary -> violates the contract
# 2. try:
# 3.     ResearchBrief.model_validate(bad)
# 4. except ValidationError as exc:
# 5.     print("REJECTED at the boundary:", exc.errors()[0]["loc"], exc.errors()[0]["type"])
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Enforce the typed round-trip in MedAssist

Now we add this to MedAssist for real, inside the existing `delegate_to_researcher` in
`medassist/agents/medassist.py` (the tool the chatbot calls, from video 5). We do NOT add a new module;
we ENFORCE the contract in the path that already exists:
- build a typed `ResearchRequest(question=..., context=..., focus=...)`,
- serialize it across the agent boundary with `request.model_dump()` and rebuild it with
  `ResearchRequest.model_validate(payload)` (typed data crosses, not prose),
- call the researcher's `research(...)` (from video 4) to get the brief,
- ENFORCE the return contract with `ResearchBrief.model_validate(brief)` so a malformed brief raises
  `pydantic.ValidationError` and is rejected here, not silently used,
- fold the validated brief into the reply with `_format_brief(brief)` (summary + a Sources block), so
  the structured citations survive the handoff.

<!-- on camera: emphasize this ENFORCES the video-3 contract inside the video-5 delegate_to_researcher,
behind the video-6 should_delegate gate; the request is model_dump()-ed across the boundary and the
return is model_validate()-d; a malformed brief raises ValidationError and is rejected (the video-8 guard
will catch that and fall back). Nothing is reimplemented; the contract is now enforced. -->
```

## Cell 14 - Code: Beat 4 - build and serialize the typed request (bare # None)

```python
# Inside medassist/agents/medassist.py delegate_to_researcher - build the typed request and cross the boundary.
# def delegate_to_researcher(question, context="", focus=""):
#     request = ResearchRequest(question=question, context=context, focus=focus)   # typed request IN
#     payload = request.model_dump()                          # serialize across the agent boundary
#     typed_request = ResearchRequest.model_validate(payload) # rebuild the typed request on the other side
#     ...                                                      # call the researcher + validate its return (next cell)
# None
```

## Cell 15 - Code: Beat 4 - call the researcher and validate the return (bare # None)

```python
# ... continued: call the researcher and ENFORCE the return contract, then weave the brief in.
#     brief = research(typed_request)                         # the researcher returns a ResearchBrief (video 4)
#     brief = ResearchBrief.model_validate(brief)             # ENFORCE: a malformed brief raises ValidationError
#     return _format_brief(brief)                             # summary + Sources block; citations survive the handoff
#
# _format_brief renders the brief as the text the chatbot weaves into its answer:
# def _format_brief(brief):
#     lines = [brief.summary.strip()]
#     if brief.citations:
#         lines.append(""); lines.append("Sources:")
#         for c in brief.citations:
#             lines.append(f"- {c.source}")
#     return "\n".join(lines)
# None
```

## Cell 16 - Markdown: Beat 4 - run the enforced delegate both ways

```markdown
Run the enforced delegate path both ways, with the researcher MOCKED at the model boundary (no live
call). With a well-formed brief, the chatbot's answer carries the summary and the citations - the
structured data survived the handoff. With a malformed brief (missing `summary`), the
`ResearchBrief.model_validate(...)` raises `pydantic.ValidationError` and the bad brief is rejected
rather than woven into the answer. This is exactly what the unit test
(`tests/unit/test_agents_typed_handoff.py`) checks and what video 8's guard will catch and fall back on.

<!-- on camera: mock the researcher to return the fixture brief, call delegate_to_researcher, and show the
answer contains the summary and the source labels; then mock it to return a dict missing summary and show
the contract raises ValidationError (rejected, not used). The typed round-trip held the handoff together. -->
```

## Cell 17 - Code: Beat 4 - verify the enforced handoff (bare # None)

```python
# Verify both halves of the enforced handoff with the researcher mocked (no live call).
# 1. def fake_research(req):
# 2.     assert isinstance(req, ResearchRequest)            # the researcher received a TYPED request
# 3.     return FIXTURE_BRIEF
# 4. out = run_delegate("latest insulin guidance", research_fn=fake_research)   # the enforced delegate path
# 5. print("answer has summary?", "insulin" in out); print("answer has sources?", "Endocrine_Tiny.txt" in out)
# 6. try:                                                   # now a malformed brief is rejected at the boundary
# 7.     run_delegate("a deep question", research_fn=lambda req: {"question": "q"})
# 8. except ValidationError:
# 9.     print("malformed brief rejected at the boundary (not used)")
# None
```

## Cell 18 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: a typed handoff between the two agents

You turned a loose prose handoff into a TYPED contract. The chatbot passes a `ResearchRequest`,
serializes it across the agent boundary with `model_dump()`, and the researcher's return is parsed back
with `ResearchBrief.model_validate(...)`. Required fields (no default: `question`, `summary`) must be
present; a malformed brief raises `pydantic.ValidationError` and is REJECTED at the boundary instead of
surfacing as a wrong medical answer later. We enforced this inside the existing `delegate_to_researcher`,
so the structured citations survive the handoff and the two agents exchange data, not guesses.

Production take-homes:
- In multi-agent systems, the handoff is the failure surface. Most failures are handoff failures, not
  model failures. A typed contract turns a silent, three-steps-later wrong answer into a loud, caught
  error at the boundary.
- Validate at the boundary, then decide what to do with a violation. Rejecting is the minimum; in
  production you can add a repair loop (re-ask the researcher with the schema) before falling back. For
  a medical assistant, never weave an unvalidated brief into an answer.
- Serialize across the boundary deliberately. `model_dump()` gives a plain dict; `model_dump(mode="json")`
  gives a JSON-safe payload when the transport needs it (e.g. a queue or an HTTP hop between agents).
- Treat the contract as a versioned interface. As the brief grows, ADD optional fields with defaults
  (or aliases) rather than changing required ones, so an older agent and a newer agent still interoperate.
- A confidence and citations field make the brief self-describing: the chatbot can lower its certainty or
  ask for more sources when `confidence` is low or `citations` is empty, which matters for grounded
  medical answers.

Next video: the researcher can still be slow, expensive, or fail outright, and the typed rejection we
just added is one of the failures that must not break the chat. We wrap the call in
`medassist/agents/researcher_guard.py` `guarded_research(request)` with a timeout, a research budget, and
a fallback, so a slow / failing / malformed researcher degrades to the chatbot's own best answer instead
of hanging or crashing.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (typed handoff: structured request in, structured cited brief out, enforced)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 6 after/app recorded (byte-for-byte); app_artifact_in == Video 6 app_artifact_out
- [ ] Colab setup: install (pydantic>=2.13 + langgraph + langchain-core + litellm) + imports + the contract types, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] One diagram placeholder present (typed-handoff-contract), indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (model_dump / model_validate round-trip + a rejected malformed brief), no MedAssist app
- [ ] Beat 4 advances MedAssist: enforces the typed round-trip inside delegate_to_researcher (no new module)
- [ ] Beat 4 references prior app artifacts by exact name (ResearchRequest, ResearchBrief, research, delegate_to_researcher, should_delegate)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] Stack: Pydantic v2 (2.13.x) for model_dump / model_validate / ValidationError; no new LLM call, no dataset load this video
- [ ] Typed-handoff gotcha taught: required vs optional fields; model_dump across the boundary; model_validate rejects a malformed brief
- [ ] Library paths web-verified current stable (pydantic 2.13 model_dump/model_validate, ValidationError on missing required field)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Video 8 (timeout + budget + fallback in guarded_research catches the typed rejection) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://pydantic.dev/docs/validation/latest/concepts/models/ - Pydantic v2 BaseModel: model_validate
   builds and validates a model from a dict and raises pydantic.ValidationError when the data does not
   fit; confirms the chatbot rebuilding ResearchRequest with model_validate and rejecting a malformed
   ResearchBrief at the boundary.
2. https://docs.pydantic.dev/latest/concepts/serialization/ - model_dump() converts a model to a dict
   and model_dump(mode="json") produces a JSON-safe dict; confirms request.model_dump() (and the
   mode="json" option) as the way the chatbot serializes the request across the agent boundary.
3. https://docs.pydantic.dev/latest/errors/validation_errors/ - Pydantic raises a ValidationError when
   it finds an error in the data it is validating (e.g. a missing required field); confirms that a brief
   missing the required summary is rejected, not silently used.
4. https://docs.pydantic.dev/latest/concepts/fields/ - fields without a default value are required and
   fields with a default value are optional; default_factory is used for mutable defaults like a list;
   confirms ResearchRequest/ResearchBrief required (question, summary) vs optional (context, focus,
   max_sources, citations via default_factory, confidence) field shape.
5. https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs - LangChain multi-agent handoffs:
   agents transfer control and data between each other; a clean, explicit handoff (rather than loose
   prose) keeps the transfer reliable; supports the agent-as-tool delegate carrying a typed object.
6. https://www.reddit.com/r/AI_Agents (Most multi-agent failures are handoff failures) - in production
   multi-agent systems the handoff is the dominant failure surface and explicit, structured handoffs
   prevent the misunderstanding; supports the felt-pain framing that a loose prose handoff is unreliable.
7. https://collinwilkins.com (LLM Structured Outputs: Schema Validation for Real Pipelines, 2026) -
   structured output is a contract; validate at the boundary and reject or repair malformed data rather
   than letting it flow downstream; supports the validate-then-reject (and optional repair-loop)
   take-home and Pydantic as the schema-validation layer.
8. https://roman.pt (Pydantic as a Backward Compatibility Layer) - evolve a Pydantic contract by adding
   optional fields with defaults / aliases rather than changing required ones so old and new consumers
   interoperate; supports the "treat the contract as a versioned interface" take-home.
9. https://pypi.org/project/pydantic/ - the Pydantic 2.13 line is the current stable release series;
   confirms the pydantic>=2.13 pin used by the built Module 6 app (2.13.4).
