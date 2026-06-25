# Module 6 Video 3: Design the Two-Agent Split - Build Plan

sub_folders: [app, notebooks, slides]
slug: design-two-agent-split

## Context

Module 6 splits MedAssist from one agent that does everything into TWO agents: a conversational
CHATBOT (the inherited `build_medassist` agent) and a dedicated RESEARCHER that the chatbot calls
only when a question needs deep digging. Video 1 was a slide-only concept video (supervisor and
sub-agent pattern: split only when one agent visibly struggles). Video 2 made the pain a NUMBER: it
added `medassist/agents/struggle_probe.py` `deep_probe(question, agent=None) -> dict`, which runs a
research-heavy question through the single inherited integrated agent
(`medassist.agent.medassist.build_medassist`) and records the step count, the wall-clock latency, and
how big the running context grew. The single agent works, but doing conversation and deep research at
once is slow and clutters its own context. That is the felt problem this module is closing.

This video is the DESIGN step, drawn BEFORE any wiring. We do not build the researcher yet (that is
video 4) and we do not connect it to the chatbot yet (that is video 5). We design the BOUNDARY
between the two agents: a clear contract for what the chatbot passes IN and what the researcher hands
BACK. This video adds `medassist/agents/contract.py`, three Pydantic v2 models: `Citation` (one
source backing a finding), `ResearchRequest` (what the chatbot passes: the question plus context,
focus, and a soft source target), and `ResearchBrief` (what the researcher returns: a synthesized
summary, a list of citations, and a self-reported confidence). Drawing the boundary first is what
keeps the handoff clean when the agents are built and wired in later videos.

The key insight the learner leaves with: in a multi-agent system the two agents must NOT pass loose
prose back and forth, because one agent then has to guess what the other meant. They exchange TYPED
objects. The chatbot serializes a `ResearchRequest` with `model_dump()` across the boundary; the
researcher's output is parsed back with `ResearchBrief.model_validate(...)`, which raises
`pydantic.ValidationError` on a malformed brief (a missing required field or a wrong type) so a bad
brief is REJECTED, not silently used. Designing this contract first, before either agent exists, is
the design discipline that keeps the system reliable.

**Coordination with Video 2**: Video 2 hands forward `medassist/agents/__init__.py` and
`medassist/agents/struggle_probe.py` `deep_probe(...)` (plus its `StruggleReport` dataclass), the
felt-pain measure of the single agent. So `before/app` of this video equals Video 2 `after/app`
byte-for-byte. `app_artifact_in` of this video equals `app_artifact_out` of Video 2:
`medassist.agents.struggle_probe.deep_probe`, the `medassist.agents` package, plus the inherited
Module 2-5 spine (`medassist.agent.medassist.build_medassist` and its tool registry,
`medassist.agent.graph.build_agent`, `medassist.tools.web_search.web_search`,
`medassist.rag.remote.remote_retrieve`, `medassist.tools.schemas.tool_spec`,
`medassist.observability.trace.trace`, `medassist.agent.budget.budget_guard`, `medassist.app.respond`,
`config`). This video does NOT touch the agent, the tools, the RAG, or the UI; it adds a sibling
types module under `agents/`. Gradio keeps running unchanged.

**Coordination with Video 4**: This video hands forward `medassist/agents/contract.py` with the
exact symbols `Citation`, `ResearchRequest`, `ResearchBrief` (and `ResearchBrief.cited_sources()`).
Video 4 (researcher-in-isolation) consumes them by exact name: `build_researcher()` builds a
`create_react_agent` with `web_search` + `remote_retrieve`, and `research(request: ResearchRequest)
-> ResearchBrief` takes a `ResearchRequest` in and returns a `ResearchBrief` out. So this video's
`app_artifact_out` is video 4's `app_artifact_in`. Video 7 later ENFORCES the round-trip in the
delegate path (`model_dump()` across the boundary, `model_validate(...)` on return); this video only
DEFINES the types and proves they validate.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work). NO model call this
  video; we only define and validate Pydantic types, so the notebook runs fully offline.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM is the inherited chatbot model (from Module 2 on), but this
  video makes NO LLM call. The work here is contract design with Pydantic v2, not a chat call.
- **Library choices** (web-verified, June 2026): Pydantic v2 (`BaseModel`, `Field`,
  `model_validate`, `model_dump`, `ValidationError`); the latest 2.x line is 2.13.4 (the contract was
  validated against pydantic 2.13.4). Pydantic ships transitively with langchain / langgraph already
  in the app, so no extra heavy install is needed; the notebook pins `pydantic>=2` for clarity. No
  torch / transformers / faiss this video.
- **Dataset / source choices**: NONE. This is a pure design/types video; it touches no corpus and
  makes no retrieval call. The medical framing lives in the EXAMPLE objects only (a sample
  `ResearchRequest` about a drug interaction, a sample `ResearchBrief` citing a textbook and a URL).
- **App artifact**: carried IN = `medassist.agents.struggle_probe.deep_probe`, the `medassist.agents`
  package, the inherited Module 2-5 spine (`build_medassist`, `build_agent`, `web_search`,
  `remote_retrieve`, `tool_spec`, `trace`, `budget_guard`, `respond`, `config`). Produced OUT =
  `medassist.agents.contract.Citation`, `medassist.agents.contract.ResearchRequest`,
  `medassist.agents.contract.ResearchBrief` (with `ResearchBrief.cited_sources()`).
- **Diagram index**:
  - Diagram slug: `two-agent-boundary.mmd`
    - Diagram path: `plans/module6/video_3/diagrams/two-agent-boundary.mmd`
    - Description: a left-to-right two-box system diagram with the typed contract drawn ON the arrows
      between them. LEFT box: "Chatbot (build_medassist)" labelled "talks to the user, stays light".
      RIGHT box: "Researcher (video 4, not built yet)" drawn FADED/dashed with a note "designed now,
      built next video". A solid arrow LEFT to RIGHT labelled "ResearchRequest" carrying a small field
      list {question, context, focus, max_sources}; a solid arrow RIGHT to LEFT labelled
      "ResearchBrief" carrying {summary, citations[], confidence}. Show a small nested box hanging off
      the ResearchBrief arrow: "Citation {source, snippet}" to show citations is a LIST of typed
      objects, not loose text. Put a CONTRAST callout under the arrows: a crossed-out grey arrow
      labelled "loose prose handoff (what we are NOT doing)" vs the two typed arrows above it. Caption
      the punchline: design the boundary first; the two agents exchange TYPED objects (request in,
      cited brief out), never loose prose.
  - Diagram slug: `handoff-validation-sequence.mmd`
    - Diagram path: `plans/module6/video_3/diagrams/handoff-validation-sequence.mmd`
    - Description: a Mermaid SEQUENCE diagram (sequenceDiagram) with two participants, "Chatbot" and
      "Researcher", showing the validated round-trip the contract makes possible (the wiring lands in
      v5/v7, but the diagram teaches WHY the types matter now). Steps in order: (1) Chatbot builds a
      ResearchRequest(question=...) and serializes it with model_dump() over the boundary. (2)
      Researcher receives the request, digs, and returns a ResearchBrief. (3) Chatbot calls
      ResearchBrief.model_validate(payload). Then draw TWO branches from step 3: the GOOD path -> a
      valid brief passes validation and the chatbot weaves its citations into the reply; the BAD path
      (a Note over Chatbot) -> a malformed brief (missing summary / wrong type) raises
      pydantic.ValidationError, so it is REJECTED, not silently used. Caption: model_dump() out,
      model_validate() back; a bad brief raises ValidationError and is rejected, not trusted.

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/agents/__init__.py` (the agents package, added in video 2).
- `medassist/agents/struggle_probe.py` -> `deep_probe(question, agent=None) -> dict` and the
  `StruggleReport` dataclass: runs the single inherited agent on a research-heavy question and records
  step count, latency, and context growth, reusing `medassist.agent.medassist.build_medassist` by
  exact name. This is the felt-pain baseline the split must beat.
- The inherited Module 2-5 spine: `medassist/agent/medassist.py` `build_medassist(...)` with its tool
  registry, `medassist/agent/graph.py` `build_agent(...)`, `medassist/tools/web_search.py`
  `web_search(...)`, `medassist/rag/remote.py` `remote_retrieve(...)`, `medassist/tools/schemas.py`
  `tool_spec(...)`, `medassist/observability/trace.py` `trace`, `medassist/agent/budget.py`
  `budget_guard(...)`, `medassist/app.py` `respond()` driving the Gradio UI, plus the RAG / routing /
  memory / guardrails / specialists modules and `config`.

What `after/app/` must add this video (one new file, `medassist/agents/contract.py`):
- `class Citation(BaseModel)`: one source backing a finding. Fields: `source: str`
  (`Field(description=...)`, required: a textbook name, a URL, or a retrieval tag) and `snippet: str`
  (`Field(default="", description=...)`: the supporting passage text, kept short).
- `class ResearchRequest(BaseModel)`: what the chatbot hands the researcher. Fields:
  `question: str` (required), `context: str = ""` (relevant conversation context), `focus: str = ""`
  (optional narrowing), `max_sources: int = 5` (a soft target for how many sources to cite). Each
  field uses `Field(description=...)` so the contract is self-documenting (V3.2).
- `class ResearchBrief(BaseModel)`: what the researcher returns. Fields: `question: str` (echoed back
  for traceability), `summary: str` (required: the synthesized answer), `citations: list[Citation] =
  Field(default_factory=list, ...)` (the sources backing the summary; may be empty only if nothing
  was found, in which case the chatbot treats the brief as low-confidence), `confidence: float = 0.5`
  (the researcher's self-reported confidence, 0.0 to 1.0). Plus a method
  `cited_sources(self) -> list[str]` returning `[c.source for c in self.citations]` so the chatbot
  can weave the citation labels into its reply (used in v5).
- The module docstring documents the boundary, names both agents, and states the serialization rule
  (`model_dump()` out, `model_validate()` back, `ValidationError` on a malformed brief). No change to
  `struggle_probe.py`, the agent, the tools, RAG, routing, memory, guardrails, the UI, or config. The
  Gradio UI keeps running unchanged; this video only adds a types module the researcher (video 4) and
  the delegate path (video 5/7) will consume.

Beat 4 builds on the Video 2 artifact by exact name: `contract.py` is a SIBLING of
`struggle_probe.py` inside the SAME `medassist/agents/` package video 2 created, and it draws the
boundary for the researcher whose felt-pain baseline `struggle_probe.deep_probe` measured. The new
`ResearchRequest` / `ResearchBrief` are exactly what video 4's `research(request: ResearchRequest) ->
ResearchBrief` consumes by name.

app_artifact_in: `medassist.agents.struggle_probe.deep_probe`, the `medassist.agents` package,
`medassist.agent.medassist.build_medassist`, `medassist.agent.graph.build_agent`,
`medassist.tools.web_search.web_search`, `medassist.rag.remote.remote_retrieve`,
`medassist.tools.schemas.tool_spec`, `medassist.observability.trace.trace`,
`medassist.agent.budget.budget_guard`, `medassist.app.respond`, `config`
app_artifact_out: `medassist.agents.contract.Citation`, `medassist.agents.contract.ResearchRequest`,
`medassist.agents.contract.ResearchBrief` (with `ResearchBrief.cited_sources()`)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(design the typed boundary between the chatbot and the researcher before any wiring):
- Slide 1: Title hook - "Design the Two-Agent Split." Subtitle: draw the boundary before you build
  either agent.
- Slide 2: The problem felt - video 2 showed the single agent struggle: a research-heavy question
  loops many steps, fills the context, and gets slow. The fix is a second agent, but the moment you
  have two agents you have a HANDOFF, and a sloppy handoff (loose prose between agents) is where
  multi-agent systems quietly break: one agent guesses what the other meant.
- Slide 3: The concept and the two roles - a conversational CHATBOT (the inherited build_medassist)
  that talks to the user and stays light, and a RESEARCHER that digs when asked. Present
  `two-agent-boundary.mmd`: the two boxes with the typed contract drawn ON the arrows (the researcher
  faded because it is built next video). The discipline: design the boundary FIRST.
- Slide 4: The contract - ResearchRequest in (question, context, focus, max_sources) and
  ResearchBrief out (summary, citations[] of Citation{source, snippet}, confidence). Why typed and
  not prose: typed data validates, prose does not. Present `handoff-validation-sequence.mmd`:
  model_dump() over, model_validate() back, ValidationError on a bad brief so it is rejected, not
  trusted.
- Slide 5: The bridge into the build - we add `medassist/agents/contract.py` (a sibling of video 2's
  `struggle_probe.py`) with `Citation`, `ResearchRequest`, `ResearchBrief`. Next video builds the
  researcher in isolation, returning exactly this `ResearchBrief`; video 5 wires it into the chatbot.

## Deliverables

- **Before notebook (unsolved)**: `module_6/video_3/before/notebooks/design_two_agent_split.ipynb`
- **After notebook (solved)**:    `module_6/video_3/after/notebooks/design_two_agent_split.ipynb`
- **Before app (full copy)**:     `module_6/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_6/video_3/after/app/`   (adds agents/contract.py: Citation + ResearchRequest + ResearchBrief)
- **Before slides (HTML deck)**:  `module_6/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - a loose prose handoff is where two agents break | 5 min | Problem markdown + naive "prose handoff" demo (runnable) |
| Section 2: The two-agent boundary diagram (typed contract on the arrows) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - a tiny Pydantic request/response that validates | 8 min | Beat 3, live-fill # None |
| Section 4: App build - Citation + ResearchRequest + ResearchBrief in agents/contract.py | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 4 | 3 min | Markdown |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (design the typed handoff boundary between the chatbot and the researcher),
taught with the full 4-beat arc. Setup cells are fully runnable in both before and after. Teaching
code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Design the Two-Agent Split 🧩

In the last video we measured the pain: a research-heavy question run through MedAssist's single agent
loops many steps, fills its context, and gets slow. The fix is a SECOND agent, a dedicated researcher
the chatbot calls only when a question needs digging. But the moment you have two agents, you have a
HANDOFF, and a sloppy handoff is where multi-agent systems quietly break.

In this video we DESIGN the split before we build either agent:
- Feel why passing loose prose between two agents is fragile (one agent has to guess what the other
  meant).
- Learn the fix: a TYPED contract. The chatbot passes a `ResearchRequest`; the researcher returns a
  `ResearchBrief` with citations. Typed data validates; prose does not.
- Build `medassist/agents/contract.py`, a sibling of the `struggle_probe.py` we wrote in video 2,
  defining `Citation`, `ResearchRequest`, and `ResearchBrief` as Pydantic v2 models.

The big idea: in a multi-agent system you design the BOUNDARY first. The two agents exchange typed
objects (request in, cited brief out), and a malformed brief raises an error and is rejected, not
silently trusted.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This is a design video, so the setup is light. We use Pydantic v2 to define the typed contract
between the two agents. Pydantic already ships with the LangChain / LangGraph stack MedAssist uses, so
there is nothing heavy to install and no model call this video. These setup cells are fully runnable;
you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q "pydantic>=2"
```

## Cell 3 - Code: Imports (runnable setup)

```python
# Pydantic v2 is how we make the handoff TYPED. BaseModel defines the shape, Field documents each
# field, and ValidationError is what gets raised when data does not fit the shape. We import them now;
# we make no model / network call this whole video.
from pydantic import BaseModel, Field, ValidationError

import pydantic
print("pydantic ready:", pydantic.VERSION)
```

## Cell 4 - Markdown: What we are NOT installing (and why)

```markdown
Notice there is no `transformers`, no `torch`, no `faiss`, and no OpenAI key cell. This video defines
data SHAPES, not behavior, so it makes no model call and touches no corpus. Pydantic already comes in
with the LangChain / LangGraph stack the app uses, so the one line above is really just making the
version explicit. If you are running this inside the MedAssist repo, Pydantic is already present.
```

## Cell 5 - Markdown: Section 1 - The problem (Beat 1)

```markdown
## Section 1: A loose prose handoff is where two agents break

Imagine the chatbot just hands the researcher a sentence ("look into the drug interaction the user
asked about") and gets back a paragraph of prose. Nothing tells the chatbot where the citations are,
whether the researcher was confident, or even whether it answered the right question. The chatbot has
to PARSE prose and guess. When the researcher's wording changes, the chatbot breaks. Let us feel that
fragility before we fix it.

<!-- on camera: read a "brief" out of a free-text blob and watch how guessy it is; this is the pain a
typed contract removes. -->
```

## Cell 6 - Code: The naive prose handoff (runnable, shows the pain)

```python
# A "researcher reply" as loose prose, the way a naive handoff would look. To USE it, the chatbot has
# to string-search for citations and confidence. This runs, but it is brittle: change the wording and
# every guess below breaks.
researcher_reply = (
    "Based on the textbook and a guideline page, combining warfarin with NSAIDs raises bleeding risk. "
    "Sources: Pharmacology textbook ch.12; https://example.org/warfarin-nsaid. Fairly confident."
)

# Guessy parsing: hunt for the word "Sources" and split on it. This is exactly what we do NOT want.
has_sources = "Sources:" in researcher_reply
sources_blob = researcher_reply.split("Sources:")[-1] if has_sources else "(none found)"
print("found a sources line?", has_sources)
print("sources (guessed):", sources_blob.strip())
print("confidence: we cannot read it reliably from prose")
```

## Cell 7 - Markdown: Section 2 - The two-agent boundary (Beat 2, diagram)

```markdown
## Section 2: Draw the boundary first

Before writing a line of researcher code, we draw the boundary between the two agents and put the
contract ON the arrows: a `ResearchRequest` going one way, a `ResearchBrief` (with citations) coming
back. Designing this first is what keeps the handoff clean when we build the researcher next video.

<!-- DIAGRAM: two-agent-boundary -->

[View diagram](../../../plans/module6/video_3/diagrams/two-agent-boundary.mmd)

The diagram shows the conversational chatbot on the left and the researcher (built next video, drawn
faded) on the right, with the typed contract drawn on the arrows between them: ResearchRequest in,
ResearchBrief out, and a crossed-out "loose prose" arrow showing what we are deliberately NOT doing.
```

## Cell 8 - Markdown: Section 2b - The validated round-trip (Beat 2, second diagram)

```markdown
A typed contract is not just documentation; it lets us VALIDATE the handoff. The chatbot serializes
the request, the researcher returns a brief, and the chatbot validates the brief before trusting it.

<!-- DIAGRAM: handoff-validation-sequence -->

[View diagram](../../../plans/module6/video_3/diagrams/handoff-validation-sequence.mmd)

The sequence diagram shows model_dump() sending the request over the boundary, model_validate()
parsing the brief on return, and the bad path where a malformed brief raises ValidationError and is
rejected instead of silently trusted.
```

## Cell 9 - Markdown: Section 3 - Isolated demo lead-in (Beat 3)

```markdown
## Section 3: A tiny typed request and response (isolated demo)

Before we touch MedAssist, let us see the whole idea in miniature with two small Pydantic models, a
`Question` going in and an `Answer` coming back. We will build a well-formed answer, validate it, and
then watch a malformed one get REJECTED. This is the contract idea in isolation, no app involved.

<!-- on camera: define two tiny models, validate a good payload, then a bad one and watch
ValidationError fire. -->
```

## Cell 10 - Code: Beat 3 isolated demo - define two tiny models (bare # None)

```python
# Define two tiny Pydantic v2 models for the isolated demo: a Question (with a required text field)
# and an Answer (with a required reply field and a list of source strings defaulting to empty).
# None
```

After-notebook fill reference: a `class Question(BaseModel)` with `text: str = Field(description=...)`
and a `class Answer(BaseModel)` with `reply: str = Field(description=...)` and
`sources: list[str] = Field(default_factory=list, description=...)`; then `print("models defined:",
Question.__name__, Answer.__name__)`.

## Cell 11 - Code: Beat 3 isolated demo - validate good and bad payloads (bare # None)

```python
# Validate a WELL-FORMED answer payload with Answer.model_validate(...), print it, then try a
# MALFORMED one (missing the required "reply") inside a try/except and print the ValidationError so we
# can see the bad payload is rejected, not silently accepted.
# None
```

After-notebook fill reference: `good = Answer.model_validate({"reply": "Yes, with caution.",
"sources": ["textbook ch.12"]})`; `print("valid answer:", good.model_dump())`; then
`try: Answer.model_validate({"sources": ["x"]})` / `except ValidationError as e: print("rejected as
expected:\n", e)`. The point: the missing required `reply` raises `ValidationError`.

## Cell 12 - Markdown: Section 4 - App build lead-in (Beat 4)

```markdown
## Section 4: The real contract in MedAssist (the app build)

Now we add the real boundary to MedAssist. We create `medassist/agents/contract.py`, a SIBLING of the
`struggle_probe.py` we wrote in video 2, inside the same `medassist/agents/` package. It defines the
three types the two agents will exchange by exact name: `Citation`, `ResearchRequest`, and
`ResearchBrief`. We do NOT build the researcher here (that is video 4) and we do NOT wire it to the
chatbot (that is video 5). We are designing the contract both will import.

<!-- on camera: write contract.py field by field, explaining what the chatbot passes (ResearchRequest)
and what the researcher returns (ResearchBrief with citations); this is the boundary the researcher in
the next video fills. -->
```

## Cell 13 - Code: Beat 4 - the Citation model (bare # None)

```python
# In medassist/agents/contract.py, define Citation(BaseModel): one source backing a research finding.
# It has a required "source" (a textbook name, a URL, or a retrieval tag) and a "snippet" (the
# supporting passage, kept short, defaulting to empty). Use Field(description=...) so the contract is
# self-documenting.
# None
```

After-notebook fill reference: matches `reference_app/module6/medassist/agents/contract.py`:
`class Citation(BaseModel)` with `source: str = Field(description="The source label: a textbook name,
a URL, or a retrieval tag.")` and `snippet: str = Field(default="", description="The supporting passage
text (kept short).")`.

## Cell 14 - Code: Beat 4 - the ResearchRequest model (bare # None)

```python
# Define ResearchRequest(BaseModel): what the CHATBOT hands the researcher. Required "question"; an
# optional "context" (conversation context, default ""); an optional "focus" (a narrowing, default "");
# and "max_sources" (a soft target for how many sources to cite, default 5). Field(description=...) on
# each so the contract documents itself (V3.2).
# None
```

After-notebook fill reference: matches the built file: `question: str` (required), `context: str = ""`,
`focus: str = ""`, `max_sources: int = 5`, each with a `Field(description=...)`.

## Cell 15 - Code: Beat 4 - the ResearchBrief model + cited_sources (bare # None)

```python
# Define ResearchBrief(BaseModel): what the RESEARCHER returns. Echo back "question"; a required
# "summary" (the synthesized answer); "citations" as a list of Citation defaulting to empty (via
# default_factory=list); and "confidence" as a float defaulting to 0.5. Add a method
# cited_sources(self) -> list[str] returning the source label of each citation, so the chatbot can
# weave the citations into its reply (used in video 5).
# None
```

After-notebook fill reference: matches the built file: `question: str`, `summary: str` (required),
`citations: list[Citation] = Field(default_factory=list, ...)`, `confidence: float = 0.5`, and
`def cited_sources(self) -> list[str]: return [c.source for c in self.citations]`.

## Cell 16 - Markdown: Section 4b - Validate the real contract round-trip

```markdown
With the three models defined, let us prove the contract holds: build a well-formed `ResearchRequest`
and `ResearchBrief`, serialize the request the way the chatbot will (`model_dump()`), validate the
brief the way the chatbot will (`model_validate(...)`), and confirm a malformed brief is rejected.
This is the round-trip videos 5 and 7 will run for real.

<!-- on camera: model_dump the request, model_validate a good brief, then a bad brief raises
ValidationError. -->
```

## Cell 17 - Code: Beat 4 - exercise the real contract (bare # None)

```python
# Build a ResearchRequest about a medical question and serialize it with model_dump() (what the
# chatbot sends across the boundary). Build a ResearchBrief with one Citation and validate a dict form
# of it with ResearchBrief.model_validate(...). Print cited_sources(). Then validate a MALFORMED brief
# (missing the required "summary") in a try/except and print the ValidationError to show it is
# rejected.
# None
```

After-notebook fill reference: `req = ResearchRequest(question="Does warfarin interact with
ibuprofen?", focus="bleeding risk")`; `print("request payload:", req.model_dump())`; build
`brief = ResearchBrief.model_validate({"question": req.question, "summary": "Combining them raises
bleeding risk.", "citations": [{"source": "Pharmacology textbook ch.12", "snippet": "NSAIDs increase
bleeding risk with warfarin."}], "confidence": 0.8})`; `print("cited sources:",
brief.cited_sources())`; then `try: ResearchBrief.model_validate({"question": "x"})` /
`except ValidationError as e: print("malformed brief rejected:\n", e)` (missing required `summary`).

## Cell 18 - Markdown: The contract at a glance (field reference)

```markdown
Before we wrap up, here is the whole contract on one screen so it is easy to refer back to while
building the researcher next video.

| Type | Direction | Fields |
|------|-----------|--------|
| `ResearchRequest` | chatbot to researcher | `question` (required), `context` (default ""), `focus` (default ""), `max_sources` (default 5) |
| `ResearchBrief` | researcher to chatbot | `question`, `summary` (required), `citations: list[Citation]` (default []), `confidence: float` (default 0.5) |
| `Citation` | inside a brief | `source` (required), `snippet` (default "") |

Two rules ride on top of these shapes: serialize a request with `model_dump()` when it crosses the
boundary, and parse a brief back with `ResearchBrief.model_validate(...)` so a malformed brief raises
`ValidationError` and is rejected rather than trusted. The researcher in video 4 fills in exactly
these shapes; video 5 wires the chatbot to call it; video 7 enforces the validated round-trip.
```

## Cell 19 - Markdown: Section 5 - Wrap-up and take-homes

```markdown
## Section 5: What we built and what comes next

We designed the boundary between MedAssist's two agents BEFORE building either one. `agents/contract.py`
now defines the typed handoff: a `ResearchRequest` the chatbot will pass and a `ResearchBrief` (with
`Citation` objects and a confidence) the researcher will return. We proved the contract validates a
good payload and rejects a malformed one with `ValidationError`.

Take-homes:
- Design the boundary first. In a multi-agent system the contract between agents is the most important
  design decision; draw it before you write either agent.
- Typed, not prose. Agents should exchange validated typed objects, not free text. Prose handoffs make
  one agent guess what the other meant and break when wording changes.
- Validate on the way back. `model_dump()` to send, `model_validate()` to receive; a malformed brief
  raises `ValidationError` and is rejected, never silently trusted (videos 7 and 8 build on this:
  the guard catches the error and degrades to a fallback).
- A brief carries citations AND a confidence, so the chatbot can ground its answer and know how much
  to trust it; an empty-citations brief is a low-confidence signal, not a hard answer.

Next video: we build the RESEARCHER agent in isolation, a `create_react_agent` with web search and
remote RAG, and run it on a hard question so it returns exactly this `ResearchBrief` before the
chatbot ever calls it.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] Colab setup: install + imports, all runnable (no model call this video)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (two diagrams indexed: boundary + validation sequence)
- [ ] Every teaching code cell is a bare `# None` (no leaked solution)
- [ ] Beat 3 is an isolated demo (tiny Question/Answer models, no app); Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (sibling of agents/struggle_probe.py)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] before/app == Video 2 after/app recorded (byte-for-byte continuity)
- [ ] Slides outline present
- [ ] No dataset / corpus used this video (pure design/types video) - noted explicitly
- [ ] All library versions pinned to web-verified current stable (pydantic 2.13.4 line)
- [ ] Recording timing reasonable for one video (~34 min)
- [ ] Bridges to next video (researcher in isolation) in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com (LangGraph Multi-Agent Supervisor) - confirms the supervisor /
   sub-agent pattern with tool-based handoff: a supervisor agent orchestrates specialized sub-agents
   and calls them as tools. Module 6 uses the simpler agent-as-tool shape (the chatbot calls the
   researcher as one tool), and this video designs the contract that handoff carries.
2. https://www.reddit.com/r/ (Multi-agent systems need stronger handoffs) - states the practice of
   forcing a WRITTEN CONTRACT (goal + non-goals) before the agent runs, and a hard handoff with a
   validated boundary; directly supports this video's "design the boundary first" framing.
3. https://www.mindstudio.ai (Agent Handoff Pattern) - best practice is to include a status/confidence
   field in every agent output and validate outputs at each step; supports the ResearchBrief carrying
   a confidence and the chatbot validating the brief before trusting it.
4. https://pydantic.dev/docs/validation/latest/concepts/models/ - Pydantic v2 BaseModel validates with
   model_validate and serializes with model_dump; ValidationError is raised when data cannot be parsed
   into a model instance. This is the exact API the contract uses (model_dump out, model_validate back,
   ValidationError on a malformed brief).
5. https://pypi.org/project/pydantic/ and https://pydantic.dev - the current Pydantic 2.x line is
   2.13.4 (2.13 beta released 2026-02-23); the built contract was validated against pydantic 2.13.4.
   Pydantic ships transitively with langchain 1.3.x / langgraph, so no heavy extra install is needed.
6. https://www.augmentcode.com (Multi-Agent Orchestration) and context-engineering 2026 guides -
   start with explicit task decomposition, a shared model, and verification gates at EVERY handoff;
   stateless sub-agents that return only a SUMMARIZED brief keep the caller's context clean. Supports
   the take-home that the researcher returns a compact typed brief, not its raw multi-step trace.
