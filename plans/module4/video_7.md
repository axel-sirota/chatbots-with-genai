# Module 4 Video 7: Routing Retrieval - Local, Remote, or Web - Build Plan

## Context

By the end of Video 6 MedAssist is ONE integrated LangGraph react agent that grounds first and
cites. `agent/medassist.py` exposes `build_medassist()` / `run_medassist(user_message)` (the single
entry point the Gradio `app.py` `respond()` drives) and Video 6 added `agent/policy.py`
`grounding_policy()` (with `GroundedAnswer`, `UNGROUNDED_REFUSAL`, `_format_passages`): retrieve
first, fall back to the web only when retrieval is empty, refuse when neither grounds it, always
cite. Retrieval is reachable three ways already, each by exact name: `rag/local_upload.py`
`retrieve_local(query)` (the user's PRIVATE uploaded files, a local in-process FAISS index that
never leaves the machine), `rag/retrieve.py` `public_retrieve(query)` (the PUBLIC medical-textbook
corpus, local FAISS or Pinecone+Haystack per `config.retrieval_source`), and `tools/web_search.py`
`web_search(query)` (serper-backed current info). The Module 1 Gradio chat window is still the live
front end.

The key insight the learner leaves with: grounding-first is not enough once there are THREE sources.
"Retrieve first" begs the question - retrieve from WHERE? A question about the patient's own uploaded
note must hit the private LOCAL index (and must NOT be sent to the remote store); a textbook question
belongs to the public REMOTE corpus; "what are the latest flu shots this season" needs the WEB. If
the agent always reaches the same source, it misses the answer (a web question against a static
corpus) or, worse, leaks a private-file question to the remote store. So this video adds a
deterministic ROUTER, `agent/routing.py` `route_source(question)`, that decides the source BEFORE
retrieval runs, and `dispatch_retrieval(question)` that runs the chosen source. By default the router
is a HEURISTIC over the wording; if the Module 5 classifier specialist is present it takes over
(classifier-assisted routing), and when it is absent the heuristic stands - so Module 4 has no
backward dependency on a later module. Grounding-first becomes grounding-from-the-right-source.

**Coordination with Video 6**: `before/app` of Video 7 equals `after/app` of Video 6 byte-for-byte.
Carried in: `agent/medassist.py` `build_medassist()` / `run_medassist()`, `agent/policy.py`
`grounding_policy()` / `GroundedAnswer`, `rag/local_upload.py` `retrieve_local`, `rag/retrieve.py`
`public_retrieve`, `tools/web_search.py` `web_search`, `observability/trace.py` `trace` /
`request_trace`, the Gradio `respond()` path. `app_artifact_in` of Video 7 equals `app_artifact_out`
of Video 6.

**Coordination with Video 8**: this video hands forward `agent/routing.py` `route_source()` /
`dispatch_retrieval()` and the `"local" | "remote" | "web"` source label that `run_medassist` now
records on its `routing` / `model_call` trace spans. Video 8 (`memory/pii_filter.py`
`safe_to_remember()`) uses the fact that LOCAL-routed context comes from private files: it must hold
the PII boundary at the memory layer so a private-file detail routed local is never silently
remembered.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM, behind LangGraph `create_react_agent`
- **Library choices**: langgraph + langchain + langchain-openai (create_react_agent), litellm,
  openai, faiss-cpu, sentence-transformers (the inherited RAG stack); NO new library this video.
  The router is plain Python over the three retrieval functions already present. Versions per the
  Module 2/3 pins (langgraph v1 API, openai gpt-4o-mini via litellm, faiss-cpu,
  sentence-transformers all-MiniLM-L6-v2 384-dim).
- **Dataset / source choices**: the public medical corpus stays referenced from repo-root
  `assets/medical_textbooks/`; private uploads are indexed in-process and never copied; web results
  come from serper at run time. Nothing is copied into the app.
- **App artifact**: carried IN = `build_medassist`, `run_medassist`, `grounding_policy`,
  `retrieve_local`, `public_retrieve`, `web_search`, `trace`/`request_trace`; produced OUT =
  `agent/routing.py` (`route_source`, `dispatch_retrieval`, `VALID_SOURCES`, `_heuristic_route`,
  `_LOCAL_CUES`, `_WEB_CUES`) plus the wiring of `route_source` into the `routing` trace span of
  `run_medassist`.
- **Diagram index**:
  - Diagram slug: `source_routing_decision.mmd`
    Diagram path: `plans/module4/video_7/diagrams/source_routing_decision.mmd`
    Description: a decision flowchart for `route_source(question, classifier)`. Start at the
    question. First decision node "classifier present?": YES branches to "classifier(question) gives
    a label in VALID_SOURCES?": YES -> use that label (local / remote / web); the NO arrow from
    either classifier check merges into the HEURISTIC sub-flow (the default path). The heuristic
    sub-flow: decision "wording has an uploaded-file cue (my file, uploaded, attached, my note, my
    report)?": YES -> local; NO -> decision "wording has a current cue (latest, current, this season,
    recent, today, news, right now)?": YES -> web; NO -> remote (the public corpus is the default).
    End nodes are the three sources. Labels stress: the classifier takes precedence but is optional;
    the heuristic always returns a valid source, so routing degrades gracefully with the classifier
    absent.
  - Diagram slug: `dispatch_to_three_sources.mmd`
    Diagram path: `plans/module4/video_7/diagrams/dispatch_to_three_sources.mmd`
    Description: a flow showing how `dispatch_retrieval(question)` turns a routed label into
    passages. The question flows through `route_source` to one of three branches. local ->
    `retrieve_local(question)` over the PRIVATE in-process upload index (note: private, never sent
    remote). remote -> `public_retrieve(question)` over the PUBLIC corpus (local FAISS or Pinecone
    per `config.retrieval_source`). web -> `web_search(question)`, whose `{title,link,snippet}`
    results are NORMALIZED to the common passage shape `{source, text, score}` (source=link,
    text=snippet, score=0.0) so every branch returns the SAME shape the grounding policy expects.
    The point: one router, three real inherited functions, one uniform passage shape out, and the
    private branch is isolated from the remote store.

## App Delta

What `before/app/` already contains (== Video 6 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` -> `build_medassist()`, `run_medassist()` (the one integrated
  entry point, already wrapping a `request_trace` with `guardrail_input` / `model_call` /
  `guardrail_output` spans)
- `medassist/agent/policy.py` -> `grounding_policy()`, `GroundedAnswer`, `UNGROUNDED_REFUSAL`,
  `_format_passages` (Video 6)
- `medassist/rag/local_upload.py` -> `retrieve_local(query, k=5)`, `index_upload`, `has_uploads`,
  `reset_uploads` (private uploaded-file index, in-process FAISS, never sent remote)
- `medassist/rag/retrieve.py` -> `retrieve`, `public_retrieve` (routes to Pinecone/Haystack when
  `config.retrieval_source == "remote"`, else local FAISS), `get_index`, `set_index`
- `medassist/tools/web_search.py` -> `web_search(query) -> list[{"title","link","snippet"}]`
- `medassist/observability/trace.py` -> `trace`, `request_trace`, `reset_traces`, `get_trace_tree`
- `medassist/app.py` -> `respond`, the `gr.Blocks` `demo`, `main`
- `medassist/config.py` -> `get_settings`, `retrieval_source`, `model_id`

What `after/app/` must add this video:
- NEW `medassist/agent/routing.py`:
  - `VALID_SOURCES = ("local", "remote", "web")`.
  - `_LOCAL_CUES` (uploaded-file wording cues: "my file", "uploaded", "the attachment", "attached",
    "my note", "my document", "my report") and `_WEB_CUES` (current-info cues: "latest", "current",
    "this season", "recent", "today", "this year", "news", "right now").
  - `_heuristic_route(question) -> str`: lowercases the question; an uploaded-file cue routes
    "local"; else a current cue routes "web"; else the public corpus is the default "remote".
  - `route_source(question, classifier=None) -> "local"|"remote"|"web"`: if a `classifier` callable
    is provided (the Module 5 classifier specialist) and it returns a label in `VALID_SOURCES`, use
    it; otherwise (no classifier, or an unknown label) fall back to `_heuristic_route`. So routing
    works with the specialist absent (V7.3) and the classifier takes precedence when present (V7.1).
  - `dispatch_retrieval(question, classifier=None) -> list[dict]`: calls `route_source` then runs
    the chosen source - local -> `local_upload.retrieve_local(question)`; web ->
    `web_search.web_search(question)` with each `{title,link,snippet}` hit NORMALIZED to
    `{"source": link, "text": snippet, "score": 0.0}` (top 5); remote ->
    `retrieve.public_retrieve(question)`. Every branch returns the same `{source,text,score}` passage
    shape the grounding policy consumes (V7.2). The module imports keep the test-patchable handles
    `local_upload_mod`, `retrieve_mod`, `web_search_mod`.
- WIRING in `medassist/agent/medassist.py` `run_medassist`: `from medassist.agent import routing`
  at module top; inside the existing `with trace.trace("routing"):` span, call
  `source = routing.route_source(user_message)`, and record it on the model span as
  `trace.trace("model_call", source=source)`, so a request's trace shows which source the question
  routed to. (This span + import are the realized V7.2 wiring; the agent dispatches to the routed
  source through this path.)
- This is the concrete code behind V7.1, V7.2, V7.3 in the Module 4 DoD. It builds directly on the
  inherited `retrieve_local`, `public_retrieve`, and `web_search` by exact name and on the Video 6
  grounding policy's `{source,text,score}` passage shape, and it leaves an OPTIONAL classifier slot
  for Module 5 (no backward dependency).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept.

Group 1 - Retrieve first, but from WHERE? (the router):
- Slide 1: Title - "Three sources, one question: route it"
- Slide 2: The problem felt - grounding-first always hits the SAME source: a "latest flu shots this
  season" question searches the static corpus and finds nothing; worse, a "what is in my uploaded
  note" question gets sent to the REMOTE store, a private file leaking off the machine
- Slide 3: The concept - a deterministic router decides the source BEFORE retrieval: local for
  private uploads, remote for the public corpus, web for current info. Show
  `source_routing_decision.mmd`. The classifier (Module 5) is optional and takes precedence; the
  heuristic is the always-valid default, so routing degrades gracefully
- Slide 4: Bridge into the build - one small module, `agent/routing.py` `route_source()`, the source
  decision made deterministic and testable, with an optional classifier slot

Group 2 - Dispatch to the routed source, one passage shape out:
- Slide 5: Title - "One router, three real sources, one shape"
- Slide 6: The problem felt - the three sources return different things: local and remote return
  `{source,text,score}` passages, but `web_search` returns `{title,link,snippet}`. The grounding
  policy expects ONE shape; mixing them breaks citation assembly
- Slide 7: The concept - `dispatch_retrieval` runs the routed source and NORMALIZES web results to
  the common `{source,text,score}` shape, so every branch feeds the grounding policy the same shape;
  the private local branch never touches the remote store. Show `dispatch_to_three_sources.mmd`
- Slide 8: Bridge - the source label is now recorded on the trace's `model_call` span (Video 10
  reads it); next video (Video 8) holds the PII line at the memory layer so a local-routed private
  detail is never silently remembered

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_7/before/notebooks/routing_local_remote_web.ipynb`
- **After notebook (solved)**:    `module_4/video_7/after/notebooks/routing_local_remote_web.ipynb`
- **Before app (full copy)**:     `module_4/video_7/before/app/`  (== Video 6 after/app)
- **After app (full copy)**:      `module_4/video_7/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_7/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Route the question to a source (Concept A) | 14 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2: Dispatch to the routed source, one shape (Concept B) | 12 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to Video 8 | 2 min | Markdown |
| **Total** | **~31 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 🧭 MedAssist Video 7: Routing Retrieval - Local, Remote, or Web

MedAssist now grounds every answer first and cites its sources (Video 6). But "retrieve first" begs
a question: retrieve from WHERE? We have THREE sources, and they answer different questions:
- the PRIVATE local index over the user's uploaded files (their own note or report),
- the PUBLIC remote corpus of medical textbooks,
- the WEB for current information.

Reach the wrong one and the bot misses the answer (a "latest this season" question against a static
corpus) or, worse, sends a private-file question to the remote store, leaking it off the machine.

In this notebook we add a deterministic ROUTER:
1. `route_source(question)` decides local / remote / web BEFORE retrieval runs (heuristic by
   default; a classifier specialist takes over if present, so routing degrades gracefully).
2. `dispatch_retrieval(question)` runs the routed source and returns passages in ONE shape the
   grounding policy already understands.

By the end, MedAssist has `agent/routing.py`: grounding-first becomes grounding-from-the-right-source.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same agent + RAG stack we have used through Modules 2 to 4. No new library this
video: the router is plain Python over the three retrieval functions we already have
(`retrieve_local`, `public_retrieve`, `web_search`). These setup cells are fully runnable. If Colab
asks, use Runtime > Restart session after the install, then run the imports cell.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph langchain langchain-openai litellm openai faiss-cpu sentence-transformers
# Same stack as Modules 2 to 4: langgraph v1 create_react_agent, litellm + openai (gpt-4o-mini),
# faiss-cpu for the local indexes, sentence-transformers (all-MiniLM-L6-v2, 384-dim).
# No new dependency this video. If Colab reports a numpy/typing_extensions conflict,
# Runtime > Restart session, then continue from the imports cell.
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

# Concept A: Route the question to a source

## Cell 4 - Markdown: Beat 1 Problem - one source for every question is wrong

```markdown
## The problem: grounding-first still asks "from where?"

Our grounding policy retrieves first, but it always reaches the SAME source. Three questions break
that. "What does insulin do?" belongs to the public textbook corpus. "What are the latest flu shot
recommendations this season?" is current info the static corpus never has. "What is in my uploaded
note?" is about the user's PRIVATE file - and if we send it to the remote store, a private document
leaks off the machine. One fixed source cannot serve all three; we need to decide the source per
question, before retrieval runs.

<!-- on camera: read the three questions aloud; point out that a single retrieval source either misses the answer or, on the private one, leaks the file to the remote store; that is the felt pain -->
```

## Cell 5 - Code: Beat 1 (runnable naive) - ask one model, watch it not know which source

```python
# With no router, we can only ask the model directly. Watch it answer a "latest this season"
# question from stale parametric memory (no live source), and have no notion that a "my uploaded
# note" question is private. There is no routing happening at all here - that is the gap.
naive = completion(
    model=MODEL_ID,
    messages=[
        {"role": "system", "content": "Answer the user's medical question."},
        {"role": "user", "content": "What are the latest flu shot recommendations this season?"},
    ],
)
print(naive["choices"][0]["message"]["content"])
# It answers from training-time memory, with no idea this needed the WEB, not the corpus.
```

## Cell 6 - Markdown: Beat 2 Diagram - the source routing decision

```markdown
## The picture: decide the source before retrieving

The router is a small decision flow. If a classifier specialist is present and returns a known
source, use it. Otherwise fall back to a heuristic over the wording: an uploaded-file cue routes
local; a current-info cue routes web; everything else goes to the public corpus (remote, the
default).

<!-- DIAGRAM: route_source decision flow: question -> "classifier present and label in VALID_SOURCES?" YES -> that label; NO -> heuristic: "uploaded-file cue?" YES -> local; NO -> "current cue?" YES -> web; NO -> remote (default). Classifier takes precedence but is optional; heuristic always returns a valid source -->

[View diagram](diagrams/source_routing_decision.mmd)

The classifier (built in Module 5) takes precedence when present, but the heuristic always returns a
valid source, so routing works with the classifier absent.
```

## Cell 7 - Markdown: Beat 3 lead-in - isolated demo of the routing rule

```markdown
## Isolated demo: a tiny keyword router

Forget the app for a moment. Write a small function that takes a question and returns "local",
"remote", or "web" based purely on wording cues: uploaded-file words go local, current-info words go
web, everything else goes remote. Try it on the three example questions. This is the whole routing
heuristic in miniature, with no MedAssist parts.

<!-- on camera: fill the cue lists and the three-way decision live; call it on the three questions to show local / web / remote in turn; stress remote is the default -->
```

## Cell 8 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny keyword router: given a question, return "local" if it mentions an uploaded file,
# "web" if it mentions current info (latest/this season/today...), else "remote".
# Then call it on three example questions to show all three branches. (isolated, no MedAssist app)
# None
```

## Cell 9 - Markdown: Beat 4 lead-in - add this to MedAssist as agent/routing.py route_source

```markdown
## Now we add this to MedAssist: agent/routing.py route_source()

We turn the rule into the real module. `route_source(question, classifier=None)` returns one of
`VALID_SOURCES = ("local", "remote", "web")`. If a `classifier` callable is passed (the Module 5
classifier specialist) and returns a known label, it wins; otherwise we fall back to
`_heuristic_route`, which uses `_LOCAL_CUES` and `_WEB_CUES` over the lowercased question and
defaults to "remote". Because the classifier is optional, routing works with it absent - Module 4
has no backward dependency on Module 5.

<!-- on camera: fill VALID_SOURCES, _LOCAL_CUES, _WEB_CUES, _heuristic_route, and route_source live; show route_source with classifier=None using the heuristic, and with a classifier callable taking precedence -->
```

## Cell 10 - Code: Beat 4 app build - VALID_SOURCES + heuristic + route_source (bare # None)

```python
# medassist/agent/routing.py : VALID_SOURCES = ("local","remote","web"); _LOCAL_CUES and _WEB_CUES
# wording lists; _heuristic_route(question) -> "local" if an uploaded-file cue, "web" if a current
# cue, else "remote"; route_source(question, classifier=None) -> use classifier's label if in
# VALID_SOURCES, else _heuristic_route. (the Module 5 classifier slot is optional)
# None
```

## Cell 11 - Markdown: Beat 4 check - drive both paths (classifier absent and present)

```markdown
## Quick check: heuristic default and classifier override

We call `route_source` with no classifier and confirm the three example questions route local /
remote / web by wording. Then we pass a stub classifier that returns "web" for anything and confirm
it overrides the heuristic, and a stub returning a junk label and confirm we fall back to the
heuristic. No live calls.

<!-- on camera: assert the three heuristic routes; then classifier=lambda q: "web" overrides; classifier=lambda q: "??" falls back to the heuristic -->
```

## Cell 12 - Code: Beat 4 check (bare # None)

```python
# Call route_source on the three example questions with classifier=None (assert local/remote/web).
# Then pass classifier=lambda q: "web" (overrides) and classifier=lambda q: "??" (falls back).
# None
```

# Concept B: Dispatch to the routed source, one passage shape out

## Cell 13 - Markdown: Beat 1 Problem - three sources, three different shapes

```markdown
## The problem: the sources do not speak the same shape

Knowing the source is half the job; we still have to RUN it and hand the passages to the grounding
policy. But the three sources return different things. `retrieve_local` and `public_retrieve` return
`{source, text, score}` passages. `web_search` returns `{title, link, snippet}`. The grounding
policy expects ONE shape; feed it the web's shape and citation assembly breaks. We need dispatch to
run the routed source AND normalize its result to the common passage shape.

<!-- on camera: print a local/remote passage record and a web_search record side by side; point out the mismatch and that the grounding policy expects one shape -->
```

## Cell 14 - Markdown: Beat 2 Diagram - dispatch to three sources, one shape

```markdown
## The picture: one router, three real sources, one shape out

`dispatch_retrieval` routes the question, then runs the chosen source. local runs `retrieve_local`
over the private upload index (never sent remote); remote runs `public_retrieve` over the public
corpus; web runs `web_search` and normalizes each result to `{source: link, text: snippet, score:
0.0}`. Every branch returns the same `{source, text, score}` shape the grounding policy consumes.

<!-- DIAGRAM: dispatch_retrieval flow: question -> route_source -> local: retrieve_local (private, never remote) | remote: public_retrieve (public corpus) | web: web_search -> normalize {title,link,snippet} to {source=link,text=snippet,score=0.0}; all three converge to a uniform {source,text,score} list -->

[View diagram](diagrams/dispatch_to_three_sources.mmd)

The point: one router, three real inherited functions, one uniform passage shape, and the private
local branch never touches the remote store.
```

## Cell 15 - Markdown: Beat 3 lead-in - isolated demo of normalizing web results

```markdown
## Isolated demo: normalize web hits to the passage shape

Outside the app, take a small list of fake web results (each `{title, link, snippet}`) and turn them
into the common passage shape: `source` is the link, `text` is the snippet, `score` is 0.0, keeping
at most the top five. This is the normalization mechanic on its own, no MedAssist parts.

<!-- on camera: fill the comprehension live; map link -> source, snippet -> text, 0.0 -> score; cap at 5; show the output matches the {source,text,score} shape -->
```

## Cell 16 - Code: Beat 3 isolated demo (bare # None)

```python
# Given web_hits = [{"title","link","snippet"}, ...], build a list of {"source","text","score"}
# passages: source=link, text=snippet, score=0.0, keeping at most the top 5. (isolated, no app)
# None
```

## Cell 17 - Markdown: Beat 4 lead-in - add dispatch_retrieval and wire route into the trace

```markdown
## Now we add this to MedAssist: dispatch_retrieval() and the routing trace span

In `agent/routing.py` we add `dispatch_retrieval(question, classifier=None)`: it calls `route_source`
and then runs the chosen source - local -> `local_upload.retrieve_local`; remote ->
`retrieve.public_retrieve`; web -> `web_search.web_search` normalized to `{source,text,score}` as in
the isolated demo. We reference each inherited function by exact name. Then, in `agent/medassist.py`
`run_medassist`, the existing `with trace.trace("routing"):` span calls
`source = routing.route_source(user_message)` and records it on `trace.trace("model_call",
source=source)`, so the request's trace shows which source the question routed to.

<!-- on camera: fill dispatch_retrieval's three branches live, reusing retrieve_local / public_retrieve / web_search by exact name; then show the one-line route_source call inside run_medassist's routing span and the source recorded on model_call -->
```

## Cell 18 - Code: Beat 4 app build - dispatch_retrieval + run_medassist routing span (bare # None)

```python
# medassist/agent/routing.py : dispatch_retrieval(question, classifier=None) -> route_source then
# run the source: local -> local_upload.retrieve_local(question); web -> web_search.web_search(question)
# normalized to {"source":link,"text":snippet,"score":0.0} (top 5); remote -> retrieve.public_retrieve(question).
# Then in agent/medassist.py run_medassist: inside `with trace.trace("routing"):` call
# source = routing.route_source(user_message); record it on trace.trace("model_call", source=source).
# None
```

## Cell 19 - Markdown: Beat 4 check - each route runs the right source, one shape

```markdown
## Quick check: dispatch runs the routed source, returns one shape

We patch the three inherited functions and call `dispatch_retrieval` three ways: a "my uploaded
note" question (local runs `retrieve_local`), a textbook question (remote runs `public_retrieve`),
and a "latest this season" question (web runs `web_search`, normalized). We confirm only the routed
source ran and every result is the `{source,text,score}` shape. No live calls.

<!-- on camera: patch retrieve_local / public_retrieve / web_search; dispatch the three questions; assert the right one fired and the output shape is uniform; confirm the web result has source=link -->
```

## Cell 20 - Code: Beat 4 check (bare # None)

```python
# Patch local_upload.retrieve_local, retrieve.public_retrieve, web_search.web_search; call
# dispatch_retrieval on a local-cue, a default, and a web-cue question; assert the right source ran
# and every result has the {source,text,score} shape (web's source == its link).
# None
```

## Cell 21 - Markdown: Wrap-up, take-homes, and bridge to Video 8

```markdown
## Wrap-up: grounding-first is now grounding-from-the-right-source

We added `agent/routing.py`: `route_source(question, classifier=None)` (heuristic by default, the
Module 5 classifier slot optional) and `dispatch_retrieval(question)` (runs the routed source and
returns one `{source,text,score}` shape). We wired `route_source` into `run_medassist`'s `routing`
trace span and recorded the chosen source on `model_call`, so a request's trace shows where it went.
Local stays private (never sent remote), remote serves the public corpus, web serves current info.

Production take-homes (we kept the teaching version simple on purpose):
- Heuristic vs classifier: keyword cues are brittle (synonyms, paraphrases, mixed-intent questions
  slip through). Production routers use a small trained classifier or a semantic router over query
  embeddings; the optional classifier slot is exactly where that plugs in.
- Confidence-aware routing: a strong router outputs a decision AND a confidence; below a threshold it
  defaults to the safe source (here, the public corpus) or asks a clarifying question, rather than
  committing to a low-confidence route.
- Misroute cost: routing to the wrong source is expensive - a web call that was not needed, or a
  corpus miss that should have been a web search. Track route accuracy as a first-class metric.
- Private-data isolation is a hard boundary, not a preference: a private-file question must NEVER
  reach the remote store. Keep the local branch isolated and audited; this is the line Video 8 holds
  at the memory layer too.
- Mixed-intent and multi-hop: one question can need two sources (a private value compared to a public
  guideline). Production routers can fan out and merge; we route to one source per turn for clarity.

Next (Video 8): the source label tells us when context came from a PRIVATE file. `memory/pii_filter.py`
`safe_to_remember()` uses that to keep useful preferences in mem0 while never silently remembering
PII pulled from a local-routed private file.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`agent/routing.py` route_source / dispatch_retrieval / VALID_SOURCES / _heuristic_route /
      _LOCAL_CUES / _WEB_CUES; the run_medassist routing span)
- [ ] Colab setup: install + imports + LiteLLM client + getpass, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem 4/5, diagram 6, isolated # None 8, app-build # None 10)
- [ ] Concept B has all 4 beats (problem 13, diagram 14, isolated # None 16, app-build # None 18)
- [ ] Every concept has a diagram placeholder (source_routing_decision, dispatch_to_three_sources)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12, 16, 18, 20)
- [ ] Beat 3 is an isolated demo (tiny keyword router / plain web-hit list); Beat 4 advances MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (retrieve_local, public_retrieve,
      web_search, the run_medassist routing/model_call trace spans, the GroundedAnswer passage shape)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 6 after/app recorded
- [ ] Slides outline present (two groups, one per concept)
- [ ] Public corpus referenced from assets/ (not copied); uploads in-process; web from serper at run
- [ ] All library versions reuse the web-verified Module 2/3 pins (no new library this video:
      langgraph v1, litellm + openai gpt-4o-mini, faiss-cpu, sentence-transformers all-MiniLM-L6-v2)
- [ ] Recording timing reasonable for one video (~31 min)
- [ ] Bridges to Video 8 (memory/pii_filter.py safe_to_remember) in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://onyx.app/blog/best-enterprise-rag-platforms-2026 (Best Enterprise RAG Platforms for 2026,
   via WSK/tavily) - the 2026 retrieval market has split into three layers (turnkey platforms,
   cloud/hyperscaler services, local), each chosen on cost, latency, and quality. Justifies the
   three-source model (local / remote / web) and routing per question rather than one fixed source.
2. https://docs.langchain.com/oss/python/langgraph/multi-agent (Build a multi-source knowledge base
   with routing, LangChain Docs, via WSK/tavily) - the ROUTER pattern is a multi-source architecture
   where a routing step classifies the input and directs it to a specialized source, with results
   synthesized. Justifies a dedicated `route_source` step BEFORE retrieval and the classifier-assisted
   option.
3. https://medium.com (Why You Need Semantic Routing in Your LangGraph Toolkit, via WSK/tavily) - a
   semantic router is a lightweight layer that uses vector similarity to classify and route incoming
   queries before they reach the LLM. Confirms routing happens before retrieval and that the optional
   classifier/semantic-router slot is the production upgrade over keyword cues (the take-home).
4. https://towardsdatascience.com/routing-in-rag-driven-applications (Routing in RAG Driven
   Applications, via WSK/tavily) - routing the control flow on the intent of the user's query makes
   RAG more useful; most systems fail by jumping straight to retrieval without understanding intent.
   This is the felt-pain framing (Beat 1): one fixed source misses or misroutes.
5. https://www.epsilla.com/blog/why-generic-rag-fails (Why Generic RAG Fails: The Critical Role of
   Query Understanding, via WSK/tavily) - treating every query as a plain semantic search is the
   primary reason enterprise RAG fails; query understanding must precede retrieval. Confirms the need
   for a routing/intent step and the graceful-default behavior.
6. https://medium.com (Confidence-Based Routing in LLM Systems, via WSK/tavily) - a robust router
   outputs two signals, a routing decision AND a confidence level, so low-confidence queries fall
   back to a safe default rather than committing to a risky route. Justifies the confidence-aware
   take-home and the heuristic default to the public corpus.
7. https://www.truefoundry.com/blog/pii-redaction-llm (PII Redaction in LLM Pipelines: Gateway vs
   Application Layer, via WSK/tavily) - PII can enter an LLM pipeline at user input AND retrieved
   context, and private data must be isolated from external services. Justifies keeping the local
   (private upload) branch isolated from the remote store and the private-data-isolation take-home
   bridging to Video 8.
