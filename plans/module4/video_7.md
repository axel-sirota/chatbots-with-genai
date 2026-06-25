# Module 4 Video 7: Routing Retrieval - Local, Remote, or Web - Build Plan

## Context

By the end of Video 6 MedAssist is ONE integrated LangGraph react agent with a grounding-first,
cited-answer guarantee. `agent/medassist.py` exposes `build_medassist()` (the single entry point)
and `run_medassist()` (the one answer contract the Gradio app drives). `agent/policy.py`
`grounding_policy()` enforces retrieve-first, then web-fallback, then refuse, and every grounded
answer carries citations. Retrieval already exists in three flavours, each reachable by exact name:
`rag/local_upload.py` `retrieve_local(query)` over the user's UPLOADED private files,
`rag/retrieve.py` `public_retrieve(query)` over the public medical-textbook corpus (local FAISS),
and `tools/web_search.py` `web_search(query)` for current info via serper. The Gradio chat window
from Module 1 is still the live front end.

The key insight the learner leaves with: grounding-first is not enough once there are THREE sources.
A question about the user's own uploaded note must hit the LOCAL index (the private data never
leaves the machine); a textbook concept like "what does insulin do" belongs in the REMOTE public
corpus; a "latest guidance this season" question belongs on the WEB. Send a question to the wrong
source and grounding-first faithfully grounds the WRONG evidence: it cites a web blog for a settled
textbook fact, or worse, ships a private patient detail out to a public web search. So before
grounding runs, we decide WHICH source a question should reach. We do it deterministically and
testably: a heuristic over the wording by default, and, if the Module 5 classifier specialist is
present, classifier-assisted, always degrading gracefully to the heuristic so Module 4 has no
backward dependency on a later module. Route first, retrieve from the right source, THEN ground and
cite.

**Coordination with Video 6**: `before/app` of Video 7 equals `after/app` of Video 6 byte-for-byte.
Carried in: `agent/medassist.py` `build_medassist()` / `run_medassist()`, `agent/policy.py`
`grounding_policy()` (the grounding-first guarantee that runs AFTER routing), `rag/local_upload.py`
`retrieve_local`, `rag/retrieve.py` `public_retrieve`, `tools/web_search.py` `web_search`, the
Gradio `respond()` path. `app_artifact_in` of Video 7 equals `app_artifact_out` of Video 6.

**Coordination with Video 8**: this video hands forward `agent/routing.py` `route_source()` and
`dispatch_retrieval()`, the per-question source decision. Video 8 builds `memory/pii_filter.py`
`safe_to_remember()` so that what comes back from a LOCAL (private-file) route is never silently
written into mem0; routing makes "where did this come from" explicit, which is exactly what the PII
boundary in Video 8 needs to reason about.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM, behind LangGraph `create_react_agent`
- **Library choices**: langgraph + langchain + langchain-openai (create_react_agent v1), litellm,
  openai, faiss-cpu, sentence-transformers (the inherited RAG stack); no NEW library this video
  (routing is plain Python over the existing retrieve_local / public_retrieve / web_search).
  Versions reuse the web-verified Module 2/3 pins.
- **Dataset / source choices**: the public medical corpus stays referenced from repo-root
  `assets/medical_textbooks/` (MedRAG/textbooks mirror); the private files are the user's own
  uploads indexed locally; web results come from serper at run time. Nothing is copied into the app.
- **App artifact**: carried IN = `build_medassist`, `run_medassist`, `grounding_policy`,
  `retrieve_local`, `public_retrieve`, `web_search`; produced OUT = `agent/routing.py`
  (`route_source`, `dispatch_retrieval`, `_heuristic_route`, `VALID_SOURCES`, `_LOCAL_CUES`,
  `_WEB_CUES`).
- **Continuity**: `before/app` of Video 7 == `after/app` of Video 6 byte-for-byte;
  `app_artifact_in` of Video 7 == `app_artifact_out` of Video 6.
- **Diagram index**:
  - Diagram slug: `source_routing_decision.mmd`
    Diagram path: `plans/module4/video_7/diagrams/source_routing_decision.mmd`
    Description: a decision flowchart for `_heuristic_route(question)` / `route_source`. Start at the
    incoming question (lowercased). First decision node "wording has a private-file cue (my file,
    uploaded, attached, my note, my report)?"; YES -> route "local" (the user's uploaded private
    files; data stays on the machine). NO -> second decision node "wording has a current/temporal cue
    (latest, current, this season, recent, today, news)?"; YES -> route "web" (serper current info).
    NO -> default route "remote" (the public medical-textbook corpus). Three terminal nodes labelled
    local / remote / web. A caption notes the default is the public corpus, so an unmatched question
    grounds in the textbook library rather than the open web.
  - Diagram slug: `classifier_with_fallback.mmd`
    Diagram path: `plans/module4/video_7/diagrams/classifier_with_fallback.mmd`
    Description: a flow showing classifier-assisted routing with graceful degradation, then dispatch.
    Start at `route_source(question, classifier)`. First decision "classifier present (not None)?";
    NO -> use `_heuristic_route`. YES -> call classifier(question) -> get a label -> decision "label
    in VALID_SOURCES (local/remote/web)?"; YES -> use that label; NO (unknown label) -> fall back to
    `_heuristic_route`. The chosen source then flows into `dispatch_retrieval`, which fans to one of
    three runners: local -> `retrieve_local`, remote -> `public_retrieve`, web -> `web_search` then
    NORMALIZE each hit to the shared {source, text, score} passage shape (score 0.0). A caption notes
    the classifier is OPTIONAL (the Module 5 slot): absent or unknown-label, routing still works.

## App Delta

What `before/app/` already contains (== Video 6 `after/app/`, byte-for-byte):
- `medassist/agent/medassist.py` -> `build_medassist()`, `run_medassist()`, `default_tools()`,
  `remote_retrieve()` (the one integrated entry point)
- `medassist/agent/policy.py` -> `grounding_policy()`, `GroundedAnswer`, `UNGROUNDED_REFUSAL`,
  `_format_passages` (grounding-first runs AFTER routing)
- `medassist/agent/system_prompt.py` -> `SYSTEM_PROMPT` (PERSONA, SCOPE, TOOL_POLICY, REFUSALS)
- `medassist/rag/local_upload.py` -> `retrieve_local(query, k)`, `index_upload`, `has_uploads`,
  `reset_uploads`
- `medassist/rag/retrieve.py` -> `retrieve`, `public_retrieve(query, k)`, `get_index`, `set_index`
- `medassist/rag/remote.py` -> `remote_retrieve(query, k)` (the Pinecone public store path)
- `medassist/tools/web_search.py` -> `web_search(query) -> list[dict]`
- `medassist/tools/agent_tools.py` -> `agent_tools()` (the tightened structured tool set)
- `medassist/app.py` -> `respond`, the `gr.Blocks` `demo`, `main`
- `medassist/config.py` -> `get_settings`, `retrieval_source`, `model_id`

What `after/app/` must add this video:
- NEW `medassist/agent/routing.py`:
  - `VALID_SOURCES = ("local", "remote", "web")` and two wording-cue tuples:
    `_LOCAL_CUES` (my file, uploaded, the attachment, attached, my note, my document, my report) and
    `_WEB_CUES` (latest, current, this season, recent, today, this year, news, right now).
  - `_heuristic_route(question) -> str`: lowercases the question; if any `_LOCAL_CUES` term is
    present -> "local"; elif any `_WEB_CUES` term -> "web"; else default "remote". This is the
    deterministic baseline (V7.1).
  - `route_source(question, classifier=None) -> "local"|"remote"|"web"`: if a `classifier` callable
    is provided (the Module 5 classifier specialist) and it returns a label in `VALID_SOURCES`, use
    that label; otherwise fall back to `_heuristic_route`. With no classifier the heuristic decides,
    so routing works with the specialist ABSENT (V7.1 / V7.3).
  - `dispatch_retrieval(question, classifier=None) -> list[dict]`: calls `route_source`, then runs
    the chosen source by exact inherited name: local -> `local_upload.retrieve_local(question)`;
    web -> `web_search.web_search(question)` NORMALIZED to the shared passage shape
    (`{"source": h["link"], "text": h["snippet"], "score": 0.0}`, top 5); remote ->
    `retrieve.public_retrieve(question)` (V7.2).
- This is the concrete code behind V7.1, V7.2, V7.3 in the Module 4 DoD. It imports the inherited
  modules by exact name (`from medassist.rag import local_upload as local_upload_mod`,
  `from medassist.rag import retrieve as retrieve_mod`, `from medassist.tools import web_search as
  web_search_mod`) and is consumed by `run_medassist()` (its `routing` span already calls
  `routing.route_source(user_message)` before the model call).

(The agent integration point already exists: `run_medassist()` carries a `routing` span. This video
fills `agent/routing.py` so that span makes a real, testable decision and `dispatch_retrieval` runs
the routed source. No new library; routing is plain Python over the existing retrieval functions.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept.

Group 1 - Right answer, wrong source (heuristic source routing):
- Slide 1: Title - "Local, remote, or web: pick the source first"
- Slide 2: The problem felt - grounding-first faithfully grounds the WRONG evidence. A question about
  the user's uploaded note gets web-searched (private data leaves the machine); a settled textbook
  fact gets a blog citation; a "latest this season" question gets a stale corpus answer
- Slide 3: The concept - decide the source BEFORE grounding: a heuristic over the wording.
  Private-file cues -> local; current/temporal cues -> web; otherwise the public corpus -> remote.
  Show `source_routing_decision.mmd`
- Slide 4: Bridge into the build - one small module, `agent/routing.py` `route_source()`,
  deterministic and testable

Group 2 - Optional brains, never a hard dependency (classifier-assisted + dispatch):
- Slide 5: Title - "A smarter router that still works without the brain"
- Slide 6: The problem felt - a learned classifier routes better on ambiguous questions, but if we
  make the agent DEPEND on it, the bot breaks whenever the specialist is missing (and Module 5 has
  not built it yet)
- Slide 7: The concept - classifier-assisted with graceful fallback: use the classifier label only
  if it is valid; otherwise fall back to the heuristic. Then `dispatch_retrieval` runs the routed
  source and normalizes web hits to the shared passage shape. Show `classifier_with_fallback.mmd`
- Slide 8: Bridge - routing makes "where did this come from" explicit; next video uses that to keep
  private-file PII out of memory

## Deliverables

- **Before notebook (unsolved)**: `module_4/video_7/before/notebooks/routing_retrieval.ipynb`
- **After notebook (solved)**:    `module_4/video_7/after/notebooks/routing_retrieval.ipynb`
- **Before app (full copy)**:     `module_4/video_7/before/app/`  (== Video 6 after/app)
- **After app (full copy)**:      `module_4/video_7/after/app/`
- **Before slides (HTML deck)**:  `module_4/video_7/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Right answer, wrong source - heuristic routing (Concept A) | 14 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2: Optional classifier with fallback + dispatch (Concept B) | 13 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to Video 8 | 2 min | Markdown |
| **Total** | **~32 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 🧭 MedAssist Video 7: Routing Retrieval - Local, Remote, or Web

MedAssist now grounds every answer in retrieval first and cites its sources. But it has THREE
sources: the LOCAL index over the user's uploaded private files, the REMOTE public
medical-textbook corpus, and the WEB for current information. Grounding-first is only as good as the
source it grounds in. Send a question to the wrong source and the bot faithfully cites the wrong
evidence, or sends a private detail out to a public web search.

In this notebook we add the decision that comes BEFORE grounding:
1. A heuristic source router: read the wording and pick local, remote, or web.
2. A classifier-assisted router that uses the Module 5 classifier if present and falls back to the
   heuristic if it is absent or unsure, plus a dispatcher that runs the routed source.

By the end, MedAssist has `agent/routing.py` `route_source()` and `dispatch_retrieval()`: route
first, retrieve from the right source, then let the grounding policy do its job.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same agent + RAG stack we have used through Modules 2 to 4. No new library this
video: routing is plain Python over the retrieval and web-search functions we already have. These
setup cells are fully runnable. If Colab asks, use Runtime > Restart session after the install,
then run the imports cell.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph langchain langchain-openai litellm openai faiss-cpu sentence-transformers
# Same stack as Modules 2 to 4: langgraph v1 create_react_agent, litellm + openai (gpt-4o-mini),
# faiss-cpu for the corpus index, sentence-transformers (all-MiniLM-L6-v2, 384-dim).
# No new dependency this video. If Colab reports a numpy/faiss conflict, pin numpy<2 and then
# Runtime > Restart session; import sentence_transformers BEFORE faiss to avoid a segfault.
```

## Cell 3 - Code: Imports + LiteLLM/OpenAI key (getpass)

```python
import os, getpass
from typing import Callable

import sentence_transformers  # import before faiss (avoids a Colab segfault)
import faiss  # noqa: F401
from litellm import completion

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

MODEL_ID = "gpt-4o-mini"  # OpenAI via LiteLLM, per the course manifest
```

# Concept A: Right answer, wrong source

## Cell 4 - Markdown: Beat 1 Problem - grounding-first grounds the WRONG source

```markdown
## The problem: grounding-first only helps if it grounds the right source

Our grounding policy retrieves first and cites. But MedAssist has three sources, and the policy does
not choose between them. Ask "what is in my uploaded note?" and a naive setup might web-search it,
sending a private detail out to the open internet. Ask "what does insulin do?" and it might cite a
random blog instead of the textbook corpus. Ask "what are the latest flu recommendations this
season?" and the static corpus gives a stale answer. Same grounding policy, three wrong outcomes,
all because nobody picked the source first.

<!-- on camera: read the three questions out loud; for each, say which source it SHOULD hit (local / remote / web) and what goes wrong if it hits the wrong one; stress the private-file one is a data-leak, not just a bad answer -->
```

## Cell 5 - Code: Beat 1 (runnable naive) - one source for everything misroutes

```python
# Naive: send EVERY question to the same source (here, pretend everything goes to the web).
# Watch three very different questions all take the same wrong path.
questions = [
    "What is in my uploaded note?",            # should be LOCAL (private file)
    "What does insulin do in the body?",       # should be REMOTE (public corpus)
    "What are the latest flu recommendations this season?",  # should be WEB (current)
]
for q in questions:
    print(f"{q!r:60} -> always 'web' (naive, one source for all)")
# A single fixed source cannot serve all three. We need to pick the source per question.
```

## Cell 6 - Markdown: Beat 2 Diagram - the source-routing decision

```markdown
## The picture: pick local, remote, or web from the wording

The router reads the lowercased question. Private-file cues (my file, uploaded, attached, my note,
my report) send it local. Current/temporal cues (latest, current, this season, recent, today, news)
send it web. Anything else defaults to the public corpus: remote.

<!-- DIAGRAM: decision flowchart for _heuristic_route(question): lowercased question -> "private-file cue?" YES -> local; NO -> "current/temporal cue?" YES -> web; NO -> default remote (public corpus); three terminal nodes local/remote/web with a caption that the default is the textbook corpus, not the open web -->

[View diagram](diagrams/source_routing_decision.mmd)

This is the deterministic baseline we will enforce in code, not just suggest in the prompt.
```

## Cell 7 - Markdown: Beat 3 lead-in - isolated demo of cue-based routing

```markdown
## Isolated demo: a tiny cue-based router

Forget the app for a moment. Write a small function that takes a question string and returns one of
"local", "remote", "web" by checking the wording for two small lists of cue words: private-file cues
and current/temporal cues. Default to "remote". Try it on three questions to see all three routes.
This is the whole routing mechanic in miniature, with no MedAssist parts.

<!-- on camera: fill the router live; lowercase the question; check local cues then web cues; else default remote; call it on the three sample questions and print the route for each -->
```

## Cell 8 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny cue-based router: given a question and two cue lists (private-file cues, current cues),
# return "local" if any private-file cue is present, "web" if any current cue is present, else
# "remote". Then call it on three sample questions and print the chosen route for each.
# (isolated, no MedAssist app)
# None
```

## Cell 9 - Markdown: Beat 4 lead-in - add this to MedAssist as agent/routing.py

```markdown
## Now we add this to MedAssist: agent/routing.py route_source()

We turn the tiny router into the real module. In `agent/routing.py` we define
`VALID_SOURCES = ("local", "remote", "web")`, the `_LOCAL_CUES` and `_WEB_CUES` tuples, and
`_heuristic_route(question)` exactly as the isolated demo. Then `route_source(question,
classifier=None)` wraps it: with no classifier it just returns `_heuristic_route(question)`. This is
the deterministic baseline the agent will call (the `run_medassist()` routing span already calls
`routing.route_source(user_message)` by exact name). We add the classifier branch in Concept B.

<!-- on camera: fill VALID_SOURCES, _LOCAL_CUES, _WEB_CUES, _heuristic_route, and route_source (heuristic-only for now); note run_medassist already calls route_source in its routing span -->
```

## Cell 10 - Code: Beat 4 app build - route_source heuristic baseline (bare # None)

```python
# medassist/agent/routing.py : VALID_SOURCES = ("local","remote","web"); _LOCAL_CUES and _WEB_CUES
# tuples; _heuristic_route(question) -> local/web/remote by wording (default remote);
# route_source(question, classifier=None) returns _heuristic_route(question) for now (classifier
# branch comes in Concept B). This is what run_medassist()'s routing span calls by exact name.
# None
```

## Cell 11 - Markdown: Beat 4 check - the three questions now take three sources

```markdown
## Quick check: route the three questions

We call `route_source` on the same three questions. The uploaded-note question returns "local", the
insulin question returns "remote", and the latest-flu question returns "web". No model call, no
retrieval yet: just the deterministic source decision.

<!-- on camera: call route_source on the three questions and assert local / remote / web; point out the private-file one stays local -->
```

## Cell 12 - Code: Beat 4 check (bare # None)

```python
# Call route_source on the three sample questions and confirm it returns "local", "remote", "web"
# in turn. No classifier passed (heuristic baseline).
# None
```

# Concept B: Optional brains, never a hard dependency

## Cell 13 - Markdown: Beat 1 Problem - a learned router that breaks when it is missing

```markdown
## The problem: a smarter router must not become a hard dependency

The heuristic is fast and clear, but it is brittle on ambiguous wording ("what's new with insulin?"
has no obvious cue). A learned classifier (a small distil-BERT-style model) routes better. But if we
make MedAssist DEPEND on that classifier, the bot breaks the moment the specialist is missing, and
Module 5 has not built it yet. We need a router that USES the classifier when it is there and still
works perfectly without it. We also need every routed source to hand back the SAME passage shape so
the grounding policy downstream does not care which source fired.

<!-- on camera: show an ambiguous question the heuristic mis-defaults to remote; say a classifier would help; then stress we cannot hard-depend on a Module 5 piece that does not exist yet -->
```

## Cell 14 - Markdown: Beat 2 Diagram - classifier with fallback, then dispatch

```markdown
## The picture: classifier-assisted with graceful fallback, then dispatch

`route_source(question, classifier)`: if no classifier, use the heuristic. If a classifier is given,
take its label only when it is a valid source; on an unknown label, fall back to the heuristic. The
chosen source flows into `dispatch_retrieval`, which runs one of three runners and normalizes web
hits to the shared {source, text, score} passage shape.

<!-- DIAGRAM: route_source(question, classifier): "classifier present?" NO -> _heuristic_route; YES -> classifier(question) -> "label in VALID_SOURCES?" YES -> use label, NO -> _heuristic_route; chosen source -> dispatch_retrieval -> local: retrieve_local / remote: public_retrieve / web: web_search normalized to {source,text,score} score 0.0; caption: classifier is the optional Module 5 slot, routing works without it -->

[View diagram](diagrams/classifier_with_fallback.mmd)

The classifier is optional: absent or unsure, routing degrades gracefully to the heuristic.
```

## Cell 15 - Markdown: Beat 3 lead-in - isolated demo of classifier-with-fallback

```markdown
## Isolated demo: prefer a classifier, fall back to a rule

Outside the app, write a small function that takes a question, an optional classifier callable, and
the heuristic from Concept A. If the classifier is None, use the heuristic. If it returns a label in
{"local","remote","web"}, use that. If it returns anything else, fall back to the heuristic. Try it
three ways: no classifier, a classifier that returns "web", and a classifier that returns a junk
label. This is the graceful-degradation mechanic on its own.

<!-- on camera: fill the fallback logic live; call it with classifier=None, classifier=lambda q:"web", and classifier=lambda q:"??"; show the junk label falls back to the heuristic -->
```

## Cell 16 - Code: Beat 3 isolated demo (bare # None)

```python
# A tiny classifier-with-fallback: given (question, classifier_or_None, heuristic_fn), return the
# classifier's label if it is in {"local","remote","web"}, else the heuristic. Call it three ways:
# no classifier, classifier -> "web", classifier -> junk label (falls back). (isolated, no app)
# None
```

## Cell 17 - Markdown: Beat 4 lead-in - add the classifier branch and dispatch_retrieval

```markdown
## Now we add this to MedAssist: classifier branch + dispatch_retrieval

In `agent/routing.py` we extend `route_source(question, classifier=None)` with the fallback logic
from the isolated demo: a valid classifier label wins, otherwise `_heuristic_route`. Then we add
`dispatch_retrieval(question, classifier=None)`: it calls `route_source`, then runs the chosen source
by exact inherited name - local -> `local_upload.retrieve_local(question)`, remote ->
`retrieve.public_retrieve(question)`, web -> `web_search.web_search(question)` normalized to the
shared `{"source","text","score"}` shape (score 0.0, top 5). Same `route_source` from Concept A, now
classifier-aware and wired to real retrieval.

<!-- on camera: extend route_source with the classifier branch; then fill dispatch_retrieval calling retrieve_local / public_retrieve / web_search by exact name; normalize web hits to the passage shape -->
```

## Cell 18 - Code: Beat 4 app build - classifier branch + dispatch_retrieval (bare # None)

```python
# medassist/agent/routing.py : extend route_source(question, classifier=None) so a classifier label
# in VALID_SOURCES wins, else _heuristic_route. Add dispatch_retrieval(question, classifier=None):
# route, then local -> local_upload.retrieve_local; remote -> retrieve.public_retrieve;
# web -> web_search.web_search normalized to {"source":link,"text":snippet,"score":0.0} (top 5).
# None
```

## Cell 19 - Markdown: Beat 4 check - dispatch runs the routed source, classifier optional

```markdown
## Quick check: dispatch the right source, with and without a classifier

We mock the three retrieval functions and confirm `dispatch_retrieval` runs the routed one: the
uploaded-note question calls `retrieve_local`, the insulin question calls `public_retrieve`, and the
latest-guidance question calls `web_search` and returns passages in the `{source,text,score}` shape.
Then we confirm a valid classifier label overrides the heuristic and an unknown label falls back. No
live calls.

<!-- on camera: patch retrieve_local / public_retrieve / web_search; assert dispatch_retrieval routes each question to the right one and normalizes the web hit; then pass a classifier and show its label wins, and a junk label falls back -->
```

## Cell 20 - Code: Beat 4 check (bare # None)

```python
# Mock retrieve_local / public_retrieve / web_search; call dispatch_retrieval on the three questions
# and confirm each routes to the right mocked source (web hit normalized to {source,text,score}).
# Then call route_source with classifier=lambda q:"web" (label wins) and lambda q:"??" (falls back).
# None
```

## Cell 21 - Markdown: Wrap-up, take-homes, and bridge to Video 8

```markdown
## Wrap-up: route first, then ground

We added `agent/routing.py`: `_heuristic_route`, `route_source(question, classifier=None)`, and
`dispatch_retrieval(question, classifier=None)`. MedAssist now decides WHICH source a question
reaches before grounding runs: private-file cues stay local, current cues go to the web, everything
else grounds in the public corpus. The classifier is optional (the Module 5 slot), and routing
degrades gracefully to the heuristic when it is absent or unsure, so Module 4 has no backward
dependency on a later module. The clean order is route -> retrieve from the right source -> ground
and cite.

Production take-homes (we kept the teaching version simple on purpose):
- Confidence-gated routing: a CRAG-style evaluator scores the retrieved chunks and, below a
  threshold, re-routes or falls back to the web rather than trusting "remote returned something".
- Learned routers are not free lunch: they need labelled data, behave as black boxes, and can route
  unpredictably; a deterministic rule baseline (what we built) is testable and is the safety net the
  classifier degrades to.
- Multi-source fan-out for ambiguous questions: when the wording is genuinely ambiguous, query a
  couple of sources and merge (Reciprocal Rank Fusion), capped at one extra attempt to avoid a
  latency blow-up.
- Route observability: log which source fired per request (cost and latency per path) so you can see
  whether a bad answer was a routing failure, a retrieval failure, or a generation failure. This
  feeds the end-to-end trace (Video 10) and the budget (Video 11).
- Keep the private boundary explicit: a local (private-file) route must never silently leak to the
  web; making the source explicit is what lets the next video keep that data out of memory.

Next (Video 8): routing makes "where did this come from" explicit. `memory/pii_filter.py`
`safe_to_remember()` uses that to keep useful preferences in mem0 while never storing PII pulled from
a private-file (local-routed) answer.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`agent/routing.py` route_source / dispatch_retrieval / _heuristic_route / VALID_SOURCES)
- [ ] Colab setup: install + imports + LiteLLM client + getpass, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem 4/5, diagram 6, isolated # None 8, app-build # None 10)
- [ ] Concept B has all 4 beats (problem 13, diagram 14, isolated # None 16, app-build # None 18)
- [ ] Every concept has a diagram placeholder (source_routing_decision, classifier_with_fallback)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12, 16, 18, 20)
- [ ] Beat 3 is an isolated demo (tiny router / fallback fn); Beat 4 advances MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (retrieve_local, public_retrieve,
      web_search, run_medassist's routing span calling route_source)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 6 after/app recorded
- [ ] Slides outline present (two groups, one per concept)
- [ ] Public corpus referenced from assets/ (not copied); private files are user uploads; web from serper
- [ ] All library versions reuse the web-verified Module 2/3 pins (no new library this video:
      langgraph v1, litellm + openai gpt-4o-mini, faiss-cpu, sentence-transformers all-MiniLM-L6-v2)
- [ ] Recording timing reasonable for one video (~32 min)
- [ ] Bridges to Video 8 (memory/pii_filter.py safe_to_remember) in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://blog.bytebytego.com/p/how-agentic-rag-works - a router agent analyzes the query and
   selects the optimal retrieval method (vectorstore, websearch, or a composite), routing each query
   to the right source. Justifies route_source choosing local / remote / web per question before
   grounding.
2. https://medium.com/@sumeet7.kumar/most-rag-failures-are-routing-failures-e6e36748d224 - most RAG
   failures are routing failures: misclassified intent sends a query to the wrong source and the
   answer "is not wrong, just not focused". This is the felt-pain (Beat 1): grounding-first grounds
   the wrong source.
3. https://dev.to/exploredataaiml/building-an-intelligent-rag-system-with-query-routing-validation-and-self-correction-2e4k -
   a simple keyword-based classifier gives an 18% accuracy gain in under 1ms and a heuristic on query
   length + keyword detection "gets you 80% of the way there". Justifies the deterministic
   _heuristic_route cue baseline over a learned router for the default path.
4. https://futureagi.com/glossary/semantic-router/ - a semantic router classifies a request and sends
   it to the right path, writing intent + confidence into metadata, with a default/fallback route for
   no-match (graceful no-match handling). Justifies route_source falling back to the heuristic on an
   absent classifier or an unknown label (VALID_SOURCES guard).
5. https://arxiv.org/pdf/2510.02388 - "Learning to Route: A Rule-Driven Agent Framework for
   Hybrid-Source RAG"; learned routers "require large labeled data, behave as black boxes during
   deployment, and tend to produce uncontrollable routing", motivating a rule-driven, controllable
   baseline. Justifies heuristic-first, classifier-optional design.
6. https://aws.amazon.com/blogs/machine-learning/implement-rag-while-meeting-data-residency-requirements-using-aws-hybrid-and-edge-services/ -
   private/sensitive documents in a local knowledge base are not transferred to cloud regions and
   remain completely local. Justifies the LOCAL route for uploaded private files (data never sent to
   a public web search), the medical data-leak felt-pain.
7. https://futureagi.com/blog/agentic-rag-systems-2025/ - a query classifier (a small distil-BERT or
   T5) predicts query difficulty; a CRAG-style retrieval evaluator scores chunks and below a
   threshold triggers a web fallback (~200-500 tokens), and an Agent Command Center reports cost and
   latency per routed path. Justifies the optional Module 5 classifier slot and the confidence-gate /
   route-observability take-homes.
8. https://towardsdatascience.com/agentic-rag-vs-classic-rag-from-a-pipeline-to-a-control-loop/ - the
   agentic RAG order is classify/route first, then retrieve, then ground/validate, then a cited
   answer. Confirms routing precedes the grounding/citation policy in run_medassist (routing span
   before the model call).
