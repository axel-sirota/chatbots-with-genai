# Module 1 Video 5: Build a Web Search Function with serper.dev - Build Plan

slug: web-search-serper
sub_folders: [app, notebooks, slides]
app_artifact_in: [medassist_app]
app_artifact_out: [medassist_app, web_search]

## Context

By the start of this video MedAssist is a small Gradio chat app that calls the OpenAI
chat API, keeps a running conversation by appending every turn to a messages list, and
stays in character through a MedAssist system prompt. The whole thing runs on the
learner's laptop (and in Colab for the concept notebook). The app package the learner
already has is `medassist_app`: it holds the OpenAI client, the `SYSTEM_PROMPT` string,
the running `messages` list, and the `chat(user_message)` function that the Gradio UI
calls each turn. Everything the model answers comes only from what it learned during
training.

The key insight the learner leaves with: a language model is frozen at its training
cutoff, so it cannot answer a "what is the latest treatment" question with anything but
stale guesses. We close that gap by giving MedAssist a way to look things up live. In
this video we write a plain Python function, `web_search(query)`, that sends a query to
serper.dev (a fast, cheap Google Search API) and returns the top results as a clean list
of dicts with a title, a link, and a snippet. We call it by hand from a script to see
real search output. It is just a function for now. It is NOT yet wired into the chat loop
and it is NOT yet an agent tool. It is the first capability the agent will later choose to
call on its own in Module 2.

For a medical assistant, the link each result carries matters: MedAssist stays
informational and not diagnostic, and surfacing source URLs lets a clinician trace and
verify an answer against trusted sources rather than trust the model blindly.

**Coordination with Video 4 (simple-memory)**: `before/app/` of this video equals
`after/app/` of Video 4 byte for byte. The carried-in artifact is `medassist_app` with
its OpenAI client, `SYSTEM_PROMPT`, running `messages` list, and `chat()` function.
`app_artifact_in` of this video equals `app_artifact_out` of Video 4 (`[medassist_app]`).

**Coordination with Video 6 (file-search)**: this video hands forward `medassist_app` plus
a new `web_search` function living in the app package. Video 6 adds a second plain function,
`file_search`, beside it over the medical files. Both stay plain functions through Module 1;
they become agent tools in Module 2.

**Key decisions:**
- **Environment**: local laptop + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI chat API, plain `openai` SDK in Module 1 (LiteLLM is introduced from
  Module 2 on). The model id is read from an `OPENAI_MODEL` env var with a current default;
  the plan does not hardcode a brittle id. This video does not change the LLM call path.
- **Library choices**: add `requests` (current stable 2.34.2, preinstalled on Colab,
  Python 3.10+). No torch, no numpy pin needed this video. Existing deps unchanged:
  python, openai, gradio, python-dotenv.
- **Dataset / source choices**: none. Web search is a live API call to serper.dev, not a
  corpus. No repo-root `assets/` dependency this video (that arrives in Video 6 file search).
- **Secrets**: `SERPER_API_KEY` loaded with `getpass.getpass()` (portable across Colab and
  laptop); OpenAI key already loaded the same way from earlier videos. Never hardcoded.
- **App artifact**: carried IN = `medassist_app` (client, `SYSTEM_PROMPT`, `messages`,
  `chat()`); produced OUT = `medassist_app` + `web_search` (a new `web_search(query, num=5)`
  function in the app package returning `list[dict]` of `{title, link, snippet}`).
- **Diagram index** (one entry per concept beat that teaches visually):
  - Diagram slug: `stale-model-vs-live-web.mmd`
    Diagram path: `plans/module1/video_5/diagrams/stale-model-vs-live-web.mmd`
    Description: a flowchart contrasting two paths for a "latest treatment" question. Path A:
    user question goes straight to the LLM, which answers only from frozen training data up to
    its cutoff and returns a stale or hedged answer. Path B: the same question goes through
    `web_search(query)` to serper.dev, returns fresh ranked results with source links, which
    can then ground a current answer. The diagram makes the training-cutoff gap visible.
  - Diagram slug: `web-search-round-trip.mmd`
    Diagram path: `plans/module1/video_5/diagrams/web-search-round-trip.mmd`
    Description: a sequence diagram of one round trip. Participants: Script, web_search (our
    Python function), serper.dev API, Google. Script calls `web_search("latest sepsis
    guidelines")`; the function POSTs JSON `{q: ...}` with the `X-API-KEY` header to
    `google.serper.dev/search`; serper.dev queries Google, returns a JSON body with an
    `organic` array (plus optional `answerBox` and `knowledgeGraph`); the function parses the
    `organic` list into `{title, link, snippet}` dicts and returns them to the Script, which
    prints them. Shows request arrow, response arrow, and the parse step.

## App Delta

What `before/app/` already contains (== Video 4 `after/app/`, byte for byte):
- the app package `medassist_app` with:
  - the OpenAI client created from the API key (loaded via getpass/env)
  - `SYSTEM_PROMPT`: the MedAssist persona string (informational, not diagnostic)
  - `messages`: the running conversation list, seeded with the system prompt
  - `chat(user_message)`: appends the user turn, calls `client.chat.completions.create`
    with the full `messages` list, appends the assistant reply, returns the reply text
  - the Gradio wiring that calls `chat()` each turn
  - `requirements.txt` with python-dotenv, openai, gradio
- the app runs as a browser chat with memory and persona, answering only from training data.

What `after/app/` must add this video:
- a new module in the app package, `web_search.py`, exposing
  `web_search(query, num=5) -> list[dict]`:
  - reads `SERPER_API_KEY` from the environment (loaded once at app start via getpass/env,
    same pattern as the OpenAI key)
  - POSTs to `https://google.serper.dev/search` with header `X-API-KEY` and JSON body
    `{"q": query, "num": num}`, a `timeout`, and `raise_for_status()` before `.json()`
  - parses `data.get("organic", [])[:num]` into a list of dicts
    `{"title": ..., "link": ..., "snippet": ...}` using `.get()` for each field so a missing
    field never raises
  - returns the list (native Python objects, the shape the Module 2 agent tool will consume)
- `requirements.txt` gains `requests`.
- `web_search` is imported and callable by hand (a short `run_search.py` script or a REPL
  call) but is NOT called inside `chat()` and is NOT registered as an agent tool. The chat
  loop and `medassist_app` behavior are unchanged; the app simply gains a new capability that
  sits beside the chat for now. This matches Beat 4 of the concept notebook exactly.

The new `web_search` module imports nothing from the chat path, so adding it cannot break the
existing `medassist_app`. The prior artifact it builds on by exact name is `medassist_app`:
`web_search.py` lives inside that same app package and reuses its env-loading convention.

## Slides Outline

BEFORE-side concept deck (`before/slides/`), presented on camera, not filled in. One concept:
"web search as a capability". Each slide lists its title, the body text the instructor speaks
to, and the Mermaid diagram it carries (if any). Slide content is written in full below.

- Slide 1 - Title: "Giving MedAssist Live Web Search"
  Body: "MedAssist can hold a conversation and stay in character, but every answer still
  comes from what the model learned in training. Today we give it a way to look things up on
  the live web with a single plain Python function." Diagram: none (title slide).

- Slide 2 - Title: "The Problem: A Frozen Model"
  Body: "A language model has a training cutoff. Ask it for the latest treatment guideline
  and it answers from old data, or hedges, or guesses. For a medical assistant, a confidently
  stale answer is worse than no answer." Diagram: `stale-model-vs-live-web.mmd` (Path A only
  highlighted: question to frozen model returns a stale answer).

- Slide 3 - Title: "The Fix: Look It Up Live"
  Body: "We add a second path. Before or alongside the model, we run a web search and pull
  fresh, ranked results with source links. The model is still frozen, but now we can feed it
  current information and cite where it came from." Diagram: `stale-model-vs-live-web.mmd`
  (full diagram, both paths visible).

- Slide 4 - Title: "How One Search Works"
  Body: "Our `web_search` function sends the query to serper.dev, a fast, cheap Google Search
  API. serper.dev asks Google, returns a JSON response with the top organic results, and our
  function parses them into a clean list of title, link, and snippet." Diagram:
  `web-search-round-trip.mmd` (the full sequence diagram).

- Slide 5 - Title: "Just a Function, For Now"
  Body: "Today `web_search` is a plain function we call by hand to see real results. It is not
  wired into the chat and it is not an agent tool yet. In Module 2 the agent will decide on its
  own when to call it. For a medical assistant, the links it returns are what let a clinician
  verify an answer." Diagram: none (bridge slide).

## Deliverables

- **Before notebook (unsolved)**: `module_1/video_5/before/notebooks/web_search_serper.ipynb`
- **After notebook (solved)**:    `module_1/video_5/after/notebooks/web_search_serper.ipynb`
- **Before app (full copy)**:     `module_1/video_5/before/app/`  (== Video 4 after/app)
- **After app (full copy)**:      `module_1/video_5/after/app/`   (+ web_search.py, + requests)
- **Before slides (HTML deck)**:  `module_1/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (installs, imports, keys) | 4 min | Code (runnable) |
| Section 1: The problem - a frozen model | 6 min | Problem markdown + runnable stale-answer demo |
| Section 2: Diagrams - stale vs live, and the round trip | 5 min | Two diagrams (primary teaching) |
| Section 3: Isolated demo - one raw serper.dev call | 7 min | One live-fill cell (bare # None) |
| Section 4: App build - web_search() in medassist_app | 9 min | One live-fill cell (bare # None) + call by hand |
| Section 5: Take-homes and bridge to file search | 4 min | Markdown wrap-up |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook teaches ONE concept, "web search as a capability", through the full 4-beat arc.
Setup cells (installs, imports, key load) are fully runnable in both before and after. Every
teaching code cell ships as a bare `# None` in `before/notebooks/` and is filled with the
runnable code shown under "AFTER (filled)" in `after/notebooks/`. Each teaching cell is
preceded by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# Module 1 Video 5: Give MedAssist Live Web Search 🔎

MedAssist can chat and remember the conversation, but every answer still comes from the
model's training data, which is frozen at a cutoff date. In this notebook we build a plain
Python function, `web_search(query)`, that looks things up live on the web through
serper.dev and returns the top results as a clean list of title, link, and snippet.

**You will learn to:**
- See why a frozen model cannot answer a "what is the latest" question
- Send one search query to serper.dev with `requests` and read the JSON response
- Parse the results into a clean list of dicts the chatbot can use later
- Add `web_search` to the MedAssist app package and call it by hand

This is just a function for now. It is not wired into the chat and it is not an agent tool
yet. That comes in Module 2, when the agent learns to call it on its own.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Setup

We need one new library this video: `requests`, to make the HTTP call to serper.dev.
`requests` is already preinstalled on Colab, so the install is a no-op there, but we run it
anyway so the notebook is self-contained on a fresh laptop too. Then we load two keys: the
OpenAI key we already used in earlier videos, and a new `SERPER_API_KEY`. Grab a free
serper.dev key at https://serper.dev (2,500 free queries, no credit card).
```

## Cell 2 - Code: Installs (runnable, not a teaching cell)

```python
# Web search needs the requests library. Preinstalled on Colab; harmless to run anywhere.
!pip install -q requests
```

## Cell 3 - Code: Imports and key load (runnable, not a teaching cell)

```python
import os
import json
import getpass
import requests
from openai import OpenAI

# OpenAI key (same pattern as earlier videos), used only by the stale-answer demo below.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OPENAI_API_KEY: ")

# New this video: the serper.dev key for live web search.
if not os.environ.get("SERPER_API_KEY"):
    os.environ["SERPER_API_KEY"] = getpass.getpass("SERPER_API_KEY: ")

client = OpenAI()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
print("requests", requests.__version__, "ready; keys loaded.")
```

## Cell 4 - Markdown: Beat 1 - The problem, a frozen model

```markdown
## Beat 1: The model is frozen

A language model has a training cutoff. Anything that happened after that date is invisible
to it. Watch what happens when we ask MedAssist a question that depends on recent
information. It will answer from old data, hedge, or guess, and for a medical assistant a
confidently stale answer is the worst outcome.

<!-- on camera: ask the model a 'latest guideline' style question and read the reply out loud, point out the hedge or the made-up confidence, and note we have no way to check it. -->
```

## Cell 5 - Code: Beat 1 runnable stale-answer demo (runnable, NOT a teaching # None)

This cell runs as-is in BOTH before and after. It is the felt-pain demo, not a live-fill cell.

```python
# A question whose answer changes over time. The model can only use its training data.
stale_question = "What is the most recent sepsis treatment guideline and what year is it from?"

reply = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[
        {"role": "system", "content": "You are MedAssist, an informational medical assistant."},
        {"role": "user", "content": stale_question},
    ],
).choices[0].message.content

print(reply)
# Read the answer: notice it cannot cite a source or confirm it is current. That is the gap.
```

## Cell 6 - Markdown: Beat 2 - Diagram, stale model vs live web

```markdown
## Beat 2: Two paths for the same question (diagram first)

Before we write any code, picture the two paths a question can take. Path A goes straight to
the frozen model and comes back stale. Path B runs a web search first, pulls fresh ranked
results with source links, and only then answers. The diagram below makes the gap visible.

<!-- DIAGRAM: a flowchart contrasting Path A (user question -> frozen LLM, training data up to cutoff -> stale or hedged answer) with Path B (user question -> web_search(query) -> serper.dev -> fresh ranked results with source links -> grounded current answer). Highlight that the model is frozen in both paths; only Path B adds live information. -->

[View diagram](video_5/diagrams/stale-model-vs-live-web.mmd)

This is the why. The rest of the notebook builds Path B as a single function.
```

## Cell 7 - Markdown: Beat 2 - Diagram, the web search round trip

```markdown
## Beat 2 (continued): One search, end to end

Path B has one moving part we control: a function that talks to serper.dev. Here is the round
trip for a single search, from our script all the way to Google and back to a parsed list of
results.

<!-- DIAGRAM: a sequence diagram with participants Script, web_search (our function), serper.dev, Google. Script calls web_search("query"); web_search POSTs JSON {q: query, num: 5} with the X-API-KEY header to google.serper.dev/search; serper.dev queries Google; Google returns ranked results; serper.dev returns a JSON body with an organic array plus optional answerBox and knowledgeGraph; web_search parses the organic list into {title, link, snippet} dicts and returns them to Script, which prints them. Use ->> for requests and -->> for responses, and a Note over web_search for the parse step. -->

[View diagram](video_5/diagrams/web-search-round-trip.mmd)

Now we write that function, in two steps: first a raw call to see the JSON, then a clean
function we drop into the app.
```

## Cell 8 - Markdown: Beat 3 - Isolated demo lead-in

```markdown
## Beat 3: One raw call to serper.dev (isolated)

Let us make the smallest possible call and look at exactly what comes back. This is a
standalone demo, no MedAssist app involved. We POST our query to serper.dev with the API key
in the `X-API-KEY` header, then print the raw JSON so we can see the `organic` array and the
optional `answerBox`.

<!-- on camera: fill this in live. Build the headers dict with X-API-KEY, the payload with q, POST to the endpoint, then print the JSON pretty. Point out the organic list and that answerBox may or may not be there. -->
```

## Cell 9 - Code: Beat 3 isolated demo (TEACHING CELL - bare # None in before)

BEFORE (unsolved), shipped in `before/notebooks/`:

```python
# None
```

AFTER (filled), shipped in `after/notebooks/`:

```python
# Isolated demo: one raw search, print the JSON. No app, just the API.
search_url = "https://google.serper.dev/search"
headers = {
    "X-API-KEY": os.environ["SERPER_API_KEY"],
    "Content-Type": "application/json",
}
payload = {"q": "latest sepsis treatment guideline", "num": 5}

response = requests.post(search_url, headers=headers, json=payload, timeout=10)
response.raise_for_status()
data = response.json()

# Look at the shape: 'organic' is the ranked list; 'answerBox' may or may not be present.
print("top-level keys:", list(data.keys()))
print(json.dumps(data.get("organic", [])[:2], indent=2))
```

## Cell 10 - Markdown: Beat 3 refinement - the answer box and empty results

```markdown
## Beat 3 (continued): not every search looks the same

Two things to notice before we wrap this into a function. First, serper.dev sometimes
returns an `answerBox`, a direct answer Google surfaces at the top, and sometimes it does
not. We must never assume it is there. Second, some queries return no organic results at
all. A robust function handles both with `.get()` and a default, so a missing key or an empty
list never crashes the call.

<!-- on camera: fill this in live. Show that answerBox is optional by printing it with .get(), and show an obscure query that returns an empty organic list. Make the point that we code for absence, not presence. -->
```

## Cell 11 - Code: Beat 3 refinement, optional fields (TEACHING CELL - bare # None in before)

BEFORE (unsolved), shipped in `before/notebooks/`:

```python
# None
```

AFTER (filled), shipped in `after/notebooks/`:

```python
# answerBox is optional: read it safely, do not assume it exists.
answer_box = data.get("answerBox")
if answer_box:
    print("Direct answer:", answer_box.get("answer") or answer_box.get("snippet"))
else:
    print("No answer box for this query (that is normal).")

# Some queries return nothing. Code for the empty case.
empty = requests.post(
    search_url,
    headers=headers,
    json={"q": "zxqwv obscure nonsense medical query 12345", "num": 5},
    timeout=10,
)
empty.raise_for_status()
print("organic results for a nonsense query:", len(empty.json().get("organic", [])))
```

## Cell 12 - Markdown: Beat 4 - App build lead-in

```markdown
## Beat 4: Add web_search to MedAssist

The raw call works, but it returns a big messy JSON blob. For the app we want a clean
function that hands back just what we need: a list of results, each with a title, a link, and
a snippet. We add this as `web_search(query)` inside the MedAssist app package, right beside
the OpenAI client and the `chat()` function the learner already built. We call it by hand
this video. We do NOT put it inside `chat()` and we do NOT make it an agent tool yet.

<!-- on camera: fill in web_search live. Reuse the same SERPER_API_KEY from the environment. POST, raise_for_status, parse data.get('organic', [])[:num] with .get() for each field so a missing snippet never crashes. Return a list of dicts. Stress that this is the exact shape the Module 2 agent tool will consume. -->
```

## Cell 13 - Code: Beat 4 app build (TEACHING CELL - bare # None in before)

BEFORE (unsolved), shipped in `before/notebooks/`:

```python
# None
```

AFTER (filled), shipped in `after/notebooks/`. This is the same code that lands in
`after/app/web_search.py` inside the `medassist_app` package:

```python
def web_search(query, num=5):
    """Search the web with serper.dev and return a clean list of results.

    Returns a list of dicts: {"title": str, "link": str, "snippet": str}.
    This is the shape MedAssist's agent tool will consume in Module 2.
    """
    response = requests.post(
        "https://google.serper.dev/search",
        headers={
            "X-API-KEY": os.environ["SERPER_API_KEY"],
            "Content-Type": "application/json",
        },
        json={"q": query, "num": num},
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()

    results = []
    for item in data.get("organic", [])[:num]:
        results.append({
            "title": item.get("title", ""),
            "link": item.get("link", ""),
            "snippet": item.get("snippet", ""),
        })
    return results
```

## Cell 14 - Markdown: Call web_search by hand

```markdown
## Run it by hand

Now we use the function the way the script will: call it with a real medical query and print
the clean results. Notice every result carries a link. For a medical assistant those links
are what let a clinician trace and verify an answer, which keeps MedAssist informational and
not diagnostic.

<!-- on camera: call web_search on a real query, loop over the results, print title, link, snippet. Emphasize the link as the source-of-truth for verification. -->
```

## Cell 15 - Code: Call web_search and print (TEACHING CELL - bare # None in before)

BEFORE (unsolved), shipped in `before/notebooks/`:

```python
# None
```

AFTER (filled), shipped in `after/notebooks/`:

```python
hits = web_search("latest sepsis treatment guideline", num=5)
print(f"{len(hits)} results\n")
for i, hit in enumerate(hits, 1):
    print(f"{i}. {hit['title']}")
    print(f"   {hit['link']}")
    print(f"   {hit['snippet']}\n")
```

## Cell 16 - Markdown: Take-homes and bridge to Video 6

```markdown
## Take-homes and what is next

We gave MedAssist a `web_search(query)` function. It is a plain function for now: we call it
by hand, it is not in the chat loop, and it is not an agent tool yet. A few things worth
remembering when this grows up:

- **Keep the key out of source control.** Load `SERPER_API_KEY` from the environment, never
  paste it into a notebook you commit. serper.dev gives 2,500 free queries to start, then
  about one dollar per thousand, so a leaked key is also a billing problem.
- **Cap and trim what you return.** We cap results with `num` and keep only title, link, and
  snippet. When this feeds an LLM later, short snippets keep token cost down. Caching repeated
  queries saves credits too.
- **Handle empty results.** A query can return zero organic results. We used `.get("organic",
  [])`, so the function returns an empty list instead of crashing. The caller decides what to
  do with nothing found.
- **Links are the point for a medical assistant.** Every result carries a source URL.
  MedAssist stays informational and not diagnostic, and the links let a clinician verify an
  answer against trusted sources rather than trust the model alone.

Next video we build a second plain function, `file_search`, that searches a folder of medical
files by keyword. Same idea, a capability we call by hand, that becomes an agent tool in
Module 2 and the seed for RAG in Module 3.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`medassist_app` carried IN; `web_search` in `web_search.py` produced OUT)
- [ ] Colab setup: install (`requests`) + imports + OpenAI client + getpass for both keys, all runnable (Cells 2, 3)
- [ ] The one concept "web search as a capability" has all 4 beats:
      Beat 1 problem (Cells 4, 5), Beat 2 diagram (Cells 6, 7), Beat 3 isolated `# None` (Cells 9, 11), Beat 4 app-build `# None` (Cell 13)
- [ ] Concept has its diagram placeholders: two `<!-- DIAGRAM: -->` entries, both indexed in Context
- [ ] Every teaching code cell is a bare `# None` in before (Cells 9, 11, 13, 15); no leaked solution, no `# YOUR CODE`, no tiers
- [ ] Beat 3 is an isolated raw call (no app); Beat 4 advances MedAssist by adding `web_search` to the app package
- [ ] Beat 4 references the prior app artifact by exact name (`medassist_app`, beside its client and `chat()`)
- [ ] app_artifact_in = [medassist_app]; app_artifact_out = [medassist_app, web_search]
- [ ] before/app == Video 4 after/app recorded (byte for byte); app_artifact_in == Video 4 app_artifact_out
- [ ] Slides outline present, full slide content written (5 slides), slides on before side only
- [ ] No dataset dependency this video (web search is a live API; assets/ not used until Video 6)
- [ ] Library versions web-verified current stable (requests 2.34.2; serper endpoint confirmed live)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 6 (file-search) in the wrap-up (Cell 16)
- [ ] Stack: plain `openai` SDK in Module 1 (no LiteLLM yet), `requests`, no Bedrock/boto3, no SageMaker
- [ ] No branding (no Datatrainers / Pluralsight / external training company)
- [ ] AI-tells clean: plain ASCII, no em/en dash, no unicode multiply, no bare separators in prose

# RESEARCH VALIDATED (June 2026)

1. https://serper.dev/ and https://github.com/deepset-ai/haystack/blob/main/haystack/components/websearch/serper_dev.py
   - serper.dev search endpoint is `https://google.serper.dev/search`, POST, header `X-API-KEY`,
     JSON body `{"q": query}` with optional `gl`, `hl`, `num`, `autocorrect`. Response JSON has an
     `organic` array (each item: title, link, snippet, position) plus optional `answerBox` and
     `knowledgeGraph`. Canonical parse reads `organic` and uses `.get()` for optional fields.
2. https://pypi.org/project/requests/
   - `requests` current stable is 2.34.2 (released May 2026), supports Python 3.10+, import path
     `import requests`, version check via `requests.__version__`. Preinstalled on Google Colab,
     so `!pip install -q requests` is a harmless no-op there and keeps the notebook self-contained.
3. https://python.langchain.com/api_reference/_modules/langchain_community/utilities/google_serper.html
   - The safe parse pattern for serper.dev results uses `.get("organic", [])` and `.get()` on each
     field because `answerBox` and `knowledgeGraph` are optional and may be absent; direct key access
     raises `KeyError`. Confirms returning a clean list of dicts is the right shape.
4. https://www.temso.ai/blog/ai-knowledge-cutoff-dates-every-major-llm-updated-for-2026
   - LLMs have a training cutoff (as of 2026, GPT-5.2 and Claude 4.6 Opus reach about August 2025);
     anything after the cutoff is invisible unless the model searches the web. This grounds Beat 1:
     a frozen model cannot answer a "latest guideline" question, which motivates live web search.
5. https://www.crawleo.dev/blog/serperdevvs-crawleodev-features-pricing-pros-and-cons-2026 and https://serper.dev/
   - serper.dev offers 2,500 free queries with no credit card, then about one dollar per thousand at
     the entry tier, credits valid six months, up to 300 queries per second. Grounds the take-home
     notes on key safety, cost, and capping result counts.
6. https://www.technologyreview.com/2025/07/21/1120522/ai-companies-have-stopped-warning-you-that-their-chatbots-arent-doctors/ and https://www.mayoclinic.org/healthy-lifestyle/consumer-health/in-depth/can-you-trust-ai-for-health-advice/art-80010355
   - Medical chatbots should stay informational and not diagnostic and users should verify against
     trusted sources (Mayo Clinic, AMA). Grounds the domain take-home: web_search returning source
     links lets a clinician trace and verify, which is exactly why each result carries `link`.
7. https://www.glukhov.org/llm-performance/cost-effective-llm-applications/
   - Caching stable web results and truncating snippets before passing to an LLM materially cut API
     and token cost. Grounds the production take-home notes on caching and trimming snippets.

