# Module 1 Video 5: Build a Web Search Function with serper.dev - Cell-by-Cell Plan

sub_folders: [app, notebooks, slides]
slug: web_search_serper

## Context

By the start of this video MedAssist is already a working Gradio chat with memory. The prior video
(v4 simple-memory) produced `medassist_app`: a Gradio chat function that keeps a `messages` list
(the running memory) and a `SYSTEM_PROMPT` string that sets the informational, not diagnostic,
MedAssist persona. The learner can hold a real back and forth, and the bot stays in character. What
it cannot do is reach past the model's training cutoff: ask it for the latest 2026 guideline and it
either hedges or guesses, because the weights are frozen at a point in time.

This video adds the first capability that breaks past that wall: a plain Python `web_search(query)`
function that calls serper.dev and returns the top results as a readable, citation-bearing string.
We write it and call it by hand. It is just a function for now. In Module 2 the agent will read its
docstring and choose to call it on its own, so we keep it a clean, pure function from the start.

The key insight the learner leaves with: an LLM is frozen at its training cutoff, and a web search
function is the tool that lets the chatbot reach current information. Tools start life as ordinary
Python functions you can run by hand, long before any agent calls them.

**Coordination with Video 4**: `before/app/` for this video equals `after/app/` of video 4,
byte-for-byte. It contains `medassist_app` with its `messages` memory list and `SYSTEM_PROMPT`. We
do not change the chat loop here. `app_artifact_in` of this video equals `app_artifact_out` of
video 4 (`medassist_app + memory + system prompt`).

**Coordination with Video 6**: this video hands forward `web_search`, the first of the two
hand-written tool functions. Video 6 (file_search) writes the second one over the local medical
corpus. Module 2 then turns both into agent tools the model invokes itself.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work)
- **LLM**: OpenAI gpt-4o-mini per the manifest (raw OpenAI SDK in Module 1; LiteLLM from Module 2 on)
- **Library choices**: `requests` (preinstalled on Colab, no pip) and `openai` (>=1.40, the 1.x
  client, `from openai import OpenAI`). No torch, transformers, datasets, or faiss this video.
- **Dataset / source choices**: no local dataset this video. The data source is live serper.dev
  Google results (endpoint `https://google.serper.dev/search`). The medical corpus under repo-root
  `assets/` is referenced only from Video 6 on.
- **App artifact**: carried IN = `medassist_app`, `messages` (memory list), `SYSTEM_PROMPT`;
  produced OUT = `medassist_app` (unchanged) plus a new `web_search` function in
  `app/tools/web_search.py`.
- **Diagram index**:
  - Diagram slug: `knowledge_cutoff_gap.mmd`
  - Diagram path: `plans/module1/video_5/diagrams/knowledge_cutoff_gap.mmd`
  - Description: a flowchart of one medical question hitting a decision node ("is the answer after
    the model's training cutoff?"); the no path returns a confident answer from the frozen weights,
    the yes path shows the model-only branch hitting a wall (stale or guessed) while a parallel
    model-plus-web-search branch reaches current information. The two branches sit side by side so
    the gain from search is visible.
  - Diagram slug: `serper_round_trip.mmd`
  - Diagram path: `plans/module1/video_5/diagrams/serper_round_trip.mmd`
  - Description: a sequence diagram of one search round trip. Participants: Notebook, serper.dev,
    Google. Notebook sends POST /search with the X-API-KEY header and a JSON body {"q": query};
    serper.dev queries Google; Google returns ranked pages; serper.dev returns JSON with an
    `organic` array (title, link, snippet) back to the Notebook.
  - Diagram slug: `web_search_function.mmd`
  - Diagram path: `plans/module1/video_5/diagrams/web_search_function.mmd`
  - Description: a flowchart of the `web_search(query)` function: query in -> read SERPER_API_KEY
    from the environment -> requests.post to serper -> raise_for_status -> read organic results,
    guard the empty case -> keep the top N -> format title, link, snippet into one string -> return.
    A side note labels the function "the seed of a future agent tool" because its docstring and
    signature are what the Module 2 agent will read.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist_app`: the Gradio chat app from video 4. It holds the `messages` list (the running
  memory of system, user, assistant turns) and a `SYSTEM_PROMPT` constant that sets the MedAssist
  informational, not diagnostic, persona. The call layer sends `messages` to OpenAI gpt-4o-mini and
  appends each reply.

What `after/app/` must add this video:
- A new module `app/tools/web_search.py` exporting one function:
  `web_search(query: str, num_results: int = 5) -> str`. It reads `SERPER_API_KEY` from
  `os.environ`, POSTs `{"q": query}` to `https://google.serper.dev/search` with the `X-API-KEY`
  header and a request `timeout`, calls `raise_for_status()`, reads `data.get("organic", [])`,
  keeps the top `num_results`, and formats each hit as title, link, snippet into one returned
  string. The docstring describes what it does and its one argument (this is what the future agent
  tool layer reads).
- `medassist_app` itself is unchanged in this video: the new `web_search` function sits beside it,
  importable, and is called by hand in the notebook. It is not yet auto-invoked by the model. The
  app spine that carries in is `medassist_app`; the new piece (`web_search`) is built to be the
  tool the agent will later choose.

app_artifact_in: medassist_app, messages, SYSTEM_PROMPT
app_artifact_out: medassist_app, web_search

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept,
plus a hook, a take-home, and a bridge.

- Slide 1 (hook): "MedAssist remembers. But it is frozen in time." One line: a chatbot with memory
  still cannot tell you what changed after its training cutoff.
- Slide 2 (problem felt): the cutoff wall. Ask MedAssist for the latest 2026 guideline and it hedges
  or guesses. The learner should feel that memory did not fix this.
- Slide 3 (Concept A, the knowledge cutoff): the model is trained once, then frozen; new events are
  outside what it learned. Carries the `knowledge_cutoff_gap` diagram.
- Slide 4 (Concept B, the serper round trip): a web search API sends a query to Google and returns
  ranked results as JSON. Carries the `serper_round_trip` diagram.
- Slide 5 (Concept C, the web_search function): wrap the raw call into one reusable function that
  returns clean, citation-bearing text. Carries the `web_search_function` diagram.
- Slide 6 (take-home): production practices for web search as a capability. Cache repeated queries,
  respect rate limits and credits, return citations, keep the function pure so it can become a tool.
- Slide 7 (bridge): next we give MedAssist a second tool, file search over your own medical files
  (Video 6), then in Module 2 the agent learns to call these tools itself.

## Deliverables

- **Before notebook (unsolved)**: `module_1/video_5/before/notebooks/web_search_serper.ipynb`
- **After notebook (solved)**:    `module_1/video_5/after/notebooks/web_search_serper.ipynb`
- **Before app (full copy)**:     `module_1/video_5/before/app/`  (== video 4 after/app)
- **After app (full copy)**:      `module_1/video_5/after/app/`
- **Before slides (HTML deck)**:  `module_1/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, keys) | 3 min | Code (runnable) |
| Section 1: Concept A - the knowledge cutoff | 8 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept B - the serper round trip | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept C - the web_search function (after/app delta) | 10 min | Problem + Diagram + 2 live-fill cells |
| Section 4: Wrap-up and bridge to file search | 3 min | Markdown + run by hand |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `web_search_serper`. The before copy ships every teaching code cell as a bare
`# None`; the after copy fills each one with the runnable reference shown below under "after fill".
Setup cells (installs, imports, keys) are fully runnable in BOTH copies.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🔎 MedAssist Video 5: Giving the Chatbot a Web Search Function

MedAssist already remembers the conversation and stays in character. But it is frozen at its
training cutoff: ask it for the latest 2026 guideline and it can only guess. In this notebook we
build the first tool that fixes that, a plain Python `web_search(query)` function that calls
serper.dev and returns real, current results we can cite.

**Learning objectives**
- See why a frozen model cannot answer "what is the latest" questions (the knowledge cutoff).
- Call the serper.dev search API from Python and read its JSON `organic` results.
- Wrap the raw call into one reusable, pure `web_search(query)` function, the seed of a tool the
  agent will later call on its own.

MedAssist answers are informational, not diagnostic. Web results are there to ground and cite, not
to give medical advice.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We only need two libraries this video. `requests` is already on Colab, so we install just the
OpenAI SDK, then load our two API keys with getpass so nothing secret is ever typed into a cell.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# requests is preinstalled on Colab; we only need the OpenAI SDK this video.
!pip install -q "openai>=1.40"
```

## Cell 3 - Code: Imports + keys + OpenAI client (runnable in before and after)

```python
import os
import json
import getpass
import requests
from openai import OpenAI

# Load both keys with getpass so they never appear in the notebook.
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")
os.environ["SERPER_API_KEY"] = getpass.getpass("Serper API Key (free at serper.dev): ")

client = OpenAI()
MODEL = "gpt-4o-mini"
print("Setup complete. OpenAI client and keys ready.")
```

## Cell 4 - Markdown: Concept A Beat 1 - Problem (the knowledge cutoff)

```markdown
## Section 1: The model is frozen in time

MedAssist has memory now, but memory only replays this conversation. It does not add new facts the
model never learned. Every model is trained once, up to a cutoff date, and then frozen. Ask it for
something that happened or changed after that date and it cannot know, so it hedges or, worse,
guesses with confidence.

Let us feel that gap. We will ask the model a "what is the latest" medical question and watch it
either refuse to commit or invent a plausible but unverifiable answer.

<!-- on camera: stress that this is not a bug; the weights are simply frozen. Memory did not fix it. -->
```

## Cell 5 - Code: Concept A Beat 1 - runnable naive example (NOT # None, it runs)

```python
# A "latest guideline" question the model cannot reliably answer from frozen weights.
stale_question = "What is the very latest 2026 hypertension treatment guideline update?"
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": stale_question}],
)
print(resp.choices[0].message.content)
# Watch it hedge, disclaim its cutoff, or guess. That is the gap web search will close.
```

## Cell 6 - Markdown: Concept A Beat 2 - Diagram (knowledge cutoff)

```markdown
<!-- DIAGRAM: knowledge_cutoff_gap -->

The diagram below shows one question reaching a decision: is the answer after the model's training
cutoff? If not, the frozen weights answer fine. If it is, the model-only path hits a wall (stale or
guessed), while a model-plus-web-search path reaches current information instead.

[View diagram](diagrams/knowledge_cutoff_gap.mmd)

- Diagram slug: `knowledge_cutoff_gap.mmd`
- Diagram path: `plans/module1/video_5/diagrams/knowledge_cutoff_gap.mmd`
- Description: flowchart. Start node "User asks a question" -> decision diamond "Answer dated after
  training cutoff?". The "No" edge -> "Frozen weights answer correctly". The "Yes" edge splits into
  two parallel branches: branch one "Model only -> hits the wall: stale or guessed"; branch two
  "Model + web_search -> fetches current results -> answers with a citation". The two Yes-branches
  sit side by side so the value of search is obvious at a glance.
```

## Cell 7 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: see the cutoff admission directly

Before we add anything, let us make the gap explicit in isolation. We ask the model, in plain terms,
what it knows about its own cutoff and whether it can see anything more recent. No app, no tools,
just the bare model telling us where its knowledge ends.

<!-- on camera: this is the smallest possible illustration of the frozen-weights idea. -->
```

## Cell 8 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 8):
```python
# Ask the bare model where its knowledge ends. Isolated: no memory, no tools.
probe = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user",
               "content": "What is your training cutoff, and can you access anything newer than it?"}],
)
print(probe.choices[0].message.content)
# The model admits it cannot see past its cutoff. That admission is the whole motivation for search.
```

## Cell 9 - Markdown: Concept A Beat 4 - app-build lead-in

```markdown
### Where this lands in MedAssist

We are not changing the chat loop yet. But it helps to name, in the app's own terms, exactly where a
fresh fact would have helped. We hold a sample medical question and note that `medassist_app`, with
its `messages` memory and `SYSTEM_PROMPT`, would still miss it, because nothing in that loop reaches
the web. That missing reach is what `web_search` will provide.

<!-- on camera: point back at medassist_app from video 4; the gap is in its call layer, not its memory. -->
```

## Cell 10 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 10):
```python
# Name the gap in the app's terms. medassist_app + messages + SYSTEM_PROMPT (from video 4) cannot
# reach the web, so a "latest" question slips through. web_search (built below) is the fix.
recent_medical_question = "What did the latest 2026 guideline change about first-line blood pressure therapy?"
print("medassist_app would route this through its frozen model and miss the update:")
print(" ", recent_medical_question)
print("Next we build web_search so this kind of question can be grounded in current results.")
```

## Cell 11 - Markdown: Concept B Beat 1 - Problem (we need real search results)

```markdown
## Section 2: Asking Google through serper.dev

To reach past the cutoff we need live search results. We will not scrape Google ourselves; we use
serper.dev, a fast, cheap search API that takes a query and hands back Google's results as clean
JSON. The free tier is generous (2,500 queries, no credit card), which is plenty for this course.

The shape is simple: POST our query to one endpoint with our API key in a header, and read the
`organic` results array out of the JSON response.

<!-- on camera: serper.dev is just an HTTP endpoint. No SDK, no magic, just requests and JSON. -->
```

## Cell 12 - Markdown: Concept B Beat 2 - Diagram (serper round trip)

```markdown
<!-- DIAGRAM: serper_round_trip -->

The diagram traces one search from our notebook out to Google and back: we POST a query, serper.dev
runs it on Google, and the ranked results come home as a JSON `organic` array.

[View diagram](diagrams/serper_round_trip.mmd)

- Diagram slug: `serper_round_trip.mmd`
- Diagram path: `plans/module1/video_5/diagrams/serper_round_trip.mmd`
- Description: sequence diagram. Participants: Notebook, Serper (google.serper.dev/search), Google.
  Notebook ->> Serper: POST /search, header X-API-KEY, body {"q": query}. Serper ->> Google: run the
  query. Google -->> Serper: ranked result pages. Serper -->> Notebook: JSON with an organic[] array
  (each item has title, link, snippet, position). A trailing note: an empty organic[] is a valid
  "no results" response, not an error.
```

## Cell 13 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: one raw call to serper.dev

Let us make one bare call and print the raw JSON, so we can see exactly what comes back before we
tidy it. This is the smallest possible serper.dev request: endpoint, header, query, response.

<!-- on camera: print the raw JSON first so the organic array and its fields are visible. -->
```

## Cell 14 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 14):
```python
# One raw serper.dev call. Standalone: no app, just requests + JSON.
raw = requests.post(
    "https://google.serper.dev/search",
    headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
    data=json.dumps({"q": "latest hypertension guideline 2026"}),
    timeout=10,
)
raw.raise_for_status()
data = raw.json()
print(json.dumps(data.get("organic", [])[:2], indent=2))  # peek at the first two organic hits
```

## Cell 15 - Markdown: Concept B Beat 4 - app-build lead-in

```markdown
### A first real call from the app's point of view

Now the same call, but framed the way the app will use it: take the recent medical question we held
earlier and send it to serper.dev, then pull out just the titles and links. This is still by hand,
but it is the exact data MedAssist will lean on once `web_search` wraps it.

<!-- on camera: reuse recent_medical_question from Concept A so the throughline is obvious. -->
```

## Cell 16 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 16):
```python
# Search the app's real question and show titles + links (the citations MedAssist will use).
res = requests.post(
    "https://google.serper.dev/search",
    headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
    data=json.dumps({"q": recent_medical_question}),
    timeout=10,
)
res.raise_for_status()
for hit in res.json().get("organic", [])[:5]:
    print(hit["title"])
    print(" ", hit["link"])
```

## Cell 17 - Markdown: Concept B take-home note (gotchas)

```markdown
A few things that bite people calling serper.dev: a 401 or 403 usually means the `X-API-KEY` header
is missing, wrong, or your plan ran out of credits; an empty `organic` array on a normal 200 means
"no results", not an error, so always read it with `.get("organic", [])`; and every call spends a
credit, so do not loop on it carelessly.
```

## Cell 18 - Markdown: Concept C Beat 1 - Problem (raw JSON is messy to reuse)

```markdown
## Section 3: Wrapping it into web_search

The raw call works, but copy and pasting that block every time we want results is exactly the kind
of thing that becomes a bug. We want one reusable function: give it a query, get back a clean string
of the top results with their links, ready to drop into an answer. One name, one job, used anywhere.

And because in Module 2 the agent will choose to call this function on its own, we keep it pure: its
output depends only on its input, it reads the key from the environment, and it never prints secrets.

<!-- on camera: this is the moment the capability becomes reusable. One function, called by hand now,
called by the agent later. -->
```

## Cell 19 - Markdown: Concept C Beat 2 - Diagram (web_search function)

```markdown
<!-- DIAGRAM: web_search_function -->

The diagram shows the inside of `web_search(query)`: from the query in, to the formatted string out,
with the empty-results guard and the top-N trim along the way.

[View diagram](diagrams/web_search_function.mmd)

- Diagram slug: `web_search_function.mmd`
- Diagram path: `plans/module1/video_5/diagrams/web_search_function.mmd`
- Description: flowchart. "query in" -> "read SERPER_API_KEY from os.environ" -> "requests.post to
  google.serper.dev/search with timeout" -> "raise_for_status" -> "read data.get('organic', [])" ->
  decision diamond "any results?": the "No" edge -> "return a 'no results found' string"; the "Yes"
  edge -> "keep top num_results" -> "format each as title, link, snippet" -> "return one string". A
  side note box labels the whole function "the seed of a future agent tool: its docstring and
  signature are what the Module 2 agent reads to decide to call it".
```

## Cell 20 - Markdown: Concept C Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: format a couple of fake results

Before writing the whole function, let us practice just the formatting piece in isolation: given a
tiny hardcoded list of result dicts, turn them into the clean title, link, snippet string. No HTTP,
no app, just the shaping step.

<!-- on camera: isolate the formatting so the full function later is just plumbing plus this. -->
```

## Cell 21 - Code: Concept C Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 21):
```python
# Practice only the formatting step on a tiny fake result list. Standalone, no network.
fake_hits = [
    {"title": "2026 Hypertension Guideline", "link": "https://example.org/htn", "snippet": "First-line therapy update."},
    {"title": "Blood Pressure Targets", "link": "https://example.org/bp", "snippet": "Revised target ranges."},
]
formatted = "\n".join(f"{h['title']}\n{h['link']}\n{h['snippet']}" for h in fake_hits)
print(formatted)
```

## Cell 22 - Markdown: Concept C Beat 4 - app-build lead-in (the after/app delta)

```markdown
### Build web_search and add it to MedAssist

Now we write the real function and place it beside `medassist_app`. This is the change that lands in
`after/app/` as `app/tools/web_search.py`. We give `web_search(query, num_results=5)` a clear
docstring (the agent will read it later), call serper.dev with a timeout, guard the empty case, trim
to the top results, and return one formatted string. Then we call it by hand on our medical question.

<!-- on camera: stress that medassist_app is unchanged; web_search sits next to it, called by hand. -->
```

## Cell 23 - Code: Concept C Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 23; this IS the after/app web_search.py body):
```python
def web_search(query: str, num_results: int = 5) -> str:
    """Search the web with serper.dev and return the top results as text.

    Args:
        query: The search query, for example "latest 2026 hypertension guideline".
        num_results: How many top results to include (default 5).

    Returns:
        A string with each result's title, link, and snippet, or a "no results" note.
    """
    response = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
        data=json.dumps({"q": query}),
        timeout=10,
    )
    response.raise_for_status()
    hits = response.json().get("organic", [])[:num_results]
    if not hits:
        return f"No web results found for: {query}"
    return "\n\n".join(
        f"{h.get('title', '')}\n{h.get('link', '')}\n{h.get('snippet', '')}" for h in hits
    )

# Call it by hand on the app's real question. medassist_app stays unchanged; this sits beside it.
print(web_search(recent_medical_question))
```

## Cell 24 - Markdown: Wrap-up and bridge (Section 4)

```markdown
## Wrap-up: MedAssist has its first tool

We gave MedAssist `web_search`, a clean, pure function that reaches past the model's frozen cutoff
and returns current results with their source links to cite. We call it by hand today. It lives in
`app/tools/web_search.py`, right next to `medassist_app`.

Production take-homes for web search as a capability:
- Cache repeated identical queries (for example with `functools.lru_cache`) to save credits and time.
- Respect rate limits and your credit budget; do not call search in a tight loop.
- Return the source link with every result so answers can cite where a fact came from. Medical
  chatbots are known to fabricate references, so real, citable links are a genuine safeguard. Web
  results stay informational, not diagnostic.
- Keep the function pure (output depends only on input) so it is easy to test, easy to cache, and
  ready to become an agent tool.

Next video: we build a second tool, file search over your own medical files (Video 6). Then in
Module 2 the agent learns to call both tools on its own.
```

# VERIFICATION CHECKLIST

- [x] Video title and learning objectives clear (Cell 0)
- [x] App Delta states before/app contents and the after/app additions, by exact artifact name
      (medassist_app, messages, SYSTEM_PROMPT in; web_search out in app/tools/web_search.py)
- [x] Colab setup: install (Cell 2) + imports + client + getpass (Cell 3), all runnable
- [x] Every concept has all 4 beats (A: Cells 4-10, B: Cells 11-16, C: Cells 18-23)
- [x] Every concept has a diagram placeholder (knowledge_cutoff_gap, serper_round_trip,
      web_search_function), each indexed in Context with slug, path, and description
- [x] Every teaching code cell is a bare `# None` in the before copy (Cells 8, 10, 14, 16, 21, 23);
      after-fill references provided for the solved copy
- [x] Beat 3 is an isolated demo (Cells 8, 14, 21); Beat 4 advances MedAssist (Cells 10, 16, 23)
- [x] Beat 4 references the prior app artifact by exact name (medassist_app, messages, SYSTEM_PROMPT,
      recent_medical_question)
- [x] app_artifact_in / app_artifact_out stated (App Delta section)
- [x] Slides outline present (7 slides, before/slides only)
- [x] No dataset this video; serper.dev endpoint verified (no local corpus until Video 6)
- [x] Library versions pinned to web-verified current stable (openai>=1.40, requests preinstalled)
- [x] Recording timing reasonable for one video (~33 min)
- [x] Bridges to next video in wrap-up (Video 6 file_search; Module 2 agent tools)
- [x] before/app of video 5 equals after/app of video 4, byte-for-byte (recorded in Context and App Delta)

# RESEARCH VALIDATED (June 2026)

1. https://rramos.github.io/2024/06/13/serper/ - serper.dev request shape: POST
   https://google.serper.dev/search, header X-API-KEY plus Content-Type application/json, JSON body
   {"q": query}; read results from the organic array.
2. https://serper.dev/ - serper.dev is a fast, low-cost Google search API aimed at LLM and agent use
   cases, returning a simple JSON schema.
3. https://www.buildmvpfast.com/alternatives/serper - serper.dev free tier is 2,500 queries with no
   credit card required; credits are valid 6 months. Ample for a course demo.
4. https://pypi.org/project/openai/ - the openai Python package is on the 1.x client series; import
   is `from openai import OpenAI` and the client is `OpenAI()`; requires Python 3.9+.
5. https://research.google.com/colaboratory/runtime-version-faq.html - Colab ships many libraries
   preinstalled and updates them frequently; requests is part of the standard environment, so only
   the OpenAI SDK needs installing this video.
6. https://www.analyticsvidhya.com/blog/2024/12/api-keys-in-google-colab/ - the canonical Colab key
   pattern is `os.environ["KEY"] = getpass.getpass(...)` so secrets never appear in a cell.
7. https://www.browserstack.com/guide/requests-raise-for-status-python - call
   response.raise_for_status() inside a try/except and set a request timeout; the recommended way to
   handle 4xx/5xx and slow responses.
8. https://developers.openai.com/api/docs/guides/function-calling - a plain typed Python function
   with a clear docstring is the canonical tool definition; the model reads the docstring and
   signature to decide when to call it, which is why we keep web_search clean and documented now.
9. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11325115/ - medical AI chatbots frequently fabricate
   references, so returning real, citable source links is a genuine grounding safeguard.
10. https://realpython.com/lru-cache-python/ - functools.lru_cache memoizes identical calls, which
    for a search function cuts repeated credits and latency; pairs with keeping the function pure.

Plan written to `plans/module1/video_5.md`. INDEX.md updated: status -> planned.

Next step: run `/build-video 5` to generate the before/after app, concept notebook, and slides from this plan, 5 cells at a time with approval between batches.

