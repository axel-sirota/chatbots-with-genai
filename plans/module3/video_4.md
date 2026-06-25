# Module 3 Video 4: Integrate Retrieval into the Agent as a Retrieve Tool - Build Plan

sub_folders: [app, notebooks, slides]
slug: retrieve-tool

## Context

MedAssist can now SEARCH meaning, but it cannot yet USE it. Video 3 added
`medassist/rag/faiss_store.py`, which exposes `build_index(corpus_dir) -> Index` and
`search(index, query, k=5) -> list[dict]` (each result a `{source, text, score}` dict) plus the
`Index` dataclass (`faiss_index`, `passages`, `sources`), `CHUNK_CHARS`, and `DEFAULT_CORPUS_DIR`. The
learner can call `search` in a notebook and watch the cosine-nearest passages come back in
milliseconds. But the agent still does not touch any of it. Its toolset (from Module 2) still carries
the OLD `file_search` tool, the keyword-style lookup that matched words and missed meaning. So when a
user asks MedAssist a clinical question, the agent either answers from the model's own (ungrounded)
memory or reaches for the keyword tool that misses the right passage. The retrieval brain is built and
sitting on the shelf.

This video puts the brain to work. We add one thin wrapper, `medassist/rag/retrieve.py`, exposing
`retrieve(query, k=5) -> list[dict]` over the local FAISS index, with the index built once and cached
(`get_index` / `set_index`) so repeated retrievals in a conversation are fast. Then in
`agent/graph.py` we wrap `retrieve` as an agent tool function whose docstring tells the model what it
is for, and we SWAP it into `DEFAULT_TOOLS` in place of the keyword `file_search`. The keyword tool
stays importable (prior modules' code still runs) but is no longer offered to the agent. Now the agent,
following the ReAct reason-act-observe loop it learned in Module 2, decides on its own to call
`retrieve`, gets back the nearest passages each tagged with its source textbook, and answers FROM
those passages, citing them. The naive file search from earlier has become real, grounded local RAG.

The key insight the learner leaves with: a tool is just a plain Python function the agent is told it
may call, and its DOCSTRING is the only thing the model reads to decide when to call it. Wrapping
`search` in a well-described `retrieve` tool and swapping it into the toolset is the entire move that
turns "search exists" into "the agent retrieves and cites." Grounding (answer from retrieved passages)
plus citation (each passage carries its source) is what stops the bot from making things up.

**Coordination with Video 3**: Video 3 hands forward `medassist/rag/faiss_store.py` with
`build_index(corpus_dir) -> Index`, `search(index, query, k=5) -> list[dict]`, the `Index` dataclass,
`CHUNK_CHARS`, and `DEFAULT_CORPUS_DIR`. So `before/app` of this video equals Video 3 `after/app`
byte-for-byte. `app_artifact_in` of this video equals `app_artifact_out` of Video 3:
`faiss_store.build_index`, `faiss_store.search`, `faiss_store.Index`, plus the inherited Module 2
agent (`agent/graph.py` `build_agent` + `DEFAULT_TOOLS`, `tools/file_search.py` `file_search`,
`tools/schemas.py` `tool_spec`, `guardrails/policy.py`, `app.py` `respond`, `config`, the LiteLLM
client, mem0 memory). Beat 4 calls `faiss_store.build_index` and `faiss_store.search` by exact name.

**Coordination with Video 5**: This video hands forward `medassist/rag/retrieve.py` with
`retrieve(query, k=5)`, `get_index()`, `set_index(index)`, the cached `_index`, AND an `agent/graph.py`
where `DEFAULT_TOOLS` now contains the semantic `retrieve` tool instead of the keyword `file_search`.
Video 5 (remote-pinecone-haystack) adds `rag/remote.py` and turns `rag/retrieve.py` into a
config-routed `public_retrieve` (local FAISS vs remote Pinecone) without changing the agent's tool
wiring. In THIS video `retrieve` reads the local FAISS index ONLY; the remote routing arrives next
video. Likewise the second tool `retrieve_local` over user uploads is Video 6, not here.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (from Module 2 on). The agent's model is selected by an
  init-chat-model string from config; `_model_string()` returns `"openai:gpt-4o-mini"` (or a
  provider-prefixed form) and `create_react_agent` builds the graph from it. The notebook's Beat 3
  isolated demo can run without a key (it just shows tool registration and the docstring); the Beat 4
  end-to-end agent turn needs the OpenAI key via getpass.
- **Library choices**: `langgraph` / `langgraph-prebuilt` (1.x, June 2026; `create_react_agent` from
  `langgraph.prebuilt`), `langchain` + `litellm` (the model string path), `faiss-cpu` (1.14.3) and
  `sentence-transformers` (inherited via `faiss_store`/`embed`). No pinecone/haystack this video
  (Video 5). No DeepEval this video (Videos 8/9).
- **Dataset / source choices**: the MedQA 18-textbook corpus, read from the course repo
  `assets/medical_textbooks/` (gitignored, never copied into reference_app/). Learners load the HF
  mirror `MedRAG/textbooks` (125,847 chunks, each at most 1000 chars; cite Xiong et al. 2024,
  arXiv:2402.13178). A tiny fixture corpus is used for the demo and tests.
- **App artifact**: carried IN = `medassist.rag.faiss_store.build_index`,
  `medassist.rag.faiss_store.search`, `medassist.rag.faiss_store.Index`, plus the Module 2
  `agent.graph.DEFAULT_TOOLS` and `agent.graph.build_agent` and `tools.file_search.file_search` (by
  exact name). Produced OUT = `medassist.rag.retrieve.retrieve`, `medassist.rag.retrieve.get_index`,
  `medassist.rag.retrieve.set_index`, and the rewired `agent.graph.retrieve` tool + the updated
  `agent.graph.DEFAULT_TOOLS` (keyword `file_search` superseded).
- **Diagram index**:
  - Diagram slug: `keyword-vs-retrieve-tool.mmd`
  - Diagram path: `plans/module3/video_4/diagrams/keyword-vs-retrieve-tool.mmd`
  - Description: a SIDE-BY-SIDE contrast of the agent's toolset BEFORE and AFTER this video. TOP row
    (before): the agent box, an arrow to a tool labeled `file_search` (keyword), an arrow to a corpus,
    and a returned passage that MISSES the right meaning (e.g. user asks "fast heartbeat" but the
    keyword tool fails to find the "tachycardia" passage); the agent answers ungrounded or wrong.
    BOTTOM row (after): the same agent box, an arrow to a tool labeled `retrieve` (semantic, FAISS),
    an arrow to the SAME corpus, and a returned passage that matches by MEANING (the tachycardia
    passage comes back with its source tag). Annotate the single change: `DEFAULT_TOOLS`:
    `file_search` is removed and `retrieve` is added; everything else (web_search, utilities, memory,
    guardrails, the Gradio UI) is unchanged. Caption: one tool swap turns keyword lookup into grounded
    semantic retrieval.
  - Diagram slug: `agent-retrieve-cite-loop.mmd`
  - Diagram path: `plans/module3/video_4/diagrams/agent-retrieve-cite-loop.mmd`
  - Description: the ReAct reason-act-observe loop for ONE grounded, cited answer. START: user question
    ("what is a normal resting heart rate?") -> the agent (LLM) REASONS "I should look this up" and
    decides to call the `retrieve` tool (note: it decides this by READING the tool's docstring) ->
    ACTION: `retrieve(query, k=5)` -> the tool calls `faiss_store.search` over the cached local index
    -> OBSERVATION: a ranked list of `{source, text, score}` passages, formatted as cited lines
    `[Cardiology] Normal resting heart rate is 60 to 100 bpm` -> the passages are fed back into the
    agent's context -> the agent GENERATES a final answer grounded in those passages and cites the
    source `[Cardiology]`. Add a side box: "grounding = answer ONLY from retrieved passages; citation =
    each passage carries its source tag, so the claim is traceable." Caption: the agent grounds its
    answer in retrieved passages and cites where each fact came from.

## App Delta

What `before/app/` already contains (== Video 3 `after/app/`, byte-for-byte):
- `medassist/rag/faiss_store.py` -> `build_index(corpus_dir=DEFAULT_CORPUS_DIR) -> Index`,
  `search(index, query, k=5) -> list[dict]` (returns `{source, text, score}` dicts), the `Index`
  dataclass (`faiss_index`, `passages`, `sources`), `CHUNK_CHARS = 800`, `DEFAULT_CORPUS_DIR`, plus
  `medassist/rag/embeddings.py` `embed`/`cosine_sim`/`EMBED_MODEL_ID` from Video 2.
- The inherited Module 2 agent: `medassist/agent/graph.py` -> `build_agent()`, `_model_string()`,
  `web_search`/`file_search` tool functions, and `DEFAULT_TOOLS = [web_search, file_search,
  calculator, now, bmi]` (the KEYWORD `file_search` is still in the toolset here);
  `medassist/tools/file_search.py` -> `file_search()` (keyword tool), `medassist/tools/schemas.py` ->
  `tool_spec()`, `medassist/guardrails/policy.py`, `medassist/app.py` -> `respond()` (the live Gradio
  UI), `medassist/config.py`, the LiteLLM client, and mem0 memory.

What `after/app/` must add this video:
- NEW module `medassist/rag/retrieve.py` exposing:
  - `_index: faiss_store.Index | None = None` (module-level cache, `None` until built).
  - `get_index() -> faiss_store.Index`: build the local FAISS index once (`faiss_store.build_index()`
    over the default corpus) and reuse it on every later call; return the cached `_index`.
  - `set_index(index) -> None`: override the cached index (used by tests and by tuning to swap in a
    fixture corpus or a chosen config); pass `None` to reset.
  - `retrieve(query, k=5) -> list[dict]`: return up to k passages most relevant to query from the
    local FAISS index as `{source, text, score}` dicts; calls `faiss_store.search(get_index(), query,
    k=k)` by exact name. (Video 5 later wraps this in a config-routed `public_retrieve`; in THIS video
    `retrieve` is local-only.)
- CHANGE `medassist/agent/graph.py`:
  - import the new module: `from medassist.rag import retrieve as retrieve_mod`.
  - add a small helper `_format_passages(results, empty_msg) -> str` that joins each passage as a
    cited line `f"[{r['source']}] {r['text'][:300]}"`, or returns `empty_msg` when there are no
    results.
  - add an agent tool function `retrieve(query: str) -> str` whose DOCSTRING describes it as looking
    up relevant passages in MedAssist's medical-textbook library WITH sources (the docstring is what
    the model reads to decide to call it); it returns `_format_passages(retrieve_mod.retrieve(query),
    "No relevant passages found in the medical library.")`.
  - SWAP the toolset: `DEFAULT_TOOLS` now lists `retrieve` in place of the keyword `file_search`
    (`DEFAULT_TOOLS = [web_search, retrieve, calculator, now, bmi]`). The keyword `file_search`
    function stays defined and importable but is removed from `DEFAULT_TOOLS`, so the agent no longer
    offers it.
- No change to `tools/file_search.py` (kept importable), `tools/schemas.py`, guardrails, `app.py`
  `respond` (the live Gradio UI keeps running unchanged), `config`, the LiteLLM client, or mem0. The
  swap is entirely inside `DEFAULT_TOOLS`; the agent answers from semantic retrieval the moment the
  tool list changes.

Beat 4 builds on the prior artifacts by exact name: the new `retrieve.retrieve` calls
`faiss_store.search` and `faiss_store.build_index` (Video 3); the new `graph.retrieve` tool replaces
the keyword `file_search` inside the Module 2 `DEFAULT_TOOLS` consumed by `build_agent`.

app_artifact_in: `medassist.rag.faiss_store.build_index`, `medassist.rag.faiss_store.search`,
`medassist.rag.faiss_store.Index`, `medassist.agent.graph.DEFAULT_TOOLS`,
`medassist.agent.graph.build_agent`, `medassist.tools.file_search.file_search`
app_artifact_out: `medassist.rag.retrieve.retrieve`, `medassist.rag.retrieve.get_index`,
`medassist.rag.retrieve.set_index`, `medassist.agent.graph.retrieve` (the tool),
`medassist.agent.graph.DEFAULT_TOOLS` (keyword `file_search` superseded by semantic `retrieve`)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(wrap retrieval as a tool and swap it into the agent for grounded, cited answers):
- Slide 1: Title hook - "Integrate Retrieval into the Agent as a Retrieve Tool." Subtitle: search
  exists; now the agent uses it.
- Slide 2: The problem felt - we built `search` last video, but the agent never calls it. Its toolset
  still carries the OLD keyword `file_search` that matches words and misses meaning. Ask "fast
  heartbeat," the keyword tool misses the "tachycardia" passage, the bot answers ungrounded. Present
  the top row of `keyword-vs-retrieve-tool.mmd`.
- Slide 3: The concept - a tool is just a plain Python function the agent may call, and its DOCSTRING
  is the only thing the model reads to decide WHEN to call it. We wrap `faiss_store.search` in a
  `retrieve` tool with a clear docstring and SWAP it into `DEFAULT_TOOLS` in place of `file_search`.
  Present the full `keyword-vs-retrieve-tool.mmd` (the one-tool-swap diagram).
- Slide 4: The mechanic - the agent's ReAct loop now reasons "I should look this up," calls
  `retrieve`, observes the passages (each tagged with its source), and answers FROM them. Grounding =
  answer only from retrieved passages; citation = each passage carries its source. Present
  `agent-retrieve-cite-loop.mmd`.
- Slide 5: The payoff and the bridge - one tool swap turns the keyword bot into grounded local RAG: a
  cited answer the user can trust. We add `rag/retrieve.py` and rewire `DEFAULT_TOOLS`. Gradio is
  unchanged but the answers now carry sources. Next video moves the public corpus to a managed remote
  store (Pinecone + Haystack) while keeping PII local.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_4/before/notebooks/retrieve_tool.ipynb`
- **After notebook (solved)**:    `module_3/video_4/after/notebooks/retrieve_tool.ipynb`
- **Before app (full copy)**:     `module_3/video_4/before/app/`  (== Video 3 after/app, byte-for-byte)
- **After app (full copy)**:      `module_3/video_4/after/app/`   (adds rag/retrieve.py; rewires DEFAULT_TOOLS)
- **Before slides (HTML deck)**:  `module_3/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - the agent never calls the search we built; keyword tool misses meaning | 6 min | Problem markdown + naive keyword-tool demo (runnable) |
| Section 2: The diagrams (tool swap + retrieve-and-cite loop) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - a tool is a function with a docstring; register and call it | 8 min | Beat 3, live-fill # None |
| Section 4: App build - rag/retrieve.py + swap retrieve into DEFAULT_TOOLS | 10 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 5 | 3 min | Markdown |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (wrap retrieval as a tool and swap it into the agent for grounded, cited
answers), taught with the full 4-beat arc. Setup cells are fully runnable in both before and after.
Teaching code cells are a bare `# None` in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Integrate Retrieval into the Agent as a Retrieve Tool 🧰

Last video we built `search`: a FAISS index that returns the most relevant passages for a question in
milliseconds. But the agent never calls it. Its toolset still carries the OLD keyword `file_search`
from Module 2, which matches words and misses meaning. The retrieval brain is built and sitting on the
shelf.

In this video you will:
- Feel the gap: the agent has search available but still uses the keyword tool that misses the right
  passage.
- Learn that a tool is just a plain Python function the agent may call, and its DOCSTRING is what the
  model reads to decide WHEN to call it.
- Wrap `faiss_store.search` in a `retrieve` tool and SWAP it into the agent's toolset in place of the
  keyword `file_search`.
- Watch the agent reason "I should look this up," call `retrieve`, and answer FROM the retrieved
  passages, citing their source.

The big idea: wrapping search as a well-described tool and swapping it into the toolset is the entire
move that turns "search exists" into "the agent retrieves and cites." Grounding plus citation is what
stops the bot from making things up.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the agent stack (`langgraph`, `langchain`, `litellm`) plus the retrieval stack (`faiss-cpu`,
`sentence-transformers`) the index needs. We load the OpenAI key with `getpass` because the full
end-to-end agent turn in Beat 4 makes a real model call; the tool-registration demo in Beat 3 does
not. These setup cells are fully runnable; you fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q langgraph langgraph-prebuilt langchain litellm faiss-cpu==1.14.3 sentence-transformers
```

## Cell 3 - Code: Imports + OpenAI key (getpass) + the LangGraph agent builder (runnable setup)

```python
import os, getpass
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langgraph.prebuilt import create_react_agent

# The full agent turn in Beat 4 makes a real model call, so load the key now.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

# MedAssist selects its model by an init-chat-model string (LiteLLM/LangChain). gpt-4o-mini per the
# course manifest; create_react_agent builds the ReAct graph from this string.
MODEL = "openai:gpt-4o-mini"
print("agent stack ready, model:", MODEL)
```

## Cell 4 - Code: A tiny corpus + the search() from video 3 (runnable setup)

```python
# A handful of medical passages standing in for assets/medical_textbooks/, each tagged with its source.
# Crucially the heart-rate passage uses the word "tachycardia", so a keyword search for "fast heartbeat"
# will MISS it while semantic search will FIND it.
CORPUS = [
    ("Cardiology",  "Tachycardia is a resting heart rate above 100 beats per minute in adults."),
    ("Cardiology",  "A normal resting heart rate for adults ranges from 60 to 100 beats per minute."),
    ("Endocrine",   "Type 2 diabetes is characterized by insulin resistance and high blood glucose."),
    ("Respiratory", "Asthma causes reversible airway narrowing, wheezing, and shortness of breath."),
]
SOURCES  = [s for s, _ in CORPUS]
PASSAGES = [t for _, t in CORPUS]

# The shared 384-dim embedding model and the video-3 search() over a FAISS IndexFlatIP.
_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def embed(texts, normalize=True):
    return _model.encode(texts, convert_to_numpy=True, normalize_embeddings=normalize).astype("float32")

_vecs = embed(PASSAGES, normalize=True)
_index = faiss.IndexFlatIP(_vecs.shape[1]); _index.add(_vecs)

def search(query, k=5):
    """The video-3 faiss_store.search: cosine-nearest passages as {source, text, score}."""
    q = embed([query], normalize=True); k = min(k, len(PASSAGES))
    scores, ids = _index.search(q, k)
    return [{"source": SOURCES[i], "text": PASSAGES[i], "score": float(s)}
            for s, i in zip(scores[0], ids[0]) if i >= 0]

print("search ready over", len(PASSAGES), "passages")
```

## Cell 5 - Markdown: Beat 1 - the problem (the agent never calls the search we built)

```markdown
## Section 1: The problem - search exists, but the agent uses the wrong tool

We built `search` last video and it works: it finds passages by MEANING. But the agent does not call
it. The agent's toolset still carries the Module 2 keyword `file_search`, which only matches words. Ask
about a "fast heartbeat" and the keyword tool looks for those literal words, missing the passage that
says "tachycardia." The agent then answers from its own memory, ungrounded, with no source to cite.

<!-- on camera: stress the gap is NOT that search is broken - it is that the agent was never given it.
The fix is plumbing: register search as a tool and swap it into the toolset. Show the keyword miss live. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the keyword miss)

```python
# The OLD keyword-style file_search: match on literal word overlap (no embeddings).
def keyword_file_search(query, k=5):
    qwords = set(query.lower().split())
    scored = [(len(qwords & set(t.lower().split())), s, t) for s, t in zip(SOURCES, PASSAGES)]
    scored.sort(reverse=True)
    return [{"source": s, "text": t, "score": n} for n, s, t in scored[:k] if n > 0]

print("keyword file_search('fast heartbeat'):")
print(keyword_file_search("fast heartbeat") or "  (no word overlap -> MISSES the tachycardia passage)")

print("\nsemantic search('fast heartbeat'):")
for r in search("fast heartbeat", k=1):
    print(" ", round(r["score"], 3), r["source"], "-", r["text"][:60])
# Keyword misses by wording; semantic finds the tachycardia passage by meaning. The agent needs THIS one.
```

## Cell 7 - Markdown: Beat 2 - the tool-swap diagram

```markdown
## Section 2: Wrap search as a tool, swap it in (diagram first)

Before any code: the change this video makes is a single tool swap. The agent keeps everything else
(web search, the utilities, memory, guardrails, the Gradio UI). We only remove the keyword `file_search`
from its toolset and add a semantic `retrieve` tool over the FAISS index.

<!-- DIAGRAM: keyword-vs-retrieve-tool -->

The diagram contrasts before (agent -> keyword file_search -> misses meaning) and after (agent ->
semantic retrieve -> finds the right passage with its source). One line of DEFAULT_TOOLS changes.
```

## Cell 8 - Markdown: Beat 2 - the retrieve-and-cite loop diagram

```markdown
The second diagram shows what happens at runtime once the tool is swapped in: the agent's ReAct loop
decides to call `retrieve`, observes the passages, and answers grounded in them with a citation.

<!-- DIAGRAM: agent-retrieve-cite-loop -->

The diagram shows: user question -> agent reasons "look this up" (it reads the tool docstring to decide)
-> retrieve(query) -> faiss search -> passages as [source] text lines -> agent answers FROM them and
cites the source. Grounding = answer only from retrieved passages; citation = each passage carries its
source.
```

## Cell 9 - Markdown: Beat 3 - isolated demo lead-in (a tool is a function with a docstring)

```markdown
## Section 3: Isolated demo - a tool is just a function the agent may call

Let's see the whole tool mechanic in isolation. A LangGraph tool is a plain Python function. The model
never sees the body; it reads the function NAME and DOCSTRING to decide whether and when to call it. So
the docstring is the most important line of a tool. We write a tiny tool that wraps our `search`, give
it a clear docstring, register it with `create_react_agent`, and confirm the agent can see it.

<!-- on camera: emphasize that the docstring IS the tool description the model reads. A vague docstring
means the agent calls the wrong tool or none at all. Nothing here is MedAssist yet - it is the raw
tool-registration mechanic on our toy search. -->
```

## Cell 10 - Code: Beat 3 - write a tool function with a docstring (bare # None)

```python
# Write a tool function that wraps search and formats each passage as a cited line.
# def lookup(query: str) -> str:
#     """Look up relevant medical passages by meaning, returning each with its [source] tag."""
#     results = search(query, k=3)
#     return "\n".join(f"[{r['source']}] {r['text']}" for r in results) or "No passages found."
# Then print lookup("fast heartbeat") to confirm it returns the tachycardia passage WITH its source.
# None
```

## Cell 11 - Markdown: Beat 3 - register the tool with the agent

```markdown
Now hand the tool to a LangGraph agent. `create_react_agent(model, tools=[...])` builds a ReAct graph
whose model may call any function in `tools`. We pass our `lookup` tool and check the agent recognizes
it. This is the exact registration mechanic MedAssist uses; the only difference in the app is the tool
list lives in `DEFAULT_TOOLS`.

<!-- on camera: build the agent with tools=[lookup], then list the registered tool names to prove the
agent can see the tool by its function name. No model call needed just to register. -->
```

## Cell 12 - Code: Beat 3 - register and inspect (bare # None)

```python
# Build a ReAct agent with the single lookup tool and confirm the tool is registered.
# agent = create_react_agent(MODEL, tools=[lookup])
# Print the registered tool names so we can SEE the agent has the lookup tool available
# (e.g. inspect agent.get_graph() / the bound tools, or simply: print([t.name for t in [lookup].__iter__()] is not it -
#  use the agent's own tool registry). Goal: show "lookup" is a tool the agent may call.
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build MedAssist's retrieve tool and swap it in

Now we do it for real. We add `medassist/rag/retrieve.py` with `retrieve(query, k=5)` over the cached
local FAISS index (built once with `faiss_store.build_index`, reused via `get_index`/`set_index`). Then
in `medassist/agent/graph.py` we wrap `retrieve` as an agent tool with a clear docstring and SWAP it
into `DEFAULT_TOOLS` in place of the keyword `file_search`. The keyword tool stays importable but is no
longer offered to the agent.

<!-- on camera: emphasize we reuse video 3's faiss_store.search/build_index by exact name, the index is
built ONCE and cached so a conversation does not rebuild it, and the swap is a single line of
DEFAULT_TOOLS. file_search stays defined (prior modules still import it) but leaves the toolset. -->
```

## Cell 14 - Code: Beat 4 - rag/retrieve.py: cached index + retrieve (bare # None)

```python
# Build medassist/rag/retrieve.py: the cached local-index wrapper the tool calls.
# from medassist.rag import faiss_store
# _index = None   # module-level cache, None until built
# get_index() -> Index: if _index is None, _index = faiss_store.build_index(); return _index
# set_index(index) -> None: override the cached _index (tests/tuning swap in a fixture corpus; None resets)
# retrieve(query, k=5) -> list[dict]: return faiss_store.search(get_index(), query, k=k)
#   -> up to k {source, text, score} passages from the local FAISS index (built once, reused).
# None
```

## Cell 15 - Code: Beat 4 - the agent retrieve tool + format helper (bare # None)

```python
# In medassist/agent/graph.py, add the tool the agent calls and the cited-line formatter.
# from medassist.rag import retrieve as retrieve_mod
# _format_passages(results, empty_msg) -> str: "\n".join(f"[{r['source']}] {r['text'][:300]}" for r in results)
#   or empty_msg when results is empty.
# def retrieve(query: str) -> str:
#     """Look up relevant passages in MedAssist's medical-textbook library, with sources."""  # docstring the model reads
#     return _format_passages(retrieve_mod.retrieve(query),
#                             "No relevant passages found in the medical library.")
# None
```

## Cell 16 - Code: Beat 4 - swap retrieve into DEFAULT_TOOLS (bare # None)

```python
# Swap the toolset: remove the keyword file_search, add the semantic retrieve.
# DEFAULT_TOOLS = [web_search, retrieve, calculator, now, bmi]   # file_search superseded by retrieve
# (file_search stays DEFINED and importable in graph.py / tools/file_search.py, just off DEFAULT_TOOLS.)
# build_agent() already uses DEFAULT_TOOLS, so the agent now retrieves by meaning with no other change.
# None
```

## Cell 17 - Markdown: Beat 4 - run the agent end to end

```markdown
Run the real MedAssist agent on a clinical question and watch it ground its answer. With `retrieve` in
`DEFAULT_TOOLS`, the agent reasons it should look this up, calls `retrieve`, gets the passages with
their sources, and answers FROM them, citing the source. This is the moment the keyword bot becomes
grounded local RAG.

<!-- on camera: ask "what is a fast heart rate called?", show the agent calling retrieve, getting the
tachycardia passage, and answering with [Cardiology] cited. Contrast with the keyword miss from Beat 1. -->
```

## Cell 18 - Code: Beat 4 - exercise the grounded agent (bare # None)

```python
# Build the MedAssist agent with the swapped toolset and run one grounded turn.
# agent = build_agent()    # uses DEFAULT_TOOLS, which now has retrieve instead of file_search
# result = agent.invoke({"messages": [{"role": "user", "content": "what is a fast heart rate called?"}]})
# print(result["messages"][-1].content)   # a grounded answer that cites [Cardiology]
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: MedAssist now retrieves and cites

You turned a shelf-bound search into a working tool. A tool is a plain Python function; the model reads
its NAME and DOCSTRING to decide when to call it. You wrapped `faiss_store.search` in a `retrieve` tool,
cached the index so a conversation does not rebuild it, and swapped `retrieve` into `DEFAULT_TOOLS` in
place of the keyword `file_search`. The agent now grounds its answers in retrieved passages and cites
their source. That is real local RAG.

Production take-homes:
- The docstring IS the tool spec. The model decides whether and when to call a tool from its name and
  docstring alone, never its body. A vague description means the agent calls the wrong tool or skips
  retrieval; write the docstring for the model, not just for humans.
- Build the index ONCE and cache it. Rebuilding the FAISS index on every turn is the most common
  latency mistake; the module-level `_index` plus `get_index`/`set_index` means cold-start pays the
  build cost once and every later retrieval is fast. `set_index` also lets tests and tuning swap a
  fixture corpus or a chosen config in without touching the agent.
- Grounding and citation are separate guarantees. Grounding means the answer comes only from the
  retrieved passages (not the model's memory); citation means each passage carries its source so the
  claim is traceable. Returning `[source] text` lines gives the model both. For a medical bot this
  traceability is the difference between informational and reckless.
- Agentic retrieval lets the model DECIDE to retrieve. Because `retrieve` is one tool among several,
  the agent can also choose web_search or a utility, or answer directly for a non-medical aside. That
  flexibility is the win over an always-retrieve pipeline, but it means the docstring and the system
  prompt must steer it toward retrieving for clinical questions.
- Supersede, do not delete. We keep `file_search` importable so older modules' code still runs; we just
  remove it from `DEFAULT_TOOLS`. Swapping a tool out of the list, not ripping the function out, keeps
  the change small and reversible.

Next video: a local index is fine on a laptop but does not scale or share across a team. For the PUBLIC
medical corpus we move to a managed remote store (Pinecone + Haystack), drawing the line that public
references can live in the cloud while anything with PII stays local. The agent's `retrieve` tool will
point at the remote store with no change to the graph.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (wrap retrieval as a tool, swap it into the agent for grounded cited answers)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 3 after/app recorded (byte-for-byte); app_artifact_in == Video 3 app_artifact_out
- [ ] Colab setup: install (langgraph/langchain/litellm + faiss-cpu 1.14.3 + sentence-transformers) + imports + getpass + the search(), all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (keyword-vs-retrieve-tool, agent-retrieve-cite-loop), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (register a toy lookup tool with create_react_agent, no MedAssist app)
- [ ] Beat 4 advances MedAssist: adds rag/retrieve.py (retrieve, get_index, set_index) and swaps retrieve into DEFAULT_TOOLS
- [ ] Beat 4 references the prior app artifact by exact name (faiss_store.search/build_index, DEFAULT_TOOLS, build_agent, file_search)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] LLM is OpenAI gpt-4o-mini via LiteLLM (init-chat-model string); no pinecone/haystack (Video 5); no DeepEval (Videos 8/9)
- [ ] Corpus referenced from assets/medical_textbooks/, never copied; HF mirror MedRAG/textbooks cited
- [ ] Library versions pinned to web-verified current stable (faiss-cpu 1.14.3; langgraph 1.x)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Video 5 (remote Pinecone + Haystack, public-vs-PII line) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt - create_react_agent lives in
   langgraph.prebuilt and builds a ReAct agent from a model plus a list of tools; this is the import
   path the agent's build_agent uses (create_react_agent(MODEL, tools=DEFAULT_TOOLS)). Confirms the
   tool-registration mechanic taught in Beats 3/4.
2. https://docs.langchain.com/oss/python/langgraph/rag - LangGraph retrieval agents let the LLM DECIDE
   whether to retrieve context from a vectorstore or answer directly; a retrieval agent is the right
   shape when retrieval should be a tool the model chooses, not an always-on pipeline. Justifies
   wrapping search as one tool among several (agentic retrieval) rather than a fixed RAG chain.
3. https://medium.com/@kbdhunga/understanding-langchain-agents-create_react_agent-vs-create_tool_calling_agent
   - the ReAct agent prompt tells the model "you have access to these tools: [...]" and the model picks
   a tool from the tool list; tools are plain functions and the model reasons over their descriptions.
   Confirms that the tool name + docstring is what the model reads to decide when to call retrieve.
4. https://pypi.org/project/langgraph - LangGraph current stable is the 1.x line (1.1.x / 1.2.x as of
   April-June 2026), installed with langgraph + langgraph-prebuilt; create_react_agent from
   langgraph.prebuilt still works and is the clearest name for teaching. Confirms the install pins.
5. https://docs.litellm.ai/docs/providers/openai - LiteLLM/LangChain select the model by a provider
   string (e.g. "openai:gpt-4o-mini"); the agent's _model_string() returns this form and
   create_react_agent builds the graph from it. Confirms the LLM wiring is OpenAI gpt-4o-mini via the
   LiteLLM/init-chat-model path, swappable later for Bedrock.
6. https://mbrenndoerfer.com/writing/rag-prompt-engineering-context-placement-citation-strategies -
   RAG grounding places the retrieved context in front of the model and uses citation formats so each
   claim is traceable to a source; returning passages tagged with their source ([source] text) is the
   standard citation strategy that reduces hallucination. Justifies the _format_passages "[source]
   text" cited-line format and the grounding/citation take-home.
7. https://you.com/articles/ai-hallucination-prevention-rag - RAG prevents hallucination by retrieving
   verified sources before generating, and a citation system creates an audit trail for verification;
   grounding the answer in retrieved passages (not model memory) is the core mechanism. Supports the
   problem framing (ungrounded bot makes things up) and the grounding-plus-citation payoff.
8. https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index - FAISS holds vectors
   in memory and building the index has a one-time cost; for repeated searches you build once and reuse,
   which is why the index is cached at module level (get_index/set_index) rather than rebuilt per turn.
   Supports the "build the index once and cache it" latency take-home.
9. https://huggingface.co/datasets/MedRAG/textbooks - MedRAG/textbooks is the 18 USMLE textbooks,
   125,847 chunks at most 1000 chars each; cite Xiong et al. 2024 (arXiv:2402.13178). Confirms the
   corpus facts the retrieve tool reads from assets/medical_textbooks/.
