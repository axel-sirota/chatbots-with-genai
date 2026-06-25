# Module 3 Video 4: Integrate Retrieval into the Agent as a Retrieve Tool - Cell-by-Cell Plan

sub_folders: [app, notebooks, slides]
slug: retrieve_tool

## Context

By the start of this video MedAssist is a full LangGraph react agent (Module 2) that has just grown a
local retrieval brain (Module 3 videos 1 to 3). It already knows how to turn text into vectors
(`medassist/rag/embeddings.py` -> `embed()`, `cosine_sim()`, video 2) and how to store and search the
medical corpus in a FAISS index (`medassist/rag/faiss_store.py` -> `build_index()`, `search()`,
video 3). But that retrieval brain is NOT wired into the agent yet. The agent still answers library
questions with the Module 2 keyword tool: `medassist.agent.graph.file_search`, which calls
`medassist.tools.file_search.file_search()` and matches by keyword. So the agent can miss anything
phrased differently from the textbook (ask about "high blood pressure" and the hypertension passage
may not surface), and even when it answers it does not ground the reply in retrieved passages or cite
a source.

This video closes that gap. We add one thin call, `medassist/rag/retrieve.py` -> `retrieve(query, k)`,
that runs over the FAISS index from video 3 (built once and cached), and we swap the agent's keyword
`file_search` for a semantic `retrieve` tool in `medassist.agent.graph.DEFAULT_TOOLS`. The agent now
retrieves by MEANING and answers FROM the retrieved passages, each tagged with its source textbook so
the reply can cite it. This is the moment the naive file search becomes real local RAG.

The key insight the learner leaves with: retrieval becomes useful to the agent only when it is a TOOL
the model can call, and grounding plus citation come for free if the tool hands back each passage with
its source. The model reads the tool's docstring to decide to call it, gets the passages back as an
observation, and writes its answer from them. The keyword tool is superseded, not deleted: it stays
importable so earlier code keeps working, but it is off the agent's toolset.

**Coordination with Video 3**: `before/app/` for this video equals `after/app/` of video 3,
byte-for-byte. It contains `medassist/rag/embeddings.py` (`embed`, `cosine_sim`),
`medassist/rag/faiss_store.py` (`build_index`, `search`, `Index`, `DEFAULT_CORPUS_DIR`), and the
Module 2 agent in `medassist/agent/graph.py` whose `DEFAULT_TOOLS` still lists the keyword
`file_search` (backed by `medassist/tools/file_search.py`). `app_artifact_in` of this video equals
`app_artifact_out` of video 3 (`medassist.rag.faiss_store.search` over a built `Index`).

**Coordination with Video 5**: this video hands forward `medassist/rag/retrieve.py` with
`retrieve(query, k)`, `get_index()`, `set_index()`, and `public_retrieve(query, k)`, plus the agent
`graph.retrieve` tool already in `DEFAULT_TOOLS`. Video 5 adds the remote Pinecone + Haystack store
(`medassist/rag/remote.py`) and makes `public_retrieve` route local-vs-remote on
`config.retrieval_source`; the agent and its `retrieve` tool do not change shape, only where
`public_retrieve` reads from. (In THIS video `public_retrieve` exists but always resolves to local.)

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work)
- **LLM**: OpenAI gpt-4o-mini per the manifest, expressed as the LiteLLM string `openai/gpt-4o-mini`
  and routed to LangGraph as `openai:gpt-4o-mini` by `graph._model_string()` (inherited, unchanged)
- **Library choices**: `langgraph` + `langchain-openai` (the react agent, inherited from Module 2),
  `sentence-transformers` + `faiss-cpu` (the index from video 3), `litellm` (the call layer). No new
  library is introduced this video; we only wire existing pieces together. Pin to current stable:
  `langgraph>=1.0`, `langchain-openai>=0.3`, `sentence-transformers>=3.0`, `faiss-cpu>=1.8`,
  `litellm>=1.89`.
- **Dataset / source choices**: the MedQA 18-textbook corpus, referenced ONCE from repo-root
  `assets/medical_textbooks/` via `faiss_store.DEFAULT_CORPUS_DIR` (never copied into the app). A tiny
  fixture corpus (Cardiology_Tiny, Endocrine_Tiny) is used in the offline test.
- **App artifact**: carried IN = `medassist.rag.faiss_store.search` / `build_index` / `Index`,
  `medassist.agent.graph.DEFAULT_TOOLS` (with keyword `file_search`); produced OUT =
  `medassist.rag.retrieve.retrieve` (+ `get_index`, `set_index`, `public_retrieve`) and
  `medassist.agent.graph.retrieve` swapped into `DEFAULT_TOOLS` in place of the keyword `file_search`.
- **Diagram index**:
  - Diagram slug: `keyword_vs_meaning_pain.mmd`
  - Diagram path: `plans/module3/video_4/diagrams/keyword_vs_meaning_pain.mmd`
  - Description: a two-lane flowchart contrasting the agent's CURRENT keyword path with the gap. Top
    lane: user asks "what is a safe heart rate?" -> agent calls keyword `file_search` -> exact-term
    match in the corpus -> misses the passage that says "normal resting pulse" (different words) ->
    answer is vague or ungrounded. A red note "vocabulary mismatch: high blood pressure != the literal
    token 'hypertension'". Bottom lane (greyed, "coming this video"): the same question -> a semantic
    `retrieve` tool -> meaning match -> the right passage returned WITH its source. The visual point:
    keyword search misses meaning, so the agent cannot ground or cite.
  - Diagram slug: `retrieve_tool_flow.mmd`
  - Diagram path: `plans/module3/video_4/diagrams/retrieve_tool_flow.mmd`
  - Description: the react loop with the new tool. user question -> LLM (reads tool docstrings) decides
    to call `retrieve(query)` -> the tool runs `retrieve_mod.public_retrieve` -> FAISS index
    (`get_index()`, built once and cached) returns top-k passages each as {source, text, score} -> the
    tool formats them as `[source] text` lines -> these come back to the LLM as a ToolMessage
    observation -> the LLM writes the final answer grounded in those passages and citing the source.
    A side note: the docstring is what the model reads to choose this tool; the cached index makes
    repeated retrievals fast.
  - Diagram slug: `tool_swap_supersede.mmd`
  - Diagram path: `plans/module3/video_4/diagrams/tool_swap_supersede.mmd`
  - Description: a before/after of `medassist.agent.graph.DEFAULT_TOOLS`. BEFORE (Module 2): the list
    contains `web_search`, keyword `file_search`, and the utilities. AFTER (this video): keyword
    `file_search` is lifted OUT of the list (drawn dimmed off to the side, labeled "kept importable,
    superseded") and the semantic `retrieve` tool drops INTO its slot, backed by
    `rag/retrieve.py -> public_retrieve -> faiss_store.search`. The point: the agent's contract
    (a tools list of plain functions) is unchanged; only which function fills the library-search slot
    changes, so nothing downstream (the graph, memory, guardrails, the Gradio respond path) is touched.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/rag/embeddings.py`: `embed(texts, normalize=...)` and `cosine_sim(a, b)` over
  sentence-transformers `all-MiniLM-L6-v2` (384-dim). (video 2)
- `medassist/rag/faiss_store.py`: `build_index(corpus_dir) -> Index` (chunk, embed normalized, add to
  `faiss.IndexFlatIP`), `search(index, query, k=5) -> list[dict]` returning `{source, text, score}`,
  the `Index` dataclass, and `DEFAULT_CORPUS_DIR` pointing at repo-root `assets/medical_textbooks/`.
  (video 3)
- `medassist/agent/graph.py`: the LangGraph react agent. `build_agent(tools, prompt)` calls
  `create_react_agent(_model_string(), tools=..., prompt=SYSTEM_PROMPT)`; `run_agent(user_message)`
  invokes it and returns the final answer string; `DEFAULT_TOOLS = [web_search, file_search,
  calculator, now, bmi]` where `file_search` is the KEYWORD tool wrapping
  `medassist.tools.file_search.file_search`. (Module 2)
- `medassist/tools/file_search.py`: the keyword/semantic-seed `file_search()` from Module 1, still
  present and importable.

What `after/app/` must add this video:
- New module `medassist/rag/retrieve.py`:
  - `_index` module-level cache (None until built); `get_index()` builds the FAISS index ONCE via
    `faiss_store.build_index()` and reuses it; `set_index(index)` overrides the cache (for tests and
    later tuning). This is the validated build-once-and-cache singleton pattern. (realizes V4.1)
  - `retrieve(query, k=5) -> list[dict]` returns `faiss_store.search(get_index(), query, k=k)` -
    the nearest passages, each `{source, text, score}`. (realizes V4.1)
  - `public_retrieve(query, k=5) -> list[dict]`: for THIS video it always returns `retrieve(query, k)`;
    it is the seam video 5 will make route local-vs-remote on `config.retrieval_source`. (forward seam)
- Edit `medassist/agent/graph.py`:
  - Add a semantic `retrieve(query: str) -> str` tool whose docstring tells the model it searches the
    PUBLIC medical-textbook library and returns passages with sources; its body calls
    `retrieve_mod.public_retrieve(query)` and formats results as `[source] text` cited lines (with an
    empty-result fallback message). (realizes V4.2, V4.3)
  - Swap the toolset: `DEFAULT_TOOLS` now lists the semantic `retrieve` IN PLACE OF the keyword
    `file_search`. The keyword `file_search` function stays defined in graph.py (and
    `medassist.tools.file_search` stays importable) but is OFF `DEFAULT_TOOLS`. (realizes V4.2)
- Light unit test `tests/unit/test_rag_retrieve.py` (model mocked, fixture corpus): `retrieve` returns
  the expected top passage; the agent's `retrieve` tool returns cited `[source]` lines; with the graph
  mocked, `run_agent` produces a final answer containing a citation. (realizes V4.4)
- The Gradio `respond` path (`medassist/app.py`) is UNCHANGED this video: it still calls
  `graph.run_agent(message)`, which now reaches the semantic `retrieve` tool. (V4.5 is the on-camera
  manual check that the UI shows a grounded, cited answer.) NOTE: the upload widget is video 6, not
  this video.

app_artifact_in: medassist.rag.faiss_store (build_index, search, Index), medassist.agent.graph.DEFAULT_TOOLS (with keyword file_search)
app_artifact_out: medassist.rag.retrieve (retrieve, get_index, set_index, public_retrieve), medassist.agent.graph.retrieve swapped into DEFAULT_TOOLS in place of keyword file_search

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept,
plus a hook, a take-home, and a bridge.

- Slide 1 (hook): "Our agent can search a FAISS index now. It just is not allowed to." One line: the
  retrieval brain from video 3 exists, but the agent still reaches for the old keyword tool.
- Slide 2 (problem felt, Concept A): the keyword tool misses meaning. Ask about "a safe pulse" and the
  passage that says "normal resting heart rate" never surfaces; the answer is vague and uncited.
  Carries the `keyword_vs_meaning_pain` diagram.
- Slide 3 (Concept B, retrieval as a tool): give the model a `retrieve` tool. It reads the docstring,
  calls it, gets passages back as an observation, and answers from them, citing the source. Carries
  the `retrieve_tool_flow` diagram.
- Slide 4 (Concept C, swap and supersede): drop `retrieve` into `DEFAULT_TOOLS` in place of the keyword
  `file_search`; keep the old tool importable but off the agent. Nothing else changes. Carries the
  `tool_swap_supersede` diagram.
- Slide 5 (take-home): grounding and citations in production. A citation-shaped hallucination is worse
  than none (users lower their guard), so ground every claim; watch lost-in-the-middle with large k;
  reranking lifts citation precision; MedAssist stays informational, not diagnostic, even when grounded.
- Slide 6 (bridge): the agent now does real LOCAL RAG with citations. Next (Video 5) we move the public
  corpus to a managed remote store (Pinecone + Haystack), drawing the line that public references can
  live remote while PII stays local.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_4/before/notebooks/retrieve_tool.ipynb`
- **After notebook (solved)**:    `module_3/video_4/after/notebooks/retrieve_tool.ipynb`
- **Before app (full copy)**:     `module_3/video_4/before/app/`  (== video 3 after/app)
- **After app (full copy)**:      `module_3/video_4/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, corpus/index) | 4 min | Code (runnable) |
| Section 1: Concept A - the keyword tool misses meaning | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept B - retrieval as a tool the agent can call | 11 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept C - swap retrieve in, supersede file_search (after/app delta) | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 4: Wrap-up, production take-homes, bridge to remote | 3 min | Markdown + run by hand |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `retrieve_tool`. The before copy ships every teaching code cell as a bare
`# None`; the after copy fills each one with the runnable reference shown below under "after fill".
Setup cells (installs, imports, key, corpus and index) are fully runnable in BOTH copies.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🔎 MedAssist Video 4: Wiring Retrieval into the Agent as a Retrieve Tool

MedAssist can already search the medical corpus by meaning: video 3 left us a FAISS index and a
`search()` over it. But the agent does not use it yet. It still answers library questions with the old
keyword `file_search`, so it misses anything phrased differently from the textbook and never grounds or
cites its answer. In this notebook we add a thin `retrieve()` over the FAISS index, expose it to the
agent as a tool, and swap it in for the keyword tool. The agent starts answering FROM retrieved
passages and citing their source. That is local RAG.

**Learning objectives**
- Feel the gap: the agent has a semantic index available but answers with a keyword tool that misses
  meaning.
- Wrap retrieval as an agent tool whose docstring tells the model when to call it, returning each
  passage tagged with its source so the answer can cite it.
- Swap the semantic `retrieve` into the agent's `DEFAULT_TOOLS` in place of the keyword `file_search`,
  superseding the old tool without deleting it, and confirm the agent now answers grounded and cited.

MedAssist answers are informational, not diagnostic. Grounding the answer in cited passages makes it
more trustworthy; it never turns the assistant into a source of personalized medical advice.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

Nothing new to install this video: we reuse the agent stack from Module 2 (langgraph, langchain-openai,
litellm) and the retrieval stack from videos 2 and 3 (sentence-transformers, faiss-cpu). We pin to
current stable versions, load the OpenAI key with getpass, point at the shared corpus, and build the
FAISS index once so the rest of the notebook is fast.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# No new dependency this video: the agent stack (langgraph, langchain-openai, litellm) plus the
# retrieval stack (sentence-transformers, faiss-cpu) are all inherited. Pinned to current stable.
!pip install -q "langgraph>=1.0" "langchain-openai>=0.3" "litellm>=1.89" \
                "sentence-transformers>=3.0" "faiss-cpu>=1.8"
```

## Cell 3 - Code: Imports + OpenAI key (runnable in before and after)

```python
import os
import getpass

from sentence_transformers import SentenceTransformer  # the 384-dim encoder from video 2
import faiss                                            # the index from video 3
from langgraph.prebuilt import create_react_agent       # the react agent from Module 2

# Load the OpenAI key with getpass so nothing secret is typed into a cell. LiteLLM/LangGraph read it
# from the environment at call time.
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")

print("Setup complete. Retrieval stack and react agent ready.")
```

## Cell 4 - Code: Build the FAISS index once (runnable in before and after)

```python
# Reuse video 3's recipe: embed a few corpus passages (normalized), add to an IndexFlatIP so inner
# product == cosine. In the app this is faiss_store.build_index() over assets/medical_textbooks/.
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

PASSAGES = [
    ("Cardiology", "A normal resting heart rate for adults ranges from 60 to 100 beats per minute."),
    ("Cardiology", "Bradycardia is a resting heart rate under 60 bpm; tachycardia is over 100 bpm."),
    ("Endocrine",  "Hypertension means persistently elevated blood pressure, often 130/80 mmHg or higher."),
    ("Endocrine",  "Type 2 diabetes is managed with diet, exercise, and medications that lower blood glucose."),
]
sources = [s for s, _ in PASSAGES]
texts = [t for _, t in PASSAGES]

vecs = encoder.encode(texts, normalize_embeddings=True)
index = faiss.IndexFlatIP(vecs.shape[1])
index.add(vecs)
print("Index built with", index.ntotal, "passages.")
```

## Cell 5 - Markdown: Concept A Beat 1 - Problem (the agent answers with a keyword tool)

```markdown
## Section 1: The agent has a semantic index, but answers with keywords

We built a real similarity search last video, yet the agent never touches it. Look at its toolset
`medassist.agent.graph.DEFAULT_TOOLS`: the library-lookup slot is the OLD keyword `file_search`, which
matches exact terms. So if a user asks "what is a safe heart rate?" and the textbook says "normal
resting pulse", the words do not line up and the right passage may never surface. Even when it does,
the answer is not grounded in a specific passage and carries no source. Let us feel that by running a
keyword-style match against our passages.

<!-- on camera: stress the gap. The brain (FAISS) exists; the agent just is not wired to it yet. -->
```

## Cell 6 - Code: Concept A Beat 1 - runnable naive example (NOT # None, it runs)

```python
# A keyword match the way the old file_search thinks: only passages that literally contain the query
# words count. Watch a meaning-equivalent question miss.
def keyword_match(query, passages):
    q_words = set(query.lower().split())
    hits = []
    for source, text in passages:
        if q_words & set(text.lower().split()):   # any shared word at all
            hits.append((source, text))
    return hits

print("Query: 'safe pulse rate'")
for s, t in keyword_match("safe pulse rate", PASSAGES):
    print(" hit:", s, "->", t)
# Likely zero hits: the corpus says "heart rate" and "beats per minute", not "pulse". Meaning lost.
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (keyword vs meaning)

```markdown
<!-- DIAGRAM: keyword_vs_meaning_pain -->

The diagram contrasts the agent's current keyword path (which misses the passage because the words
differ) with the semantic path we are about to give it (which matches by meaning and returns the source).

[View diagram](diagrams/keyword_vs_meaning_pain.mmd)

- Diagram slug: `keyword_vs_meaning_pain.mmd`
- Diagram path: `plans/module3/video_4/diagrams/keyword_vs_meaning_pain.mmd`
- Description: two-lane flowchart. Top lane: user "what is a safe heart rate?" -> agent calls keyword
  file_search -> exact-term match -> misses the "normal resting pulse" passage (different words) ->
  vague, ungrounded answer; red note "vocabulary mismatch". Bottom lane (greyed, "coming this video"):
  same question -> semantic retrieve tool -> meaning match -> right passage WITH its source. Visual
  point: keyword search misses meaning, so the agent cannot ground or cite.
```

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: the same question, by meaning instead of words

Let us prove the index already does better, in isolation. We embed the question with the same encoder,
search the FAISS index, and print the top passages with their scores. No agent, no app, just the index
from video 3. The point: the meaning-equivalent question that the keyword match missed now ranks the
right passage first.

<!-- on camera: this is the capability we are about to hand the agent. It works; it is just not wired in. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 9):
```python
# Semantic search over the index for the SAME question the keyword match missed. Standalone, no app.
def semantic_search(query, k=2):
    q = encoder.encode([query], normalize_embeddings=True)
    scores, ids = index.search(q, k)
    return [(sources[i], texts[i], float(scores[0][j])) for j, i in enumerate(ids[0]) if i >= 0]

for src, text, score in semantic_search("what is a safe heart rate?"):
    print(f"[{src}] ({score:.2f}) {text}")
# The "normal resting heart rate 60 to 100 bpm" passage ranks first, even though the question said
# "safe heart rate", not "normal resting". Meaning matched where words did not.
```

## Cell 10 - Markdown: Concept A Beat 4 - app-build lead-in

```markdown
### Where this lands in MedAssist: a thin retrieve() over the cached index

In the app, that search lives behind one thin call, `medassist/rag/retrieve.py` -> `retrieve(query, k)`.
It builds the FAISS index ONCE and caches it (`get_index()`), so repeated retrievals in a conversation
are fast, and delegates to `medassist.rag.faiss_store.search` (from video 3) for the actual lookup.
`set_index()` lets tests and later tuning swap in a different index. This is the function the agent's
tool will call.

<!-- on camera: point at faiss_store.search from video 3. retrieve() is the cached, app-facing wrapper. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 11; this IS the after/app rag/retrieve.py core):
```python
# medassist/rag/retrieve.py: build the FAISS index once, cache it, retrieve over it. Uses video 3's
# faiss_store.build_index / faiss_store.search by exact name.
from medassist.rag import faiss_store

_index = None  # module-level cache: built on first retrieve, reused after

def get_index():
    """Build (once) and return the local FAISS index over the default corpus."""
    global _index
    if _index is None:
        _index = faiss_store.build_index()
    return _index

def set_index(idx):
    """Override the cached index (tests and tuning)."""
    global _index
    _index = idx

def retrieve(query, k=5):
    """Return up to k passages most relevant to query, each {source, text, score}."""
    return faiss_store.search(get_index(), query, k=k)

def public_retrieve(query, k=5):
    """Public-corpus retrieval. This video: always local. Video 5 makes it route on config."""
    return retrieve(query, k=k)

# Prove it against our in-notebook index (set_index injects it so we do not read the big corpus here).
set_index(index_like := type("Idx", (), {"passages": texts, "sources": sources, "faiss_index": index}))
# (in the app this is a faiss_store.Index dataclass; faiss_store.search reads .passages/.sources/.faiss_index)
```

## Cell 12 - Markdown: Concept B Beat 1 - Problem (retrieval is not a tool yet)

```markdown
## Section 2: Retrieval is only useful to the agent as a TOOL it can call

`retrieve()` is a plain function. The agent cannot use a function it has not been told about. For the
model to pull passages on its own, retrieval has to be a TOOL in the agent's toolset, with a docstring
that tells the model when to reach for it. And to ground and cite, the tool must hand back each passage
WITH its source, so the model can quote the text and name the textbook. Right now the agent has none of
that for semantic retrieval; it still only has the keyword `file_search` tool.

<!-- on camera: the model reads the docstring to decide to call the tool. The tool output is its evidence. -->
```

## Cell 13 - Markdown: Concept B Beat 2 - Diagram (the retrieve tool flow)

```markdown
<!-- DIAGRAM: retrieve_tool_flow -->

The diagram traces one turn: the model decides to call retrieve, the tool searches the cached FAISS
index, the passages come back as an observation, and the model answers grounded in them, citing the
source.

[View diagram](diagrams/retrieve_tool_flow.mmd)

- Diagram slug: `retrieve_tool_flow.mmd`
- Diagram path: `plans/module3/video_4/diagrams/retrieve_tool_flow.mmd`
- Description: react loop with the new tool. user question -> LLM (reads tool docstrings) decides to
  call retrieve(query) -> tool runs retrieve_mod.public_retrieve -> FAISS index (get_index(), built
  once and cached) returns top-k {source, text, score} -> tool formats `[source] text` lines -> these
  return to the LLM as a ToolMessage observation -> LLM writes the final answer grounded and citing the
  source. Side note: the docstring is what the model reads to choose this tool; the cached index makes
  repeats fast.
```

## Cell 14 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: format retrieved passages as cited lines

Before we touch the agent, let us build the exact string the tool will return, in isolation. Take the
passages from `retrieve()` and format each as `[source] text` (truncated so a long passage does not
flood the model's context). That cited shape is what lets the model quote the text and name the source.

<!-- on camera: this little formatter is the whole citation trick. Each line carries its own source. -->
```

## Cell 15 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 15):
```python
# Turn retrieved passages into cited lines the model can quote. Standalone, no agent.
def format_passages(results, empty_msg="No relevant passages found."):
    if not results:
        return empty_msg
    return "\n".join(f"[{r['source']}] {r['text'][:300]}" for r in results)

demo_results = retrieve("what is a safe heart rate?", k=2)
print(format_passages(demo_results))
# Each line begins with [source], so the model can cite the textbook and quote the passage. Long
# passages are truncated to 300 chars to keep the tool output inside the context budget.
```

## Cell 16 - Markdown: Concept B Beat 4 - app-build lead-in

```markdown
### Land it in MedAssist: the agent's semantic retrieve tool

Now the real tool that ships in `after/app/`. In `medassist/agent/graph.py` we add a `retrieve(query)`
function whose DOCSTRING tells the model it searches the PUBLIC medical-textbook library and returns
passages with sources. Its body calls `retrieve_mod.public_retrieve(query)` (our cached call from
Concept A) and formats the results as `[source] text` cited lines, with a friendly fallback when
nothing matches. This is a plain Python function; the model will choose it by reading the docstring.

<!-- on camera: the docstring is the contract with the model. Body = public_retrieve + cited formatting. -->
```

## Cell 17 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 17; this IS the after/app graph.py retrieve tool):
```python
# medassist/agent/graph.py: the semantic retrieve tool the agent calls. Docstring = what the model
# reads to decide to use it. Body delegates to rag/retrieve.py public_retrieve and cites sources.
from medassist.rag import retrieve as retrieve_mod

def _format_passages(results, empty_msg):
    if not results:
        return empty_msg
    return "\n".join(f"[{r['source']}] {r['text'][:300]}" for r in results)

def retrieve(query: str) -> str:
    """Look up relevant passages in MedAssist's PUBLIC medical-textbook library, with sources.

    Returns the retrieved passages each tagged with its source textbook so the answer can cite them.
    This is the Module 3 semantic retrieval tool that replaced the keyword file_search.
    """
    return _format_passages(
        retrieve_mod.public_retrieve(query),
        "No relevant passages found in the medical library.",
    )

# Show what the agent will see when it calls the tool.
print(retrieve("what is a safe heart rate?"))
```

## Cell 18 - Markdown: Concept B take-home note (gotchas)

```markdown
A couple of grounding gotchas worth knowing now: the model can still write a confident answer that the
retrieved passages do not actually support, a citation-shaped hallucination, which is more dangerous
than a plain one because the source makes users lower their guard, so keep the passages in the prompt
and tell the model to answer only from them. And do not over-retrieve: too many passages bury the
relevant one in the middle of the context (the lost-in-the-middle effect), so a small k plus, in
production, a reranker keeps citation precision high.
```

## Cell 19 - Markdown: Concept C Beat 1 - Problem (the tool exists but is not on the agent)

```markdown
## Section 3: Swap retrieve into the toolset, supersede the keyword tool

We have a semantic `retrieve` tool, but the agent's `DEFAULT_TOOLS` still lists the OLD keyword
`file_search` in the library-lookup slot. Defining the tool is not enough; the agent only calls tools
that are in its list. We need to swap `retrieve` IN and lift `file_search` OUT, without breaking
anything that imports the old tool. The fix is a one-line change to the toolset, and the keyword tool
stays defined and importable so earlier modules' code still runs; it is just off the agent.

<!-- on camera: the agent's contract is "a list of tool functions". We only change which function fills one slot. -->
```

## Cell 20 - Markdown: Concept C Beat 2 - Diagram (the tool swap)

```markdown
<!-- DIAGRAM: tool_swap_supersede -->

The diagram shows DEFAULT_TOOLS before and after: the keyword file_search is lifted out (kept
importable, off the agent) and the semantic retrieve drops into its slot, with nothing else changing.

[View diagram](diagrams/tool_swap_supersede.mmd)

- Diagram slug: `tool_swap_supersede.mmd`
- Diagram path: `plans/module3/video_4/diagrams/tool_swap_supersede.mmd`
- Description: before/after of medassist.agent.graph.DEFAULT_TOOLS. BEFORE (Module 2): web_search,
  keyword file_search, utilities. AFTER (this video): keyword file_search lifted OUT (dimmed off to the
  side, "kept importable, superseded"); semantic retrieve drops INTO its slot, backed by
  rag/retrieve.py -> public_retrieve -> faiss_store.search. Point: the agent's contract (a list of tool
  functions) is unchanged; only which function fills the library-search slot changes, so the graph,
  memory, guardrails, and the Gradio respond path are untouched.
```

## Cell 21 - Markdown: Concept C Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: swap one function in a tool list

The swap itself is just list editing. Let us practice in isolation with a tiny tool list: define two
stand-in tools, then build a new list that drops one in place of the other. Same idea we will apply to
the real DEFAULT_TOOLS, no app yet.

<!-- on camera: the swap is a list operation; the rest of the agent never notices. -->
```

## Cell 22 - Code: Concept C Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 22):
```python
# Swapping one tool for another is just rebuilding the list. Standalone, no app.
def web_search_stub(q): "search the web"; return []
def keyword_file_search(q): "OLD keyword library search"; return []
def semantic_retrieve(q): "NEW semantic library search with sources"; return []

old_tools = [web_search_stub, keyword_file_search]
new_tools = [web_search_stub, semantic_retrieve]   # keyword tool lifted out, semantic dropped in
print("before:", [t.__name__ for t in old_tools])
print("after: ", [t.__name__ for t in new_tools])
# keyword_file_search is still importable and callable; it just is not in the agent's list anymore.
```

## Cell 23 - Markdown: Concept C Beat 4 - app-build lead-in (the after/app delta)

```markdown
### Land it in MedAssist: rebuild DEFAULT_TOOLS and run the agent

Now the real change in `after/app/`. In `medassist/agent/graph.py`, `DEFAULT_TOOLS` lists the semantic
`retrieve` in place of the keyword `file_search` (which stays defined in the module, off the list). We
then build the agent with `build_agent()` and ask a corpus question through `run_agent()`. Because the
contract is unchanged, the Gradio `respond` path, mem0 memory, and guardrails all keep working; the
agent simply answers from retrieved passages now and cites the source.

<!-- on camera: one list edit. Then run_agent answers grounded and cited, with no other change. -->
```

## Cell 24 - Code: Concept C Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 24; this IS the after/app DEFAULT_TOOLS swap + run):
```python
# medassist/agent/graph.py: DEFAULT_TOOLS now carries the semantic retrieve instead of keyword
# file_search. file_search stays defined above (importable) but is OFF this list.
from langgraph.prebuilt import create_react_agent
from medassist.config import get_settings
from medassist.memory.conversation import SYSTEM_PROMPT
from medassist.tools import utilities

DEFAULT_TOOLS = [web_search, retrieve, utilities.calculator, utilities.now, utilities.bmi]
#                            ^^^^^^^^ semantic retrieve replaced the keyword file_search

def run_agent(user_message, tools=None):
    agent = create_react_agent(_model_string(), tools=tools or DEFAULT_TOOLS, prompt=SYSTEM_PROMPT)
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    return result["messages"][-1].content

print(run_agent("what is a safe resting heart rate?"))
# The agent calls retrieve, gets the cited passages, and answers from them, e.g.
# "A normal resting heart rate is 60 to 100 bpm [Cardiology]." Grounded and cited, via meaning.
```

## Cell 25 - Markdown: Wrap-up and bridge (Section 4)

```markdown
## Wrap-up: MedAssist now does grounded, cited local RAG

We wrapped the FAISS index behind a thin cached `retrieve()`, exposed it to the agent as a `retrieve`
tool that returns each passage with its source, and swapped it into `DEFAULT_TOOLS` in place of the
keyword `file_search`. The agent now retrieves by meaning and answers FROM the retrieved passages,
citing the textbook, and nothing else in the app had to change. The old keyword tool is superseded but
still importable.

Production take-homes for a grounded, cited retrieve tool:
- Answer only from retrieved passages and keep them in the prompt; a citation-shaped hallucination is
  worse than a plain one because the source makes users trust an unverified claim.
- Keep k small and consider a reranker: flooding the context buries the relevant passage in the middle
  (lost-in-the-middle) and lowers citation precision.
- Truncate long passages in the tool output so retrieval does not eat the model's context budget.
- MedAssist stays informational, not diagnostic, even when its answers are grounded and cited.

Next video: the public corpus does not belong on one laptop. Video 5 moves it to a managed remote
store with Pinecone and Haystack, and `public_retrieve` starts routing local-vs-remote on config,
while the agent's `retrieve` tool stays exactly the same shape. The line we draw: public references can
live remote, but PII stays local (video 6).
```

# VERIFICATION CHECKLIST

- [x] Video title and learning objectives clear (Cell 0)
- [x] App Delta states before/app contents and the after/app additions, by exact artifact name
      (rag/retrieve.py retrieve/get_index/set_index/public_retrieve; graph.retrieve swapped into
      DEFAULT_TOOLS in place of keyword file_search)
- [x] Colab setup: install (Cell 2) + imports + key (Cell 3) + index build (Cell 4), all runnable
- [x] Every concept has all 4 beats (A: Cells 5-11, B: Cells 12-17, C: Cells 19-24)
- [x] Every concept has a diagram placeholder (keyword_vs_meaning_pain, retrieve_tool_flow,
      tool_swap_supersede), each indexed in Context with slug, path, and description
- [x] Every teaching code cell is a bare `# None` in the before copy (Cells 9, 11, 15, 17, 22, 24);
      after-fill references provided for the solved copy
- [x] Beat 3 is an isolated demo (Cells 9, 15, 22); Beat 4 advances MedAssist (Cells 11, 17, 24)
- [x] Beat 4 references the prior app artifact by exact name (medassist.rag.faiss_store.search /
      build_index, medassist.rag.retrieve.public_retrieve, medassist.agent.graph.DEFAULT_TOOLS,
      run_agent)
- [x] app_artifact_in / app_artifact_out stated (App Delta section)
- [x] Slides outline present (6 slides, before/slides only)
- [x] Corpus referenced from repo-root assets/medical_textbooks/ via faiss_store.DEFAULT_CORPUS_DIR,
      never copied; tiny fixtures used in tests
- [x] Library versions pinned to web-verified current stable (langgraph>=1.0, langchain-openai>=0.3,
      sentence-transformers>=3.0, faiss-cpu>=1.8, litellm>=1.89); no new library this video
- [x] Recording timing reasonable for one video (~36 min)
- [x] Bridges to next video in wrap-up (Video 5 remote Pinecone + Haystack; public_retrieve routing)
- [x] before/app of video 4 equals after/app of video 3, byte-for-byte (recorded in Context and App
      Delta); app_artifact_in of video 4 equals app_artifact_out of video 3

# RESEARCH VALIDATED (June 2026)

1. https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent -
   create_react_agent (langgraph.prebuilt) accepts plain Python callables in tools=[...]; the function
   name, docstring, and signature become the tool spec the model uses; the agent node calls the model,
   runs any requested tools, appends the results, and loops until no tool calls remain.
2. https://docs.langchain.com/oss/python/langchain/tools - a function's docstring becomes the tool
   description the model reads to decide WHEN to call it; vague docstrings are the top reason models pick
   the wrong tool, so the docstring is the contract that grounds tool selection.
3. https://docs.langchain.com/oss/python/releases/langgraph-v1 - create_react_agent (prompt=) still
   works in LangGraph v1 and is being superseded by langchain.agents.create_agent (system_prompt=); the
   course keeps create_react_agent for teaching clarity, matching the comment in agent/graph.py.
4. https://machinelearningplus.com/gen-ai/langgraph-tool-calling-agent-actions/ - the tool node wraps
   each tool's output in a ToolMessage (observation) added to the message history; on the next loop the
   model sees that observation and composes its final answer from it.
5. https://medium.com/@Nexumo_/rag-grounding-11-tests-that-expose-fake-citations-30d84140831a - a
   citation-shaped hallucination is more dangerous than a plain one because users lower their guard when
   they see a source; ground every claim in the retrieved evidence rather than trusting the citation.
6. https://www.aitude.com/the-ultimate-guide-to-faiss-indexing-with-sentence-transformers-for-semantic-search/ -
   with normalized embeddings, inner product equals cosine, so faiss.IndexFlatIP over normalized
   all-MiniLM-L6-v2 (384-dim) vectors gives cosine-ranked nearest passages; the recipe reused by
   faiss_store and the retrieve tool.
7. https://medium.com/@abheshith7/hybrid-search-rag-combining-keyword-and-semantic-search-for-enhanced-retrieval-e594b49647e5 -
   keyword/lexical search suffers vocabulary mismatch (it cannot tell "automobile" == "car"); dense
   embeddings retrieve by meaning, which is the felt-pain motivation for replacing keyword file_search.
8. https://dev.to/sreeni5018/semantic-caching-in-rag-systems-ai-agents-2gal - the standard performance
   pattern is a module-level singleton that builds/loads the index once and returns the same instance,
   avoiding repeated FAISS construction; matches retrieve.py _index / get_index() / set_index().
9. https://apxml.com/courses/getting-started-rag/chapter-4-rag-generation-augmentation/managing-context-length -
   keep a small fixed top_k and truncate passages so the query plus retrieved text stays inside the
   model's context window; over-retrieval floods the window and buries the relevant passage.
10. https://arxiv.org/html/2605.00846 - clinical RAG chatbots (ClinicBot) attach complete source
    attribution to each retrieved unit so answers are citable, and keep responses informative and
    cautious rather than diagnostic, matching MedAssist's informational-not-diagnostic scope.
