# Module 3 Video 5: Going Remote with Pinecone and Haystack - Build Plan

sub_folders: [app, notebooks, slides]
slug: remote-pinecone-haystack

## Context

At the start of this video MedAssist is a LangGraph react agent that answers from SEMANTIC retrieval.
Video 2 added `medassist/rag/embeddings.py` (`embed`, `cosine_sim`, `EMBED_MODEL_ID =
"sentence-transformers/all-MiniLM-L6-v2"`, 384-dim). Video 3 added `medassist/rag/faiss_store.py`
(`build_index`, `search` over a local `faiss.IndexFlatIP(384)`). Video 4 added
`medassist/rag/retrieve.py` (`retrieve`, `get_index`/`set_index`, and `public_retrieve`) and swapped
the keyword `file_search` for the semantic `retrieve` tool in `agent/graph.py` `DEFAULT_TOOLS`. So the
agent already grounds answers in retrieved passages and cites their source. But that index is LOCAL:
it lives in one Python process, is rebuilt on every start, and cannot be shared across a team or kept
always-on. That does not scale for a public medical library many people query.

This video moves the PUBLIC corpus to a managed remote vector store. We add
`medassist/rag/remote.py`: a Haystack indexing pipeline and a Haystack query pipeline backed by a
Pinecone serverless index, both using the SAME 384-dim `all-MiniLM-L6-v2` model so vectors line up
with the local store. The agent and the graph do not change at all: `retrieve.py` `public_retrieve`
routes to the remote store or the local FAISS index based on `config` (`MEDASSIST_RETRIEVAL`). The key
insight the learner leaves with: swapping where the public corpus lives is a config switch behind a
stable retrieval contract, AND there is a privacy line - public references can live in the cloud, but
anything carrying PII (a patient's uploaded file, video 6) stays local.

**Coordination with Video 4**: `before/app/` of this video is byte-for-byte equal to video 4's
`after/app/`. That state includes `medassist/rag/retrieve.py` with `retrieve(query, k=5)`,
`get_index`/`set_index`, and `public_retrieve(query, k=5)` (already present, routing on config);
`medassist/rag/embeddings.py` `EMBED_MODEL_ID` (384-dim); `medassist/agent/graph.py` `retrieve` tool
in `DEFAULT_TOOLS`; `medassist/config.py` `get_settings()`. `app_artifact_in` of this video equals
`app_artifact_out` of video 4.

**Coordination with Video 6**: this video hands forward `medassist/rag/remote.py` (`remote_retrieve`)
and the config-routed `public_retrieve`. Video 6 (local-file-upload) adds a Gradio upload that indexes
attached files into a LOCAL store (`rag/local_upload.py` `retrieve_local`) and gives the agent a
SECOND retrieve tool, so the agent then has `retrieve` (public, possibly remote) plus `retrieve_local`
(private, always local). The public-vs-PII line drawn in this video is exactly what motivates video 6.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (model id per manifest, routed via LiteLLM from Module 2 on). Not
  exercised in this notebook beyond the agent it already has; the notebook teaches the retrieval store
  and mocks Pinecone so no live keys are needed.
- **Library choices**: `haystack-ai` (validated 2.30.2, Jun 2026), `pinecone-haystack` (6.2.0),
  `pinecone` (9.1.0), `sentence-transformers` (5.6.0, the same model the local store uses),
  `faiss-cpu` (1.14.3, inherited). Imports verified current: `from haystack import Document,
  Pipeline`; `from haystack.components.embedders import SentenceTransformersDocumentEmbedder,
  SentenceTransformersTextEmbedder`; `from haystack.components.preprocessors import DocumentSplitter`;
  `from haystack.components.writers import DocumentWriter`; `from
  haystack_integrations.document_stores.pinecone import PineconeDocumentStore`; `from
  haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever`.
- **Dataset / source choices**: the public corpus is the MedQA 18-textbook set referenced from
  repo-root `assets/medical_textbooks/` (HF mirror `MedRAG/textbooks`); the remote store holds public
  passages only. The notebook uses a tiny in-memory fixture and a mocked Pinecone so it needs no live
  key and no corpus download.
- **App artifact**: carried IN = `retrieve.py` `public_retrieve`/`retrieve` (local FAISS, video 4) +
  `embeddings.py` `EMBED_MODEL_ID` (384-dim) + `config.get_settings()` + the `retrieve` tool in
  `agent/graph.py` `DEFAULT_TOOLS`. Produced OUT = `rag/remote.py`
  (`build_document_store`, `build_indexing_pipeline`, `build_query_pipeline`, `build_remote_index`,
  `remote_retrieve`) + `config` remote fields (`retrieval_source`, `pinecone_index`,
  `pinecone_region`, `pinecone_cloud`) + `public_retrieve` now able to route to `remote.remote_retrieve`.
  The graph, tools, and the `retrieve` tool contract are UNCHANGED.
- **Diagram index**:
  - Concept A (a local index does not scale or share; a managed remote store does):
    - Diagram slug: `local-vs-remote-store.mmd`
    - Diagram path: `plans/module3/video_5/diagrams/local-vs-remote-store.mmd`
    - Description: A side-by-side. LEFT "Local FAISS": one laptop box containing an in-process
      `IndexFlatIP(384)` that is rebuilt on every start, reachable only from that one process, no
      sharing. RIGHT "Managed remote (Pinecone serverless)": a cloud box holding a persistent cosine
      384-dim index, queried from many clients/team members, always-on, indexed once. A dividing line
      labeled "privacy boundary": PUBLIC medical references may cross to the cloud; PII / uploaded
      patient files must stay on the LEFT (local), which is video 6. A note: the same 384-dim
      all-MiniLM-L6-v2 model embeds both sides so vectors line up.
  - Concept B (Haystack remote RAG: two pipelines, one config switch):
    - Diagram slug: `haystack-pinecone-pipelines.mmd`
    - Diagram path: `plans/module3/video_5/diagrams/haystack-pinecone-pipelines.mmd`
    - Description: Two Haystack pipelines sharing one PineconeDocumentStore. INDEXING pipeline (top):
      Documents -> DocumentSplitter -> SentenceTransformersDocumentEmbedder (384-dim) -> DocumentWriter
      -> PineconeDocumentStore. QUERY pipeline (bottom): query string -> SentenceTransformersTextEmbedder
      (384-dim) -> PineconeEmbeddingRetriever (reads the same store, top_k=k) -> passages
      (source + text + score). A wire label notes the query wiring
      `text_embedder.embedding -> retriever.query_embedding`. Off to the side, a config switch box:
      `public_retrieve` reads `config.retrieval_source` ("remote" -> this Pinecone query pipeline;
      else -> local FAISS), with the agent's `retrieve` tool unchanged above the switch.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/rag/embeddings.py`: `embed`, `cosine_sim`, `EMBED_MODEL_ID =
  "sentence-transformers/all-MiniLM-L6-v2"` (384-dim).
- `medassist/rag/faiss_store.py`: `build_index`, `search` over `faiss.IndexFlatIP(384)`.
- `medassist/rag/retrieve.py`: `retrieve(query, k=5)`, `get_index`/`set_index`, and
  `public_retrieve(query, k=5)` (the routing seam already exists from video 4).
- `medassist/agent/graph.py`: the semantic `retrieve` tool in `DEFAULT_TOOLS` (built on
  `public_retrieve`), with the keyword `file_search` superseded.
- `medassist/config.py`: `get_settings()` returning `Settings`.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `medassist/rag/remote.py` exposing:
  - `EMBED_DIM = 384` and reuse of `from medassist.rag.embeddings import EMBED_MODEL_ID` (the SAME
    model the local store uses, so the remote store dimension matches).
  - `build_document_store() -> PineconeDocumentStore`: `PineconeDocumentStore(index=s.pinecone_index,
    metric="cosine", dimension=EMBED_DIM, spec={"serverless": {"region": s.pinecone_region, "cloud":
    s.pinecone_cloud}})`, reading the index/region/cloud from `get_settings()` and
    `PINECONE_API_KEY` from the env (the integration reads it).
  - `build_indexing_pipeline(document_store) -> Pipeline`: `DocumentSplitter(split_by="sentence",
    split_length=4)` -> `SentenceTransformersDocumentEmbedder(model=EMBED_MODEL_ID)` ->
    `DocumentWriter(document_store=document_store)`, wired `pipe.connect("splitter","embedder")` and
    `pipe.connect("embedder","writer")`.
  - `build_query_pipeline(document_store) -> Pipeline`:
    `SentenceTransformersTextEmbedder(model=EMBED_MODEL_ID)` ->
    `PineconeEmbeddingRetriever(document_store=document_store)`, wired
    `pipe.connect("text_embedder.embedding","retriever.query_embedding")`.
  - `build_remote_index(texts, sources, document_store=None) -> PineconeDocumentStore`: wraps each
    text as `Document(content=t, meta={"source": src})`, runs the indexing pipeline, returns the store.
  - `remote_retrieve(query, k=5, document_store=None) -> list[dict]`: runs the query pipeline
    (`pipe.run({"text_embedder": {"text": query}, "retriever": {"top_k": k}})`), maps each returned
    Document to `{"source", "text", "score"}` (same shape the local `retrieve` returns).
- `medassist/config.py` gains the remote fields: `retrieval_source` (`MEDASSIST_RETRIEVAL`, default
  "local"), `pinecone_index` (default "medassist-public"), `pinecone_region` (default "us-east-1"),
  `pinecone_cloud` (default "aws"), and `pinecone_api_key` from the env.
- `medassist/rag/retrieve.py` `public_retrieve` now routes: when `get_settings().retrieval_source ==
  "remote"` it lazily imports `medassist.rag.remote` and calls `remote.remote_retrieve(query, k=k)`;
  otherwise it calls the local `retrieve(query, k=k)`. (The routing seam may already exist from video
  4; this video makes the remote branch real.)
- The graph, the `retrieve` tool, the tools list, memory, and guardrails are UNCHANGED. `after/app/`
  remains a FULL runnable copy of the whole package, not a patch.

These map to the DoD V-rows for video 5:
- V5.1: `rag/remote.py` builds a `PineconeDocumentStore` (cosine, 384-dim, serverless) and the Haystack
  indexing pipeline (splitter -> `SentenceTransformersDocumentEmbedder` -> `DocumentWriter`).
- V5.2: `remote_retrieve(query, k=5)` uses the query pipeline (`SentenceTransformersTextEmbedder` ->
  `PineconeEmbeddingRetriever`, `top_k=k`).
- V5.3: `config` selects retrieval source for the public corpus (`MEDASSIST_RETRIEVAL`;
  `public_retrieve` routes on it).
- V5.4: test (Pinecone + Haystack mocked) returns fixture passages with no live calls.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - A local index does not scale; a managed remote store does (and the privacy line):
- Slide 1: "Our retrieval lives on one laptop" - the hook. The FAISS index is in-process and rebuilt
  every start; nobody else can query it.
- Slide 2: The problem felt - a public medical library should be shared, always-on, and scalable. A
  local index is none of those for a team or a hosted app.
- Slide 3: The concept + diagram - move the PUBLIC corpus to a managed remote store. Presents
  `local-vs-remote-store.mmd`. Draw the privacy line: public references can live in the cloud, PII
  (uploaded patient files) stays local (video 6).
- Slide 4: Bridge into the build - we will index the public corpus into Pinecone with Haystack and
  query it from anywhere, behind the SAME retrieve tool.

Group 2 - Haystack remote RAG: two pipelines, one config switch:
- Slide 5: "Indexing and querying are two pipelines" - the hook. One writes vectors in; one reads
  them out. Both use the same 384-dim model so the vectors line up.
- Slide 6: The problem felt - we must not change the agent or the retrieve tool just to change where
  the corpus lives. The switch belongs in config.
- Slide 7: The concept + diagram - the Haystack indexing pipeline (splitter -> doc embedder -> writer
  -> Pinecone) and query pipeline (text embedder -> retriever <- Pinecone). Presents
  `haystack-pinecone-pipelines.mmd`. `public_retrieve` routes local vs remote on `config`.
- Slide 8: Bridge into the build - we write `rag/remote.py`, add the Pinecone fields to config, and
  flip `MEDASSIST_RETRIEVAL=remote` to serve the public corpus from the cloud with no graph change.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_5/before/notebooks/remote-pinecone-haystack.ipynb`
- **After notebook (solved)**:    `module_3/video_5/after/notebooks/remote-pinecone-haystack.ipynb`
- **Before app (full copy)**:     `module_3/video_5/before/app/`  (== video 4 after/app)
- **After app (full copy)**:      `module_3/video_5/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install haystack-ai/pinecone-haystack/sentence-transformers, imports, getpass, fixture docs) | 4 min | Code (runnable) |
| Section 1: Concept A - Local index vs managed remote store + the privacy line (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - Haystack two pipelines + config routing (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app remote.py + config + public_retrieve routing) + wrap-up | 5 min | Live app code + bridge |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `remote-pinecone-haystack.ipynb`. Setup cells (0 to 4) are fully runnable in BOTH the
before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy
fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each `# None` cell is
preceded by a short markdown lead-in and an HTML-comment narration cue. To teach the remote store
without a live Pinecone key, the notebook builds the SAME Haystack pipeline shape over an
InMemoryDocumentStore in the isolated demos, and the app-build cells show the real Pinecone code that
goes into `after/app/rag/remote.py`.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Going Remote with Pinecone and Haystack

Our agent retrieves by meaning, but the index lives in one Python process and is rebuilt on every
start. That is fine on a laptop and wrong for a public medical library that a whole team or a hosted
app should query. In this notebook we move the PUBLIC corpus to a managed remote vector store with
Haystack and Pinecone, and we draw a line: public references can live in the cloud, but PII stays
local.

What we cover:
1. Why a local index does not scale or share, what a managed remote store gives us, and the privacy
   line between public references and PII.
2. Haystack remote RAG: an indexing pipeline and a query pipeline over a Pinecone store, both using
   the same 384-dim model, with a config switch that routes public retrieval local vs remote and
   leaves the agent and its retrieve tool unchanged.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

We install Haystack, the Pinecone integration, and sentence-transformers, import the pieces, and set
up a tiny fixture corpus. We read a Pinecone key with getpass if you have one, but the demos below use
an in-memory store and a mocked Pinecone, so a live key is optional. In the real app the model is the
same all-MiniLM-L6-v2 the local FAISS store uses (384-dim), so vectors line up across stores.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q haystack-ai==2.30.2 pinecone-haystack==6.2.0 pinecone==9.1.0 sentence-transformers==5.6.0
```

## Cell 3 - Code: Imports + getpass (RUNNABLE in before and after)

```python
import os
from getpass import getpass

from haystack import Document, Pipeline
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter

# The same embedding model the local FAISS store uses (384-dim), so both stores share one vector space.
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384

# The remote demos mock Pinecone, so a live key is optional here. In the app PINECONE_API_KEY is read
# from the environment by the integration.
if not os.environ.get("PINECONE_API_KEY"):
    try:
        os.environ["PINECONE_API_KEY"] = getpass("Paste your Pinecone API key (hidden, optional): ")
    except Exception:
        pass
```

## Cell 4 - Code: Fixture public-corpus passages (RUNNABLE in before and after)

```python
# A tiny stand-in for the public medical corpus, so we can index and query without the full dataset.
# In MedAssist these passages come from the MedQA textbooks in assets/medical_textbooks/.
PUBLIC_PASSAGES = [
    ("A normal resting heart rate for adults is 60 to 100 beats per minute.", "Cardiology"),
    ("Insulin lowers blood glucose by promoting cellular uptake of glucose.", "Endocrinology"),
    ("Tachycardia means a faster-than-normal heart rate, above 100 bpm at rest.", "Cardiology"),
]
texts = [t for t, _ in PUBLIC_PASSAGES]
sources = [s for _, s in PUBLIC_PASSAGES]
print(f"{len(texts)} fixture passages ready.")
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (our index lives on one laptop)

```markdown
## Section 1 - A local index does not scale; a managed remote store does

Our FAISS index is built in-process and rebuilt every time the app starts. Only this one process can
query it. For a public medical library that a team or a hosted app should share, that is the wrong
home: we want a persistent, always-on, scalable store that many clients can query, and we only want to
index it once.

<!-- on camera: point out that build_index runs at startup and the index dies with the process. That is the pain for a shared public corpus. -->
```

## Cell 6 - Code: Concept A Beat 1 - the local index is per-process (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (not a teaching `# None`). It shows
that a local index is just an in-process object that does not persist or share.

```python
local_index = {"vectors": "(in this process only)", "rebuilt_on_start": True, "shared": False}
print("Local FAISS index:")
for k, v in local_index.items():
    print(f"  {k}: {v}")
print("\nNothing outside this process can query it, and it is gone when the process exits.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (local vs remote store + privacy line)

```markdown
A local index and a managed remote store solve different problems. The local FAISS index is in-process,
rebuilt each start, single-machine. A managed remote store (Pinecone serverless) is persistent, shared,
always-on, and scalable, indexed once and queried from anywhere. Crucially there is a privacy line:
PUBLIC medical references may live in the cloud, but PII (a patient's uploaded file) must stay local,
which is video 6.

<!-- DIAGRAM: see local-vs-remote-store.mmd. Walk LEFT (local FAISS, one laptop, rebuilt) vs RIGHT (Pinecone serverless, persistent, shared) with the privacy boundary between them. -->

[View diagram](video_5/diagrams/local-vs-remote-store.mmd)
```

- Diagram slug: `local-vs-remote-store.mmd`
- Diagram path: `plans/module3/video_5/diagrams/local-vs-remote-store.mmd`
- Description: A side-by-side. LEFT "Local FAISS": one laptop box with an in-process IndexFlatIP(384)
  rebuilt on every start, reachable only from that process, no sharing. RIGHT "Managed remote (Pinecone
  serverless)": a cloud box holding a persistent cosine 384-dim index, queried from many clients,
  always-on, indexed once. A dividing "privacy boundary" line: PUBLIC references may cross to the
  cloud; PII / uploaded files stay LEFT (video 6). Note: the same 384-dim all-MiniLM-L6-v2 model embeds
  both sides so vectors line up.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us prove a remote-style store works WITHOUT any cloud account. We build the exact Haystack pipeline
shape over an InMemoryDocumentStore: index a few passages, then query them with the same 384-dim model.
The store class is the only thing that will change when we go to Pinecone.

<!-- on camera: fill this live. Index the fixture passages into an in-memory store with a Haystack pipeline. Same shape as the remote one. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
from haystack.document_stores.in_memory import InMemoryDocumentStore

# Same pipeline shape we will use for Pinecone; only the store class differs.
store = InMemoryDocumentStore(embedding_similarity_function="cosine")
docs = [Document(content=t, meta={"source": s}) for t, s in PUBLIC_PASSAGES]

index_pipe = Pipeline()
index_pipe.add_component("embedder", SentenceTransformersDocumentEmbedder(model=EMBED_MODEL_ID))
index_pipe.add_component("writer", DocumentWriter(document_store=store))
index_pipe.connect("embedder", "writer")
index_pipe.run({"embedder": {"documents": docs}})
print("Indexed", store.count_documents(), "passages into the in-memory store.")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (the same passages, Pinecone in the app)

```markdown
Now the real thing in MedAssist. In after/app/rag/remote.py the SAME pipeline writes to a Pinecone
serverless store instead of an in-memory one: build_document_store makes a cosine, 384-dim serverless
index, and build_remote_index indexes the public passages into it. The model and the wiring are
identical to the demo; only the store changes.

<!-- on camera: this is the after/app remote.py indexing path. Stress EMBED_MODEL_ID is the same 384-dim model the local store uses, so dimension matches. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app remote.py indexing path):

```python
from medassist.config import get_settings
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

def build_document_store():
    s = get_settings()
    return PineconeDocumentStore(
        index=s.pinecone_index,
        metric="cosine",
        dimension=EMBED_DIM,                       # must match all-MiniLM-L6-v2 (384)
        spec={"serverless": {"region": s.pinecone_region, "cloud": s.pinecone_cloud}},
    )

def build_indexing_pipeline(document_store):
    pipe = Pipeline()
    pipe.add_component("splitter", DocumentSplitter(split_by="sentence", split_length=4))
    pipe.add_component("embedder", SentenceTransformersDocumentEmbedder(model=EMBED_MODEL_ID))
    pipe.add_component("writer", DocumentWriter(document_store=document_store))
    pipe.connect("splitter", "embedder")
    pipe.connect("embedder", "writer")
    return pipe

def build_remote_index(texts, sources, document_store=None):
    document_store = document_store or build_document_store()
    docs = [Document(content=t, meta={"source": src}) for t, src in zip(texts, sources)]
    build_indexing_pipeline(document_store).run({"splitter": {"documents": docs}})
    return document_store
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (query without touching the agent)

```markdown
## Section 2 - Haystack remote RAG: two pipelines, one config switch

Indexing put vectors in; now we need to read them out for a question, and we need the agent and its
retrieve tool to stay exactly the same whether the corpus is local or remote. So querying is its own
Haystack pipeline, and the choice of store lives in config, not in the graph.

<!-- on camera: the agent's retrieve tool must not know or care where the corpus lives. The switch belongs in config. -->
```

## Cell 13 - Code: Concept B Beat 1 - the contract the agent depends on (RUNNABLE, not # None)

```python
# The retrieve tool only depends on this result shape, not on where the passages came from.
RETRIEVE_CONTRACT = {"source": "str (textbook title)", "text": "str (passage)", "score": "float"}
print("retrieve() returns a list of dicts shaped like:")
for k, v in RETRIEVE_CONTRACT.items():
    print(f"  {k}: {v}")
print("\nLocal or remote, the tool gets the same shape, so the graph never changes.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (two pipelines + config switch)

```markdown
Here is the whole remote RAG: two Haystack pipelines sharing one Pinecone store. The indexing pipeline
splits, embeds, and writes. The query pipeline embeds the question and retrieves the nearest passages.
Both use the same 384-dim model. A config switch (public_retrieve reading config.retrieval_source)
chooses local FAISS or this remote pipeline, leaving the agent's retrieve tool untouched.

<!-- DIAGRAM: see haystack-pinecone-pipelines.mmd. Top: indexing (splitter -> doc embedder -> writer -> Pinecone). Bottom: query (text embedder -> retriever <- Pinecone). Side: config switch. -->

[View diagram](video_5/diagrams/haystack-pinecone-pipelines.mmd)
```

- Diagram slug: `haystack-pinecone-pipelines.mmd`
- Diagram path: `plans/module3/video_5/diagrams/haystack-pinecone-pipelines.mmd`
- Description: Two Haystack pipelines sharing one PineconeDocumentStore. INDEXING (top): Documents ->
  DocumentSplitter -> SentenceTransformersDocumentEmbedder (384-dim) -> DocumentWriter ->
  PineconeDocumentStore. QUERY (bottom): query string -> SentenceTransformersTextEmbedder (384-dim) ->
  PineconeEmbeddingRetriever (reads the same store, top_k=k) -> passages (source + text + score). Wire
  label on the query side: text_embedder.embedding -> retriever.query_embedding. A config switch box:
  public_retrieve reads config.retrieval_source ("remote" -> this query pipeline; else -> local FAISS),
  with the agent's retrieve tool unchanged above the switch.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us build and run the QUERY pipeline in isolation against the in-memory store we filled earlier,
returning the same source/text/score shape the retrieve tool expects. We wire the text embedder's
embedding output into the retriever's query_embedding input, then map the returned Documents to dicts.

<!-- on camera: fill this live. text embedder -> retriever, wired text_embedder.embedding -> retriever.query_embedding; run with the question and top_k. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever

query_pipe = Pipeline()
query_pipe.add_component("text_embedder", SentenceTransformersTextEmbedder(model=EMBED_MODEL_ID))
query_pipe.add_component("retriever", InMemoryEmbeddingRetriever(document_store=store))
query_pipe.connect("text_embedder.embedding", "retriever.query_embedding")

result = query_pipe.run({"text_embedder": {"text": "what is a fast heart rate?"}, "retriever": {"top_k": 2}})
passages = [
    {"source": d.meta.get("source", "public"), "text": d.content, "score": float(d.score or 0.0)}
    for d in result["retriever"]["documents"]
]
for p in passages:
    print(f"[{p['source']}] {p['text']}  (score={p['score']:.3f})")
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (remote_retrieve + config routing)

```markdown
The real query path in after/app/rag/remote.py is the same shape, but the retriever is the
PineconeEmbeddingRetriever over the Pinecone store. Then retrieve.py public_retrieve routes: with
config.retrieval_source == "remote" it calls remote.remote_retrieve; otherwise the local FAISS
retrieve. Flipping MEDASSIST_RETRIEVAL=remote serves the public corpus from the cloud with no change to
the graph or the retrieve tool.

<!-- on camera: this is the after/app remote.py query path plus the public_retrieve switch. Note remote is imported lazily so the package imports without the Haystack stack on the path. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app remote.py query path + the routing seam):

```python
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever

def build_query_pipeline(document_store):
    pipe = Pipeline()
    pipe.add_component("text_embedder", SentenceTransformersTextEmbedder(model=EMBED_MODEL_ID))
    pipe.add_component("retriever", PineconeEmbeddingRetriever(document_store=document_store))
    pipe.connect("text_embedder.embedding", "retriever.query_embedding")
    return pipe

def remote_retrieve(query, k=5, document_store=None):
    document_store = document_store or build_document_store()
    pipe = build_query_pipeline(document_store)
    result = pipe.run({"text_embedder": {"text": query}, "retriever": {"top_k": k}})
    return [
        {"source": (d.meta or {}).get("source", "public"),
         "text": d.content,
         "score": float(d.score) if d.score is not None else 0.0}
        for d in result["retriever"]["documents"]
    ]

# In rag/retrieve.py, public_retrieve gains the remote branch (graph and tool unchanged):
def public_retrieve(query, k=5):
    if get_settings().retrieval_source == "remote":
        from medassist.rag import remote          # lazy: package imports without the Haystack stack
        return remote.remote_retrieve(query, k=k)
    return retrieve(query, k=k)                    # local FAISS (video 4)
```

## Cell 19 - Code: Confirm the config switch routes (RUNNABLE, not # None)

A small runnable proof that the routing seam picks remote vs local from config, with both retrievers
stubbed so there is no live call.

```python
def public_retrieve_demo(query, retrieval_source, k=5):
    if retrieval_source == "remote":
        return [{"source": "remote-store", "text": f"remote passage for {query}", "score": 0.9}]
    return [{"source": "local-faiss", "text": f"local passage for {query}", "score": 0.8}]

print("remote ->", public_retrieve_demo("heart rate", "remote")[0]["source"])
print("local  ->", public_retrieve_demo("heart rate", "local")[0]["source"])
```

## Cell 20 - Markdown: Wrap-up and bridge to Video 6

```markdown
## Wrap-up

MedAssist's PUBLIC corpus can now live in a managed remote vector store. We added
medassist/rag/remote.py (build_document_store, build_indexing_pipeline, build_query_pipeline,
build_remote_index, remote_retrieve) using Haystack over a Pinecone serverless index, with the SAME
384-dim all-MiniLM-L6-v2 model the local store uses. We added the Pinecone fields to config and made
public_retrieve route local vs remote on MEDASSIST_RETRIEVAL. The agent, the graph, and the retrieve
tool did not change at all.

A few things worth keeping in mind:
- The store dimension must match the embedding model (384). If you ever change the embedding model,
  recreate the index, or the distances become meaningless.
- Pinecone serverless idles to near-zero compute, so the first query after idle can take a couple of
  seconds (a cold start) before settling to tens of milliseconds.
- For real bulk loads, batch upserts and consider Pinecone's S3 import; namespaces partition tenants.
  This managed, in-account direction is exactly what the Bedrock Knowledge Base epilogue builds on.
- The privacy line is the point: PUBLIC references can live remote; anything with PII stays local.

Next video: users will want to ask about their own files, which may carry PII. We add a Gradio upload
that indexes attached files into a LOCAL store (rag/local_upload.py retrieve_local) and give the agent
a SECOND retrieve tool, so the agent has retrieve (public, possibly remote) and retrieve_local
(private, always local).
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (move the public corpus to a managed remote store with Haystack + Pinecone; config switch routes local vs remote; the agent and retrieve tool are unchanged; public references can live remote, PII stays local)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`remote.py` `build_document_store`, `build_indexing_pipeline`, `build_query_pipeline`, `build_remote_index`, `remote_retrieve`; config `retrieval_source`/`pinecone_index`/`pinecone_region`/`pinecone_cloud`; `public_retrieve` routing; `EMBED_MODEL_ID`; `retrieve`)
- [ ] Colab setup: install haystack-ai/pinecone-haystack/sentence-transformers + imports + getpass + fixture, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`local-vs-remote-store.mmd`, `haystack-pinecone-pipelines.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and proof demos (cells 6, 13, 19) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (InMemoryDocumentStore, no MedAssist app, no Pinecone); Beat 4 advances MedAssist (remote.py + public_retrieve routing)
- [ ] Beat 4 references the prior app artifact by exact name (`EMBED_MODEL_ID`, `get_settings`, `public_retrieve`, `retrieve` from video 4)
- [ ] app_artifact_in / app_artifact_out stated (in = local-FAISS retrieve/public_retrieve + EMBED_MODEL_ID + config + retrieve tool; out = rag/remote.py + config remote fields + public_retrieve remote branch; graph unchanged)
- [ ] Slides outline present (two groups: local vs remote store + privacy line; Haystack two pipelines + config switch)
- [ ] All dataset ids verified (public corpus = MedQA / MedRAG/textbooks from assets/medical_textbooks/; notebook uses a fixture + mocked Pinecone, no live key)
- [ ] All library versions pinned to web-verified current stable (haystack-ai 2.30.2, pinecone-haystack 6.2.0, pinecone 9.1.0, sentence-transformers 5.6.0)
- [ ] Recording timing reasonable for one video (~33 min, within 20-40)
- [ ] Bridges to next video in wrap-up (local-file-upload: Gradio upload -> local index, second retrieve tool)
- [ ] before/app == video 4 after/app, byte-for-byte (local FAISS retrieval; semantic retrieve tool)
- [ ] after/app is a FULL runnable copy with rag/remote.py added, config remote fields added, and public_retrieve routing; graph/tools unchanged

# RESEARCH VALIDATED (June 2026)

1. https://haystack.deepset.ai/integrations/pinecone-document-store - PineconeDocumentStore(index, metric="cosine", dimension, spec={"serverless": {"region": "us-east-1", "cloud": "aws"}}); PINECONE_API_KEY read from env; default serverless spec is us-east-1. Confirms build_document_store's call shape.
2. https://docs.haystack.deepset.ai/docs/pineconedenseretriever - PineconeEmbeddingRetriever needs a Text Embedder in the query pipeline and a Document Embedder in the indexing pipeline; accepts top_k and filters. Confirms the query pipeline shape and remote_retrieve's top_k.
3. https://docs.haystack.deepset.ai/docs/pipelines - indexing pipeline is splitter -> SentenceTransformersDocumentEmbedder -> DocumentWriter; query pipeline is text embedder -> retriever, wired text_embedder.embedding -> retriever.query_embedding. Basis for build_indexing_pipeline / build_query_pipeline.
4. https://docs.pinecone.io/guides/index-data/create-an-index - the index dimension and metric must match the embedding model; mismatched dimensions silently produce garbage; cosine is standard for normalized vectors. Justifies EMBED_DIM = 384 and metric="cosine".
5. https://docs.haystack.deepset.ai/docs/sentencetransformerstextembedder - Pipeline.run() triggers warm_up() which downloads the model from Hugging Face on first use; the default model is all-mpnet-base-v2, so the model must be set explicitly to all-MiniLM-L6-v2 (384-dim). Basis for the Colab first-run note and EMBED_MODEL_ID.
6. https://docs.haystack.deepset.ai/docs/inmemorydocumentstore - InMemoryDocumentStore + InMemoryEmbeddingRetriever give the same Haystack pipeline shape with no external service, so the isolated demo teaches the mechanic without a Pinecone key. Basis for Beat 3 cells 9 and 16.
7. https://medium.com/@ayushgoelar/configuration-driven-rag-40ae4f19f5a5 - configuration-driven RAG selects components (including the store) per config rather than hardcoding; an env var switches the storage engine without code change. Justifies public_retrieve routing on config.retrieval_source (MEDASSIST_RETRIEVAL).
8. https://www.pinecone.io/blog/serverless/ - Pinecone serverless indexes idle to near-zero compute, so the first query after idle can take 2-5 seconds (cold start) before settling to tens of milliseconds. Basis for the wrap-up take-home.
9. https://www.accountablehq.com/post/pii-in-healthcare-what-it-is-examples-and-compliance-best-practices - in healthcare, PII (names, MRNs, etc.) becomes PHI under HIPAA when combined with clinical data and must be protected; sensitive data should not be sent to third-party services. Basis for the public-vs-PII privacy line.
