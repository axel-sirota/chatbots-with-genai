# Module 3 Video 5: Going Remote with Pinecone and Haystack - Cell-by-Cell Plan

sub_folders: [app, notebooks, slides]
slug: remote-pinecone-haystack

## Context

By the start of this video MedAssist is a full LangGraph react agent (Module 2) that does real LOCAL
RAG (Module 3 videos 1 to 4). It can turn text into vectors (`medassist/rag/embeddings.py` ->
`embed()`, `cosine_sim()`, video 2), store and search the medical corpus in a FAISS index
(`medassist/rag/faiss_store.py` -> `build_index()`, `search()`, video 3), and the agent answers FROM
retrieved passages with citations because video 4 swapped the keyword `file_search` for a semantic
`retrieve` tool in `medassist.agent.graph.DEFAULT_TOOLS`. The agent calls that tool through
`medassist/rag/retrieve.py` -> `public_retrieve(query, k)`, which in video 4 ALWAYS resolves to the
local FAISS index.

But that local index lives on ONE laptop and is rebuilt from scratch on every start. That is fine for
a demo, and it does not scale to a shared, always-on public library that a team queries together. For
the PUBLIC medical corpus the better home is a managed, persistent, serverless vector store. This
video moves the public corpus into Pinecone, using Haystack to build the indexing and query pipelines,
and makes `public_retrieve` ROUTE between the local FAISS store and the remote Pinecone store on a
config switch (`config.retrieval_source`, env `MEDASSIST_RETRIEVAL`). The agent and its `retrieve`
tool do not change shape at all; only where `public_retrieve` reads from changes.

The privacy line we draw, and keep for the rest of the module: PUBLIC reference material (textbooks)
can live in the remote store; PII (a patient's uploaded file) NEVER leaves the machine and stays in
the local FAISS index (video 6). So the config switch is not just an optimization, it is the seam that
separates public-remote from private-local retrieval.

The key insight the learner leaves with: a retrieval backend is swappable behind one stable interface.
Because video 4 routed the agent through `public_retrieve`, we can move the public corpus to a managed
serverless store WITHOUT touching the graph, the tools, memory, guardrails, or the Gradio respond
path. Haystack expresses indexing and querying as small component pipelines (a directed graph of
components wired with `pipe.connect(...)`); Pinecone serverless gives an always-on, persistent,
shared index we build once and query from anywhere. The same 384-dim `all-MiniLM-L6-v2` model embeds
on BOTH the indexing and the query side so vectors land in the same space and match the store
dimension.

**Coordination with Video 4**: `before/app/` for this video equals `after/app/` of video 4,
byte-for-byte. It contains `medassist/rag/embeddings.py` (`embed`, `cosine_sim`, `EMBED_MODEL_ID`),
`medassist/rag/faiss_store.py` (`build_index`, `search`, `Index`, `DEFAULT_CORPUS_DIR`),
`medassist/rag/retrieve.py` (`retrieve`, `get_index`, `set_index`, and `public_retrieve` that ALWAYS
returns local in video 4), and the agent in `medassist/agent/graph.py` whose `DEFAULT_TOOLS` already
carries the semantic `retrieve` tool (backed by `public_retrieve`). `app_artifact_in` of this video
equals `app_artifact_out` of video 4 (`medassist.rag.retrieve.public_retrieve` over the local FAISS
index; `medassist.agent.graph.retrieve` in `DEFAULT_TOOLS`).

**Coordination with Video 6**: this video hands forward `medassist/rag/remote.py` (the Pinecone +
Haystack indexing and query pipelines and `remote_retrieve`), the extended `medassist/config.py`
(`retrieval_source`, `pinecone_index`, `pinecone_region`, `pinecone_cloud`, `PINECONE_API_KEY`), and a
`public_retrieve` that now routes local-vs-remote on config. Video 6 adds a SECOND, separate retrieval
path: a Gradio upload that indexes attached files into a LOCAL-ONLY store (`rag/local_upload.py`,
`retrieve_local`), so the agent ends up with two tools, one private-local and one public (which this
video made remote-capable). The public-vs-PII line drawn here is exactly what justifies video 6
keeping uploads local.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in the epilogue/deploy work). Restart the Colab
  runtime if the install bumps a pinned numpy, then re-run the setup cells.
- **LLM**: OpenAI gpt-4o-mini per the manifest, expressed as the LiteLLM string `openai/gpt-4o-mini`
  and routed to LangGraph by `graph._model_string()` (inherited from Module 2, unchanged this video).
  No model call is needed to teach the remote store; the agent answer at the end uses the inherited
  call layer.
- **Library choices**: NEW this video are `haystack-ai==2.30.2` and `pinecone-haystack==6.2.0`
  (pulls `pinecone==9.1.0`). Reused: `sentence-transformers==5.6.0` (the same `all-MiniLM-L6-v2`
  embedder Haystack will load), `faiss-cpu` (the local store from video 3), plus the inherited agent
  stack (`langgraph`, `langchain-openai`, `litellm`). Import paths verified current:
  `from haystack import Document, Pipeline`; `from haystack.components.embedders import
  SentenceTransformersDocumentEmbedder, SentenceTransformersTextEmbedder`;
  `from haystack.components.preprocessors import DocumentSplitter`;
  `from haystack.components.writers import DocumentWriter`;
  `from haystack_integrations.document_stores.pinecone import PineconeDocumentStore`;
  `from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever`.
- **Dataset / source choices**: the SAME MedQA 18-textbook public corpus referenced from repo-root
  `assets/medical_textbooks/` (never copied). The notebook indexes a tiny in-cell set of public
  passages into Pinecone so the demo is fast and free; the test uses mocked Pinecone (no live calls).
- **App artifact**: carried IN = `medassist.rag.retrieve.public_retrieve` (local-only) and
  `medassist.agent.graph.retrieve` in `DEFAULT_TOOLS`, `medassist.rag.embeddings.EMBED_MODEL_ID`,
  `medassist.config.get_settings`. Produced OUT = `medassist.rag.remote` (`build_document_store`,
  `build_indexing_pipeline`, `build_query_pipeline`, `build_remote_index`, `remote_retrieve`),
  `medassist.config` extended with `retrieval_source` + Pinecone settings, and
  `medassist.rag.retrieve.public_retrieve` now ROUTING local-vs-remote on `config.retrieval_source`.
- **Diagram index**:
  - Diagram slug: `local_index_does_not_scale.mmd`
  - Diagram path: `plans/module3/video_5/diagrams/local_index_does_not_scale.mmd`
  - Description: the felt-pain picture. LEFT: one laptop holding the local FAISS index, labeled
    "rebuilt from scratch on every start, tied to this one machine". A second laptop and a server next
    to it each show their OWN separate, out-of-sync copy (or no copy at all), with a red note "every
    machine re-embeds the whole corpus; nothing is shared or persistent". The public textbook corpus
    icon is duplicated awkwardly across the machines. RIGHT (greyed, "coming this video"): one managed
    Pinecone serverless store in the cloud holding the public corpus ONCE, with all three clients
    drawing an arrow to the same store, labeled "index once, query from anywhere, always on". Visual
    point: a local index does not scale to a shared, always-on public library.
  - Diagram slug: `haystack_pinecone_pipelines.mmd`
  - Diagram path: `plans/module3/video_5/diagrams/haystack_pinecone_pipelines.mmd`
  - Description: the two Haystack pipelines as component graphs feeding ONE Pinecone store. TOP
    (indexing pipeline): public passages as Haystack Documents -> `DocumentSplitter` (split_by
    sentence) -> `SentenceTransformersDocumentEmbedder` (all-MiniLM-L6-v2, 384-dim) ->
    `DocumentWriter` -> arrow into the `PineconeDocumentStore` (cosine, 384-dim, serverless aws
    us-east-1). Each arrow is a `pipe.connect(...)` edge: `splitter -> embedder`,
    `embedder -> writer`. BOTTOM (query pipeline): a user query string -> `SentenceTransformersTextEmbedder`
    (SAME 384-dim model) -> `PineconeEmbeddingRetriever(document_store=store, top_k=k)` reading FROM
    the same store -> top-k Documents back, each mapped to {source, text, score}. A connecting edge
    label `text_embedder.embedding -> retriever.query_embedding`. A side note: SAME embedding model on
    both sides so vectors match the store dimension. Visual point: Haystack pipelines are small
    directed graphs of components; the store is the shared persistent backend.
  - Diagram slug: `public_retrieve_routing.mmd`
  - Diagram path: `plans/module3/video_5/diagrams/public_retrieve_routing.mmd`
  - Description: the config seam, drawn as a router. The agent's `retrieve` tool (UNCHANGED) calls
    `medassist.rag.retrieve.public_retrieve(query, k)`. Inside, a diamond checks
    `config.retrieval_source` (env `MEDASSIST_RETRIEVAL`). Branch "local" (default) -> `retrieve()` ->
    `faiss_store.search` over the local FAISS index. Branch "remote" -> `remote.remote_retrieve` ->
    the Pinecone query pipeline. Both branches return the SAME result shape {source, text, score}. A
    separate, walled-off lane on the side shows PII / uploaded files always going to the LOCAL store
    only (labeled "video 6, never routed remote"), to make the privacy line explicit. Visual point:
    one stable interface, two backends chosen by config; public can go remote, PII stays local.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `medassist/rag/embeddings.py`: `embed(texts, normalize=...)`, `cosine_sim(a, b)`, and the shared
  `EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"` (384-dim). (video 2)
- `medassist/rag/faiss_store.py`: `build_index()`, `search(index, query, k)` returning
  `{source, text, score}`, the `Index` dataclass, `DEFAULT_CORPUS_DIR`. (video 3)
- `medassist/rag/retrieve.py`: `retrieve(query, k)`, `get_index()`, `set_index()`, and
  `public_retrieve(query, k)` that in video 4 ALWAYS returns `retrieve(query, k)` (local only).
  (video 4)
- `medassist/agent/graph.py`: the react agent; `DEFAULT_TOOLS` carries the semantic `retrieve` tool
  whose body calls `retrieve_mod.public_retrieve`. (video 4)
- `medassist/config.py`: `get_settings()` -> `Settings` with `model_id`, `openai_api_key`,
  `serper_api_key` (Module 2 shape; no Pinecone fields yet).

What `after/app/` must add this video:
- New module `medassist/rag/remote.py` (the whole remote RAG layer; this is the after/app delta):
  - `EMBED_DIM = 384` constant (the store dimension must match the embedding model). (supports V5.1)
  - `build_document_store() -> PineconeDocumentStore`: `PineconeDocumentStore(index=s.pinecone_index,
    metric="cosine", dimension=EMBED_DIM, spec={"serverless": {"region": s.pinecone_region,
    "cloud": s.pinecone_cloud}})`, reading the index name and serverless region from
    `config.get_settings()`; `PINECONE_API_KEY` is read from the environment by the integration.
    (realizes V5.1)
  - `build_indexing_pipeline(document_store) -> Pipeline`: `DocumentSplitter(split_by="sentence",
    split_length=4)` -> `SentenceTransformersDocumentEmbedder(model=EMBED_MODEL_ID)` ->
    `DocumentWriter(document_store=document_store)`, wired `pipe.connect("splitter","embedder")` and
    `pipe.connect("embedder","writer")`. (realizes V5.1)
  - `build_remote_index(texts, sources, document_store=None) -> PineconeDocumentStore`: wraps each
    `(text, source)` as `Document(content=t, meta={"source": src})`, runs the indexing pipeline via
    `pipe.run({"splitter": {"documents": docs}})`, returns the store. (realizes V5.1)
  - `build_query_pipeline(document_store) -> Pipeline`: `SentenceTransformersTextEmbedder(model=
    EMBED_MODEL_ID)` -> `PineconeEmbeddingRetriever(document_store=document_store)`, wired
    `pipe.connect("text_embedder.embedding","retriever.query_embedding")`. (realizes V5.2)
  - `remote_retrieve(query, k=5, document_store=None) -> list[dict]`: runs the query pipeline with
    `pipe.run({"text_embedder": {"text": query}, "retriever": {"top_k": k}})`, maps each returned
    `Document` to `{"source": d.meta.get("source","public"), "text": d.content, "score":
    float(d.score) if d.score is not None else 0.0}`. (realizes V5.2)
- Edit `medassist/config.py`:
  - Add `DEFAULT_RETRIEVAL_SOURCE = "local"`, `DEFAULT_PINECONE_INDEX = "medassist-public"`,
    `DEFAULT_PINECONE_REGION = "us-east-1"`, `DEFAULT_PINECONE_CLOUD = "aws"`.
  - Extend `Settings` with `retrieval_source`, `pinecone_api_key`, `pinecone_index`,
    `pinecone_region`, `pinecone_cloud`, and read them in `get_settings()` (env `MEDASSIST_RETRIEVAL`,
    `PINECONE_API_KEY`, `MEDASSIST_PINECONE_INDEX`, `MEDASSIST_PINECONE_REGION`,
    `MEDASSIST_PINECONE_CLOUD`). All optional so the package still imports with no env. (realizes V5.3)
- Edit `medassist/rag/retrieve.py`:
  - `public_retrieve(query, k=5)` now branches: if `get_settings().retrieval_source == "remote"`,
    lazily `from medassist.rag import remote` and return `remote.remote_retrieve(query, k=k)`;
    otherwise return the local `retrieve(query, k)`. The lazy import keeps the package importable
    WITHOUT the Haystack/Pinecone stack on the path. (realizes V5.3)
- Light unit test `tests/unit/test_rag_remote.py` (Pinecone + Haystack mocked, no live calls):
  `remote_retrieve` maps fixture Documents to the result shape and passes `top_k` through;
  `build_document_store` is built cosine, 384-dim, serverless; `public_retrieve` routes to remote when
  `MEDASSIST_RETRIEVAL=remote` and stays local by default. (realizes V5.4)
- The agent (`medassist/agent/graph.py`) and the Gradio `respond` path (`medassist/app.py`) are
  UNCHANGED this video: the agent's `retrieve` tool still calls the local-only `retrieve_mod.retrieve`
  function, NOT `public_retrieve`. The rewiring of the tool body to `public_retrieve` (so the agent
  can actually read from Pinecone) lands in Video 6, alongside the second `retrieve_local` tool. This
  video only builds and proves `public_retrieve`'s routing in isolation (V5.3, V5.4); V5.5's "- [ ]"
  on-camera check demonstrates that routing directly (e.g. a notebook cell calling `public_retrieve`
  or `remote_retrieve` after flipping `MEDASSIST_RETRIEVAL=remote`), not through the shipped agent.

app_artifact_in: medassist.rag.retrieve.public_retrieve (local-only), medassist.agent.graph.retrieve in DEFAULT_TOOLS, medassist.rag.embeddings.EMBED_MODEL_ID, medassist.config.get_settings
app_artifact_out: medassist.rag.remote (build_document_store, build_indexing_pipeline, build_query_pipeline, build_remote_index, remote_retrieve), medassist.config extended (retrieval_source + Pinecone settings), medassist.rag.retrieve.public_retrieve routing local-vs-remote on config.retrieval_source

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept,
plus a hook, a take-home, and a bridge.

- Slide 1 (hook): "Our RAG works. It just lives on one laptop." One line: the local FAISS index is
  rebuilt on every start and is tied to this machine, so it cannot back a shared, always-on public
  library.
- Slide 2 (problem felt, Concept A): a local index does not scale or share. Every machine re-embeds
  the whole corpus, the copies drift, nothing is persistent. Carries the
  `local_index_does_not_scale` diagram. State the privacy line up front: public references can live in
  a managed store; anything with PII stays local.
- Slide 3 (Concept B, Haystack + Pinecone pipelines): move the PUBLIC corpus to a managed serverless
  store. Haystack expresses the work as two small component pipelines: an indexing pipeline (split,
  embed, write) and a query pipeline (embed the query, retrieve). The same 384-dim model embeds on
  both sides so vectors match the store dimension. Carries the `haystack_pinecone_pipelines` diagram.
- Slide 4 (Concept C, the config seam): `public_retrieve` routes local-vs-remote on
  `config.retrieval_source`. The agent's `retrieve` tool, the graph, memory, guardrails, and the
  Gradio UI never change; only where the public corpus is read from changes. PII never routes here.
  Carries the `public_retrieve_routing` diagram.
- Slide 5 (take-home): production concerns for a remote store. Pinecone serverless is eventually
  consistent (a freshly upserted vector takes a short time to become query-able), the index must be
  "ready" before upserts, cost is per read/write unit and namespaces multiply it, and if you ever
  change the embedding model you MUST reindex because the store dimension is fixed. Keep
  `PINECONE_API_KEY` in the environment, never in code.
- Slide 6 (bridge): the public corpus now lives in a managed remote store, selectable by config, while
  the seam keeps PII local. Next (Video 6) we add a Gradio upload that indexes a user's own files into
  a LOCAL-only store, giving the agent two retrieval tools: private-local and public (now remote).

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_5/before/notebooks/remote_pinecone_haystack.ipynb`
- **After notebook (solved)**:    `module_3/video_5/after/notebooks/remote_pinecone_haystack.ipynb`
- **Before app (full copy)**:     `module_3/video_5/before/app/`  (== video 4 after/app)
- **After app (full copy)**:      `module_3/video_5/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_5/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install haystack-ai + pinecone-haystack, imports, keys) | 4 min | Code (runnable) |
| Section 1: Concept A - a local index does not scale or share | 8 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept B - Haystack + Pinecone indexing and query pipelines | 13 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept C - route public_retrieve on config (after/app delta) | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 4: Wrap-up, production take-homes, bridge to local uploads | 3 min | Markdown + run by hand |
| **Total** | **~37 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `remote_pinecone_haystack`. The before copy ships every teaching code cell as a
bare `# None`; the after copy fills each one with the runnable reference shown below under "after fill".
Setup cells (installs, imports, keys) are fully runnable in BOTH copies.

## Cell 0 - Markdown: Title and Overview

```markdown
# Cloud MedAssist Video 5: Going Remote with Pinecone and Haystack

MedAssist already does real local RAG: video 4 gave the agent a semantic `retrieve` tool that answers
from passages in a local FAISS index and cites the source. But that index lives on one laptop and is
rebuilt from scratch every time the app starts. That does not scale to a shared, always-on public
library. In this notebook we move the PUBLIC medical corpus into Pinecone, a managed serverless vector
store, using Haystack to build the indexing and query pipelines, and we make the agent's public
retrieval ROUTE between local FAISS and remote Pinecone with a single config switch. The line we draw,
and keep: public references can live in the cloud; PII stays local.

**Learning objectives**
- Feel the gap: a local FAISS index is rebuilt on every start and tied to one machine, so it cannot
  back a shared, persistent, always-on public library.
- Build the remote store with Haystack: an indexing pipeline (split, embed, write) and a query
  pipeline (embed the query, retrieve) over a Pinecone serverless index, using the SAME 384-dim
  all-MiniLM-L6-v2 model on both sides so vectors match the store dimension.
- Route `public_retrieve` between local and remote on `config.retrieval_source`, so the agent, the
  graph, memory, guardrails, and the Gradio UI never change; only where the public corpus is read
  from does. PII never routes remote.

MedAssist answers are informational, not diagnostic. Moving the public corpus to a managed store does
not change that; it only changes WHERE the public references live, and the privacy seam keeps anything
with PII on the local machine.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This video adds two libraries: `haystack-ai` (the pipeline framework) and `pinecone-haystack` (the
Pinecone integration, which also pulls the `pinecone` client). We reuse the same
`sentence-transformers` model from video 2 so the remote vectors match the local ones. We load two
keys with getpass: the OpenAI key (for the agent at the end) and the Pinecone key (read from the
environment by the Haystack integration). If the install bumps numpy, restart the Colab runtime and
re-run these setup cells.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# New this video: haystack-ai (pipelines) and pinecone-haystack (the Pinecone integration, pulls the
# pinecone client). Reused: sentence-transformers (the same 384-dim embedder) and faiss-cpu (local).
# Pinned to current stable verified for this slice.
!pip install -q "haystack-ai==2.30.2" "pinecone-haystack==6.2.0" \
                "sentence-transformers==5.6.0" "faiss-cpu"
# If numpy was upgraded above, Colab may ask you to restart the runtime: do it, then re-run from here.
```

## Cell 3 - Code: Imports + OpenAI and Pinecone keys (runnable in before and after)

```python
import os
import getpass

from haystack import Document, Pipeline
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.writers import DocumentWriter
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever

# The shared embedding model from video 2: same model on both sides so dims match the store (384).
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384

# Load keys with getpass so nothing secret is typed into a cell. The Haystack Pinecone integration
# reads PINECONE_API_KEY from the environment automatically; the agent reads OPENAI_API_KEY.
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")
os.environ["PINECONE_API_KEY"] = getpass.getpass("Pinecone API Key: ")

print("Setup complete. Haystack + Pinecone integration imported; embedding model id ready.")
```

## Cell 4 - Markdown: Concept A Beat 1 - Problem (the local index does not scale)

```markdown
## Section 1: A local index does not scale or share

Our local FAISS index is great on one laptop, but look at what it costs us. It is rebuilt from scratch
every time the app starts (`get_index()` calls `build_index()` on first use), it lives only in this
process's memory, and a second machine has no access to it at all: it would have to re-embed the whole
corpus itself. For a shared, always-on public library that a whole team queries, that is the wrong
shape. Let us feel it by timing how long a from-scratch build of just a few passages takes, then
imagining that across the full corpus and across every machine and every restart.

<!-- on camera: stress that this rebuild happens on EVERY start, on EVERY machine. Nothing is shared. -->
```

## Cell 5 - Code: Concept A Beat 1 - runnable naive example (NOT # None, it runs)

```python
# Feel the rebuild cost: embedding even a handful of passages from scratch takes real time, and this
# happens on every start, on every machine, with no sharing or persistence.
import time
from sentence_transformers import SentenceTransformer

PUBLIC_PASSAGES = [
    ("Cardiology", "A normal resting heart rate for adults ranges from 60 to 100 beats per minute."),
    ("Endocrine",  "Hypertension means persistently elevated blood pressure, often 130/80 mmHg or higher."),
    ("Endocrine",  "Type 2 diabetes is managed with diet, exercise, and medications that lower blood glucose."),
    ("Pulmonary",  "Asthma is a chronic inflammatory airway disease that causes wheezing and shortness of breath."),
]
texts = [t for _, t in PUBLIC_PASSAGES]

t0 = time.time()
encoder = SentenceTransformer(EMBED_MODEL_ID)   # cold load + embed, same as the app's build_index()
_ = encoder.encode(texts, normalize_embeddings=True)
print(f"From-scratch embed of {len(texts)} passages took {time.time() - t0:.1f}s.")
print("Now multiply that by the full corpus, by every restart, by every machine. Nothing is shared.")
```

## Cell 6 - Markdown: Concept A Beat 2 - Diagram (local does not scale)

```markdown
<!-- DIAGRAM: local_index_does_not_scale -->

The diagram contrasts every machine holding its own from-scratch local index (no sharing, no
persistence) with one managed serverless store the public corpus lives in once and everyone queries.

[View diagram](diagrams/local_index_does_not_scale.mmd)

- Diagram slug: `local_index_does_not_scale.mmd`
- Diagram path: `plans/module3/video_5/diagrams/local_index_does_not_scale.mmd`
- Description: LEFT: one laptop with the local FAISS index, "rebuilt from scratch on every start, tied
  to this one machine"; a second laptop and a server each with their own separate out-of-sync copy,
  red note "every machine re-embeds the whole corpus; nothing shared or persistent". RIGHT (greyed,
  "coming this video"): one managed Pinecone serverless store holding the public corpus ONCE, all
  three clients arrow to the same store, "index once, query from anywhere, always on". Point: a local
  index does not scale to a shared, always-on public library.
```

## Cell 7 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: a shared store would be built once, then just queried

In isolation, picture the two halves of a remote store as plain dictionaries: an INDEX step that puts
passages in once, and a QUERY step that reads them back without re-embedding everything. No Pinecone,
no Haystack yet, just the shape: write once, read many, from a store that outlives the process.

<!-- on camera: this toy "store" is the shape we are about to make real with Pinecone. Build once, query many. -->
```

## Cell 8 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 8):
```python
# A toy "remote store" as a dict: index once, then query many times without rebuilding. Standalone.
shared_store = {}

def index_once(passages):
    for i, (source, text) in enumerate(passages):
        shared_store[i] = {"source": source, "text": text}   # written once, persists for all readers
    return len(shared_store)

def query_store(word):
    return [v for v in shared_store.values() if word.lower() in v["text"].lower()]

print("indexed:", index_once(PUBLIC_PASSAGES), "passages (once)")
for hit in query_store("heart"):
    print(" ->", hit["source"], "|", hit["text"])
# The store is built ONCE; any number of queries read from it without re-embedding. That persistence
# and sharing is exactly what a managed serverless vector store gives us, at real scale.
```

## Cell 9 - Markdown: Concept A Beat 4 - app-build lead-in

```markdown
### Where this lands in MedAssist: a config field that selects the public retrieval source

In the app, the choice of WHERE the public corpus lives becomes a config field. We extend
`medassist/config.py` with `retrieval_source` (env `MEDASSIST_RETRIEVAL`, default "local") plus the
Pinecone settings (`pinecone_index`, `pinecone_region`, `pinecone_cloud`, `pinecone_api_key`). Nothing
routes on it yet; this is the switch Concept C will read. It defaults to "local" so the app behaves
exactly like video 4 until we flip it.

<!-- on camera: we are adding the dial now; we wire what it controls in Concept C. Default stays local. -->
```

## Cell 10 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 10; this IS the after/app config.py delta):
```python
# medassist/config.py: add the public-corpus retrieval source and the Pinecone settings. Read from
# env, all optional, so the package still imports with no environment set. Defaults keep behavior local.
import os
from dataclasses import dataclass

DEFAULT_RETRIEVAL_SOURCE = "local"          # "local" = FAISS; "remote" = Pinecone + Haystack
DEFAULT_PINECONE_INDEX = "medassist-public"
DEFAULT_PINECONE_REGION = "us-east-1"
DEFAULT_PINECONE_CLOUD = "aws"

@dataclass(frozen=True)
class Settings:
    model_id: str
    openai_api_key: str | None
    serper_api_key: str | None
    retrieval_source: str
    pinecone_api_key: str | None
    pinecone_index: str
    pinecone_region: str
    pinecone_cloud: str

def get_settings():
    return Settings(
        model_id=os.environ.get("MEDASSIST_MODEL_ID", "openai/gpt-4o-mini"),
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        serper_api_key=os.environ.get("SERPER_API_KEY"),
        retrieval_source=os.environ.get("MEDASSIST_RETRIEVAL", DEFAULT_RETRIEVAL_SOURCE),
        pinecone_api_key=os.environ.get("PINECONE_API_KEY"),
        pinecone_index=os.environ.get("MEDASSIST_PINECONE_INDEX", DEFAULT_PINECONE_INDEX),
        pinecone_region=os.environ.get("MEDASSIST_PINECONE_REGION", DEFAULT_PINECONE_REGION),
        pinecone_cloud=os.environ.get("MEDASSIST_PINECONE_CLOUD", DEFAULT_PINECONE_CLOUD),
    )

print("retrieval_source default:", get_settings().retrieval_source)   # 'local' until we flip it
```

## Cell 11 - Markdown: Concept B Beat 1 - Problem (we need a managed store and a way to fill it)

```markdown
## Section 2: Build the remote store with Haystack pipelines over Pinecone

We want the public corpus in a managed serverless store, but a vector store is empty until we put
vectors in it, and we need to read them back the same way we wrote them. That is two jobs: an INDEXING
pipeline that splits the passages, embeds them, and writes them to the store, and a QUERY pipeline that
embeds the user's question and retrieves the nearest passages. The trap: if the two sides use different
embedding models, the query vector and the stored vectors live in different spaces and the dimension
will not even match the store. Haystack lets us express each job as a small pipeline of components; we
will use the SAME 384-dim model on both sides.

<!-- on camera: two pipelines, one store. Same embedding model both sides or the dimensions will not match. -->
```

## Cell 12 - Markdown: Concept B Beat 2 - Diagram (the two Haystack pipelines)

```markdown
<!-- DIAGRAM: haystack_pinecone_pipelines -->

The diagram shows the indexing pipeline (split, embed, write) and the query pipeline (embed the query,
retrieve) as component graphs, both connected to one Pinecone serverless store, with the same 384-dim
model on each side.

[View diagram](diagrams/haystack_pinecone_pipelines.mmd)

- Diagram slug: `haystack_pinecone_pipelines.mmd`
- Diagram path: `plans/module3/video_5/diagrams/haystack_pinecone_pipelines.mmd`
- Description: TOP (indexing): Documents -> DocumentSplitter (split_by sentence) ->
  SentenceTransformersDocumentEmbedder (all-MiniLM-L6-v2, 384-dim) -> DocumentWriter -> into
  PineconeDocumentStore (cosine, 384-dim, serverless aws us-east-1); edges are pipe.connect: splitter
  -> embedder, embedder -> writer. BOTTOM (query): query string -> SentenceTransformersTextEmbedder
  (SAME 384-dim model) -> PineconeEmbeddingRetriever(document_store, top_k=k) reading FROM the same
  store -> top-k Documents back -> mapped to {source, text, score}; edge label
  text_embedder.embedding -> retriever.query_embedding. Side note: same model both sides so vectors
  match the store dimension. Point: Haystack pipelines are small directed graphs of components; the
  store is the shared persistent backend.
```

## Cell 13 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: a two-component Haystack pipeline wired with connect()

Before we touch Pinecone, let us see what a Haystack pipeline IS, in isolation: add named components,
wire them with `pipe.connect("from", "to")`, then run it. We will build a trivial splitter-only
pipeline over one Document so the mechanic is clear: components are nodes, `connect` makes the edges,
`run` pushes data through. (In a pipeline the embedders warm up automatically on run.)

<!-- on camera: a Haystack pipeline is a tiny graph. add_component = node, connect = edge, run = go. -->
```

## Cell 14 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 14):
```python
# A minimal Haystack pipeline: one DocumentSplitter, wired and run. Standalone, no Pinecone.
demo_pipe = Pipeline()
demo_pipe.add_component("splitter", DocumentSplitter(split_by="sentence", split_length=4))
# (only one component here, so nothing to connect; connect() is how we add edges between components)
doc = Document(content="Asthma causes wheezing. It is a chronic airway disease. Inhalers help.")
out = demo_pipe.run({"splitter": {"documents": [doc]}})
print("split into", len(out["splitter"]["documents"]), "passages:")
for d in out["splitter"]["documents"]:
    print(" -", d.content)
# A pipeline is a graph of named components; run() pushes data through. Next we add the embedder and a
# writer to make a real INDEXING pipeline into Pinecone, and a separate QUERY pipeline to read it back.
```

## Cell 15 - Markdown: Concept B Beat 4 - app-build lead-in

```markdown
### Land it in MedAssist: the remote module (store + indexing + query + remote_retrieve)

Now the real `medassist/rag/remote.py`. `build_document_store()` makes a `PineconeDocumentStore`
(cosine, 384-dim, serverless aws/us-east-1, name from config; `PINECONE_API_KEY` read from env).
`build_indexing_pipeline()` wires splitter -> `SentenceTransformersDocumentEmbedder` -> `DocumentWriter`.
`build_query_pipeline()` wires `SentenceTransformersTextEmbedder` -> `PineconeEmbeddingRetriever`.
`build_remote_index(texts, sources)` runs the indexing pipeline over Documents, and
`remote_retrieve(query, k)` runs the query pipeline and maps each returned Document to the SAME
{source, text, score} shape the local store uses. Same 384-dim model on both sides.

<!-- on camera: same result shape as faiss_store.search, so the agent's retrieve tool cannot tell the difference. -->
```

## Cell 16 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 16; this IS the after/app rag/remote.py core):
```python
# medassist/rag/remote.py: Pinecone store + Haystack indexing/query pipelines + remote_retrieve.
from medassist.config import get_settings

EMBED_DIM = 384  # must match all-MiniLM-L6-v2 and the store dimension

def build_document_store():
    """Pinecone serverless store for the public corpus (cosine, 384-dim). Name/region from config."""
    s = get_settings()
    return PineconeDocumentStore(
        index=s.pinecone_index, metric="cosine", dimension=EMBED_DIM,
        spec={"serverless": {"region": s.pinecone_region, "cloud": s.pinecone_cloud}},
    )

def build_indexing_pipeline(document_store):
    """splitter -> SentenceTransformersDocumentEmbedder -> DocumentWriter."""
    pipe = Pipeline()
    pipe.add_component("splitter", DocumentSplitter(split_by="sentence", split_length=4))
    pipe.add_component("embedder", SentenceTransformersDocumentEmbedder(model=EMBED_MODEL_ID))
    pipe.add_component("writer", DocumentWriter(document_store=document_store))
    pipe.connect("splitter", "embedder")
    pipe.connect("embedder", "writer")
    return pipe

def build_query_pipeline(document_store):
    """SentenceTransformersTextEmbedder -> PineconeEmbeddingRetriever (same 384-dim model)."""
    pipe = Pipeline()
    pipe.add_component("text_embedder", SentenceTransformersTextEmbedder(model=EMBED_MODEL_ID))
    pipe.add_component("retriever", PineconeEmbeddingRetriever(document_store=document_store))
    pipe.connect("text_embedder.embedding", "retriever.query_embedding")
    return pipe

def build_remote_index(texts, sources, document_store=None):
    document_store = document_store or build_document_store()
    docs = [Document(content=t, meta={"source": src}) for t, src in zip(texts, sources)]
    build_indexing_pipeline(document_store).run({"splitter": {"documents": docs}})
    return document_store

def remote_retrieve(query, k=5, document_store=None):
    """Top-k public passages from Pinecone, mapped to {source, text, score} like the local store."""
    document_store = document_store or build_document_store()
    result = build_query_pipeline(document_store).run(
        {"text_embedder": {"text": query}, "retriever": {"top_k": k}}
    )
    return [
        {"source": (d.meta or {}).get("source", "public"), "text": d.content,
         "score": float(d.score) if d.score is not None else 0.0}
        for d in result["retriever"]["documents"]
    ]
```

## Cell 17 - Markdown: Concept B take-home note (gotchas)

```markdown
Two gotchas worth knowing now. First, the embedding model MUST be the same 384-dim model on both the
indexing and the query side; if the dimensions differ, the store rejects the vectors and queries fail,
and if you ever switch models you have to reindex from scratch because the store dimension is fixed.
Second, Pinecone serverless is EVENTUALLY CONSISTENT: a freshly upserted vector takes a short while to
become query-able, and a brand-new index has to reach "ready" status before it accepts writes, so a
query run immediately after indexing can come back empty until the store catches up.
```

## Cell 18 - Markdown: Concept C Beat 1 - Problem (the store exists but the agent never uses it)

```markdown
## Section 3: Route public retrieval on config, without touching the agent

We have a remote store and a `remote_retrieve` that returns the same shape as the local search. But the
agent still only ever reads local: video 4's `public_retrieve` always calls the local `retrieve`. We
do NOT want to edit the agent, the graph, the tools, memory, guardrails, or the Gradio path to switch
backends; that would ripple through everything. The fix is to make the ONE function the agent already
goes through, `public_retrieve`, choose its backend by config. And the PII line must hold: only the
PUBLIC corpus is ever eligible for the remote branch; uploaded private files (video 6) always stay
local.

<!-- on camera: the agent calls public_retrieve. We change only what public_retrieve reads from. -->
```

## Cell 19 - Markdown: Concept C Beat 2 - Diagram (the config routing seam)

```markdown
<!-- DIAGRAM: public_retrieve_routing -->

The diagram shows public_retrieve as a router: a config check sends public queries to the local FAISS
search or the remote Pinecone query pipeline, both returning the same shape, while PII always stays
local.

[View diagram](diagrams/public_retrieve_routing.mmd)

- Diagram slug: `public_retrieve_routing.mmd`
- Diagram path: `plans/module3/video_5/diagrams/public_retrieve_routing.mmd`
- Description: the agent's retrieve tool (UNCHANGED) calls public_retrieve(query, k). Inside, a diamond
  checks config.retrieval_source (env MEDASSIST_RETRIEVAL). Branch "local" (default) -> retrieve() ->
  faiss_store.search over the local FAISS index. Branch "remote" -> remote.remote_retrieve -> the
  Pinecone query pipeline. Both branches return the SAME {source, text, score}. A walled-off side lane
  shows PII / uploaded files always going to the LOCAL store only ("video 6, never routed remote").
  Point: one stable interface, two backends chosen by config; public can go remote, PII stays local.
```

## Cell 20 - Markdown: Concept C Beat 3 - isolated demo lead-in

```markdown
### Isolated demo: a backend selected by a config string

The routing itself is a tiny dispatch. In isolation, write a function that reads a "source" string and
calls one of two stand-in backends that return the SAME shape. Same idea we apply to the real
`public_retrieve`, no app yet. The point: callers do not change when the backend does, because the
return shape is identical.

<!-- on camera: the caller is blind to the backend. Same return shape is what makes the swap invisible. -->
```

## Cell 21 - Code: Concept C Beat 3 - isolated demo (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 21):
```python
# A config-selected backend: two stand-ins with the SAME return shape, chosen by a string. Standalone.
def local_backend(q, k):
    return [{"source": "Cardiology", "text": "heart rate 60-100 bpm (local)", "score": 0.9}][:k]

def remote_backend(q, k):
    return [{"source": "Cardiology", "text": "heart rate 60-100 bpm (remote)", "score": 0.9}][:k]

def route(q, k=5, source="local"):
    return remote_backend(q, k) if source == "remote" else local_backend(q, k)

print("local: ", route("safe heart rate", source="local"))
print("remote:", route("safe heart rate", source="remote"))
# The caller gets the same shape either way; only the "source" string decides which backend ran. That
# is exactly how public_retrieve will pick local FAISS vs remote Pinecone.
```

## Cell 22 - Markdown: Concept C Beat 4 - app-build lead-in (the after/app delta)

```markdown
### Land it in MedAssist: public_retrieve routes local-vs-remote on config

Now the real change in `after/app/`. In `medassist/rag/retrieve.py`, `public_retrieve` reads
`get_settings().retrieval_source`: if it is "remote", it lazily imports `medassist.rag.remote` and
returns `remote.remote_retrieve(query, k)`; otherwise it returns the local `retrieve(query, k)`. The
lazy import means the package still imports cleanly even without the Haystack/Pinecone stack installed.
The agent's `retrieve` tool, the graph, memory, guardrails, and the Gradio UI are all untouched: they
still call `public_retrieve` and get the same shape back. Flip `MEDASSIST_RETRIEVAL=remote` and the
public corpus answers come from Pinecone.

<!-- on camera: one branch in one function. Then run_agent answers from remote, with nothing else changed. -->
```

## Cell 23 - Code: Concept C Beat 4 - app build (# None in before)

```python
# None
```

After fill (after/notebooks reference for Cell 23; this IS the after/app retrieve.py delta + run):
```python
# medassist/rag/retrieve.py: public_retrieve now routes on config. Lazy import keeps the package
# importable without the Haystack/Pinecone stack on the path.
from medassist.config import get_settings

def public_retrieve(query, k=5):
    """Public-corpus retrieval. config.retrieval_source == 'remote' -> Pinecone; else local FAISS.
    Same {source, text, score} either way. Private uploads (video 6) are never routed here."""
    if get_settings().retrieval_source == "remote":
        from medassist.rag import remote   # lazy: only needed on the remote branch
        return remote.remote_retrieve(query, k=k)
    return retrieve(query, k=k)

# Index a few public passages into Pinecone, flip to remote, then ask the agent. The retrieve tool and
# the whole agent are unchanged; only public_retrieve's backend changed.
from medassist.rag import remote
remote.build_remote_index(texts, [s for s, _ in PUBLIC_PASSAGES])   # write once to the remote store
os.environ["MEDASSIST_RETRIEVAL"] = "remote"

from medassist.agent.graph import run_agent
print(run_agent("what is a safe resting heart rate?"))
# The agent calls retrieve -> public_retrieve -> (remote) Pinecone, and answers from the remote
# passages, citing the source, exactly as it did from the local index. Backend swapped, behavior same.
```

## Cell 24 - Markdown: Wrap-up and bridge (Section 4)

```markdown
## Wrap-up: MedAssist's public corpus now lives in a managed remote store

We moved the public medical corpus off the single laptop into Pinecone, a managed serverless vector
store, built with two Haystack pipelines: an indexing pipeline (split, embed, write) and a query
pipeline (embed the query, retrieve), using the same 384-dim model on both sides. Then we made
`public_retrieve` route local-vs-remote on `config.retrieval_source`, so the agent, the graph, memory,
guardrails, and the Gradio UI never changed; only where the public corpus is read from did. And the
seam keeps the privacy line: only the public corpus is eligible for remote; PII never routes there.

Production take-homes for a remote vector store:
- Use the SAME embedding model on both sides; if dimensions differ the store rejects the vectors, and
  changing models forces a full reindex because the store dimension is fixed.
- Pinecone serverless is eventually consistent: a freshly upserted vector takes a short time to become
  query-able, and a new index must be "ready" before it accepts writes; do not query right after a
  bulk index and expect everything immediately.
- Cost is per read and write unit, and namespaces multiply it; keep the public corpus in one namespace
  and reuse the index rather than rebuilding it.
- Keep PINECONE_API_KEY in the environment, never in code, and never put PII in the remote store.

Next video: users will want to ask about their OWN files, which may carry PII and must never leave the
machine. Video 6 adds a Gradio upload that indexes attached files into a LOCAL-only store
(`rag/local_upload.py`, `retrieve_local`), giving the agent two retrieval tools: a private-local one
for uploads and the public one we just made remote-capable. The privacy line we drew here is exactly
what makes that split correct.
```

# VERIFICATION CHECKLIST

- [x] Video title and learning objectives clear (Cell 0)
- [x] App Delta states before/app contents and the after/app additions, by exact artifact name
      (rag/remote.py build_document_store/build_indexing_pipeline/build_query_pipeline/
      build_remote_index/remote_retrieve; config retrieval_source + Pinecone settings; retrieve.py
      public_retrieve routing on config.retrieval_source)
- [x] Colab setup: install (Cell 2) + imports + keys (Cell 3), all runnable
- [x] Every concept has all 4 beats (A: Cells 4-10, B: Cells 11-16, C: Cells 18-23)
- [x] Every concept has a diagram placeholder (local_index_does_not_scale, haystack_pinecone_pipelines,
      public_retrieve_routing), each indexed in Context with slug, path, and description
- [x] Every teaching code cell is a bare `# None` in the before copy (Cells 8, 10, 14, 16, 21, 23);
      after-fill references provided for the solved copy
- [x] Beat 3 is an isolated demo (Cells 8, 14, 21); Beat 4 advances MedAssist (Cells 10, 16, 23)
- [x] Beat 4 references the prior app artifact by exact name (medassist.config.get_settings/Settings,
      medassist.rag.embeddings.EMBED_MODEL_ID, medassist.rag.retrieve.public_retrieve / retrieve,
      medassist.agent.graph.run_agent, faiss_store.search shape)
- [x] app_artifact_in / app_artifact_out stated (App Delta section)
- [x] Slides outline present (6 slides, before/slides only)
- [x] Public corpus referenced from repo-root assets/medical_textbooks/, never copied; a tiny in-cell
      passage set indexes the remote demo; tests mock Pinecone (no live calls)
- [x] Library versions pinned to web-verified current stable (haystack-ai==2.30.2,
      pinecone-haystack==6.2.0 -> pinecone==9.1.0, sentence-transformers==5.6.0, faiss-cpu)
- [x] Recording timing reasonable for one video (~37 min)
- [x] Bridges to next video in wrap-up (Video 6 local file upload; second retrieve tool)
- [x] before/app of video 5 equals after/app of video 4, byte-for-byte (recorded in Context and App
      Delta); app_artifact_in of video 5 equals app_artifact_out of video 4

# RESEARCH VALIDATED (June 2026)

1. https://haystack.deepset.ai/integrations/pinecone-document-store - the current Pinecone-Haystack
   integration (Haystack 2.30): PineconeDocumentStore from haystack_integrations.document_stores.pinecone
   and PineconeEmbeddingRetriever from haystack_integrations.components.retrievers.pinecone; the store
   takes metric, dimension, and a serverless spec with cloud and region.
2. https://pypi.org/project/pinecone-haystack/ - pinecone-haystack 6.2.0 (released May 8, 2026) is the
   current release of the integration; it pulls the pinecone client; install with pip alongside
   haystack-ai. Confirms the pinned versions for this slice.
3. https://docs.haystack.deepset.ai/docs/creating-pipelines - Haystack pipelines are directed
   multigraphs of components: add_component names a node, pipe.connect("from","to") makes an edge, and
   pipe.run pushes data through; the same recipe builds both indexing and query pipelines.
4. https://docs.haystack.deepset.ai/docs/documentsplitter - DocumentSplitter splits documents with
   split_by in {function,page,passage,period,word,line,sentence} and split_length / split_overlap;
   confirms DocumentSplitter(split_by="sentence", split_length=4) used in the indexing pipeline.
5. https://docs.haystack.deepset.ai/docs/sentencetransformerstextembedder - SentenceTransformersTextEmbedder
   turns a query string into a vector with a Sentence Transformers model; it must be the SAME model as
   the document embedder so the query and stored vectors share the space and dimension (384).
6. https://medium.com/building-a-haystack-custom-component-step-by-step - in a Haystack pipeline a
   component's warm_up (model load) runs automatically on pipeline.run; only standalone component use
   needs an explicit warm_up() call.
7. https://community.pinecone.io/t/pinecone-takes-about-2-3-minutes-for-upsert-vector-to-be-available-for-query/ -
   Pinecone is eventually consistent: an upserted vector takes a short time (often a couple of minutes)
   to become query-able, so a query immediately after indexing can return empty; the take-home gotcha.
8. https://community.pinecone.io/t/how-soon-after-creating-an-index-can-i-do-an-upsert/ - a new index
   must reach "ready" status before it accepts upserts; the time varies by size and type.
9. https://www.pinecone.io/learn/manage-serverless-costs-with-read-units/ - Pinecone serverless cost is
   measured in read and write units per operation; combined with the namespace multiplier, this is the
   cost axis to keep in mind (one namespace per public index, reuse rather than rebuild).
10. https://tianpan.co/notes/2024-embedding-models-in-production-index-drift - embedding-model drift: if
    the embedding model changes, the existing index becomes inconsistent and must be reindexed because
    the store dimension is fixed; motivates pinning one shared 384-dim model across local and remote.
11. https://sdk.pinecone.io/python/authentication - never hardcode the Pinecone API key; set
    PINECONE_API_KEY in the environment (getpass in Colab), which the Haystack integration reads
    automatically.
