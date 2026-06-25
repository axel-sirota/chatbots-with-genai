# Module 3 Video epilogue: Secure Retrieval with Bedrock Knowledge Bases - Cell-by-Cell Plan

slug: `bedrock-kb`
sub_folders: [app, notebooks, slides]

## Context

MedAssist at the end of Module 3 retrieves by meaning. The LangGraph react agent from Module 2 now
grounds its answers in real RAG: `medassist/rag/embeddings.py` (`embed`, `cosine_sim`) turns text
into 384-dim vectors with sentence-transformers `all-MiniLM-L6-v2`; `medassist/rag/faiss_store.py`
(`build_index`, `search`, `Index`) holds a local cosine FAISS index over the MedQA corpus;
`medassist/rag/retrieve.py` (`retrieve`, `public_retrieve`, `get_index`, `set_index`) is the thin call
the agent uses; `medassist/rag/remote.py` (`remote_retrieve`, `build_document_store`,
`build_query_pipeline`) adds a Pinecone + Haystack store for the public corpus;
`medassist/rag/local_upload.py` (`index_upload`, `retrieve_local`) indexes uploaded files locally;
and `medassist/config.py` `get_settings().retrieval_source` selects which store answers public-corpus
questions ("local" the on-disk FAISS index, "remote" the Pinecone store). The agent in
`medassist/agent/graph.py` exposes `retrieve` (public corpus) and `retrieve_local` (private uploads)
as tools in `DEFAULT_TOOLS`; the Gradio window from Module 1 is still the front end through
`medassist/app.py` `respond` and `app.demo`.

This epilogue does the SAME public-corpus retrieval the managed, secure way: the corpus lives in S3,
and an Amazon Bedrock Knowledge Base handles the chunking, embedding, indexing, and querying inside
the AWS account. Nothing runs on the local device. This is the path that fits HIPAA for medical data.

Because the public-corpus retrieval is already behind one switch (`public_retrieve` routing on
`config.retrieval_source`), pointing MedAssist at a Bedrock KB is a new retrieval backend plus a
config branch, not a rewrite of the agent. We add ONE module, `medassist/rag/bedrock_kb.py`, whose
`bedrock_retrieve(query, k)` returns the SAME `{"source", "text", "score"}` shape every other
retriever returns, by calling the `bedrock-agent-runtime` `retrieve` API against a Knowledge Base id.
We add a `"bedrock"` branch to `public_retrieve`. The LangGraph graph, the `retrieve` tool, mem0, and
the guardrails all run unchanged (DoD VE.2).

The key insight the learner leaves with: when you put retrieval behind a single source switch
(`public_retrieve` + `config.retrieval_source`), swapping in a managed in-account knowledge base is a
new backend that returns the same contract, not a new agent. The managed service owns the parts you
used to operate yourself (chunking, the embedding model, the vector index), and in return the data and
the retrieval stay inside your AWS account, which is what a medical team needs.

**Coordination with Video 9**: `before/app` of this epilogue equals `after/app` of video_9
byte-for-byte (the master reconciles this). It carries IN the exact artifacts video_9 produced:
`medassist.rag.retrieve.retrieve` / `public_retrieve` / `get_index` / `set_index`,
`medassist.rag.remote.remote_retrieve`, `medassist.rag.faiss_store.build_index` / `search` / `Index`,
`medassist.rag.embeddings.embed`, `medassist.config.get_settings` / `retrieval_source` /
`DEFAULT_RETRIEVAL_SOURCE`, `medassist.agent.graph.retrieve` (tool) / `retrieve_local` /
`DEFAULT_TOOLS` / `build_agent`, `medassist.app.respond` / `app.demo`. Beat 4 of every concept extends
these by their exact names; it never reinvents them. `app_artifact_in` of this epilogue equals
`app_artifact_out` of video_9.

**Coordination with Module 4**: this epilogue closes Module 3. Retrieval is now grounded, scored,
tuned, and (here) available the managed in-account way. It does not start Module 4's work
(fine-tuning helpers); it only names that the next module adds the small fine-tuned models.

**Key decisions:**
- **Environment**: local + Google Colab; this epilogue uses AWS Bedrock Knowledge Bases through boto3.
  No SageMaker. The Knowledge Base build (S3 upload, create KB, ingestion) is shown and explained; the
  app-code delta the learner ships is the `bedrock_retrieve` query path plus the config branch, which
  is what the unit layer tests with boto3 mocked.
- **LLM**: unchanged. The agent's chat model is still selected by config (the Module 2 LiteLLM path).
  This epilogue changes the RETRIEVAL backend, not the chat model. The Knowledge Base uses an AWS
  embedding model, `amazon.titan-embed-text-v2:0` (1024-dim, the KB default), to embed the corpus on
  ingestion; the app no longer manages the embedding model or the index on this path.
- **Library choices**: boto3 (the `bedrock-agent-runtime` client for `retrieve`, and `bedrock-agent`
  for creating the KB / data source / ingestion). `!pip install -q -U boto3` (current 1.43.34 ships
  both the `bedrock-agent` and `bedrock-agent-runtime` clients). The app's existing
  faiss / sentence-transformers / haystack / langgraph / gradio are unchanged and stay for the local
  and remote paths.
- **Credentials / region**: boto3 reads `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and
  `AWS_DEFAULT_REGION` from the environment; we keep the getpass habit from the OpenAI key, applied to
  the AWS credentials. The Knowledge Base must live in a covered Region for the HIPAA path.
- **Dataset / source choices**: the SAME MedQA 18-textbook corpus the local FAISS index uses,
  referenced from repo-root `assets/medical_textbooks/` (not copied). For the KB path the corpus is
  uploaded ONCE to S3; the KB ingests it from there. Tiny fixtures live under `tests/`.
- **App artifact**: carried IN = [retrieve, public_retrieve, get_index, set_index, remote_retrieve,
  build_index, search, Index, embed, get_settings, retrieval_source, DEFAULT_RETRIEVAL_SOURCE,
  graph.retrieve (tool), retrieve_local, DEFAULT_TOOLS, build_agent, respond, app.demo]; produced
  OUT = the SAME artifacts, PLUS new `medassist/rag/bedrock_kb.py` `bedrock_retrieve`, a `"bedrock"`
  branch in `rag/retrieve.public_retrieve`, and config additions (`DEFAULT_KB_ID` /
  `MEDASSIST_BEDROCK_KB_ID`, the AWS region). No agent / tool / memory / guardrail body is rewritten.
- **Diagram index** (one entry per concept, diagrams are the primary teaching device):
  - Diagram slug: `bedrock_kb_vs_self_hosted.mmd`
  - Diagram path: `plans/module3/video_epilogue/diagrams/bedrock_kb_vs_self_hosted.mmd`
  - Description: two columns. LEFT "self-hosted" (what Module 3 built): you write the chunker, you pick
    and run the embedding model (all-MiniLM-L6-v2, 384-dim), you build and host the index (local FAISS
    or Pinecone), and for Pinecone the data leaves your account. RIGHT "managed Bedrock Knowledge
    Base": you put the corpus in S3 and the KB does chunking, embedding (Titan, 1024-dim), indexing,
    and querying inside your AWS account. The boxes you operate shrink to just "S3 bucket + config".
    Annotate that both return the same `{source, text, score}` contract to MedAssist.
  - Diagram slug: `bedrock_kb_ingestion_flow.mmd`
  - Diagram path: `plans/module3/video_epilogue/diagrams/bedrock_kb_ingestion_flow.mmd`
  - Description: the corpus (and later the patient files) flowing into an S3 bucket, then a Bedrock
    Knowledge Base over that bucket running an ingestion job: split into chunks -> embed each chunk
    with amazon.titan-embed-text-v2:0 -> write vectors to the managed vector index (S3 Vectors). All of
    it sits inside a box labeled "your AWS account". A note: re-run the ingestion sync when the corpus
    changes; the KB returns up to 5 results by default.
  - Diagram slug: `bedrock_kb_trust_boundary.mmd`
  - Diagram path: `plans/module3/video_epilogue/diagrams/bedrock_kb_trust_boundary.mmd`
  - Description: the MedAssist agent's `retrieve` tool -> `public_retrieve` (config = "bedrock") ->
    `bedrock_kb.bedrock_retrieve` -> `bedrock-agent-runtime` Retrieve -> the Knowledge Base over S3.
    A trust boundary is drawn around S3, the Knowledge Base, the embedding model, and the vector index,
    labeled "your AWS account". An arrow to an outside third-party store (Pinecone) is crossed out.
    Labels: data encrypted at rest in-Region, model vendors have no access to your prompts or logs,
    Bedrock is HIPAA eligible, a signed AWS BAA is required, scope the KB service role to least
    privilege. This is the trust boundary VE.3 documents.

## App Delta

What `before/app/` already contains (== video_9 `after/app/`, byte-for-byte):
- `medassist/rag/embeddings.py` - `embed(texts, normalize=False)`, `cosine_sim(a, b)`, `EMBED_MODEL_ID`
  (`all-MiniLM-L6-v2`, 384-dim).
- `medassist/rag/faiss_store.py` - `build_index(corpus_dir)`, `search(index, query, k)`, the `Index`
  dataclass, `DEFAULT_CORPUS_DIR` (walks up to `assets/medical_textbooks/`).
- `medassist/rag/retrieve.py` - `retrieve(query, k)` over the local FAISS index (cached via
  `get_index` / `set_index`) and `public_retrieve(query, k)` that routes on
  `get_settings().retrieval_source` ("remote" -> `remote.remote_retrieve`, else local `retrieve`).
- `medassist/rag/remote.py` - the Pinecone + Haystack public-corpus store (`remote_retrieve`,
  `build_document_store`, `build_indexing_pipeline`, `build_query_pipeline`, `build_remote_index`).
- `medassist/rag/local_upload.py` - `index_upload(file_paths)`, `retrieve_local(query, k)` (private
  uploads, local only).
- `medassist/rag/eval.py` and `medassist/rag/tune.py` - DeepEval scoring and the tuning sweep.
- `medassist/config.py` - `get_settings()` returns `Settings(..., retrieval_source, pinecone_*)`;
  `DEFAULT_RETRIEVAL_SOURCE = "local"`; `retrieval_source` overridable via `MEDASSIST_RETRIEVAL`.
- `medassist/agent/graph.py` - the `retrieve` tool calls `retrieve_mod.public_retrieve`; the
  `retrieve_local` tool calls `local_upload_mod.retrieve_local`; both are in `DEFAULT_TOOLS`;
  `build_agent` / `run_agent` build the react agent.
- `medassist/app.py` - `respond(message, history)` drives the agent; `app.demo` is the Gradio UI; no
  auto-launch on import.

What `after/app/` must add this video (one new module + one config branch, no agent rewrite):
- New `medassist/rag/bedrock_kb.py`:
  - `bedrock_retrieve(query, k=5) -> list[dict]` builds a `bedrock-agent-runtime` client and calls
    `retrieve(knowledgeBaseId=<kb id from config>, retrievalQuery={"text": query},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}})`, then maps each
    `retrievalResults` item to `{"source": basename(item["location"]["s3Location"]["uri"]),
    "text": item["content"]["text"], "score": float(item.get("score", 0.0))}`. Same shape as
    `faiss_store.search` and `remote.remote_retrieve`, so callers do not change.
  - (Optional, documented helper, NOT on the agent path) `build_knowledge_base(...)` /
    `start_ingestion(...)` using the `bedrock-agent` client (`create_knowledge_base`,
    `create_data_source`, `start_ingestion_job`) so the KB build is reproducible from code; this is
    explained on camera but the agent only needs `bedrock_retrieve`.
- Edit `medassist/rag/retrieve.py` `public_retrieve` to add a `"bedrock"` branch BY EXACT NAME: if
  `get_settings().retrieval_source == "bedrock"`, lazily import `medassist.rag.bedrock_kb` and return
  `bedrock_kb.bedrock_retrieve(query, k=k)`; the existing "remote" and local branches are unchanged.
- Edit `medassist/config.py` to add the KB id and region settings: `DEFAULT_KB_ID` (None by default),
  read `MEDASSIST_BEDROCK_KB_ID` and the AWS region from the environment; `retrieval_source` may now be
  "local", "remote", or "bedrock".
- `medassist/agent/graph.py` (the `retrieve` tool), mem0, the guardrails, `build_agent`, `respond`, and
  `app.demo` are all UNCHANGED. They call `public_retrieve` by name; flipping config to "bedrock" is
  what re-points them, with no graph edit.
- `app_artifact_in` = [retrieve, public_retrieve, get_index, set_index, remote_retrieve, build_index,
  search, Index, embed, get_settings, retrieval_source, DEFAULT_RETRIEVAL_SOURCE, graph.retrieve
  (tool), retrieve_local, DEFAULT_TOOLS, build_agent, respond, app.demo]
- `app_artifact_out` = the SAME artifacts PLUS `bedrock_kb.bedrock_retrieve`, the `"bedrock"` branch in
  `public_retrieve`, and config `DEFAULT_KB_ID` / `MEDASSIST_BEDROCK_KB_ID` + region. No body rewrite.

This mirrors the DoD epilogue rows VE.1 (`rag/bedrock_kb.py` exposes a retrieve with the same contract,
backed by a Bedrock Knowledge Base over S3, selected by config), VE.2 (the agent's retrieve tool can
point at the Bedrock KB with no change to the graph, tools, memory, or guardrails; test with boto3
mocked returns fixture passages), and VE.3 (the HIPAA pieces documented: data and retrieval stay
in-account, BAA, encryption, access control; nothing runs on the local device).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Problem-first sequence (the
pain of operating your own retrieval, the managed alternative, building it over S3, the one-line
config switch, the trust boundary, the payoff):

- Slide 1: Title - "MedAssist Module 3 Epilogue: Secure Retrieval with Bedrock Knowledge Bases". One
  line: the same grounded retrieval, now managed and in-account, the path that fits HIPAA.
- Slide 2 (the pain): "We are operating a vector store by hand". Module 3 made us write the chunker,
  pick and run the embedding model, build the FAISS index (or push the corpus to Pinecone, which leaves
  the account). For regulated medical data, who runs it and where the data lives is the hard part.
  Felt problem, no code.
- Slide 3 (the managed alternative): "Let AWS run the retrieval, in your account". Carries the
  `bedrock_kb_vs_self_hosted` diagram: the parts you operate shrink to an S3 bucket and a config value;
  Bedrock does chunking, embedding, indexing, and querying inside your account. Same
  `{source, text, score}` contract back to MedAssist.
- Slide 4 (build it over S3): "Corpus in S3, Knowledge Base over it". Carries the
  `bedrock_kb_ingestion_flow` diagram: upload the MedQA corpus to S3 once, create a KB, run an
  ingestion job (chunk -> Titan embed -> managed vector index). Note: re-run the sync when the corpus
  changes; default returns up to 5 results.
- Slide 5 (the switch): "One config value, not a new agent". Because public-corpus retrieval already
  routes through `public_retrieve` on `config.retrieval_source`, we add a `"bedrock"` branch that calls
  `bedrock_kb.bedrock_retrieve`. The graph, the tools, mem0, and the guardrails do not change.
- Slide 6 (credentials and region): "Credentials and Region stay in the environment".
  `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION` via getpass; the KB must live in a
  covered Region for the HIPAA path; scope the KB service role to least privilege.
- Slide 7 (trust boundary): "Why a medical team picks in-account". Carries the
  `bedrock_kb_trust_boundary` diagram: S3, the KB, the embedding model, and the index sit inside your
  AWS account; data is encrypted at rest in-Region; model vendors cannot see your prompts or logs;
  Bedrock is HIPAA eligible; a signed AWS BAA is required. This is VE.3.
- Slide 8 (production note + bridge): "Retrieve wide, rerank narrow; keep the role tight". The
  retrieve-wide-rerank-narrow pattern, hybrid vs semantic search (`overrideSearchType` HYBRID is only
  on some stores like OpenSearch Serverless; S3 Vectors is SEMANTIC only), and least-privilege service
  roles. Retrieval is now managed and in-account; Module 4 adds the small fine-tuned helper models
  next.

## Deliverables

- **Before notebook (unsolved)**: `module_3/epilogue/before/notebooks/bedrock_kb.ipynb`
- **After notebook (solved)**:    `module_3/epilogue/after/notebooks/bedrock_kb.ipynb`
- **Before app (full copy)**:     `module_3/epilogue/before/app/`  (== video_9 after/app)
- **After app (full copy)**:      `module_3/epilogue/after/app/`
- **Before slides (HTML deck)**:  `module_3/epilogue/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab setup (install boto3, AWS creds + region via getpass) | 4 min | Code (runnable) |
| Section 1: Concept 1 - why a managed Knowledge Base over a hand-run store | 11 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - build the KB over S3 and query it | 12 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept 3 - wire it into the agent and draw the trust boundary | 8 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook file: `bedrock_kb.ipynb`. The before notebook ships every teaching code cell as a bare
`# None`; the after notebook fills each one with the runnable reference shown under "AFTER fill".
Setup cells (installs, imports, credentials) are fully runnable in BOTH notebooks. This is the Module 3
Bedrock epilogue: public-corpus retrieval already routes through `public_retrieve`, so the teaching
cells are about standing up a managed Knowledge Base and pointing the SAME retrieve tool at it, not
about rewriting the agent.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 3 Epilogue: Secure Retrieval with Bedrock Knowledge Bases 🏥🔒

## What we build in this video

We take the public-corpus retrieval we built in Module 3 (chunk, embed, FAISS or Pinecone) and do it
the managed, secure way: put the medical corpus in S3 and let an Amazon Bedrock Knowledge Base handle
the chunking, embedding, indexing, and querying inside our own AWS account. We add ONE module,
`medassist/rag/bedrock_kb.py`, that returns the same `{source, text, score}` passages the agent
already expects, and a one-line `"bedrock"` branch in `public_retrieve`. The agent graph, the retrieve
tool, mem0, and the guardrails do not change.

## Learning objectives

By the end of this video you will be able to:
- Explain why a medical team runs retrieval inside its own AWS account (the data and the retrieval
  stay in-account, encrypted at rest, and Bedrock is HIPAA eligible under a signed BAA).
- Stand up a Bedrock Knowledge Base over a corpus in S3 and let it do the chunking, embedding, and
  indexing for you.
- Query the Knowledge Base from code with the `bedrock-agent-runtime` Retrieve API and map its results
  to the same passage contract MedAssist uses.
- Point MedAssist's existing retrieve tool at the Knowledge Base by adding one config branch, with no
  change to the agent graph.

MedAssist is informational, not diagnostic. It answers from the medical corpus and never gives
personalized diagnosis or dosing. The corpus is OCR-derived textbook text, so minor scanning artifacts
are expected.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We install boto3 (which ships the `bedrock-agent` client for building the Knowledge Base and the
`bedrock-agent-runtime` client for querying it), then set our AWS credentials and Region with getpass,
the same habit we used for the OpenAI key. These setup cells are fully written and runnable. Only the
teaching cells later are left blank for me to fill on camera.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# The app already depends on faiss, sentence-transformers, haystack, langgraph, gradio. For the
# managed Bedrock Knowledge Base path we add boto3, which ships both clients we need:
#   bedrock-agent          - create the Knowledge Base, the S3 data source, run the ingestion job
#   bedrock-agent-runtime  - query the Knowledge Base (the Retrieve API)
!pip install -q -U boto3
```

## Cell 3 - Code: Imports, AWS credentials via getpass, Region (fully runnable, both notebooks)

```python
import os
import getpass
import boto3

# Keep the same getpass habit we used for the OpenAI key, now applied to AWS credentials.
# Never hardcode these in a notebook. boto3 reads them from the environment.
os.environ["AWS_ACCESS_KEY_ID"] = getpass.getpass("AWS Access Key ID: ")
os.environ["AWS_SECRET_ACCESS_KEY"] = getpass.getpass("AWS Secret Access Key: ")
# The Knowledge Base must live in a covered Region for the HIPAA path. boto3 reads AWS_DEFAULT_REGION.
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

# A Knowledge Base id you created in this account (we build one below). Set it here for the demos.
KB_ID = "REPLACE_WITH_YOUR_KNOWLEDGE_BASE_ID"
print("Region:", os.environ["AWS_DEFAULT_REGION"])
print("boto3 version:", boto3.__version__)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🔁

Right now MedAssist answers public-corpus questions from a vector store we run ourselves: we wrote the
chunker, we run the embedding model, and we host the index (local FAISS, or Pinecone which lives
outside our account). We are going to do the SAME retrieval the managed way, with an Amazon Bedrock
Knowledge Base, so the corpus and the retrieval stay inside our AWS account. We will:

1. See why a hand-run vector store is the hard part for regulated medical data, and what a managed
   Knowledge Base takes off our plate.
2. Put the corpus in S3, create a Knowledge Base over it, and query it from code.
3. Point MedAssist's existing retrieve tool at the Knowledge Base with one config branch, and draw the
   trust boundary that makes this the HIPAA-aligned path.

Because public-corpus retrieval already routes through `public_retrieve`, this is a new backend plus a
config value, not a new agent.
```

## Cell 5 - Markdown: Concept 1, Beat 1 (Problem) - we are operating a vector store by hand

```markdown
## Concept 1: Why a managed Knowledge Base over a hand-run store 🧰

### The problem

In Module 3 we built the retrieval ourselves: a chunker in `faiss_store.py`, the embedding model in
`embeddings.py`, and an index we host (local FAISS, or Pinecone in the cloud). That is a lot to
operate, and for a hospital or insurer it raises the real question: where does the medical text live
and who can touch it. Pinecone is outside the AWS account; the local index is on one laptop. Let's see
exactly which pieces we are responsible for today, so we can feel what a managed service would remove.

<!-- on camera: open faiss_store.py and embeddings.py; point at the chunker, the embedding model, and
the IndexFlatIP we build and hold; say "all of this is ours to run and secure" -->
```

## Cell 6 - Code: Concept 1, Beat 1 (optional naive code, fully runnable) - list what we operate today

```python
# Show the pieces we operate ourselves today for public-corpus retrieval.
from medassist.rag import embeddings, faiss_store
from medassist.config import get_settings

print("embedding model we run :", embeddings.EMBED_MODEL_ID)        # all-MiniLM-L6-v2 (384-dim)
print("our chunk size (chars) :", faiss_store.CHUNK_CHARS)          # our hand-written chunker
print("retrieval source now   :", get_settings().retrieval_source)  # 'local' (or 'remote' = Pinecone)
# We own the chunker, the embedding model, and the index. A managed Knowledge Base takes all three.
```

## Cell 7 - Markdown: Concept 1, Beat 2 (Diagram) - self-hosted vs managed Knowledge Base

```markdown
### How a managed Knowledge Base changes the picture

<!-- DIAGRAM: two columns. LEFT "self-hosted" (what Module 3 built): you write the chunker, you pick
and run the embedding model (all-MiniLM-L6-v2, 384-dim), you build and host the index (local FAISS or
Pinecone), and for Pinecone the data leaves your account. RIGHT "managed Bedrock Knowledge Base": you
put the corpus in S3 and the KB does chunking, embedding (Titan, 1024-dim), indexing, and querying
inside your AWS account; the boxes you operate shrink to "S3 bucket + config". Both return the same
{source, text, score} contract to MedAssist -->

[View diagram: self-hosted vs managed Knowledge Base](../../../../plans/module3/video_epilogue/diagrams/bedrock_kb_vs_self_hosted.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the parts we operate shrink to an S3 bucket and a config value. Bedrock runs the
chunking, the embedding, and the index for us, inside our account, and hands back the same passages.
```

## Cell 8 - Markdown: Concept 1, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: open a Bedrock client and confirm the Knowledge Base is there

Before we touch MedAssist, let's just connect to Bedrock and confirm our Knowledge Base exists. We
open the `bedrock-agent` client and call `get_knowledge_base` with our KB id, then read its name and
status. This proves our account can see a managed Knowledge Base, no app code involved.

<!-- on camera: open boto3.client('bedrock-agent'), call get_knowledge_base(knowledgeBaseId=KB_ID),
print the name and status; say "this is the managed thing AWS runs for us" -->
```

## Cell 9 - Code: Concept 1, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Connect to Bedrock and confirm our Knowledge Base exists, standalone (no MedAssist app here).
import boto3

agent = boto3.client("bedrock-agent")
kb = agent.get_knowledge_base(knowledgeBaseId=KB_ID)["knowledgeBase"]
print("name  :", kb["name"])
print("status:", kb["status"])   # ACTIVE once it is ready
# This managed Knowledge Base is what runs the chunking, embedding, and index for us, in-account.
```

## Cell 10 - Markdown: Concept 1, Beat 4 (app-build lead-in) - add the bedrock_kb module skeleton

```markdown
### Now we add this to MedAssist: a bedrock_kb module that returns our passage contract

Now we start the real change. We add `medassist/rag/bedrock_kb.py` with a `bedrock_retrieve(query, k)`
that will call the Knowledge Base and return the SAME `{source, text, score}` shape that
`faiss_store.search` and `remote.remote_retrieve` already return. In this beat we write the function
and read the Knowledge Base id from `config` (our existing `get_settings`), so the rest of the app can
stay exactly as it is. We fill in the actual query call in Concept 2.

<!-- on camera: create bedrock_kb.py; stress the return shape must match the other retrievers exactly
so public_retrieve and the retrieve tool do not change; pull the KB id from get_settings() -->
```

## Cell 11 - Code: Concept 1, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Start medassist/rag/bedrock_kb.py: the same passage contract, backed (next) by a Bedrock KB.
import os
import boto3
from medassist.config import get_settings


def _kb_id() -> str:
    # The Knowledge Base id comes from config (MEDASSIST_BEDROCK_KB_ID), like every other backend.
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set; cannot query the Bedrock Knowledge Base.")
    return kb_id


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    # Filled in Concept 2: call the Retrieve API and map results to {source, text, score}.
    # For now, prove the contract and the config wiring hold.
    _ = _kb_id()
    return []  # replaced by the real Retrieve call in Cell 17

# Same shape as faiss_store.search / remote.remote_retrieve, so public_retrieve will not change.
print("bedrock_retrieve defined; KB id from config:", os.environ.get("MEDASSIST_BEDROCK_KB_ID"))
```

## Cell 12 - Markdown: Concept 2, Beat 1 (Problem) - the corpus is not in the Knowledge Base yet

```markdown
## Concept 2: Build the Knowledge Base over S3 and query it 🗂️

### The problem

A Knowledge Base is only useful once it has our corpus in it. Bedrock does not read our local
`assets/medical_textbooks/` folder; it reads from S3. So we need to put the corpus in an S3 bucket,
create a Knowledge Base over that bucket, and run an ingestion job so Bedrock chunks and embeds the
text. Then we can query it. Let's do that, and see Bedrock do the chunking and embedding we used to do
ourselves.

<!-- on camera: say the KB reads from S3, not the laptop; we upload once, then Bedrock ingests; the
chunker and the embedding model are now Bedrock's, not ours -->
```

## Cell 13 - Markdown: Concept 2, Beat 2 (Diagram) - corpus into S3, Knowledge Base ingests it

```markdown
### How ingestion works

<!-- DIAGRAM: the corpus (and later the patient files) flowing into an S3 bucket, then a Bedrock
Knowledge Base over that bucket running an ingestion job: split into chunks -> embed each chunk with
amazon.titan-embed-text-v2:0 -> write vectors to the managed vector index (S3 Vectors). All inside a
box labeled "your AWS account". Note: re-run the ingestion sync when the corpus changes; the KB returns
up to 5 results by default -->

[View diagram: Knowledge Base ingestion flow](../../../../plans/module3/video_epilogue/diagrams/bedrock_kb_ingestion_flow.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the corpus enters once via S3, and Bedrock runs the chunk-embed-index pipeline
inside the account. When the corpus changes, we re-run the ingestion sync.
```

## Cell 14 - Markdown: Concept 2, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: upload the corpus to S3 and kick off ingestion

Let's upload the corpus to S3 and start an ingestion job, standalone. We put the textbook files in a
bucket, then call `start_ingestion_job` on the Knowledge Base's data source and read the job status.
This is the managed chunk-and-embed step happening, with no app code involved.

<!-- on camera: upload a couple of textbook files to the bucket with put_object; call
start_ingestion_job(knowledgeBaseId, dataSourceId); read the ingestionJob status -->
```

## Cell 15 - Code: Concept 2, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Upload the corpus to S3 and start a Bedrock ingestion job, standalone (no MedAssist app here).
import os
import boto3

BUCKET = "medassist-corpus-demo"      # a bucket in your account, in the covered Region
DATA_SOURCE_ID = "REPLACE_WITH_YOUR_DATA_SOURCE_ID"
CORPUS_DIR = "assets/medical_textbooks"

s3 = boto3.client("s3")
for name in sorted(os.listdir(CORPUS_DIR))[:3]:   # a few files for the demo
    if name.endswith(".txt"):
        s3.upload_file(os.path.join(CORPUS_DIR, name), BUCKET, f"textbooks/{name}")

agent = boto3.client("bedrock-agent")
job = agent.start_ingestion_job(knowledgeBaseId=KB_ID, dataSourceId=DATA_SOURCE_ID)["ingestionJob"]
print("ingestion job:", job["ingestionJobId"], job["status"])   # STARTING -> IN_PROGRESS -> COMPLETE
# Bedrock now chunks and embeds the corpus inside the account; nothing ran on this laptop.
```

## Cell 16 - Markdown: Concept 2, Beat 4 (app-build lead-in) - finish bedrock_retrieve with the Retrieve API

```markdown
### Now we add this to MedAssist: query the Knowledge Base from bedrock_retrieve

Now we finish `bedrock_retrieve` in `medassist/rag/bedrock_kb.py`. We open the
`bedrock-agent-runtime` client and call its `retrieve` API with our KB id, the query text, and the
number of results, then map each `retrievalResults` item to our `{source, text, score}` contract:
`content.text` becomes `text`, the basename of `location.s3Location.uri` becomes `source`, and `score`
stays. Because the shape matches, `public_retrieve` and the agent's retrieve tool will not change.

<!-- on camera: call client.retrieve(knowledgeBaseId, retrievalQuery={'text': query},
retrievalConfiguration={'vectorSearchConfiguration': {'numberOfResults': k}}); map the results to the
same dict shape the other retrievers return -->
```

## Cell 17 - Code: Concept 2, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Finish bedrock_retrieve: call the Retrieve API and map to {source, text, score}.
import os
import boto3
from medassist.config import get_settings


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set.")
    client = boto3.client("bedrock-agent-runtime")
    resp = client.retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}},
    )
    results = []
    for item in resp.get("retrievalResults", []):
        uri = item.get("location", {}).get("s3Location", {}).get("uri", "knowledge-base")
        results.append(
            {
                "source": os.path.basename(uri),
                "text": item["content"]["text"],
                "score": float(item.get("score", 0.0)),
            }
        )
    return results

# Same {source, text, score} shape as faiss_store.search and remote.remote_retrieve.
for r in bedrock_retrieve("What is hypertension?", k=3):
    print(r["score"], r["source"], "->", r["text"][:80])
```

## Cell 18 - Markdown: Concept 3, Beat 1 (Problem) - the agent still does not use the Knowledge Base

```markdown
## Concept 3: Wire it into the agent and draw the trust boundary ✅

### The problem

We can query the Knowledge Base directly now, but MedAssist's retrieve tool still goes to the local
FAISS index (or Pinecone) through `public_retrieve`. We want the agent to use the Knowledge Base
WITHOUT touching the graph, the tools, mem0, or the guardrails. And we want to be honest about why a
medical team would do this at all: the trust boundary. Let's add the one config branch that routes
`public_retrieve` to Bedrock, then draw the boundary that makes this the HIPAA-aligned path.

<!-- on camera: open retrieve.py public_retrieve; show it already branches on retrieval_source for
remote; we add a 'bedrock' branch the same way; the retrieve tool in graph.py does not change -->
```

## Cell 19 - Markdown: Concept 3, Beat 2 (Diagram) - the in-account trust boundary

```markdown
### Why this matters: the in-account picture

<!-- DIAGRAM: the MedAssist agent's retrieve tool -> public_retrieve (config = "bedrock") ->
bedrock_kb.bedrock_retrieve -> bedrock-agent-runtime Retrieve -> the Knowledge Base over S3. A trust
boundary is drawn around S3, the Knowledge Base, the embedding model, and the vector index, labeled
"your AWS account"; an arrow to an outside third-party store (Pinecone) is crossed out. Labels: data
encrypted at rest in-Region, model vendors have no access to your prompts or logs, Bedrock is HIPAA
eligible, a signed AWS BAA is required, scope the KB service role to least privilege -->

[View diagram: Bedrock Knowledge Base trust boundary](../../../../plans/module3/video_epilogue/diagrams/bedrock_kb_trust_boundary.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This is the payoff for a medical team. The corpus, the embedding, the index, and the retrieval all sit
inside their own AWS account. That is the trust boundary VE.3 documents.
```

## Cell 20 - Markdown: Concept 3, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: route public_retrieve to Bedrock with config

Let's set `MEDASSIST_RETRIEVAL=bedrock` and call `public_retrieve` directly, to confirm the source
switch sends the call to the Knowledge Base and returns our passage contract. This is the routing in
isolation, before we run the whole agent.

<!-- on camera: set MEDASSIST_RETRIEVAL=bedrock and MEDASSIST_BEDROCK_KB_ID; call
public_retrieve('What is hypertension?'); show the passages came back from the KB -->
```

## Cell 21 - Code: Concept 3, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Route public_retrieve to the Knowledge Base via config, standalone (no agent built yet).
import os
from medassist.rag import retrieve as retrieve_mod

os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"   # the one switch: local | remote | bedrock

passages = retrieve_mod.public_retrieve("What is hypertension?", k=3)
for p in passages:
    print(p["score"], p["source"], "->", p["text"][:80])
# public_retrieve sent the call to bedrock_retrieve because retrieval_source == 'bedrock'.
```

## Cell 22 - Markdown: Concept 3, Beat 4 (app-build lead-in) - run the same agent on the Knowledge Base

```markdown
### Now we add this to MedAssist: run the same agent, now retrieving from the Knowledge Base

Finally we run the SAME agent. With `MEDASSIST_RETRIEVAL=bedrock` set, we call the existing
`run_agent` (or `app.respond`) by name. The `retrieve` tool calls `public_retrieve`, which now routes
to the Knowledge Base. We do NOT touch `build_agent`, the `retrieve` tool, mem0, or the guardrails. The
agent answers from passages the Knowledge Base returned, in-account, and still cites their source.

<!-- on camera: keep config on bedrock; call run_agent("What is the first line treatment for
hypertension?"); point out the graph, tools, memory, and guardrails are identical; only the backend
moved -->
```

## Cell 23 - Code: Concept 3, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Run the SAME MedAssist agent; it now retrieves from the Bedrock Knowledge Base because config says so.
# No graph, tool, memory, or guardrail code changed.
import os
from medassist.agent import graph

os.environ["MEDASSIST_BEDROCK_KB_ID"] = KB_ID
os.environ["MEDASSIST_RETRIEVAL"] = "bedrock"

answer = graph.run_agent("What is the first line treatment for hypertension?")
print(answer)
# The retrieve tool -> public_retrieve -> bedrock_retrieve -> the Knowledge Base, all in-account.
```

## Cell 24 - Markdown: Wrap-up and bridge to Module 4

```markdown
## What MedAssist can do now, and what comes next 🎯

We moved MedAssist's public-corpus retrieval from a vector store we run by hand to a managed Amazon
Bedrock Knowledge Base over S3, so the corpus, the embedding, the index, and the retrieval all stay
inside our own AWS account. We added ONE module (`medassist/rag/bedrock_kb.py`) and ONE config branch
in `public_retrieve`. The agent graph, the retrieve tool, mem0, and the guardrails ran unchanged. That
ease is the payoff for putting retrieval behind a single source switch back in video 5: pointing at a
new backend is a config value, not a new agent.

Two take-homes to remember:
- Retrieve wide, rerank narrow: the Knowledge Base returns up to 5 results by default; raise
  `numberOfResults` for better recall, then rerank down to the best few. Hybrid search
  (`overrideSearchType` HYBRID, which blends vector and keyword) lifts quality, but it is only
  available on certain vector stores (OpenSearch Serverless); S3 Vectors is SEMANTIC only, so on the
  S3 Vectors path you tune `numberOfResults` and reranking, not HYBRID. Re-run the ingestion sync
  whenever the corpus changes.
- Keep the role tight: scope the Knowledge Base service role and the caller's permissions to least
  privilege (the specific S3 prefix, the vector index, `bedrock:Retrieve`, `bedrock:InvokeModel` for
  the embedding model). For PHI you need a signed AWS BAA and a covered Region; data is encrypted at
  rest in-Region and model vendors never see your prompts or logs.

Retrieval is now grounded, scored, tuned, and available the managed in-account way. Module 4 builds on
this by adding the small fine-tuned helper models (a summarizer and a classifier) that make MedAssist
faster and cheaper at the narrow jobs. That is where we go next.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (bedrock_kb.bedrock_retrieve, public_retrieve, config.retrieval_source / DEFAULT_KB_ID /
      MEDASSIST_BEDROCK_KB_ID, retrieve tool, build_agent, respond, app.demo)
- [ ] Colab setup: install (Cell 2) + imports + AWS creds via getpass + Region (Cell 3), all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 diagram cells, 3 matching index entries)
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 21, 23)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (public_retrieve, retrieval_source,
      get_settings, run_agent)
- [ ] app_artifact_in / app_artifact_out stated in App Delta
- [ ] Slides outline present (8-slide before-side deck)
- [ ] Dataset referenced from assets/medical_textbooks/ (same MedQA corpus), uploaded once to S3; no
      copy into the app
- [ ] Library versions: boto3 current 1.43.34 (`!pip install -q -U boto3`); KB embedding model
      amazon.titan-embed-text-v2:0 (1024-dim, the KB default)
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Module 4 (small fine-tuned helper models) in the wrap-up
- [ ] before/app == video_9 after/app recorded; app_artifact_in == video_9 app_artifact_out
- [ ] One new module + one config branch: no agent / tool / memory / guardrail body rewritten
- [ ] No SageMaker; the Knowledge Base is reached through boto3 (bedrock-agent + bedrock-agent-runtime)

# RESEARCH VALIDATED (June 2026)

1. https://aws.amazon.com/bedrock/knowledge-bases/ - Amazon Bedrock Knowledge Bases connect a
   foundation model to your data inside the managed service; the KB ingests from your data source,
   chunks the content, generates embeddings, and stores vectors, so you do not run the retrieval
   stack yourself.
2. https://docs.aws.amazon.com/bedrock/latest/userguide/s3-data-source-connector.html - the S3 data
   source connector crawls new/modified/deleted content on each sync; you can scope it to an S3 prefix
   (a folder or file) rather than the whole bucket.
3. https://docs.aws.amazon.com/bedrock/latest/userguide/kb-chunking.html - on ingestion Bedrock first
   splits documents into chunks (fixed-size with configurable token count and overlap, hierarchical,
   or semantic), then converts the chunks to embeddings and writes them to the vector index while
   keeping a mapping back to the source document.
4. https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-bedrock-kb.html - S3 Vectors
   integrates with Bedrock Knowledge Bases: Bedrock fetches from the S3 data source, converts content
   to text blocks, generates embeddings, and stores them in the S3 Vectors index; supported embedding
   models include amazon.titan-embed-text-v2:0, and the embedding model dimensions must match the
   vector index dimensions or ingestion fails. The S3 Vectors path uses SEMANTIC search (HYBRID is a
   feature of other stores such as OpenSearch Serverless), so tune numberOfResults and reranking there.
5. https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Retrieve.html
   - the bedrock-agent-runtime Retrieve API (boto3 1.43.34) takes knowledgeBaseId,
   retrievalQuery={"text": ...}, and retrievalConfiguration={"vectorSearchConfiguration":
   {"numberOfResults": k, "overrideSearchType": "HYBRID"|"SEMANTIC"}}; each retrievalResults item
   carries content.text, location.s3Location.uri, score, and metadata. This maps to MedAssist's
   {source, text, score} contract. (retrieve_and_generate is the sibling that also calls a model;
   for plain retrieval the agent only needs Retrieve.)
6. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-agent/client/create_knowledge_base.html
   - the bedrock-agent client (boto3 1.43.34) creates the Knowledge Base programmatically
   (create_knowledge_base with a VECTOR config and an embedding model ARN such as
   amazon.titan-embed-text-v2:0, create_data_source, start_ingestion_job); permissions include
   s3vectors:* for the vector store, bedrock:InvokeModel for query embeddings, and the KB management
   actions.
7. https://docs.aws.amazon.com/bedrock/latest/userguide/titan-embedding-models.html - the KB default
   embedding model amazon.titan-embed-text-v2:0 outputs 1024-dimensional vectors (256/512/1024
   supported), is optimized for retrieval, and intakes up to 8,192 tokens; the app no longer manages
   the embedding model on the KB path.
8. https://aws.amazon.com/bedrock/security-compliance/ - Amazon Bedrock is HIPAA eligible; customer
   content is encrypted at rest in the Region where you use Bedrock; model providers have no access to
   your prompts, continuations, or Bedrock logs; data is not used to train base models; using PHI
   requires a signed AWS BAA and operating only covered services in covered Regions. This is the
   in-account trust boundary VE.3 documents. (Corroborated by current HIPAA-on-Bedrock build guides
   confirming Bedrock is HIPAA-eligible under a customer-signed BAA with PHI never used for training.)
9. https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-double-search.html - hybrid
   search combines semantic (vector) and keyword search for better retrieval quality, but it is
   available only on stores that support it (such as OpenSearch Serverless); the "retrieve wide,
   rerank narrow" pattern (retrieve more chunks, rerank down to the best few) outperforms retrieving a
   few directly; the KB returns up to 5 results by default.
10. https://aws.amazon.com/blogs/security/implementing-least-privilege-access-for-amazon-bedrock/ -
    scope the Knowledge Base service role to the specific data source and vector store (least
    privilege) rather than a broad managed policy; a compromised over-permissioned role is a real
    risk, so role scoping is an operational requirement, not launch-day hygiene.
