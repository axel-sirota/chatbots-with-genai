# Module 3 Video 6: Attach Local Files from Gradio, Indexed Locally - Cell-by-Cell Plan

## Context

MedAssist is a LangGraph react agent (built in Module 2) that answers medical questions through a
Gradio chat window. By the end of Video 5 it retrieves the PUBLIC medical corpus two ways: a local
FAISS index and a remote Pinecone + Haystack store, chosen by config. The agent's tool set is
`DEFAULT_TOOLS = [web_search, retrieve, calculator, now, bmi]`, where `retrieve` calls
`retrieve_mod.public_retrieve(query)` which routes local-vs-remote on `get_settings().retrieval_source`.
The chat front end is `respond(message, history)` inside a `gr.Blocks` named `demo`, with guardrails
on input and output around `graph.run_agent`.

The key insight the learner leaves with: a patient's own document is PII. It must never be sent to a
remote vector store. So uploads are read, chunked, embedded, and indexed in a LOCAL FAISS index that
lives only in this process, and the agent gets a SECOND retrieval tool, `retrieve_local`, that the
agent routes to by its docstring. Public references can live in the cloud; private files stay on the
machine. This is the concrete realization of the public-vs-PII line drawn in Video 5, and it sets up
the Bedrock Knowledge Base epilogue (the in-account HIPAA path).

**Coordination with Video 5**: `before/app` of Video 6 equals `after/app` of Video 5 byte-for-byte.
Carried in: the public `retrieve` tool and `retrieve_mod.public_retrieve` (config-routed local/remote),
`faiss_store.build_index` / `faiss_store.search` / `faiss_store._chunk`, `embed`,
`agent/graph.DEFAULT_TOOLS`, `build_agent`, the Gradio `demo` Blocks and `respond` in `app.py`.
`app_artifact_in` of Video 6 equals `app_artifact_out` of Video 5.

**Coordination with Video 7**: this video hands forward TWO live retrieval sources (local-private
uploads via `retrieve_local`, public-corpus via `retrieve`). Video 7 builds `rag/compare.py`
`compare_sources()` to run a question through both and compare latency, cost, scale, privacy, quality.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work)
- **LLM**: OpenAI `gpt-4o-mini` per manifest, via LiteLLM, behind LangGraph `create_react_agent`
- **Library choices**: gradio, faiss-cpu (IndexFlatIP, 384-dim), sentence-transformers
  (all-MiniLM-L6-v2), langgraph + langchain + langchain-openai (create_react_agent), litellm, openai
- **Dataset / source choices**: uploaded files come from the learner's machine (tiny text fixtures on
  camera); the public corpus stays referenced from repo-root `assets/medical_textbooks/`
- **App artifact**: carried IN = `retrieve` / `public_retrieve`, `faiss_store.build_index`/`search`/
  `_chunk`, `embed`, `DEFAULT_TOOLS`, `build_agent`, `demo`, `respond`; produced OUT =
  `rag/local_upload.py` (`index_upload`, `retrieve_local`, `has_uploads`, `reset_uploads`),
  `agent/graph.retrieve_local` registered in `DEFAULT_TOOLS`, `app.py` `handle_upload` + the upload widget
- **Diagram index**:
  - Diagram slug: `privacy_boundary.mmd`
    Diagram path: `plans/module3/video_6/diagrams/privacy_boundary.mmd`
    Description: a trust/privacy boundary flowchart with two subgraphs. "This machine (private)"
    holds the upload -> read/chunk/embed -> local FAISS index -> `retrieve_local`. "Cloud (public)"
    holds the public corpus -> Pinecone/remote store -> `retrieve`. The agent sits between them; an
    arrow from uploads to the cloud is crossed out to show PII never leaves the machine.
  - Diagram slug: `two_tool_routing.mmd`
    Diagram path: `plans/module3/video_6/diagrams/two_tool_routing.mmd`
    Description: a decision flowchart. The agent reads the question, hits a decision node
    "{about an attached/uploaded file?}"; YES branches to `retrieve_local` (private local index),
    NO branches to `retrieve` (public corpus). Labels show the tool docstrings are what drive the
    branch. Both tools return cited passages back to the agent, which answers.

## App Delta

What `before/app/` already contains (== Video 5 `after/app/`, byte-for-byte):
- `medassist/rag/embeddings.py` -> `embed(texts, normalize=...)`
- `medassist/rag/faiss_store.py` -> `build_index`, `search`, `_chunk`, `Index` dataclass, `CHUNK_CHARS`
- `medassist/rag/retrieve.py` -> `retrieve`, `public_retrieve` (config-routed), `get_index`, `set_index`
- `medassist/rag/remote.py` -> Haystack/Pinecone index + `remote_retrieve`
- `medassist/agent/graph.py` -> `web_search`, `retrieve`, `file_search` (superseded), `build_agent`,
  `run_agent`, `DEFAULT_TOOLS = [web_search, retrieve, calculator, now, bmi]`
- `medassist/app.py` -> `respond`, the `gr.Blocks` `demo`, `main`
- `medassist/config.py` -> `get_settings`, `retrieval_source`, `model_id`

What `after/app/` must add this video:
- NEW `medassist/rag/local_upload.py`:
  - `index_upload(file_paths: list[str]) -> faiss_store.Index` reads each file (best-effort decode),
    chunks with `faiss_store._chunk`, embeds with `embed(passages, normalize=True)`, builds
    `faiss.IndexFlatIP(384)`, and caches it in a module-level `_upload_index`. Empty input yields an
    empty index. Each chunk's source is the file's base name.
  - `retrieve_local(query, k=5) -> list[dict]` returns `faiss_store.search(_upload_index, query, k)`
    or `[]` if nothing uploaded; same shape as the public retriever (`source`, `text`, `score`).
  - `has_uploads()` and `reset_uploads()` helpers.
- `medassist/agent/graph.py`: add a `retrieve_local(query)` tool function that formats
  `local_upload_mod.retrieve_local(query)` into cited lines with a clear empty message, and register
  it in `DEFAULT_TOOLS` alongside the existing `retrieve` (by exact name). Distinct docstrings:
  `retrieve` says "PUBLIC medical-textbook library"; `retrieve_local` says "user's UPLOADED files
  (private, local-only)... Use this for a document the user attached; use retrieve for the public
  library." This cross-tool guidance is what routes the agent correctly.
- `medassist/app.py`: add `handle_upload(file_paths)` that calls `local_upload.index_upload(paths)`
  and reports the indexed names; wire a `gr.File(label=..., file_count="multiple", type="filepath")`
  upload widget inside the existing `demo` Blocks with
  `upload.change(fn=handle_upload, inputs=upload, outputs=upload_status)`. Uploaded files are indexed
  locally only and never sent remote.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per concept.

Group 1 - Private files do not belong in the public corpus:
- Slide 1: Title - "Your own files: ask MedAssist about them, keep them private"
- Slide 2: The problem felt - the agent can only search the public textbooks; my lab report is not in
  there, and I will not paste private data into a cloud vector store
- Slide 3: The concept - read/chunk/embed the upload into a LOCAL FAISS index (same cosine recipe),
  show `privacy_boundary.mmd` (this machine vs cloud, PII never crosses)
- Slide 4: Bridge into the build - one small module, `rag/local_upload.py`, and a Gradio upload widget

Group 2 - A second tool the agent routes to:
- Slide 5: Title - "Two retrieval tools, one agent"
- Slide 6: The problem felt - one retrieval tool cannot tell my private doc from the public textbooks
- Slide 7: The concept - give the agent a second tool; the docstrings ARE the routing, show
  `two_tool_routing.mmd` (decision node private vs public)
- Slide 8: Bridge - register `retrieve_local` in `DEFAULT_TOOLS`; next video compares the two sources

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_6/before/notebooks/local_file_upload.ipynb`
- **After notebook (solved)**:    `module_3/video_6/after/notebooks/local_file_upload.ipynb`
- **Before app (full copy)**:     `module_3/video_6/before/app/`  (== Video 5 after/app)
- **After app (full copy)**:      `module_3/video_6/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_6/before/slides/`

sub_folders = [app, notebooks, slides]

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: Index an uploaded file locally (Concept A) | 13 min | Problem + Diagram + isolated # None + app-build # None |
| Section 2: A second tool the agent routes to (Concept B) | 13 min | Problem + Diagram + isolated # None + app-build # None |
| Section 3: Wrap-up and bridge to Video 7 | 2 min | Markdown |
| **Total** | **~31 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# 📎 MedAssist Video 6: Attach Local Files, Indexed Locally

So far MedAssist retrieves from the PUBLIC medical corpus. But a patient often wants to ask about
their OWN file, a lab report, a discharge summary, a referral letter. That file is private. It must
never be sent to a remote vector store.

In this notebook we:
1. Read an uploaded file, chunk and embed it, and index it in a LOCAL FAISS index (same cosine recipe
   we already use for the corpus), so a private file never leaves the machine.
2. Give the agent a SECOND retrieval tool, `retrieve_local`, beside the public `retrieve`, and let the
   agent route between them by the tool docstrings.

By the end, MedAssist has two retrieval brains: a private local one for uploaded files and the public
one for the textbooks. Public references can live in the cloud; PII stays local.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install the same RAG stack we have used through Module 3 plus Gradio for the upload widget. These
setup cells are fully runnable. If Colab asks, use Runtime > Restart session after the install, then
run the imports cell.
```

## Cell 2 - Code: Installs

```python
!pip install -q gradio faiss-cpu sentence-transformers langgraph langchain langchain-openai litellm openai
# faiss-cpu 1.14.3 (Jun 2026), gradio 6.19 (Messages-format chat by default),
# sentence-transformers (all-MiniLM-L6-v2, 384-dim), langgraph v1 create_react_agent.
# If Colab reports a numpy/typing_extensions conflict, Runtime > Restart session, then
# continue from the imports cell.
```

## Cell 3 - Code: Imports + LiteLLM/OpenAI key (getpass)

```python
import os, getpass
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langgraph.prebuilt import create_react_agent

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

# Shared embedding model: same one the corpus uses, so an upload index matches the corpus index.
_EMB = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts, normalize=True):
    """Encode texts to a (n, 384) float32 array; normalize for cosine via inner product."""
    return _EMB.encode(list(texts), normalize_embeddings=normalize).astype("float32")
```

# Concept A: Index an uploaded file locally

## Cell 4 - Markdown: Beat 1 Problem - the public corpus does not have my file

```markdown
## The problem: my private file is not in the public corpus

MedAssist retrieves from the public medical textbooks. But a patient's own lab report is not in those
textbooks, and I am not going to paste a private medical document into a cloud vector store. I need
MedAssist to answer about MY file, while keeping that file on MY machine.

<!-- on camera: read out a line from a fake lab report and point out the public corpus cannot answer it; the file is private and local -->
```

## Cell 5 - Code: Beat 1 (runnable naive) - the public retriever misses the private file

```python
# A line that only exists in a private file the user has, not in the public corpus.
private_line = "Patient A1C result on 2026-03-02 was 7.8 percent, up from 6.9 percent."
public_corpus = [
    "Type 2 diabetes is managed with lifestyle changes and medication.",
    "Hypertension is high blood pressure measured over time.",
]
# A naive keyword check against the public corpus: the private detail is simply not there.
hit = any("7.8 percent" in passage for passage in public_corpus)
print("private detail found in public corpus?", hit)  # False - the public corpus cannot help here
```

## Cell 6 - Markdown: Beat 2 Diagram - the privacy boundary

```markdown
## The picture: a privacy boundary

The upload feeds a LOCAL index on this machine; the public corpus lives in the cloud store. The
private file never crosses the boundary into the cloud.

<!-- DIAGRAM: privacy boundary flowchart, two subgraphs (this machine / cloud), upload to local FAISS to retrieve_local, public corpus to remote store to retrieve, agent in the middle, the upload-to-cloud arrow crossed out -->

[View diagram](diagrams/privacy_boundary.mmd)

This shows why uploads index locally only and the public corpus can live remote.
```

## Cell 7 - Markdown: Beat 3 lead-in - isolated demo of local indexing

```markdown
## Isolated demo: index a couple of strings into a local FAISS index

Forget the app for a moment. Take two short text snippets (as if from an uploaded file), embed them,
build a local cosine FAISS index, and search it. This is the whole mechanic of a local upload index in
miniature.

<!-- on camera: fill the cell live; normalize, IndexFlatIP, add, search; show the matching snippet comes back -->
```

## Cell 8 - Code: Beat 3 isolated demo (bare # None)

```python
# Build a tiny local FAISS index over two snippets and search it by meaning. (isolated, no app)
# None
```

## Cell 9 - Markdown: Beat 4 lead-in - add this to MedAssist as rag/local_upload.py

```markdown
## Now we add this to MedAssist: rag/local_upload.py

We turn that mechanic into a real module. `index_upload(file_paths)` reads each file, chunks it with
the SAME `faiss_store._chunk`, embeds with our `embed(..., normalize=True)`, builds an
`faiss.IndexFlatIP(384)`, and caches it in a module-level `_upload_index`. `retrieve_local(query, k)`
searches it with `faiss_store.search` (or returns `[]` if nothing is uploaded). The result shape
matches the public retriever: `{"source", "text", "score"}`.

<!-- on camera: fill index_upload and retrieve_local live, reusing faiss_store._chunk, embed, and faiss_store.search by exact name -->
```

## Cell 10 - Code: Beat 4 app build - index_upload + retrieve_local (bare # None)

```python
# medassist/rag/local_upload.py : index_upload(file_paths) and retrieve_local(query, k)
# Reuse faiss_store._chunk, embed(..., normalize=True), faiss.IndexFlatIP(384), faiss_store.search.
# Cache the built index in a module-level _upload_index; empty input -> empty index.
# None
```

## Cell 11 - Markdown: Beat 4 check - index a fake file and retrieve from it

```markdown
## Quick check: write a fake file, index it locally, retrieve from it

We write a tiny text file to disk (standing in for an upload), call `index_upload([path])`, then ask
`retrieve_local` about it. The private detail comes back, from the local index, never from the cloud.

<!-- on camera: write a 2-line fake lab report, index_upload it, retrieve_local the A1C line -->
```

## Cell 12 - Code: Beat 4 check (bare # None)

```python
# Write a fake uploaded file, index it with index_upload, then retrieve_local a question about it.
# None
```

# Concept B: A second tool the agent routes to

## Cell 13 - Markdown: Beat 1 Problem - one tool cannot tell private from public

```markdown
## The problem: one retrieval tool cannot tell private from public

The agent currently has a single retrieval tool, `retrieve`, pointed at the public corpus. If we just
make it also search uploads, the agent has no way to keep the two straight, and a public question
could pull private passages or the reverse. We want the agent to CHOOSE: private file question goes to
the upload index, public question goes to the corpus.

<!-- on camera: point out that mixing the two sources in one tool blurs the privacy line we just drew -->
```

## Cell 14 - Markdown: Beat 2 Diagram - tool routing decision

```markdown
## The picture: the agent routes by the tool docstrings

The agent reads the question and decides which tool fits. The docstrings are the routing logic: one
says "the user's uploaded files (private)", the other says "the public medical library".

<!-- DIAGRAM: routing flowchart, agent reads question, decision node "about an attached file?", YES to retrieve_local (private local index), NO to retrieve (public corpus), both return cited passages back to the agent -->

[View diagram](diagrams/two_tool_routing.mmd)

This shows the docstrings, not extra code, are what steer the agent to the right source.
```

## Cell 15 - Markdown: Beat 3 lead-in - isolated demo of two-tool routing

```markdown
## Isolated demo: two trivial tools, distinct docstrings

Outside the app, define two tiny tools whose ONLY real difference is their docstring, give them to a
`create_react_agent`, and watch the agent pick the right one for a private-file question vs a public
question.

<!-- on camera: fill two stub tools with clearly distinct docstrings, build a small agent, ask one private and one public question, show which tool fires -->
```

## Cell 16 - Code: Beat 3 isolated demo (bare # None)

```python
# Two trivial tools that differ only by docstring; a small create_react_agent picks between them.
# (isolated, no MedAssist app)
# None
```

## Cell 17 - Markdown: Beat 4 lead-in - register retrieve_local in the agent

```markdown
## Now we add this to MedAssist: a second tool in DEFAULT_TOOLS

In `agent/graph.py` we add a `retrieve_local(query)` tool that formats
`local_upload_mod.retrieve_local(query)` into cited `[source] text` lines (with a clear "nothing
attached yet" message when empty), then register it in `DEFAULT_TOOLS` beside the existing public
`retrieve`. The two docstrings are deliberately distinct: `retrieve` is the PUBLIC library;
`retrieve_local` is the user's UPLOADED files (private, local-only) with a line telling the agent
which to use when. Tools are keyed by name, so `retrieve` and `retrieve_local` coexist cleanly.

<!-- on camera: fill the retrieve_local tool wrapper and add it to DEFAULT_TOOLS next to retrieve, by exact name -->
```

## Cell 18 - Code: Beat 4 app build - retrieve_local tool + DEFAULT_TOOLS (bare # None)

```python
# agent/graph.py : add a retrieve_local(query) tool (cited lines + clear empty message) and register
# it in DEFAULT_TOOLS beside the existing public retrieve. Distinct docstrings drive the routing.
# None
```

## Cell 19 - Markdown: Beat 4 lead-in - the Gradio upload widget

```markdown
## Wire the upload widget into the Gradio app

In `app.py` we add `handle_upload(file_paths)` that calls `local_upload.index_upload(paths)` and
reports the indexed file names, then add a `gr.File(file_count="multiple", type="filepath")` to the
existing `demo` Blocks and connect it with `upload.change(fn=handle_upload, inputs=upload,
outputs=upload_status)`. The chat `respond` path and guardrails are unchanged; we only added a way to
attach private files that index locally.

<!-- on camera: fill handle_upload and the gr.File widget inside the existing demo Blocks; stress files are indexed locally, never sent remote -->
```

## Cell 20 - Code: Beat 4 app build - handle_upload + gr.File widget (bare # None)

```python
# app.py : handle_upload(file_paths) -> index_upload locally + status; add gr.File upload widget to
# the existing demo Blocks and wire upload.change(handle_upload). Never send uploads remote.
# None
```

## Cell 21 - Markdown: Beat 4 check - end to end, attach then ask

```markdown
## End to end: attach a file, then ask the agent about it

We index a fake upload, build the agent with the new `DEFAULT_TOOLS`, and ask a question about the
uploaded content. The agent routes to `retrieve_local`, gets the private passage, and answers with a
citation, all from the local index.

<!-- on camera: index_upload a fake file, build_agent(), ask about its content, show retrieve_local fires and the answer cites the local source -->
```

## Cell 22 - Code: Beat 4 check (bare # None)

```python
# Index a fake upload, build the agent with the new tool set, ask about the file; show retrieve_local
# answers with a cited local passage. The public retrieve path is untouched.
# None
```

## Cell 23 - Markdown: Wrap-up, take-homes, and bridge to Video 7

```markdown
## Wrap-up: MedAssist now has two retrieval brains

We added a LOCAL upload index (`rag/local_upload.py`: `index_upload`, `retrieve_local`) and a second
agent tool, `retrieve_local`, registered in `DEFAULT_TOOLS` beside the public `retrieve`, plus a Gradio
upload widget. Private files index locally and never leave the machine; the public corpus can live
remote. The agent routes by the tool docstrings.

Production take-homes (we kept the teaching version simple on purpose):
- Per-session isolation: our `_upload_index` is a module-level global (a variable defined outside the
  function), which Gradio shares across ALL users. A real multi-user app keys an index per session
  via `gr.State` (session-scoped) or a Redis-backed store, so one patient's upload is never retrieved
  for another. (Keep Gradio current for upload security fixes as well.)
- Ephemeral by design: the index is in-memory only and `reset_uploads()` clears it. For PHI that is
  the SAFER choice (nothing persists to disk); persisting with `faiss.write_index` would not be wanted.
- Upload validation (OWASP): whitelist file types, set `demo.launch(max_file_size=...)`, do not trust
  the Content-Type header, and scan/clean PDFs and Office files (CDR). We read plain text only.
- Beyond plain text: real files are PDF/DOCX; production extracts text (Tika/CDR) before indexing.
- Deduplication: re-uploading the same file re-indexes duplicate chunks; production dedups at ingest.
- Tool docstrings: keep them specific enough to differentiate from peers and include cross-tool
  guidance ("use retrieve_local for attached files, retrieve for the public library"); a misroute
  compounds errors.

Next (Video 7): we put the two sources head to head. `rag/compare.py` `compare_sources(query)` runs the
same question through local and remote and compares latency, cost, scale, privacy, and quality, ending
with a rule of thumb for when to reach for each.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`local_upload.py` index_upload/retrieve_local, graph.py DEFAULT_TOOLS, app.py handle_upload)
- [ ] Colab setup: install + imports + embed helper + getpass, all runnable (Cells 2, 3)
- [ ] Concept A has all 4 beats (problem 4/5, diagram 6, isolated # None 8, app-build # None 10)
- [ ] Concept B has all 4 beats (problem 13, diagram 14, isolated # None 16, app-build # None 18)
- [ ] Every concept has a diagram placeholder (privacy_boundary, two_tool_routing)
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 12, 16, 18, 20, 22)
- [ ] Beat 3 is an isolated demo (in-memory strings / two trivial tools); Beat 4 advances MedAssist
- [ ] Beat 4 references prior app artifacts by exact name (faiss_store._chunk/search, embed,
      DEFAULT_TOOLS, retrieve, demo Blocks, respond)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 5 after/app recorded
- [ ] Slides outline present (two groups, one per concept)
- [ ] Public corpus referenced from assets/ (not copied); uploads are tiny on-camera fixtures
- [ ] All library versions pinned to web-verified current stable (faiss-cpu 1.13+, gradio 5/6,
      langgraph v1, sentence-transformers all-MiniLM-L6-v2)
- [ ] Recording timing reasonable for one video (~31 min)
- [ ] Bridges to Video 7 (compare.py compare_sources) in wrap-up

# RESEARCH VALIDATED (June 2026)

Researched via kryla wsk (tavily backend), June 2026.

1. https://gradio.app (Gradio Docs, gr.File) - gr.File(file_count="multiple", type="filepath")
   creates a file component that accepts one or more files and returns their filepaths; the upload
   triggers a change event. Matches the built app's gr.File widget + upload.change(handle_upload).
2. https://pypi.org/project/faiss-cpu/ - faiss-cpu 1.14.3 is current (released Jun 12, 2026);
   `pip install faiss-cpu`. IndexFlatIP does exact inner-product search; on L2-normalized vectors
   inner product equals cosine, so faiss.IndexFlatIP(384) over normalized embeddings ranks by cosine.
   Confirms the local upload index recipe (same as faiss_store).
3. https://community.latenode.com (Understanding tool selection in LangGraph) +
   https://forum.langchain.com (Tool Chaining Inside create_react_agent) - in LangGraph the react
   agent selects a tool from its docstring/description; there is no built-in tool chaining. So the
   DISTINCT docstrings on retrieve vs retrieve_local are exactly what routes the agent. Tools are a
   list keyed by name, so the two coexist without collision.
4. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 - the model maps text to 384-dim
   vectors; encode(..., normalize_embeddings=True) returns unit vectors for cosine via dot product.
   Same embedding model on the upload index as on the corpus index so they match dimension.
5. https://gradio.app (Interface State / State In Blocks) - a variable defined OUTSIDE the function is
   Gradio GLOBAL state, shared across ALL users; session state (gr.State) isolates per user. The built
   app's module-level _upload_index is global; the take-home is to key the upload index per session in
   a real multi-user deployment. (CVE-2026-28416 also tracks a Gradio session-state issue fixed in a
   recent release - another reason to keep Gradio current.)
6. https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html +
   https://www.glasswall.com (file-upload best practice) - whitelist file types, set a max file size,
   do not trust the Content-Type header, and apply Content Disarm and Reconstruction (CDR) to PDFs and
   Office files. Take-homes; the teaching app reads plain text only.
7. https://www.actian.com (HIPAA-Compliant RAG Without Cloud Exposure) +
   https://www.linkedin.com (Data Isolation in Vector Databases: a HIPAA Compliance Risk) - PHI must
   stay on local/in-account infrastructure; a BAA alone does not make cloud safe, and a SHARED vector
   index across tenants is itself a HIPAA risk (Clinic A data retrievable for Clinic B). Grounds the
   felt-pain framing and the privacy-boundary diagram: uploads index locally and never enter the
   remote store.


