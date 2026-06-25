# Module 3 Video 3: Store and Search with FAISS - Build Plan

sub_folders: [app, notebooks, slides]
slug: faiss-index

## Context

By the start of this video MedAssist is a working LangGraph react agent (built across Module 2),
wired through LiteLLM, with mem0 memory, guardrails, observability, and a live Gradio chat window.
In Video 2 we opened the retrieval black box at its smallest piece and added the first file of the
Module 3 RAG layer, `medassist/rag/embeddings.py`, with `embed(texts)` (text to a 384-dim float32
vector) and `cosine_sim(a, b)` (score two meanings). The learner can now turn any text into a vector
and score how close two vectors are. But they can only compare ONE pair at a time.

This video confronts that limit head on. The real corpus is the MedQA 18-textbook set, roughly
125,000 chunks. Looping `cosine_sim` over every chunk for every question is hopeless. So we add the
second file of the RAG layer, `medassist/rag/faiss_store.py`: we chunk and `embed()` the whole corpus
once, store the vectors in a FAISS `IndexFlatIP(384)`, and then answer any question by asking the
index for its nearest passages in milliseconds. The key insight the learner leaves with: a vector
index turns "compare against everything" into "jump straight to the nearest neighbors," so semantic
search scales from one pair to a whole corpus without re-embedding anything at query time.

This is a script-level concept video. It produces no user-facing change in Gradio yet (the bot
behaves the same this video); the new file is the local retrieval brain that Video 4 hands to the
agent as the `retrieve` tool. The "Before" is the one-pair-at-a-time `cosine_sim` script from Video
2; the "After" is a local FAISS index that returns the most relevant passages for a query.

**Coordination with Video 2**: Video 2 added `medassist/rag/embeddings.py` with `embed()`,
`cosine_sim()`, and `EMBED_MODEL_ID`. `before/app/` of THIS video is byte-identical to Video 2's
`after/app/`, so `app_artifact_in` is the finished Module 2 app PLUS `medassist/rag/embeddings.py`.
This video imports `embed()` by exact name to vectorize the corpus, and reuses the L2-normalized
384-dim recipe established in Video 2 (so inner product equals cosine inside FAISS).

**Coordination with Video 4**: this video hands forward `medassist/rag/faiss_store.py` exposing
`build_index()`, `search()`, the `Index` dataclass, `CHUNK_CHARS`, and `DEFAULT_CORPUS_DIR`. Video 4
(retrieve-tool) wraps `build_index()` + `search()` in `medassist/rag/retrieve.py` `retrieve()`
(index built once and cached) and registers it on the agent's `DEFAULT_TOOLS` in place of the
Module 2 keyword `file_search`, so answers become grounded and cited. The result shape this video
returns (each passage carries `source`, `text`, `score`) is exactly what Video 4 formats into
`[source] text` citation lines.

**Key decisions:**
- **Environment**: local laptop plus Google Colab (Bedrock only in the epilogue and deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), via LiteLLM. This video does NOT call the LLM in its
  teaching cells (it is a pure index-build and search script), but the setup cell loads the key and
  does a one-line LiteLLM smoke check so the notebook stays consistent with the course pattern.
- **Library choices**: `faiss-cpu` (1.14.3, current stable June 2026; imported as `import faiss`),
  `sentence-transformers` (5.6.x, pulled in via `embed()`), `numpy`. torch, transformers, numpy are
  preinstalled on Colab; no numpy pin is needed in 2026. FAISS arrives THIS video (it was
  deliberately kept out of Video 2 to keep the embeddings concept clean).
- **Index type**: `faiss.IndexFlatIP(384)` over L2-normalized vectors, so inner product equals
  cosine. IndexFlatIP is exact brute-force (perfect recall), which is the right teaching choice and
  fine for our corpus scale; the honest caveat (approximate indexes like IVF or HNSW for billions of
  vectors) is a wrap-up take-home, not built here.
- **Chunking**: line-bounded fixed-size chunks of about `CHUNK_CHARS = 800` characters
  (`_chunk(text)`), one source id per chunk. Chunk size affects retrieval quality; this is a knob
  Video 9 tunes with DeepEval, called out as a take-home here.
- **Dataset / source choices**: the MedQA 18-textbook corpus, read from the gitignored repo-root
  `assets/medical_textbooks/` (the learner-facing load path is the Hugging Face mirror
  `MedRAG/textbooks`: ~125,847 chunks, RecursiveCharacterTextSplitter at most 1000 chars, fields
  id/title/content/contents). Raw text is NEVER copied into `reference_app/`; `DEFAULT_CORPUS_DIR`
  walks up to the shared assets dir. The notebook teaching cells use a tiny hand-typed corpus so the
  index builds instantly on camera; the full corpus is shown referenced, not loaded live.
- **App artifact**: carried IN = finished Module 2 app + `medassist/rag/embeddings.py`
  (`embed`, `cosine_sim`, `EMBED_MODEL_ID`); produced OUT = the same app PLUS
  `medassist/rag/faiss_store.py` exposing `build_index()`, `search()`, `Index`, `CHUNK_CHARS`,
  `DEFAULT_CORPUS_DIR`. The agent behavior is unchanged this video; the index becomes a tool in
  Video 4.
- **Diagram index**:
  - Concept 1 (build the index: documents to a searchable store) -> `corpus-to-faiss-index.mmd`
    - Diagram slug: `corpus-to-faiss-index.mmd`
    - Diagram path: `plans/module3/video_3/diagrams/corpus-to-faiss-index.mmd`
    - Description: a `flowchart LR` pipeline of the build path. Several textbook documents
      `DOCS["18 medical textbooks (.txt)"]` flow into `CHUNK["chunk into ~800-char passages"]`, then
      `EMB["embed() -> all-MiniLM-L6-v2, L2-normalized 384-d float32"]`, then
      `IDX["faiss.IndexFlatIP(384) (index.add)"]`. Annotate that the embeddings are computed ONCE at
      build time and stored, and that each vector keeps a parallel source id + passage text. The
      message: a pile of documents becomes one searchable vector store.
  - Concept 2 (search the index: query to nearest passages) -> `query-to-nearest-passages.mmd`
    - Diagram slug: `query-to-nearest-passages.mmd`
    - Diagram path: `plans/module3/video_3/diagrams/query-to-nearest-passages.mmd`
    - Description: a `flowchart LR` query path. A user question
      `Q["question: 'normal resting heart rate?'"]` flows into `QEMB["embed([q]) -> same 384-d
      normalized vector"]`, then `SEARCH["index.search(q, k) -> scores, ids (top k)"]`, then
      `HITS["k nearest passages: source + text + cosine score"]`. Annotate that the query MUST be
      embedded with the SAME model and normalized the SAME way as the corpus, and that on unit
      vectors inner product equals cosine so search returns cosine-ranked neighbors. Add a small side
      note: "one pair at a time (Video 2) -> nearest of all passages at once (FAISS)."

## App Delta

What `before/app/` already contains (byte-for-byte equal to Video 2 `after/app/`):
- The LangGraph react agent in `medassist/agent/graph.py` (`build_agent()`, `DEFAULT_TOOLS`), routed
  through LiteLLM, with mem0 memory, guardrails (`guardrails/policy.py`), observability, and the
  inherited tools including `medassist/tools/file_search.py` (`file_search`, `build_index`).
- The Gradio chat app `app.py` (`respond()`), the live front end.
- `medassist/config` for provider and retrieval selection.
- The Module 3 RAG package so far: `medassist/rag/__init__.py` and `medassist/rag/embeddings.py`
  exposing `embed(texts, normalize=True)`, `cosine_sim(a, b)`, and `EMBED_MODEL_ID`
  (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim).
- There is NO `medassist/rag/faiss_store.py` yet.

What `after/app/` must add this video:
- A new module `medassist/rag/faiss_store.py` exposing exactly:
  - `CHUNK_CHARS = 800` - target passage size in characters.
  - `DEFAULT_CORPUS_DIR` - resolved by `_default_corpus_dir()`, which walks up from the file up to 8
    levels looking for `assets/medical_textbooks/` and falls back to the bare relative path. The
    corpus is read in place from the shared gitignored assets dir, never copied into the app.
  - `@dataclass class Index` with fields `faiss_index: faiss.Index`, `passages: list[str]`,
    `sources: list[str]` - the FAISS index kept together with its parallel passage text and source
    ids so a search result can name where it came from.
  - `_chunk(text: str) -> list[str]` - split a document into rough fixed-size chunks on line
    boundaries (accumulate lines until adding the next would exceed `CHUNK_CHARS`, then flush).
  - `build_index(corpus_dir: str = DEFAULT_CORPUS_DIR) -> Index` - read every `.txt` in `corpus_dir`
    (sorted), chunk each, collect `passages` and parallel `sources` (the textbook id = filename
    without `.txt`), then `vecs = embed(passages, normalize=True)`,
    `index = faiss.IndexFlatIP(vecs.shape[1])`, `index.add(vecs)`. Returns the `Index` dataclass.
    Builds on Video 2's `embed()` by EXACT name (normalize=True) so the vectors are unit length and
    inner product equals cosine.
  - `search(index: Index, query: str, k: int = 5) -> list[dict]` - `q = embed([query],
    normalize=True)`, cap `k` at `len(index.passages)` (return `[]` if empty), then
    `scores, ids = index.faiss_index.search(q, k)`, skip any `idx < 0`, and return a list of
    `{"source", "text", "score": float(score)}` dicts (at most k, each carrying its source textbook
    id, the passage text, and the cosine score).
- This new file does not touch the agent graph, the tools, the guardrails, or `app.py`. The agent is
  unchanged this video. The module is the local retrieval brain Video 4 imports
  (`from medassist.rag import faiss_store`) to build the `retrieve` tool by exact name.

The new code builds on the inherited app by importing `embed` from `medassist/rag/embeddings.py`
(the exact Video 2 artifact) and reusing the same L2-normalized 384-dim space; it adds FAISS on top
so retrieval scales from one pair to the whole corpus.

This video uses notebooks and slides in addition to the app, so it is NOT a pure app-wiring video.
sub_folders = [app, notebooks, slides].

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept.

- Slide 1 (hook): "We can score two meanings. Now do it against 125,000 passages, in milliseconds."
  Title plus a one-line setup that Video 2 gave us `cosine_sim` for one pair, but the real corpus is
  the whole MedQA 18-textbook set, and we need to find the nearest passages to a question fast.
- Slide 2 (the problem felt): "One pair at a time does not scale." Show the naive loop: embed the
  question, then `cosine_sim` against every one of ~125,000 chunks, sort, take the top. State that
  this is O(n) comparisons per question and is far too slow to do live; we need a data structure
  built for nearest-neighbor search.
- Slide 3 (the concept plus which diagram): "Build a vector index once." A FAISS index stores all the
  corpus vectors so a query jumps straight to its nearest neighbors. We chunk each textbook, embed
  the chunks ONCE with the same `all-MiniLM-L6-v2` model, normalize, and `index.add` them; carries
  diagram `corpus-to-faiss-index`. Stress: embeddings are computed at build time, not query time.
- Slide 4 (the mechanism): "Search returns the nearest passages." Embed the question with the SAME
  model, normalize the SAME way, call `index.search(q, k)`; because the vectors are unit length the
  `IndexFlatIP` inner product equals cosine, so the top hits are the cosine-nearest passages, each
  with its source and score; carries diagram `query-to-nearest-passages`.
- Slide 5 (bridge into the build): "The local retrieval brain." We write `build_index` and `search`
  in `medassist/rag/faiss_store.py` now, reusing `embed()` from Video 2; Video 4 wraps them in a
  `retrieve` tool and hands it to the agent so answers are grounded and cited. State one honest
  caveat: `IndexFlatIP` is exact brute-force (perfect recall, fine at our scale); at billions of
  vectors you switch to an approximate index (IVF or HNSW), and chunk size is a quality knob we tune
  later with DeepEval.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_3/before/notebooks/faiss_store.ipynb`
- **After notebook (solved)**:    `module_3/video_3/after/notebooks/faiss_store.ipynb`
- **Before app (full copy)**:     `module_3/video_3/before/app/`  (== Video 2 after/app)
- **After app (full copy)**:      `module_3/video_3/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install faiss-cpu + sentence-transformers + litellm, imports, key, smoke) | 4 min | Code (runnable) |
| Section 1: Concept 1 - Build a FAISS index over the corpus | 14 min | Problem + Diagram + 2 live-fill `# None` cells (isolated demo, then the app build) |
| Section 2: Concept 2 - Search the index for nearest passages | 12 min | Problem + Diagram + 2 live-fill `# None` cells (isolated demo, then the app build) |
| Section 3: Wrap-up, caveats (exact vs approximate, chunking), bridge to the retrieve tool | 4 min | Markdown |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `faiss_store`. Setup cells (installs, imports, key) are fully runnable in BOTH
the before and after notebooks. Teaching cells are a bare `# None` in the before notebook; the
filled, runnable version shown under each cell is what the after notebook contains and what the
instructor types on camera.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Video 3: Store and Search with FAISS 🗂️

In Video 2 we taught MedAssist to score how close two meanings are with `cosine_sim`. That works for
ONE pair. But the real medical corpus is the MedQA 18-textbook set, roughly 125,000 passages. We
cannot loop a cosine comparison over all of them for every question. In this notebook I build a
vector index so a question jumps straight to its nearest passages in milliseconds.

We will:
- feel why one-pair-at-a-time similarity does not scale to a real corpus,
- chunk a small corpus, embed every chunk once, and load the vectors into a FAISS `IndexFlatIP`,
- search the index with a question and read back the nearest passages with their source and score, and
- package this as `build_index()` and `search()` in `medassist/rag/faiss_store.py`, the local
  retrieval brain the agent's retrieve tool will call next video.

Learning objective: build a FAISS index over the corpus and run nearest-neighbor search.

Reminder on scope: MedAssist is informational, not diagnostic. It answers from a medical reference
corpus and never gives personalized diagnosis or dosing.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Setup

We install FAISS and the embedding library, import what we need, and paste our OpenAI key. These
cells are plumbing and run as-is. Run them top to bottom before the teaching cells. We add `faiss-cpu`
this video (it was not needed in Video 2). We reuse the same `embed()` recipe from Video 2, so every
vector here lives in the same 384-dimensional space.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
# torch, transformers and numpy are already on Colab; we add faiss-cpu (the index), and keep
# sentence-transformers (for embed) and litellm (course pattern). FAISS arrives THIS video.
!pip install -q faiss-cpu sentence-transformers litellm
```

## Cell 3 - Code: Imports + OpenAI key via getpass + LiteLLM smoke (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
import getpass, os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from litellm import completion

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")

# Quick smoke check that the key works through LiteLLM (the same call MedAssist uses elsewhere).
# This video does not use the LLM in its teaching cells; this just confirms the environment.
_smoke = completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "Reply with OK."}])
print(_smoke.choices[0].message.content)

# Re-create the Video 2 embed() so this notebook stands alone. In the app this lives in
# medassist/rag/embeddings.py and is imported; here we inline it so the index cells can call it.
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_model = SentenceTransformer(EMBED_MODEL_ID)

def embed(texts, normalize=True):
    vecs = _model.encode(texts, convert_to_numpy=True, normalize_embeddings=normalize)
    return vecs.astype("float32")

print(embed(["smoke test"]).shape)   # (1, 384) float32 - the shared space from Video 2
```

## Cell 4 - Markdown: Concept 1 - Beat 1 (Problem): one pair at a time does not scale

```markdown
## Section 1: Build a FAISS index over the corpus

Let me show the problem before the fix. In Video 2 we scored ONE pair of phrases with `cosine_sim`.
Now imagine the real corpus: roughly 125,000 passages from 18 medical textbooks. To answer a single
question the naive way, I would embed the question and then run a cosine comparison against every one
of those 125,000 vectors, sort them all, and take the top few. That is O(n) comparisons for every
single question, and the embeddings would be recomputed or scanned each time. It is far too slow to
do live. We need a data structure that is built for one job: given a query vector, return its nearest
neighbors fast.

<!-- on camera: say out loud "125,000 cosine comparisons per question, every question" and let the
absurdity land before showing the tiny timed loop below. -->
```

## Cell 5 - Code: Beat 1 problem demo - naive cosine loop over many passages (RUNNABLE, shows the pain)

```python
# This cell RUNS in both notebooks - it is the pain, not a teaching gap. It is NOT a # None.
# Fake a "corpus" of many passages by repeating a few, then time the naive all-pairs cosine scan.
import time
passages = ([
    "A normal resting heart rate for adults ranges from 60 to 100 beats per minute.",
    "Hypertension is blood pressure that is consistently above the normal range.",
    "The quarterly tax return was filed on time by the accounting department.",
] * 4000)                                  # ~12,000 passages, a small fraction of the real corpus
P = embed(passages)                        # embed them all once (this part is unavoidable)
q = embed(["what is a normal resting heart rate"])[0]

t0 = time.time()
scores = P @ q                             # one dot product per passage: the naive O(n) scan
best = int(np.argmax(scores))
dt = (time.time() - t0) * 1000
print(f"scanned {len(passages)} passages in {dt:.1f} ms, best score {scores[best]:.3f}")
print("best passage:", passages[best][:60])
# Even at 12k it is noticeable; at 125k, for every question, this scan is the bottleneck.
```

## Cell 6 - Markdown: Concept 1 - Beat 2 (Diagram): documents become a searchable vector store

```markdown
The fix is to do the expensive work ONCE, at build time, and store the result in a structure designed
for nearest-neighbor search. We chunk each textbook into passages, embed every chunk with the same
`all-MiniLM-L6-v2` model from Video 2, normalize the vectors, and add them to a FAISS index. After
that, the corpus is a single searchable store: the vectors live in the index, and we keep a parallel
list of each passage's text and source so a hit can say where it came from.

<!-- DIAGRAM: the build pipeline - several textbook .txt documents flow into a chunker, then into
embed() (all-MiniLM-L6-v2, normalized 384-d float32), then into faiss.IndexFlatIP via index.add.
Emphasize embeddings are computed once at build time, and each vector keeps its source id + text. -->

[View build diagram](diagrams/corpus-to-faiss-index.mmd)

- Diagram slug: `corpus-to-faiss-index.mmd`
- Diagram path: `plans/module3/video_3/diagrams/corpus-to-faiss-index.mmd`
- Description: A `flowchart LR` build pipeline. `DOCS["18 medical textbooks (.txt)"] -->
  CHUNK["chunk into ~800-char passages"] --> EMB["embed() -> all-MiniLM-L6-v2, L2-normalized 384-d
  float32"] --> IDX["faiss.IndexFlatIP(384), index.add(vecs)"]`. Annotate EMB "computed ONCE at
  build time" and IDX "stores all vectors; parallel passages[] + sources[] keep text and origin."
  The message: a pile of documents becomes one searchable vector store.

## Cell 7 - Markdown: Concept 1 - Beat 3 lead-in (isolated demo)

```markdown
Isolated demo of building an index, away from MedAssist and away from the file layout. We take a few
hand-typed passages, embed them normalized, and load them into a `faiss.IndexFlatIP`. We just want to
SEE the index fill up: how many vectors it holds and that the dimension matches our 384-d space. The
key recipe: normalized vectors plus `IndexFlatIP` means the index's inner product equals cosine.
```

## Cell 8 - Code: Concept 1 - Beat 3 (isolated demo) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# A tiny standalone corpus. Embed normalized, then add to an IndexFlatIP. No app, no files.
demo_passages = [
    "A normal resting heart rate for adults is 60 to 100 beats per minute.",
    "Tachycardia means the heart is beating faster than normal.",
    "Hypertension is persistently high blood pressure.",
    "The quarterly tax return was filed on time.",
]
demo_vecs = embed(demo_passages, normalize=True)        # (4, 384) float32, unit length
print("vectors:", demo_vecs.shape, demo_vecs.dtype)

index = faiss.IndexFlatIP(demo_vecs.shape[1])           # 384-d; IP on unit vectors == cosine
index.add(demo_vecs)                                     # load all vectors into the index
print("index holds", index.ntotal, "vectors")           # 4
# The index now stores 4 vectors. Because they are normalized, an inner-product search is a cosine
# search. Next we will ask it for the nearest passage to a question.
```

## Cell 9 - Markdown: Concept 1 - Beat 4 lead-in (the app build): build_index() over the corpus

```markdown
That demo built an index from a Python list. MedAssist needs to build one from the real corpus on
disk: 18 textbook files in the shared `assets/medical_textbooks/` directory, chunked into passages,
each chunk remembering which textbook it came from. So we write the first function of
`medassist/rag/faiss_store.py`: `build_index(corpus_dir)`. It reads every `.txt`, chunks it into
roughly `CHUNK_CHARS`-sized passages on line boundaries, calls our Video 2 `embed()` (normalized) on
all passages, builds a `faiss.IndexFlatIP(384)`, and returns an `Index` dataclass that keeps the FAISS
index together with the parallel `passages` and `sources` lists. The corpus is read in place from
`assets/`, never copied into the app.

<!-- on camera: name medassist/rag/faiss_store.py, build_index, the Index dataclass, and embed() out
loud; stress that sources[] is parallel to passages[] so a hit can say which textbook it came from. -->
```

## Cell 10 - Code: Concept 1 - Beat 4 (build_index + the Index dataclass) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# This is the build half of medassist/rag/faiss_store.py. CHUNK_CHARS is the target passage size.
from dataclasses import dataclass

CHUNK_CHARS = 800

@dataclass
class Index:
    faiss_index: object        # a faiss.Index in the app; kept with its passages + sources
    passages: list
    sources: list

def _chunk(text):
    # Rough fixed-size chunks on line boundaries: accumulate lines until the next would overflow.
    chunks, buf = [], ""
    for line in text.splitlines():
        if len(buf) + len(line) + 1 > CHUNK_CHARS and buf:
            chunks.append(buf.strip()); buf = ""
        buf += line + "\n"
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if c]

def build_index(corpus_dir):
    # Read every .txt, chunk it, keep a parallel source id (filename without .txt) per chunk.
    passages, sources = [], []
    for name in sorted(os.listdir(corpus_dir)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(corpus_dir, name), encoding="utf-8", errors="ignore") as fh:
            for chunk in _chunk(fh.read()):
                passages.append(chunk); sources.append(name[:-4])
    vecs = embed(passages, normalize=True)              # Video 2 embed(): unit 384-d float32
    index = faiss.IndexFlatIP(vecs.shape[1])            # IP on unit vectors == cosine
    index.add(vecs)
    return Index(faiss_index=index, passages=passages, sources=sources)

# Build against a tiny on-disk corpus so it runs instantly on camera (the real corpus is in assets/).
os.makedirs("mini_corpus", exist_ok=True)
open("mini_corpus/Cardiology_Tiny.txt", "w").write(
    "A normal resting heart rate for adults is 60 to 100 beats per minute.\n"
    "Tachycardia is a resting heart rate over 100 beats per minute.\n")
open("mini_corpus/Finance_Tiny.txt", "w").write(
    "The quarterly tax return was filed on time by the accounting department.\n")

idx = build_index("mini_corpus")
print("passages:", len(idx.passages), "| sources:", sorted(set(idx.sources)))
# A folder of .txt files is now one searchable index, each passage tagged with its textbook.
```

## Cell 11 - Markdown: Concept 2 - Beat 1 (Problem): we have an index, now we need to query it

```markdown
## Section 2: Search the index for nearest passages

We built an index, but an index is useless until we can ask it questions. A FAISS index does not take
text; it takes a query VECTOR. And there is a trap: if we embed the question with a different model,
or skip normalization, the query vector will not live in the same space as the stored vectors and the
results will be garbage. FAISS also has a shape contract: the query must be a 2D float32 array, and
`index.search` returns two 2D arrays (the scores and the row ids of the hits). We need to honor that
contract and translate the row ids back into the passages and sources we stored.

<!-- on camera: stress the two traps - SAME model + SAME normalization for the query, and the 2D
float32 shape - before showing the search call. -->
```

## Cell 12 - Markdown: Concept 2 - Beat 2 (Diagram): query to nearest passages

```markdown
Searching is the mirror of building. We embed the question with the SAME `all-MiniLM-L6-v2` model and
normalize it the SAME way, then call `index.search(q, k)`. Because every vector is unit length, the
`IndexFlatIP` inner product equals cosine, so the index hands back the k cosine-nearest neighbors as
two arrays: their scores and their row ids. We map each row id back to its stored passage text and
source id, and we have the top passages, ranked by meaning, with where each one came from.

<!-- DIAGRAM: the query path - a question flows into embed([q]) (same 384-d normalized vector), then
index.search(q, k) returns scores + ids (top k), then we map ids back to passages[]/sources[] to get
k hits, each with source + text + cosine score. Note: same model + same normalization as the corpus;
on unit vectors inner product == cosine. -->

[View search diagram](diagrams/query-to-nearest-passages.mmd)

- Diagram slug: `query-to-nearest-passages.mmd`
- Diagram path: `plans/module3/video_3/diagrams/query-to-nearest-passages.mmd`
- Description: A `flowchart LR` query path. `Q["question"] --> QEMB["embed([q]) -> same 384-d
  normalized vector"] --> SEARCH["index.search(q, k) -> scores, ids (top k)"] -->
  MAP["map ids -> passages[]/sources[]"] --> HITS["k nearest passages: source + text + cosine
  score"]`. Annotate "same model + same normalization as the corpus" and "on unit vectors inner
  product == cosine." Side note contrasting Video 2's one-pair scan with FAISS searching all at once.

## Cell 13 - Markdown: Concept 2 - Beat 3 lead-in (isolated demo)

```markdown
Isolated demo of searching, on the small `index` we built in Cell 8. We embed a question the same way
the passages were embedded, call `index.search`, and inspect the raw return: two 2D arrays, scores
and ids. We will see the shape contract directly and read which demo passage came back first.
```

## Cell 14 - Code: Concept 2 - Beat 3 (isolated demo) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# Search the small index from Cell 8. Embed the query the SAME way (normalized), keep it 2D float32.
q = embed(["what is a normal resting heart rate"], normalize=True)   # shape (1, 384) float32
print("query shape:", q.shape, q.dtype)

scores, ids = index.search(q, 2)        # ask for the 2 nearest; returns two 2D arrays
print("scores:", scores)                # shape (1, 2): cosine scores of the top 2
print("ids:", ids)                      # shape (1, 2): row ids into demo_passages
print("top hit:", demo_passages[int(ids[0][0])], "| score", round(float(scores[0][0]), 3))
# The heart-rate passage comes back first with the highest score. ids index back into our passages.
```

## Cell 15 - Markdown: Concept 2 - Beat 4 lead-in (the app build): the search() function

```markdown
Now we add the second function of `medassist/rag/faiss_store.py`: `search(index, query, k=5)`. It does
exactly what the demo did, but against our `Index` dataclass and returning clean, citable results. It
embeds the query normalized, caps k at the number of passages (so a small corpus does not error),
calls `index.faiss_index.search`, skips any -1 id (FAISS returns -1 when fewer than k results exist),
and returns a list of `{"source", "text", "score"}` dicts. That dict shape is the contract Video 4's
retrieve tool turns into `[source] text` citation lines. With `build_index` and `search` together,
this is the "After": a local FAISS index that returns the most relevant passages for a query.

<!-- on camera: name medassist/rag/faiss_store.py and search() out loud, run it on idx from Cell 10,
and read the returned source + score so the citation shape is concrete for next video. -->
```

## Cell 16 - Code: Concept 2 - Beat 4 (search + run it on the built index) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# This is the search half of medassist/rag/faiss_store.py: search() over the Index dataclass.
def search(index, query, k=5):
    q = embed([query], normalize=True)                 # same model + normalization as the corpus
    k = min(k, len(index.passages))
    if k == 0:
        return []
    scores, ids = index.faiss_index.search(q, k)       # cosine-ranked because vectors are unit length
    results = []
    for score, i in zip(scores[0], ids[0]):
        if i < 0:                                       # FAISS uses -1 when fewer than k hits exist
            continue
        results.append({"source": index.sources[i], "text": index.passages[i], "score": float(score)})
    return results

# Run it on idx from Cell 10 (the on-disk mini corpus). The "After": passages ranked by meaning.
for hit in search(idx, "what is a normal resting heart rate", k=2):
    print(f"[{hit['source']}] {hit['score']:.3f}  {hit['text'][:60]}")
# The cardiology passage ranks first with its source id and cosine score - ready to be cited.
```

## Cell 17 - Markdown: Concept 2 - Beat 4 continued: the full corpus is referenced, not loaded live

```markdown
On camera we built against a two-file mini corpus so it runs instantly. In the real app,
`build_index()` defaults to `DEFAULT_CORPUS_DIR`, which resolves to the shared
`assets/medical_textbooks/` directory (the MedQA 18-textbook set, ~125,000 chunks). That corpus is
gitignored and read in place; it is never copied into MedAssist. Building over all 18 textbooks takes
a few minutes once, after which every search is milliseconds. We do not run the full build live here;
we just point at where it lives.

<!-- on camera: show DEFAULT_CORPUS_DIR resolving to assets/medical_textbooks/ and say "build once,
search forever" - the embeddings are the slow part and they are done at build time. -->
```

## Cell 18 - Code: Concept 2 - Beat 4 - DEFAULT_CORPUS_DIR resolution (RUNNABLE, no full build)

```python
# This cell RUNS in both notebooks - it just resolves the shared corpus path. It is NOT a # None.
def _default_corpus_dir():
    # Walk up from here looking for assets/medical_textbooks/ (the shared, gitignored corpus).
    d = os.path.abspath(".")
    for _ in range(8):
        cand = os.path.join(d, "assets", "medical_textbooks")
        if os.path.isdir(cand):
            return cand
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return "assets/medical_textbooks"

DEFAULT_CORPUS_DIR = _default_corpus_dir()
print("real corpus dir:", DEFAULT_CORPUS_DIR)
# In the app, build_index(DEFAULT_CORPUS_DIR) indexes the full MedQA set. We do not run that here;
# the mini corpus above proves the mechanism. The raw text is never copied into the app.
```

## Cell 19 - Markdown: Wrap-up and bridge to the retrieve tool

```markdown
## Wrap-up

MedAssist now has a local retrieval brain. We chunked a corpus, embedded every passage ONCE with the
same `embed()` from Video 2, loaded the vectors into a `faiss.IndexFlatIP(384)`, and searched it for
the nearest passages to a question, each result carrying its source textbook and cosine score. All of
this lives in `medassist/rag/faiss_store.py` as `build_index()` and `search()`, with the `Index`
dataclass holding the index next to its passages and sources. We felt the payoff: instead of scanning
every passage for every question, the index returns the nearest neighbors in milliseconds.

Two honest caveats worth carrying forward. First, `IndexFlatIP` is exact brute-force: it compares
against every vector, so recall is perfect but search time grows with the corpus. At our scale that is
fine, but at billions of vectors you switch to an approximate index like IVF or HNSW, trading a little
recall for big speed. Second, chunk size is a real quality knob: too big and a passage mixes topics,
too small and it loses context. We hard-coded `CHUNK_CHARS = 800` here; later in this module we tune
chunk size, overlap, and k with DeepEval instead of guessing.

Next video we hand this index to the agent. We wrap `build_index()` + `search()` in a `retrieve` tool
(`medassist/rag/retrieve.py`), build the index once and cache it, and register that tool on the
agent's `DEFAULT_TOOLS` in place of the Module 2 keyword `file_search`. From then on MedAssist answers
from retrieved passages and cites them. The keyword search that missed meaning is finally replaced by
real local RAG.

Take-home notes worth remembering: build the index once (embedding is the slow part, done at build
time); use the SAME embedding model and the SAME normalization for the corpus and the query, or the
vectors do not live in the same space; on unit vectors `IndexFlatIP` inner product equals cosine, so
search returns cosine-ranked neighbors; keep a parallel `passages`/`sources` list so every hit can be
cited; and remember the index type (exact vs approximate) and chunk size are choices, not constants.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear (build a FAISS index over the corpus and run
      nearest-neighbor search)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (finished Module 2 app + `medassist/rag/embeddings.py` in; new `medassist/rag/faiss_store.py`
      with `build_index()`, `search()`, `Index`, `CHUNK_CHARS`, `DEFAULT_CORPUS_DIR` out)
- [ ] before/app == prior after/app recorded: byte-identical to Video 2 after/app
- [ ] Colab setup: install (faiss-cpu, sentence-transformers, litellm) + imports + getpass + LiteLLM
      smoke + inlined embed(), all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Concept 1 carries diagram `corpus-to-faiss-index`; Concept 2 carries `query-to-nearest-passages`
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16); filled reference shown for
      the after notebook only
- [ ] Runnable (not `# None`) demo cells are clearly marked: Cell 5 (naive cosine scan), Cell 18
      (corpus dir resolution)
- [ ] Beat 3 is an isolated demo (hand-typed list, no app); Beat 4 advances MedAssist (the
      rag/faiss_store module functions)
- [ ] Beat 4 names the prior app artifact by exact name (imports `embed` from
      `medassist/rag/embeddings.py`; the new module is `medassist/rag/faiss_store.py`)
- [ ] app_artifact_in = finished Module 2 app + `medassist/rag/embeddings.py`
      (`embed`, `cosine_sim`, `EMBED_MODEL_ID`); app_artifact_out = same app +
      `medassist/rag/faiss_store.py` (`build_index`, `search`, `Index`, `CHUNK_CHARS`,
      `DEFAULT_CORPUS_DIR`)
- [ ] Slides outline present (5-slide BEFORE deck)
- [ ] Full corpus referenced from gitignored `assets/medical_textbooks/`, never copied; teaching
      cells use a tiny corpus so the index builds instantly on camera
- [ ] Library versions web-verified current stable (faiss-cpu 1.14.3; sentence-transformers 5.6.x;
      IndexFlatIP on normalized vectors == cosine); no numpy pin needed
- [ ] Key gotchas captured as narration cues (same model + same normalization for query and corpus;
      2D float32 query shape; search returns 2D scores + ids; FAISS uses -1 for missing hits)
- [ ] Recording timing reasonable (~34 min); the mini corpus indexes instantly on camera
- [ ] Wrap-up bridges to Video 4 (the retrieve tool wraps build_index + search) and to DeepEval tuning
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM (smoke only); faiss-cpu + sentence-transformers;
      no SageMaker, no boto3, no Bedrock (epilogue only)
- [ ] No branding (no Datatrainers, Pluralsight, or external training company)
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose

# RESEARCH VALIDATED (June 2026)

1. https://pypi.org/project/faiss-cpu/ - faiss-cpu latest stable is 1.14.3 (released June 12, 2026);
   `pip install faiss-cpu` installs the CPU build cleanly on Colab; imported as `import faiss`.
2. https://github.com/facebookresearch/faiss/issues/1119 - for cosine similarity with IndexFlatIP,
   normalize vectors first (faiss.normalize_L2 mutates in place, no copy); on normalized vectors the
   inner product ranges from -1 to +1 and equals cosine similarity.
3. https://github.com/facebookresearch/faiss/issues/95 - `index = faiss.IndexFlatIP(d)`; IP stands
   for inner product, and on normalized vectors the inner product becomes cosine similarity, so
   IndexFlatIP over unit vectors returns cosine-ranked nearest neighbors.
4. https://github.com/matsui528/faiss_tips - FAISS nearest-neighbor search: the query must be a 2D
   float32 array; `index.search(q, k)` returns two 2D arrays (the distances/scores and the integer
   row ids of the hits), with -1 ids when fewer than k results exist.
5. https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index - choosing an index
   is about scale and number of searches; a flat (exact, brute-force) index gives exact results but
   scans every vector, while IVF or HNSW give approximate, much faster search at large scale.
6. https://huggingface.co/datasets/MedRAG/textbooks - the MedRAG/textbooks corpus is the MedQA 18
   English medical textbooks, processed into chunks of no more than 1000 characters with LangChain's
   RecursiveCharacterTextSplitter; fields id/title/content/contents (~125,847 chunks).
7. https://www.firecrawl.dev/blog/best-chunking-strategies-rag-llms-2026 - chunk size is a key RAG
   quality knob: fixed-size character chunking is fast but can split context and degrade retrieval
   precision; recursive splitting with overlap around a few hundred tokens is a common recommendation,
   which is why chunk size is worth tuning rather than fixing blindly.
