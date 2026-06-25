# Module 3 Video 3: Store and Search with FAISS - Build Plan

sub_folders: [app, notebooks, slides]
slug: faiss-index

## Context

MedAssist can now measure MEANING. Video 2 added `medassist/rag/embeddings.py`, which exposes
`embed(texts, normalize=True) -> ndarray` (sentence-transformers `all-MiniLM-L6-v2`, 384-dim,
L2-normalized float32) and `cosine_sim(a, b) -> float`. The learner saw that "fast heart rate" and
"tachycardia" land close in vector space even with no shared words. But that win was demonstrated one
pair at a time: to find the best passage in the corpus you would call `cosine_sim` against every
single chunk and sort the scores yourself. With 18 medical textbooks and over a hundred thousand
chunks, that brute-by-hand approach is hopeless. We need something that stores every passage vector
once and answers "what is nearest to THIS question" in milliseconds.

This video adds the local retrieval brain: a FAISS index. We chunk each textbook, embed the chunks
with the SAME `embed()` from video 2, add the normalized vectors to a `faiss.IndexFlatIP`, and then
search it with a normalized query vector. Because the vectors are unit length, FAISS inner product
equals cosine similarity, so `index.search(q, k)` returns the cosine-nearest passages directly. FAISS
stores only numbers, so we keep the passage text and its source textbook id in parallel lists beside
the index and stitch them back onto each result. The output of `search` is a ranked list of
`{source, text, score}` dicts: the nearest passages to a question, with where they came from.

The key insight the learner leaves with: an embedding model turns text into meaning-vectors; a vector
INDEX (FAISS) makes searching millions of those vectors fast and exact. The index holds the vectors;
WE hold the text. Build once, query forever.

**Coordination with Video 2**: Video 2 hands forward `medassist/rag/embeddings.py` with `embed()` and
`cosine_sim()` and the shared model id `EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"`.
So `before/app` of this video equals Video 2 `after/app` byte-for-byte. `app_artifact_in` of this
video equals `app_artifact_out` of Video 2: the `medassist/rag/` package, `embed`, `cosine_sim`,
`EMBED_MODEL_ID`, plus the inherited Module 2 agent (`agent/graph.py` `build_agent`, `tools/`,
`app.py` `respond`, `config`).

**Coordination with Video 4**: This video hands forward `medassist/rag/faiss_store.py` with
`build_index(corpus_dir) -> Index`, `search(index, query, k=5) -> list[dict]`, the `Index` dataclass
(`faiss_index`, `passages`, `sources`), `CHUNK_CHARS`, and `DEFAULT_CORPUS_DIR`. Video 4
(retrieve-tool) wraps this in `medassist/rag/retrieve.py` `retrieve(query, k=5)` (index built once and
cached) and swaps the agent's keyword `file_search` for the semantic `retrieve` tool, so the search
built here becomes the grounded, cited answer path. Beat 4's `build_index`/`search` are the exact
spine Video 4 calls.

**Key decisions:**
- **Environment**: local + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (from Module 2 on). This video is RETRIEVAL only and makes
  NO model call in the concept notebook: building and searching a FAISS index needs no LLM. The model
  is named only as the consumer downstream (Video 4 feeds retrieved passages to the agent).
- **Library choices**: `sentence-transformers` (for `embed`, inherited from video 2) and `faiss-cpu`
  (1.14.3, June 2026) for the index. `numpy` for the vectors. No langgraph, no litellm, no pinecone in
  this video's notebook (Pinecone + Haystack arrive in Video 5).
- **Dataset / source choices**: the MedQA 18-textbook corpus, read from the course repo
  `assets/medical_textbooks/` (gitignored, never copied into reference_app/). Learners load the HF
  mirror `MedRAG/textbooks` (125,847 chunks, each at most 1000 chars; cite Xiong et al. 2024,
  arXiv:2402.13178). A tiny fixture corpus is used in tests.
- **App artifact**: carried IN = `medassist.rag.embeddings.embed`,
  `medassist.rag.embeddings.cosine_sim`, `medassist.rag.embeddings.EMBED_MODEL_ID` (by exact name).
  Produced OUT = `medassist.rag.faiss_store.build_index`, `medassist.rag.faiss_store.search`,
  `medassist.rag.faiss_store.Index`, `medassist.rag.faiss_store.CHUNK_CHARS`,
  `medassist.rag.faiss_store.DEFAULT_CORPUS_DIR`.
- **Diagram index**:
  - Diagram slug: `faiss-index-build.mmd`
  - Diagram path: `plans/module3/video_3/diagrams/faiss-index-build.mmd`
  - Description: the OFFLINE build pipeline. LEFT: a stack of corpus documents
    (`assets/medical_textbooks/*.txt`). Flow rightward through stages: "chunk each doc (CHUNK_CHARS,
    line-bounded)" -> a list of passage strings + a parallel list of source ids -> "embed(passages,
    normalize=True)" producing a float32 matrix of shape (n_passages, 384) with each row unit length ->
    "faiss.IndexFlatIP(384); index.add(vecs)". END STATE on the right: an `Index` box holding three
    things side by side: the faiss_index (vectors only), the passages list, and the sources list,
    aligned by row position (annotate "row i of the index == passages[i] == sources[i]"). Caption the
    punchline: FAISS stores only the numbers; we keep the text and source beside it, aligned by index.
  - Diagram slug: `faiss-query-search.mmd`
  - Diagram path: `plans/module3/video_3/diagrams/faiss-query-search.mmd`
  - Description: the ONLINE query path. START: a user question ("what is a normal resting heart
    rate?"). Flow: "embed([query], normalize=True)" -> a single normalized 384-dim query vector ->
    "index.search(q, k)" against the IndexFlatIP -> two arrays `scores` and `ids` each of shape (1, k).
    Then a "stitch" step: for each id, look up `passages[id]` and `sources[id]` and pair with the
    score, dropping any id < 0 -> a ranked list of `{source, text, score}`. Add a bold side note box:
    "the query MUST be embedded and normalized the SAME way the passages were, else inner product is
    not cosine and ranking goes random." Caption: because vectors are unit length, IndexFlatIP inner
    product == cosine, so search returns the cosine-nearest passages.

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `medassist/rag/__init__.py` and `medassist/rag/embeddings.py` -> `embed(texts, normalize=True) ->
  np.ndarray` (shape `(len(texts), 384)`, float32, L2-normalized when `normalize=True`), `cosine_sim(a,
  b) -> float`, and `EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"` plus the lazy
  `_get_model()` loader.
- The inherited Module 2 agent: `medassist/agent/graph.py` -> `build_agent()` + the tool list,
  `medassist/tools/file_search.py` -> `file_search()` (the keyword search, still in place this video),
  `medassist/tools/schemas.py` -> `tool_spec()`, `medassist/guardrails/policy.py`,
  `medassist/app.py` -> `respond()` (the live Gradio UI), `medassist/config.py`, the LiteLLM client,
  and mem0 memory.

What `after/app/` must add this video:
- NEW module `medassist/rag/faiss_store.py` exposing:
  - `CHUNK_CHARS = 800`: the rough per-chunk character budget for `_chunk`.
  - `Index` dataclass with three aligned fields: `faiss_index: faiss.Index`, `passages: list[str]`,
    `sources: list[str]` (row i of the faiss index corresponds to `passages[i]` and `sources[i]`).
  - `_chunk(text) -> list[str]`: split a document into line-bounded chunks of about `CHUNK_CHARS`
    characters (accumulate lines into a buffer, flush when adding the next line would exceed the
    budget; drop empty chunks).
  - `_default_corpus_dir() -> str` and `DEFAULT_CORPUS_DIR`: walk up from this file (up to 8 levels)
    until `assets/medical_textbooks/` is found, so the shared corpus is read in place regardless of cwd
    and is never copied into reference_app/.
  - `build_index(corpus_dir=DEFAULT_CORPUS_DIR) -> Index`: read every `.txt` in `corpus_dir` (sorted),
    `_chunk` each file, collect `passages` and a parallel `sources` (the file name without `.txt`),
    then `vecs = embed(passages, normalize=True)`, `index = faiss.IndexFlatIP(vecs.shape[1])`,
    `index.add(vecs)`, and return `Index(faiss_index=index, passages=passages, sources=sources)`. It
    calls `embed` from video 2 by exact name.
  - `search(index, query, k=5) -> list[dict]`: `q = embed([query], normalize=True)`; clamp `k` to
    `len(index.passages)` (return `[]` if empty); `scores, ids = index.faiss_index.search(q, k)`; for
    each `(score, idx)` in `zip(scores[0], ids[0])` skip `idx < 0`, else append `{"source":
    index.sources[idx], "text": index.passages[idx], "score": float(score)}`.
- No change to the agent, tools, guardrails, app.py, config, memory, or the LiteLLM client this video.
  `file_search` (the Module 2 keyword tool) is untouched here; it is superseded by `retrieve` in
  Video 4, not this one. The Gradio UI keeps running unchanged; the new index is library-level only
  and becomes user-facing when Video 4 wires it into the agent.

Beat 4 builds on the Video 2 artifact by exact name: `embed` (`medassist.rag.embeddings.embed`) is
called inside `build_index` and `search`, and the shared `EMBED_MODEL_ID` guarantees the index, the
build vectors, and the query vector all live in the same 384-dim space.

app_artifact_in: `medassist.rag.embeddings.embed`, `medassist.rag.embeddings.cosine_sim`,
`medassist.rag.embeddings.EMBED_MODEL_ID`
app_artifact_out: `medassist.rag.faiss_store.build_index`, `medassist.rag.faiss_store.search`,
`medassist.rag.faiss_store.Index`, `medassist.rag.faiss_store.CHUNK_CHARS`,
`medassist.rag.faiss_store.DEFAULT_CORPUS_DIR`

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(store the corpus in a FAISS index and search it for the nearest passages):
- Slide 1: Title hook - "Store and Search with FAISS." Subtitle: build once, query forever.
- Slide 2: The problem felt - in video 2 we scored similarity ONE pair at a time. To find the best
  passage you would `cosine_sim` your question against every chunk and sort by hand. Across 18
  textbooks and 125k chunks that does not scale. We need an index that searches all of them at once.
- Slide 3: The concept - a vector INDEX stores every passage vector once and answers "nearest to this
  query" fast. Show the build pipeline: docs -> chunk -> embed (the same `embed` from video 2) ->
  normalize -> add to `IndexFlatIP`. Present `faiss-index-build.mmd`.
- Slide 4: The mechanic - because vectors are UNIT length, FAISS inner product equals cosine, so
  `index.search(q, k)` returns the cosine-nearest passages. FAISS stores only numbers; we keep the
  passage text and source beside it, aligned by row. Present `faiss-query-search.mmd`, highlighting
  the "normalize the query the same way" warning.
- Slide 5: The payoff and the bridge - one call returns the top-k most relevant passages with their
  source textbook and a score, in milliseconds. We add `rag/faiss_store.py` with `build_index` and
  `search`. Next video turns this into a `retrieve` TOOL the agent calls, so answers are grounded in
  these passages and can cite them.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_3/before/notebooks/faiss_index.ipynb`
- **After notebook (solved)**:    `module_3/video_3/after/notebooks/faiss_index.ipynb`
- **Before app (full copy)**:     `module_3/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_3/video_3/after/app/`   (adds medassist/rag/faiss_store.py)
- **Before slides (HTML deck)**:  `module_3/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - similarity one pair at a time does not scale | 5 min | Problem markdown + naive brute-force demo (runnable) |
| Section 2: The FAISS diagrams (build + query) | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - tiny IndexFlatIP, add and search | 8 min | Beat 3, live-fill # None |
| Section 4: App build - faiss_store.build_index + search over the corpus | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 4 | 3 min | Markdown |
| **Total** | **~34 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (store the corpus in a FAISS index and search it), taught with the full 4-beat
arc. Setup cells are fully runnable in both before and after. Teaching code cells are a bare `# None`
in before; filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Store and Search with FAISS 🔎

In the last video we turned text into meaning-vectors with `embed()` and scored similarity with
`cosine_sim()`. But we did it ONE pair at a time. To find the best passage in the whole medical
corpus you would compare your question against every chunk and sort by hand. Across 18 textbooks and
over 100,000 chunks, that does not scale.

In this video you will:
- Feel why pairwise similarity does not scale to a real corpus.
- Learn what a vector INDEX is: it stores every passage vector once and finds the nearest ones fast.
- Build a FAISS `IndexFlatIP` so inner product equals cosine on normalized vectors.
- Chunk and embed the corpus into the index, then search it and get back the nearest passages with
  their source textbook and score.

The big idea: the embedding model gives you meaning; the index makes searching that meaning fast and
exact. Build the index once, query it forever.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install `faiss-cpu` (the vector index) and `sentence-transformers` (the same embedding model from
video 2), then load a small corpus to index. No OpenAI key is needed in this video: building and
searching a FAISS index is pure retrieval, no model call. These setup cells are fully runnable; you
fill in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q faiss-cpu==1.14.3 sentence-transformers
```

## Cell 3 - Code: Imports + the shared embed() from video 2 (runnable setup)

```python
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# The SAME embedding model id MedAssist uses everywhere (video 2). One shared 384-dim space so the
# index vectors and the query vector always match.
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_model = SentenceTransformer(EMBED_MODEL_ID)

def embed(texts, normalize=True):
    """Embed texts into a float32 (len(texts), 384) array. With normalize=True the rows are unit
    length, so a dot product equals cosine similarity. This is MedAssist's medassist.rag.embeddings.embed."""
    vecs = _model.encode(texts, convert_to_numpy=True, normalize_embeddings=normalize)
    return vecs.astype("float32")

print("embed ready, dim:", embed(["hello"]).shape[1])
```

## Cell 4 - Code: A tiny corpus to index (runnable setup)

```python
# A handful of medical passages standing in for the real corpus, each tagged with its source
# textbook. In the app the corpus is the MedQA 18-textbook set under assets/medical_textbooks/.
CORPUS = [
    ("Cardiology", "A normal resting heart rate for adults ranges from 60 to 100 beats per minute."),
    ("Cardiology", "Tachycardia is a heart rate that exceeds the normal resting rate, above 100 bpm."),
    ("Endocrine",  "Type 2 diabetes is characterized by insulin resistance and high blood glucose."),
    ("Respiratory","Asthma causes reversible airway narrowing, wheezing, and shortness of breath."),
    ("Renal",      "The kidneys filter blood to form urine and regulate fluid and electrolyte balance."),
]
SOURCES = [src for src, _ in CORPUS]
PASSAGES = [text for _, text in CORPUS]
print(len(PASSAGES), "passages loaded")
```

## Cell 5 - Markdown: Beat 1 - the problem (pairwise does not scale)

```markdown
## Section 1: The problem - similarity one pair at a time does not scale

Video 2 let us score how close two meanings are. To find the best passage for a question, the obvious
move is: embed the question, then compute `cosine_sim` against EVERY passage and sort. That works for
five passages. It is hopeless for 125,000 chunks, and it gets slower with every document we add. We
need a structure that stores all the vectors once and answers "nearest to this query" instantly.

<!-- on camera: stress that the naive loop is correct but O(n) per query and recomputed every time.
The gap is not correctness, it is that there is no INDEX doing the work for us. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# The brute-force way: embed the query, score it against every passage by hand, sort.
def cosine_sim(a, b):
    a = np.asarray(a, dtype="float32").ravel(); b = np.asarray(b, dtype="float32").ravel()
    return float(np.dot(a, b))  # rows are already unit length, so dot == cosine

q = embed(["what is a normal resting heart rate"])[0]
doc_vecs = embed(PASSAGES)
scored = sorted(
    ({"source": s, "text": t, "score": cosine_sim(q, v)} for s, t, v in zip(SOURCES, PASSAGES, doc_vecs)),
    key=lambda r: r["score"], reverse=True,
)
for r in scored[:2]:
    print(round(r["score"], 3), r["source"], "-", r["text"][:50])
# Correct - but imagine running this loop against 125,000 chunks on every single question.
```

## Cell 7 - Markdown: Beat 2 - the build diagram

```markdown
## Section 2: What a vector index is (diagram first)

Before any code: a FAISS index stores every passage vector ONCE. Building it is an offline pipeline:
take the documents, chunk them, embed the chunks (the same `embed` from video 2), normalize, and add
the vectors to the index. FAISS stores only the numbers, so we keep the passage text and its source
in parallel lists aligned to the index rows.

<!-- DIAGRAM: faiss-index-build -->

The diagram shows the build pipeline: documents -> chunk -> embed + normalize -> IndexFlatIP, ending
in an Index that holds the faiss vectors plus the aligned passages and sources lists.
```

## Cell 8 - Markdown: Beat 2 - the query diagram

```markdown
The second diagram shows the query path at runtime: embed the question the SAME way, search the index,
and stitch the returned ids back to their passage text and source.

<!-- DIAGRAM: faiss-query-search -->

The diagram shows: query -> embed + normalize -> index.search(q, k) -> (scores, ids) -> look up
passages[id] and sources[id] -> ranked {source, text, score}. Because vectors are unit length,
IndexFlatIP inner product equals cosine, so the results are cosine-nearest. The warning box: normalize
the query exactly like the passages, or the ranking goes random.
```

## Cell 9 - Markdown: Beat 3 - isolated demo lead-in (build a tiny index)

```markdown
## Section 3: Isolated demo - build and search a tiny FAISS index

Let's build the smallest possible index in isolation. We embed our few toy passages (normalized), make
a `faiss.IndexFlatIP` of the right dimension, and add the vectors. `IndexFlatIP` is EXACT (brute force
under the hood) and uses inner product, which equals cosine on unit vectors. This is the whole index
build, end to end, on five passages.

<!-- on camera: point out IndexFlatIP takes the dimension (384), index.add takes the (n, 384) matrix,
and that nothing here knows about MedAssist yet - it is the raw FAISS mechanic. -->
```

## Cell 10 - Code: Beat 3 - build a tiny IndexFlatIP (bare # None)

```python
# Build a FAISS index over PASSAGES.
# 1. vecs = embed(PASSAGES, normalize=True)            # (n, 384) float32, unit-length rows
# 2. index = faiss.IndexFlatIP(vecs.shape[1])          # inner product == cosine on unit vectors
# 3. index.add(vecs)                                   # store all passage vectors
# 4. print index.ntotal to confirm how many vectors are stored
# None
```

## Cell 11 - Markdown: Beat 3 - search the tiny index

```markdown
Now search it. Embed the question the SAME way (normalized), then call `index.search(q, k)`. FAISS
returns two arrays: `scores` and `ids`, each of shape (1, k). The ids are positions into our PASSAGES
and SOURCES lists, so we stitch them back to readable text.

<!-- on camera: show that search returns (scores, ids) as numpy arrays, ids are row positions, and
that we must use the SAME embed+normalize on the query. Print the top hit's source and text. -->
```

## Cell 12 - Code: Beat 3 - search and stitch results (bare # None)

```python
# Search the tiny index for the nearest passages to a question.
# 1. q = embed(["what is a normal resting heart rate"], normalize=True)   # (1, 384)
# 2. scores, ids = index.search(q, k=2)                                   # each shape (1, 2)
# 3. for score, idx in zip(scores[0], ids[0]): print(round(float(score),3), SOURCES[idx], PASSAGES[idx][:50])
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build MedAssist's local FAISS store

Now we add this to MedAssist for real, as `medassist/rag/faiss_store.py`. It does three things: chunk
each textbook into passages, build a cosine FAISS index over them with the SAME `embed` from video 2,
and search it. We keep the passages and their source ids beside the index in an `Index` dataclass so
every result carries where it came from. The corpus is read in place from
`assets/medical_textbooks/`, never copied into the app.

<!-- on camera: emphasize we reuse video 2's embed by exact name (one shared 384-dim space), that the
Index dataclass keeps faiss_index + passages + sources aligned by row, and that DEFAULT_CORPUS_DIR
walks up to the shared assets dir so the corpus is never duplicated. -->
```

## Cell 14 - Code: Beat 4 - chunking + the Index dataclass (bare # None)

```python
# Define the chunker and the container that keeps vectors, text, and sources aligned.
# CHUNK_CHARS = 800
# @dataclass Index: faiss_index (faiss.Index), passages (list[str]), sources (list[str])
#   -> row i of faiss_index corresponds to passages[i] and sources[i]
# _chunk(text) -> list[str]: accumulate lines into a buffer; when the next line would push the buffer
#   past CHUNK_CHARS, flush the buffer as a chunk and start a new one; drop empty chunks.
# None
```

## Cell 15 - Code: Beat 4 - build_index over the corpus (bare # None)

```python
# build_index(corpus_dir) -> Index: read every .txt (sorted) in corpus_dir, chunk each file, and
# collect passages plus a parallel sources list (the file name without .txt). Then:
#   vecs = embed(passages, normalize=True)        # reuse video 2's embed by exact name
#   index = faiss.IndexFlatIP(vecs.shape[1]); index.add(vecs)
#   return Index(faiss_index=index, passages=passages, sources=sources)
# (In the app, DEFAULT_CORPUS_DIR walks up to assets/medical_textbooks/ so the corpus is read in place.)
# None
```

## Cell 16 - Code: Beat 4 - search the corpus index (bare # None)

```python
# search(index, query, k=5) -> list[dict]: embed the query the SAME way, search, stitch results.
#   q = embed([query], normalize=True); k = min(k, len(index.passages)); if k == 0: return []
#   scores, ids = index.faiss_index.search(q, k)
#   for score, idx in zip(scores[0], ids[0]): skip idx < 0, else append
#     {"source": index.sources[idx], "text": index.passages[idx], "score": float(score)}
# None
```

## Cell 17 - Markdown: Beat 4 - run it end to end

```markdown
Run the real store against our tiny corpus (standing in for `assets/medical_textbooks/`): build the
index, then ask a clinical question and print the top passages with their source and score. This is
exactly the function the agent's `retrieve` tool will call in the next video.

<!-- on camera: build over the toy corpus dir, search a heart-rate question, show the cardiology
passage comes back first with its source and score. Note results return in milliseconds even as the
corpus grows, because the index does the work. -->
```

## Cell 18 - Code: Beat 4 - exercise the store (bare # None)

```python
# Write the toy CORPUS to .txt files in a temp dir (one file per source), then:
#   index = build_index(that_dir)
#   results = search(index, "what is a normal resting heart rate", k=2)
#   for r in results: print(round(r["score"], 3), r["source"], "-", r["text"][:60])
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: MedAssist has a retrieval brain

You built the local retrieval brain. A FAISS `IndexFlatIP` stores every passage vector once; on
unit-length vectors its inner product equals cosine, so `search` returns the cosine-nearest passages
fast and exact. FAISS holds the numbers; the `Index` dataclass holds the passage text and source
beside it, aligned by row. Build once with `build_index`, query forever with `search`.

Production take-homes:
- Match build and query EXACTLY. If you normalize the passages but not the query (or use a different
  metric), inner product is no longer cosine and the ranking goes random. The single most common FAISS
  bug. Use the same `embed(..., normalize=True)` on both sides.
- The query and the index MUST share an embedding model and dimension (384 here). Re-embedding the
  corpus with a different model means rebuilding the index. One shared `EMBED_MODEL_ID` keeps them in
  the same space.
- `IndexFlatIP` is EXACT (brute force) and is the right choice for a small-to-medium corpus (under
  about a million vectors). At larger scale you switch to an approximate index (HNSW, IVF) to trade a
  little recall for speed. Always get the exact Flat baseline first, then tune.
- FAISS is a similarity-search LIBRARY, not a database: it holds vectors in memory, with no built-in
  persistence, metadata, or access control. For a small corpus rebuilding on startup is fine; in
  production you persist with `faiss.write_index` / `faiss.read_index`, or move to a managed store.
  That managed, remote path is exactly the next step after we wire this in.
- Chunk size matters for retrieval quality. We use a simple ~800-char line-bounded chunk; the MedRAG
  corpus is pre-split to under 1000 chars. Tuning chunk size, overlap, and top_k against real metrics
  is its own video later (DeepEval tuning).

Next video: we wrap `build_index` and `search` in a `retrieve` TOOL and give it to the agent, so it
grounds its answers in these passages and can cite them. The keyword `file_search` from Module 2 gets
replaced by real local RAG.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (store the corpus in a FAISS index and search it)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 2 after/app recorded (byte-for-byte); app_artifact_in == Video 2 app_artifact_out
- [ ] Colab setup: install (faiss-cpu 1.14.3 + sentence-transformers) + imports + the shared embed(), all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (faiss-index-build, faiss-query-search), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (tiny IndexFlatIP build + search, no MedAssist app)
- [ ] Beat 4 advances MedAssist: adds rag/faiss_store.py (build_index, search, Index, CHUNK_CHARS, DEFAULT_CORPUS_DIR)
- [ ] Beat 4 references the prior app artifact by exact name (embed, EMBED_MODEL_ID from video 2)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] No OpenAI/LiteLLM call in the notebook (this video is retrieval only); no pinecone (Video 5)
- [ ] Corpus referenced from assets/medical_textbooks/, never copied; HF mirror MedRAG/textbooks cited
- [ ] Library versions pinned to web-verified current stable (faiss-cpu 1.14.3)
- [ ] Recording timing reasonable for one video (~34 min)
- [ ] Bridges to Video 4 (retrieve tool replaces keyword file_search) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index - IndexFlatIP /
   IndexFlatL2 are the only EXACT indexes and the baseline for all others; use Flat when the dataset
   is small (under about 500k to 1M vectors) or exact precision is mandatory; HNSW for 100k to 10M,
   IVF for over 10M. Justifies IndexFlatIP for this corpus and the "exact baseline first" take-home.
2. https://dzone.com/articles/similarity-search-with-faiss-a-practical-guide - IndexFlatIP uses inner
   product; on unit-normalized vectors inner product equals cosine similarity; the build-then-query
   normalization must match or ranking goes random (the #1 FAISS bug).
3. https://www.aitude.com/the-ultimate-guide-to-faiss-indexing-with-sentence-transformers-for-semantic-search/
   - the standard workflow: encode docs with normalize_embeddings=True, build IndexFlatIP(dim),
   index.add(vecs), then search with a normalized query vector. Matches build_index/search exactly.
4. https://sbert.net/docs/package_reference/SentenceTransformer.html - all-MiniLM-L6-v2 is 384-dim;
   encode(texts, convert_to_numpy=True, normalize_embeddings=True) returns a float32 (n, 384) array
   with unit-length rows, so a dot product equals cosine. Confirms the inherited embed() shape.
5. https://pypi.org/project/faiss-cpu/ - current stable faiss-cpu is 1.14.3 (June 2026);
   index.search(q, k) returns (distances, indices) as numpy arrays of shape (M, k), indices int64,
   with -1 filling when k exceeds the number of vectors (the idx < 0 guard in search).
6. https://www.firecrawl.dev/blog/best-chunking-strategies-rag - 2026 chunking default is
   RecursiveCharacterTextSplitter at 400-512 tokens with 10-20% overlap; the reference uses a simple
   ~800-char line-bounded chunk with no overlap, fine for a teaching slice; chunk-size/overlap tuning
   is its own (DeepEval) video later. Supports the chunking take-home.
7. https://huggingface.co/datasets/MedRAG/textbooks - MedRAG/textbooks is the 18 USMLE textbooks,
   125,847 chunks at most 1000 chars each (LangChain RecursiveCharacterTextSplitter, 200-char
   overlap), avg 182 tokens; cite Xiong et al. 2024 (arXiv:2402.13178). Confirms the corpus facts.
8. https://www.freecodecamp.org/news/build-rag-app-faiss-fastapi/ - FAISS is a similarity-search
   library, not a full database: vectors live in memory with no built-in persistence/metadata/access
   control; persist with faiss.write_index/read_index or wrap in a service for production. Supports
   the "FAISS is a library not a DB" take-home and bridges to the remote (Pinecone) video.

