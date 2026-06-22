# Module 1 Video 6: Build a File Search Function over the Medical Files - Build Plan

## Context

By the start of this video MedAssist is already a working Gradio chatbot with memory and a
persona, and it just gained its first tool. Concretely, `before/app/` contains the running
Gradio app object `medassist_app` (conversation plus a simple appended-messages memory and a
system prompt that sets the informational, not diagnostic, MedAssist persona) and one plain
Python function `web_search(query)` that calls serper.dev and returns the top web results. That
web_search function is just a function for now; nothing calls it automatically yet.

This video adds the chatbot's SECOND tool: a `file_search(query, k)` function that searches the
project's own medical files by meaning, not by keyword, and returns the best matching passages.
This is the seed of Retrieval Augmented Generation (RAG): we embed the MedQA medical-textbook
corpus with a small sentence-transformer, store the vectors in a FAISS index, and at query time
embed the question and pull the nearest passages. The key insight the learner leaves with: a
keyword search misses meaning (a learner asks about a "heart attack" while the textbook says
"myocardial infarction" and they share no words), but an embedding search puts those two phrases
near each other in vector space and finds the passage anyway. It works and is useful, though it
is not optimal yet, which is exactly the gap real RAG closes in Module 3.

**Coordination with Video 5**: `before/app/` of this video is byte-identical to Video 5's
`after/app/`. Video 5 produced `medassist_app` (Gradio chat plus simple memory plus system
prompt) and the first tool `web_search`. This video reads those exact artifacts and extends them;
it does not re-implement memory, the system prompt, or web_search.

**Coordination with Video 7 and the Module 1 epilogue**: this video hands forward `file_search`
as the second plain-function tool. Module 2 will let an agent decide on its own when to call
`web_search` versus `file_search` (function calling). Module 3 turns this naive file_search into
real RAG (reranking, persistence in a vector database, evaluation with DeepEval). The Module 1
Bedrock epilogue repeats the same model calls against a Bedrock Knowledge Base over this same
corpus. Nothing here should pre-build any of that; this video stops at a plain, runnable
file_search function wired beside web_search.

**Key decisions:**
- **Environment**: local laptop plus Google Colab (Bedrock only in the epilogue and deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), called through LiteLLM (`from litellm import completion`).
- **Library choices**: `sentence-transformers` (v5.x), `faiss-cpu` (1.14.x), `datasets` (current),
  `numpy`, `litellm`. torch, transformers, numpy, pandas are preinstalled on Colab. No numpy pin
  is needed in 2026 (verified); if Colab shows an ABI warning after install, restart the runtime
  once (hygiene, not a version pin).
- **Embedding model**: `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, about 80 MB.
- **Index**: `faiss.IndexFlatIP(384)` with `faiss.normalize_L2` on both corpus and query vectors,
  so inner product equals cosine similarity. Exact search, ideal for a corpus under one million
  vectors.
- **Dataset / source choices**: the MedQA 18-textbook English corpus, learner-facing load path is
  the Hugging Face mirror `MedRAG/textbooks` (fields `id`, `title`, `content`, `contents`;
  125,847 snippets at most 1000 characters each; split `train`). Stored locally under the
  gitignored repo-root `assets/medical_textbooks/`; raw text never committed. We embed a SUBSET
  (about 2000 snippets via `.select(range(2000))`) live so the encode finishes in seconds on
  camera; the full corpus is the same code at scale. Cite Xiong et al. 2024 (arXiv:2402.13178).
- **App artifact**: carried IN = `medassist_app`, `web_search`; produced OUT = `medassist_app`,
  `web_search`, `file_search`.
- **Diagram index**:
  - Concept 1 -> `keyword-miss-vs-embedding.mmd`
  - Concept 2 -> `faiss-index-build.mmd` and `file-search-query-flow.mmd`

## App Delta

What `before/app/` already contains (byte-for-byte equal to Video 5 `after/app/`):
- The Gradio app object `medassist_app` (chat UI plus the simple appended-messages memory list
  plus the system prompt that sets the informational, not diagnostic, MedAssist persona).
- The first tool, a plain function `web_search(query)` that calls serper.dev and returns the top
  results.
- The LiteLLM-based answer call already used by `medassist_app` (`completion(model="gpt-4o-mini",
  messages=...)`).

What `after/app/` must add this video:
- A new module-level setup that, on app start, loads a subset of the MedQA corpus, embeds the
  `contents` field with `all-MiniLM-L6-v2`, normalizes with `faiss.normalize_L2`, and builds a
  `faiss.IndexFlatIP(384)`. It keeps a parallel Python list of the snippet metadata (`id`,
  `title`, `content`) so an index position maps back to a readable passage.
- A new plain function `file_search(query, k=10)` that embeds the query with the SAME model,
  normalizes it, calls `index.search`, maps the returned positions back to snippets, and returns
  the top results (caller keeps the top 3 to 5). It sits in the SAME app module that defines
  `web_search`, as the second tool, by exact name.
- A grounding wire in the existing answer path: when the app uses file_search, its top 3 to 5
  snippets are injected as a CONTEXT block into the system or user message of the existing
  `medassist_app` `completion(model="gpt-4o-mini", ...)` call, each snippet labeled with its
  source `title`. The system instruction is extended to "answer from the provided context; if the
  answer is not in it, say you do not have it in your files." This reuses the call already there;
  it does not add a new model client.

This video uses notebooks and slides in addition to the app, so it is NOT a pure app-wiring video.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per
concept.

- Slide 1 (hook): "MedAssist can search the web. It still cannot read your own medical files."
  Title plus a one-line setup that this video gives the chatbot eyes on its own documents.
- Slide 2 (the problem felt): "Keyword search misses meaning." Show the query "what causes a
  heart attack" against a textbook line that only ever says "myocardial infarction" - zero shared
  words, so a keyword scan returns nothing. The learner feels the gap.
- Slide 3 (the concept plus which diagram): "Meaning becomes geometry." Embeddings turn text into
  vectors so that similar meanings sit close together; carries diagram `keyword-miss-vs-embedding`.
- Slide 4 (the mechanism): "Index once, search many times." Embed the corpus into a FAISS index,
  then embed each query and pull the nearest passages; carries diagrams `faiss-index-build` and
  `file-search-query-flow`.
- Slide 5 (bridge into the build): "Your second tool, beside web_search." We write file_search as
  a plain function now; later the agent will choose when to call it, and Module 3 makes the
  retrieval production grade. Set the informational, not diagnostic, framing and the note that the
  corpus is OCR-derived textbook text (minor scanning artifacts are expected).

## Deliverables

- **Before notebook (unsolved)**: `module_1/video_6/before/notebooks/file_search.ipynb`
- **After notebook (solved)**:    `module_1/video_6/after/notebooks/file_search.ipynb`
- **Before app (full copy)**:     `module_1/video_6/before/app/`  (== Video 5 after/app)
- **After app (full copy)**:      `module_1/video_6/after/app/`
- **Before slides (HTML deck)**:  `module_1/video_6/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, load corpus subset) | 3 min | Code (runnable) |
| Section 1: Concept 1 - Keyword search misses meaning | 8 min | Problem + Diagram + 2 live-fill `# None` cells |
| Section 2: Concept 2 - FAISS index and file_search, wired into MedAssist | 13 min | Problem + 2 Diagrams + 2 live-fill `# None` cells (isolated demo, then the app build) |
| Section 3: Wrap-up and bridge to RAG | 2 min | Markdown |
| **Total** | **~26 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `file_search`. Setup cells (installs, imports, key, corpus load) are fully
runnable in BOTH the before and after notebooks. Teaching cells are a bare `# None` in the before
notebook; the filled, runnable version shown under each cell is what the after notebook contains
and what the instructor types on camera.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Video 6: A File Search Over the Medical Files

So far MedAssist can hold a conversation, stay in character, and search the web. It still cannot
read our own medical files. In this notebook I give it that second sense: a `file_search` function
that finds the most relevant passages in our medical textbook corpus by MEANING, not by keyword.

This is the seed of Retrieval Augmented Generation (RAG). We will:
- feel why a plain keyword search misses obvious medical synonyms,
- turn text into vectors with a small embedding model,
- store those vectors in a FAISS index and search it,
- and wire a `file_search` tool into MedAssist, right next to the `web_search` we built last time.

Reminder on scope: MedAssist is informational, not diagnostic. It answers from a medical reference
corpus and never gives personalized diagnosis or dosing. The corpus is OCR-derived textbook text,
so expect the occasional scanning artifact.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Setup

We install the embedding and search libraries, import them, paste our OpenAI key, and load a
slice of the medical corpus. These cells are plumbing and run as-is. Run them top to bottom before
the teaching cells.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
# torch, transformers, numpy and pandas are already on Colab; we add the four we need.
!pip install -q sentence-transformers faiss-cpu datasets litellm
```

## Cell 3 - Code: Imports + OpenAI key via getpass (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
# Import sentence_transformers before faiss (clean import order; only matters on some local macs).
import getpass, os
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from datasets import load_dataset
from litellm import completion

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")

# Quick smoke check that the key works through LiteLLM (same call MedAssist already uses).
_smoke = completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "Reply with OK."}])
print(_smoke.choices[0].message.content)
```

## Cell 4 - Code: Load the medical corpus subset (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
# Learner-facing load path: the Hugging Face mirror of the MedQA 18-textbook corpus.
# Fields per row: id, title, content, contents (contents = title + content, the retrieval field).
# We take a 2000-snippet subset so embedding finishes in seconds on camera. The full corpus
# (125,847 snippets) is the exact same code at scale.
corpus = load_dataset("MedRAG/textbooks", split="train").select(range(2000))
print(corpus)
print(corpus[0]["title"], "::", corpus[0]["content"][:160])
```

## Cell 5 - Markdown: Concept 1 - Beat 1 (Problem): keyword search misses meaning

```markdown
## Section 1: Why a keyword search is not enough

Let me show the problem before the fix. A learner asks about a "heart attack." Our textbooks are
written in clinical language and say "myocardial infarction." Those two phrases mean the same
thing and share no words at all. A search that matches words will find nothing useful.

<!-- on camera: read a real query out loud, then point at the textbook phrasing and say "same
meaning, zero shared words" before running the keyword check. -->
```

## Cell 6 - Code: Beat 1 problem demo - naive keyword search (RUNNABLE, shows the bad result)

```python
# This cell RUNS in both notebooks - it is the pain, not a teaching gap. It is not a # None.
# A naive keyword search: keep snippets whose text shares words with the query.
def keyword_search(query, rows, k=5):
    q_words = set(query.lower().split())
    hits = []
    for row in rows:
        text_words = set(row["content"].lower().split())
        overlap = len(q_words & text_words)
        if overlap > 0:
            hits.append((overlap, row["title"], row["content"][:120]))
    hits.sort(reverse=True)
    return hits[:k]

# The learner's words vs the textbook's words.
print(keyword_search("what causes a heart attack", corpus))
# Expect few or no medically relevant hits: the corpus says "myocardial infarction", not "heart attack".
```

## Cell 7 - Markdown: Concept 1 - Beat 2 (Diagram): meaning becomes geometry

```markdown
Keyword search compares WORDS. What we want is to compare MEANING. An embedding model turns a
piece of text into a vector (a point in space) so that texts with similar meaning land close
together, even when they use different words. "Heart attack" and "myocardial infarction" end up as
neighbors.

<!-- DIAGRAM: keyword search compares token sets ("heart","attack") vs ("myocardial","infarction")
and finds zero overlap, so NO MATCH; an embedding search maps both phrases into the same vector
space where they sit close, so MATCH. Two side-by-side paths making the contrast obvious. -->

[View diagram](diagrams/keyword-miss-vs-embedding.mmd)

- Diagram slug: `keyword-miss-vs-embedding.mmd`
- Diagram path: `plans/module1/video_6/diagrams/keyword-miss-vs-embedding.mmd`
- Description: A two-panel `flowchart LR`. Panel A "Keyword search": node
  `Q["query: heart attack"] --> KT["tokens {heart, attack}"]`; node
  `DOC["text: myocardial infarction"] --> DT["tokens {myocardial, infarction}"]`; both arrow into
  `OVL{"shared words?"}` which arrows `-->|none| MISS["NO MATCH"]`. Panel B "Embedding search":
  `Q2["query vector"] --> SPACE(("embedding space"))` and `DOC2["doc vector"] --> SPACE`, with
  `SPACE -->|vectors are close| HIT["MATCH"]`. The contrast (zero overlap vs close vectors) is the
  whole point.
```

## Cell 8 - Markdown: Concept 1 - Beat 3 lead-in (isolated demo)

```markdown
Isolated demo of the idea, away from MedAssist and away from FAISS. We embed three short medical
phrases with `all-MiniLM-L6-v2` and look at the cosine similarity between them. We should see the
two heart phrases score high against each other and low against the unrelated one.

<!-- on camera: stress that the same model must embed everything we compare, or the numbers are
meaningless. -->
```

## Cell 9 - Code: Concept 1 - Beat 3 (isolated demo) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# Load the small embedding model once. 384-dimensional vectors.
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

phrases = [
    "what causes a heart attack",
    "myocardial infarction pathophysiology",
    "fracture of the femur in elderly patients",
]
# normalize_embeddings=True gives unit vectors, so a dot product is the cosine similarity.
vecs = embedder.encode(phrases, normalize_embeddings=True)
sims = vecs @ vecs.T  # 3x3 cosine-similarity matrix
print(np.round(sims, 3))
# Expect: phrase 0 and 1 (the two heart phrases) clearly closer to each other than to phrase 2.
```

## Cell 10 - Markdown: Concept 1 - Beat 4 lead-in (toward the app)

```markdown
Those vectors are exactly what MedAssist will use to find passages. The corpus rows become vectors
once, the user's question becomes a vector each turn, and "relevant" just means "closest in this
space." Next we make that searchable at scale and turn it into the `file_search` tool that lives
beside `web_search` in `medassist_app`.

<!-- on camera: name web_search and medassist_app out loud so the continuity is explicit. -->
```

## Cell 11 - Code: Concept 1 - Beat 4 (app-context bridge) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# Embed the corpus subset we loaded. We embed the "contents" field (title + content) so the
# source name is part of what we match on. This is the same encode() call as the demo, at scale.
corpus_texts = corpus["contents"]
corpus_embeddings = embedder.encode(
    corpus_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True
)
print(corpus_embeddings.shape)  # (2000, 384)
# These 2000 vectors are MedAssist's view of its own files. Next: store and search them with FAISS.
```

## Cell 12 - Markdown: Concept 2 - Beat 1 (Problem): searching 2000 (then 125,000) vectors fast

```markdown
## Section 2: A searchable index, and the file_search tool

We have 2000 vectors now and the real corpus has 125,847. Comparing the query against every vector
by hand does not scale and it is fiddly to get right (we must compare the right way, every time).
We want a purpose-built structure that stores the vectors once and answers "give me the k nearest"
quickly. That is what FAISS is.

<!-- on camera: say the quiet part out loud - this is the same idea as the demo, just stored
properly so it survives 125,000 passages and many queries. -->
```

## Cell 13 - Markdown: Concept 2 - Beat 2 (Diagrams): index build and query flow

```markdown
There are two halves to this. First we BUILD the index once: every snippet becomes a vector, we
normalize the vectors, and we add them to a FAISS index. Then we QUERY many times: the question
becomes a vector with the SAME model, we normalize it, ask the index for the nearest passages, map
those back to readable text, keep the best few, and hand them to the model as grounding.

<!-- DIAGRAM: two small flows. Build: corpus contents -> MiniLM encode (384d) -> normalize_L2 ->
FAISS IndexFlatIP.add. Query: user query -> same MiniLM encode -> normalize_L2 -> index.search(k)
-> map positions to title+content -> keep top 3 to 5 -> inject as context -> gpt-4o-mini answer. -->

[View build diagram](diagrams/faiss-index-build.mmd)
[View query diagram](diagrams/file-search-query-flow.mmd)

- Diagram slug: `faiss-index-build.mmd`
- Diagram path: `plans/module1/video_6/diagrams/faiss-index-build.mmd`
- Description: A `flowchart LR` chain:
  `CORPUS["MedQA snippets (contents)"] --> EMB["MiniLM encode -> 384d float32"] --> NORM["faiss.normalize_L2"] --> IDX["FAISS IndexFlatIP(384) .add"]`.
  One straight pipeline; emphasize "build once."
- Diagram slug: `file-search-query-flow.mmd`
- Diagram path: `plans/module1/video_6/diagrams/file-search-query-flow.mmd`
- Description: A `flowchart LR` chain:
  `UQ["user query"] --> QE["same MiniLM encode([query]) -> (1,384)"] --> QN["faiss.normalize_L2"] --> SCH["index.search(k=10)"] --> MAP["map I -> title + content"] --> TOP["keep top 3 to 5"] --> GND["inject as CONTEXT"] --> LLM["completion(gpt-4o-mini)"] --> ANS["grounded answer"]`.
  Emphasize "same model as the build" on the QE node and "higher score = closer" near SCH.
```

## Cell 14 - Markdown: Concept 2 - Beat 3 lead-in (isolated demo): a tiny FAISS index

```markdown
Isolated demo of FAISS itself, on just the three phrases from Concept 1, so the mechanics are
visible with no corpus noise. We build a tiny IndexFlatIP, add the three normalized vectors, and
search it with a fourth phrase. Watch the gotchas: float32, normalize both sides, and a 2D query
shape.

<!-- on camera: call out each gotcha as you type it - float32, normalize_L2 on both, query is a
(1, 384) array, and with inner product a HIGHER score means closer. -->
```

## Cell 15 - Code: Concept 2 - Beat 3 (isolated FAISS demo) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# Build a tiny index over the three phrases from before, to see FAISS end to end.
demo_vecs = embedder.encode(phrases, convert_to_numpy=True)
demo_vecs = np.ascontiguousarray(demo_vecs, dtype="float32")  # FAISS wants float32, C-contiguous
faiss.normalize_L2(demo_vecs)                                  # normalize the stored vectors

demo_index = faiss.IndexFlatIP(384)   # 384 = all-MiniLM-L6-v2 dimension; IP = cosine once normalized
demo_index.add(demo_vecs)

q = embedder.encode(["chest pain from a cardiac event"], convert_to_numpy=True)  # list -> (1, 384)
q = np.ascontiguousarray(q, dtype="float32")
faiss.normalize_L2(q)                  # normalize the query the SAME way
scores, idx = demo_index.search(q, k=3)  # higher score = closer
for rank, (s, i) in enumerate(zip(scores[0], idx[0])):
    print(rank, round(float(s), 3), phrases[i])
# Expect the two heart phrases on top; the femur phrase last.
```

## Cell 16 - Markdown: Concept 2 - Beat 4 lead-in (the app build): file_search beside web_search

```markdown
Now the real thing. We build the index over the whole corpus subset and write `file_search(query,
k)`, the second tool for MedAssist. It lives in the same place as `web_search` and has the same
plain shape: text in, results out. Nothing calls it automatically yet; we call it ourselves and
hand its passages to `medassist_app` as grounding, exactly the way the agent will later do on its
own.

<!-- on camera: build the index from corpus_embeddings, then define file_search, then ground a
medassist_app answer with its hits - naming web_search and medassist_app as you go. -->
```

## Cell 17 - Code: Concept 2 - Beat 4 (build index + file_search) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# Build the corpus index once, from the embeddings we made in Cell 11.
index_vecs = np.ascontiguousarray(corpus_embeddings, dtype="float32")
faiss.normalize_L2(index_vecs)
file_index = faiss.IndexFlatIP(384)
file_index.add(index_vecs)

# Keep the metadata so an index position maps back to a readable, citable passage.
snippets = [{"id": r["id"], "title": r["title"], "content": r["content"]} for r in corpus]

# The second tool, beside web_search. Plain function: query in, ranked passages out.
def file_search(query, k=10):
    q = embedder.encode([query], convert_to_numpy=True)
    q = np.ascontiguousarray(q, dtype="float32")
    faiss.normalize_L2(q)
    scores, idx = file_index.search(q, k)
    results = []
    for s, i in zip(scores[0], idx[0]):
        hit = snippets[i]
        results.append({"score": float(s), "title": hit["title"], "content": hit["content"]})
    return results

# Try it: the semantic search the keyword scan could not do.
for hit in file_search("what causes a heart attack", k=10)[:3]:
    print(round(hit["score"], 3), hit["title"], "::", hit["content"][:120])
```

## Cell 18 - Markdown: Concept 2 - Beat 4 continued: ground a MedAssist answer with the hits

```markdown
The passages are only useful if MedAssist answers FROM them. We keep the top 3 to 5 hits, label
each with its source title, and pass them as a CONTEXT block into the same `completion(model=
"gpt-4o-mini", ...)` call `medassist_app` already uses, with one added instruction: answer from the
context, and if it is not there, say so. This is the grounding wire the after/app realizes.

<!-- on camera: show the model answering with the textbook passage and naming its source, then ask
something off-corpus and show it decline rather than invent. -->
```

## Cell 19 - Code: Concept 2 - Beat 4 (grounded answer) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
def answer_from_files(question, k=10):
    hits = file_search(question, k=k)[:5]  # keep the top few
    context = "\n\n".join(f"[{h['title']}] {h['content']}" for h in hits)
    messages = [
        {"role": "system", "content": (
            "You are MedAssist, an informational, not diagnostic, medical assistant. "
            "Answer using ONLY the provided context passages and cite their source titles. "
            "If the answer is not in the context, say you do not have it in your files."
        )},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
    ]
    resp = completion(model="gpt-4o-mini", messages=messages)
    return resp.choices[0].message.content

print(answer_from_files("what causes a heart attack"))
# In the after/app this same wiring is added beside web_search inside medassist_app.
```

## Cell 20 - Markdown: Wrap-up and bridge to RAG

```markdown
## Wrap-up

MedAssist now has two tools sitting side by side: `web_search` for the open web and `file_search`
for our own medical files. We gave it `file_search` by turning text into vectors, storing them in a
FAISS index, and pulling the nearest passages by meaning, so a question about a "heart attack"
finds the textbook's "myocardial infarction." Then we grounded the answer in those passages and
cited the source textbook, keeping MedAssist informational and not diagnostic.

This works, and it is honestly only a seed. It is naive retrieval: one off-the-shelf embedding
model, a flat index, top-k with no quality bar, over an OCR-derived corpus that has the odd
scanning artifact. Module 3 turns this into real RAG: a domain-aware retriever, reranking the hits,
a relevance threshold so weak matches are dropped, persistence in a vector database instead of
re-embedding every run, and measurement with DeepEval so we can prove the retrieval got better.
Next module, an agent will decide on its own when to reach for `web_search` versus `file_search`,
instead of us calling them by hand. And the Module 1 Bedrock epilogue runs these same calls
against a managed Knowledge Base inside an AWS account.

Take-home notes worth remembering: embed the query with the SAME model you indexed with; keep the
vectors float32 and normalized on both sides; cite the source so an answer is auditable; and when
nothing scores well, it is better to say "I do not have that in my files" than to paste a weak match.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear (add a semantic `file_search` tool, the RAG seed)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`medassist_app`, `web_search` in; `file_search` plus grounding wire out)
- [ ] Colab setup: install + imports + getpass + LiteLLM smoke + corpus load, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Concept 1 carries diagram `keyword-miss-vs-embedding`; Concept 2 carries `faiss-index-build`
      and `file-search-query-flow`
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 19); filled reference shown
      for the after notebook only
- [ ] Beat 3 is an isolated demo (toy phrases, tiny index); Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (`web_search`, `medassist_app`)
- [ ] app_artifact_in = [medassist_app, web_search]; app_artifact_out = [medassist_app, web_search, file_search]
- [ ] Slides outline present (5-slide BEFORE deck)
- [ ] Dataset id verified: `MedRAG/textbooks`, fields id/title/content/contents, split train,
      125,847 snippets at most 1000 chars, cite arXiv:2402.13178; loaded from gitignored assets/
- [ ] Library versions web-verified current stable (faiss-cpu 1.14.x, sentence-transformers v5.x,
      MiniLM-L6-v2 = 384 dim); no numpy pin needed
- [ ] FAISS gotchas captured as narration cues (float32, normalize both sides, 2D query, same model,
      higher IP score = closer)
- [ ] Recording timing reasonable (~26 min); 2000-snippet encode is seconds at ~14k sentences/sec
- [ ] Wrap-up bridges to Module 3 RAG (rerank, threshold, persistence, DeepEval), Module 2 agent
      function-calling, and the Module 1 Bedrock epilogue
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/datasets/MedRAG/textbooks - MedRAG/textbooks fields are id, title,
   content, contents (contents = title + content); 125,847 snippets, split "train", chunks at most
   1000 chars via RecursiveCharacterTextSplitter; example id like `Anatomy_Gray_0`.
2. https://arxiv.org/pdf/2402.13178 - Xiong et al. 2024, the MedRAG benchmark and the 18-textbook
   USMLE corpus this video searches.
3. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 - all-MiniLM-L6-v2 maps text to a
   384-dimensional vector space, about 80 MB, about 22.7M params; designed for cosine similarity.
4. https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html -
   `SentenceTransformer("...all-MiniLM-L6-v2")` and `model.encode(texts, normalize_embeddings=True)`;
   sentence-transformers is at v5.x in 2025-2026.
5. https://www.datasciencebyexample.com/2023/01/18/fais-index-and-normalization/ - canonical FAISS
   recipe: `index = faiss.IndexFlatIP(384)`, `faiss.normalize_L2(vecs)`, `index.add(vecs)`,
   `D, I = index.search(q, k)`; normalized vectors make inner product equal cosine.
6. https://pypi.org/project/faiss-cpu/ - faiss-cpu latest 1.14.3, abi3 wheels for Python 3.10+,
   installs cleanly on Colab.
7. https://github.com/huggingface/datasets/releases - datasets library actively maintained (latest
   June 2026), supports `load_dataset(..., split="train")` and `.select(range(n))` for a fast subset.
8. https://github.com/huggingface/sentence-transformers/issues/2291 - the sentence-transformers plus
   faiss segfault is macOS-only and explicitly does NOT affect Google Colab or Linux.
9. https://discuss.huggingface.co/t/faiss-similarity-search-error/82789 - FAISS `search` expects a 2D
   array; a single query must be shape (1, d) (use `encode([query])` or `.reshape(1, -1)`).
10. https://www.aitude.com/top-5-sentence-transformer-embedding-mistakes-and-their-easy-fixes-for-better-nlp-results/
    - common mistakes: FAISS needs float32 (cast with astype), normalize and use cosine not L2, and
    index and query MUST use the same embedding model.
11. https://docs.litellm.ai/docs/providers/openai - LiteLLM `from litellm import completion;
    completion(model="gpt-4o-mini", messages=[...])` reads OPENAI_API_KEY from the environment.
12. https://mljourney.com/sparse-vs-dense-retrieval-for-rag-bm25-embeddings-and-hybrid-search/ -
    keyword/BM25 matches literal tokens and fails on paraphrase or synonyms; dense embeddings capture
    meaning; hybrid wins in production (a Module 3 refinement, not this seed).
13. https://www.technetexperts.com/fix-on-prem-ocr-rag-pipeline/ - for OCR-derived corpora, cleaning
    the text yields more retrieval gain than swapping embedding models (the corpus here is OCR text).
14. https://inferencebench.io/models/sentence-transformers/all-minilm-l6-v2/ - MiniLM-L6-v2 throughput
    is roughly 14,000 sentences/sec on CPU with batching and far faster on GPU, so a 2000-snippet
    subset encodes in seconds on camera.
15. https://deepeval.com/guides/guides-rag-evaluation - DeepEval's Contextual Precision, Recall, and
    Relevancy metrics are the Module 3 way to measure retrieval quality (named in the wrap-up bridge).
16. https://www.technologyreview.com/2025/07/21/1120522/ai-companies-have-stopped-warning-you-that-their-chatbots-arent-doctors/
    - a specific informational, not diagnostic, disclaimer matters; a generic "see a doctor" does not
    count, which is why MedAssist states scope plainly and cites its source.

