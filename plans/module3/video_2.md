# Module 3 Video 2: Embeddings and Similarity with Sentence Transformers - Build Plan

sub_folders: [app, notebooks, slides]
slug: embeddings-similarity

## Context

By Video 1 of Module 3, MedAssist is the finished Module 2 app: a LangGraph react agent the model
drives itself (`agent/graph.py` `build_agent()` / `run_agent()` with `DEFAULT_TOOLS`), a keyword-ish
file tool (`tools/file_search.py` `file_search()`), a web tool (`tools/web_search.py` `web_search()`),
tool schemas (`tools/schemas.py` `tool_spec()`), guardrails (`guardrails/policy.py` `check_input()` /
`check_output()`), mem0 + messages-list memory, observability (`observability/trace.py` `trace()`),
the LiteLLM client (`llm/client.py` `chat()`), and `app.py` `respond()` driving the same Gradio window
from Module 1. Video 1 was a slides-only concept opener: it added NO code and installed one mental
model, that searching by WORDS misses meaning, so to search by meaning we turn text into vectors
(embeddings) where similar meaning lands at nearby points no matter the wording.

This video writes the first real Module 3 code. It adds the `medassist/rag/` package and
`medassist/rag/embeddings.py`: `embed(texts)` turns a list of sentences into 384-dim vectors with the
sentence-transformers model `all-MiniLM-L6-v2`, and `cosine_sim(a, b)` scores how close two meanings
are. The learner runs it and SEES it: "tachycardia" scores higher against "the heart is beating very
fast" than against "the quarterly tax return was filed on time", even though tachycardia shares no
words with either. The concept slide from Video 1 becomes something you can run.

The key insight the learner leaves with: an embedding is a point in a meaning space, and cosine
similarity is the angle between two of those points. On L2-normalized vectors the cosine is just the
dot product, which is why we normalize once and compare with a cheap multiply. This is the atom of
everything Module 3 builds: the FAISS index (Video 3) stores these vectors; the retrieve tool (Video
4) searches them; remote Pinecone (Video 5) hosts them; DeepEval (Videos 8 and 9) scores and tunes
the whole pipeline. Every vector in MedAssist will live in this one 384-dim space because every part
reuses the SAME `embed` and the SAME `EMBED_MODEL_ID`.

**Coordination with Video 1 (text-as-vectors)**: Video 1 handed forward only the mental model and
vocabulary (encoder, embedding, meaning space, cosine similarity), not code. Module 3's app dir began
as a byte-for-byte copy of the finished Module 2 app and Video 1 added nothing, so `before/app` of
this video equals Video 1 `after/app`, which equals the finished Module 2 app. `app_artifact_in` of
this video is the finished Module 2 symbol set. The two Video 1 diagrams (text into an encoder out as
a vector; the 2D meaning-space cluster picture) are the reference images the instructor calls back to
while building `embed` and `cosine_sim` here.

**Coordination with Video 3 (faiss-index)**: This video hands forward `medassist/rag/__init__.py`,
`medassist/rag/embeddings.py` with `embed(texts, normalize=True) -> ndarray`, `cosine_sim(a, b) ->
float`, `EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"`, and the lazy `_get_model()`
loader. Video 3 (faiss-index) calls `embed` by exact name inside `build_index` and `search` to fill a
`faiss.IndexFlatIP`, so the index, the build vectors, and the query vector all live in this video's
shared 384-dim space. The single-pair `cosine_sim` from this video is exactly what FAISS replaces with
an indexed, all-at-once search next video.

**Key decisions:**
- **Environment**: local laptop + Google Colab (Bedrock only in epilogue/deploy work).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (inherited from Module 2). This video makes NO chat-model
  call in the concept notebook: embeddings come from a separate sentence-transformers model that runs
  locally, no API key. The chat model is named only to contrast it with the embedding model (the model
  that ANSWERS is not the model that turns text into vectors for SEARCH).
- **Library choices**: `sentence-transformers` (5.6.0, the reference-app pin; the 5.x family is current
  and Transformers v5 compatible as of June 2026) for the embedding model, and `numpy` (1.26.4, the
  reference-app pin, compatible with the torch/HF stack on Colab) for the vectors. No faiss this video
  (Video 3), no langgraph/litellm/pinecone this video.
- **Dataset / source choices**: no corpus loaded this video. The concept runs on a handful of inline
  medical sentence pairs (clinical-vs-plain phrasings) so the meaning effect is visible without a big
  download. The MedQA corpus (HF mirror `MedRAG/textbooks`, referenced from repo-root
  `assets/medical_textbooks/`; cite Xiong et al. 2024, arXiv:2402.13178) is named only as the thing the
  FAISS index will embed starting in Video 3.
- **App artifact**: carried IN = the finished Module 2 symbols [`build_agent`, `run_agent`,
  `DEFAULT_TOOLS`, `file_search`, `web_search`, `tool_spec`, `check_input`, `check_output`, `chat`,
  `trace`, `app.py` `respond`]. Produced OUT = `medassist.rag.embeddings.embed`,
  `medassist.rag.embeddings.cosine_sim`, `medassist.rag.embeddings.EMBED_MODEL_ID`, and the
  `medassist/rag/` package itself.
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `text-to-embedding.mmd`
  - Diagram path: `plans/module3/video_2/diagrams/text-to-embedding.mmd`
  - Description: the encoding mechanic, concrete. THREE input sentences on the LEFT, stacked:
    "tachycardia", "the heart is beating very fast", and a faded third "the quarterly tax return was
    filed on time". All three flow rightward into ONE box labeled "encoder (sentence-transformers
    all-MiniLM-L6-v2)". Out of the box come three vectors, each drawn as a short row of numbered cells
    with the label "384 numbers (one vector), L2-normalized to unit length". A caption notes "the
    individual numbers are not meant to be read; together they place each text at one point in meaning
    space" and a second caption notes "the SAME encoder runs on every text, so all vectors share one
    384-dim space". A dotted bracket joins the first two output vectors labeled "close: same meaning,
    no shared words" and a long dotted line to the third labeled "far: different meaning". Punchline
    caption: words went in, comparable points came out.
  - Diagram slug: `cosine-similarity-angle.mmd`
  - Diagram path: `plans/module3/video_2/diagrams/cosine-similarity-angle.mmd`
  - Description: cosine similarity as an ANGLE between unit vectors. A 2D plane (axes labeled "a
    flattened 2D view of the real 384-dim space") with the origin and three unit-length arrows ending
    on a unit circle: arrow Q ("tachycardia"), arrow R ("fast heart rate") at a SMALL angle to Q, and
    arrow U ("tax return") at a LARGE angle to Q. Annotate the small angle theta_R with "cos(theta) is
    near 1: very similar" and the large angle theta_U with "cos(theta) is near 0: unrelated". A side
    box states the recipe: "because both arrows have length 1, cos(theta) = a . b (the dot product),
    so normalize once then just multiply"; below it "cosine ranges from -1 (opposite) through 0
    (unrelated) to 1 (identical meaning)". Punchline caption: similarity is the angle, and on
    unit vectors the angle is one dot product away.

## App Delta

What `before/app/` already contains (== Video 1 `after/app/`, == the finished Module 2 app,
byte-for-byte):
- `medassist/agent/graph.py` `build_agent()` / `run_agent()` and `DEFAULT_TOOLS` (the LangGraph react
  agent the model drives).
- `medassist/tools/file_search.py` `file_search(query, k=5)` (the keyword-ish file tool the course
  narrative is about to replace with semantic retrieval), `medassist/tools/web_search.py`
  `web_search(query)`, `medassist/tools/schemas.py` `tool_spec()`.
- `medassist/guardrails/policy.py` `check_input()` / `check_output()`.
- `medassist/memory/mem0_store.py` plus the messages-list memory; `medassist/observability/trace.py`
  `trace()`; `medassist/llm/client.py` `chat()` (routed through LiteLLM).
- `medassist/app.py` `respond(message, history)` and the Gradio `demo` (the running UI).
- There is NO `medassist/rag/` package yet; the file tool still matches words, not meaning.

What `after/app/` must add this video:
- NEW package `medassist/rag/__init__.py`: a short docstring that names the retrieval layer and notes
  the embedding model is loaded lazily on first use, so importing the package does nothing heavy. No
  symbols, just the package marker and doc.
- NEW module `medassist/rag/embeddings.py` exposing:
  - `EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"`: the one shared 384-dim model id used
    everywhere in the RAG layer (Video 3 faiss_store, Video 5 Haystack embedders) so all vectors match.
  - `_model: SentenceTransformer | None = None` and `_get_model() -> SentenceTransformer`: lazy-load
    the model once into a module-level singleton, so the first call pays the load cost and later calls
    reuse it; importing the module loads nothing.
  - `embed(texts: list[str], normalize: bool = True) -> np.ndarray`: call
    `_get_model().encode(texts, convert_to_numpy=True, normalize_embeddings=normalize)` and return
    `.astype("float32")`, shape `(len(texts), 384)`. With `normalize=True` the rows are unit length, so
    a dot product equals cosine (the recipe Video 3's IndexFlatIP relies on). `normalize=False` returns
    raw vectors.
  - `cosine_sim(a: np.ndarray, b: np.ndarray) -> float`: cosine similarity of two vectors; ravel both
    to float32, compute norms, return `0.0` if either norm is zero, else `float(np.dot(a, b) / (na *
    nb))`. Normalizes defensively so it is correct even on raw (non-normalized) vectors.
- A light unit test `tests/unit/test_rag_embeddings.py`: `embed` returns shape `(n, 384)` float32, and
  `cosine_sim` ranks "tachycardia" closer to "the heart is beating very fast" than to a finance
  sentence (meaning beats words). The model loads locally, no API call, fully offline. (DoD V2.3.)
- No change to the agent, tools, guardrails, app.py, config, memory, observability, or the LiteLLM
  client this video. `file_search` is untouched (it is superseded by `retrieve` in Video 4, not here).
  The Gradio UI keeps running unchanged; this video is library-level only and becomes user-facing once
  Video 4 wires the retrieve tool into the agent (DoD V2.4: "not user-facing yet; verified by the unit
  test only this video").

Beat 4 builds the FIRST Module 3 code on top of the Module 2 app by exact name: the new
`medassist/rag/` package sits alongside the existing `medassist/agent`, `medassist/tools`,
`medassist/llm`, `medassist/app.py`; nothing in Module 2 is reimplemented. `embed` and
`EMBED_MODEL_ID` produced here are the exact symbols Video 3's `faiss_store.build_index` / `search`
import and call.

app_artifact_in: [`build_agent`, `run_agent`, `DEFAULT_TOOLS`, `file_search`, `web_search`,
`tool_spec`, `check_input`, `check_output`, `chat`, `trace`, `app.py` `respond`] (the finished
Module 2 app, copied in)
app_artifact_out: `medassist.rag` (package), `medassist.rag.embeddings.embed`,
`medassist.rag.embeddings.cosine_sim`, `medassist.rag.embeddings.EMBED_MODEL_ID`

## Slides Outline

BEFORE-side concept deck (`module_3/video_2/before/slides/`) - presented on camera, not filled in.
There is no after/slides. One concept this video (turn text into embeddings and score meaning with
cosine similarity), taught with the two diagrams above:
- Slide 1: Title hook - "Embeddings and Similarity with Sentence Transformers." Subtitle: make the
  meaning idea from the last slide something you can run.
- Slide 2: The problem felt - Video 1 SHOWED that keyword search misses meaning ("heart attack" vs
  "myocardial infarction"). But it was a picture. We could not compute it. We need a concrete number
  that says how close two meanings are, for any two pieces of text.
- Slide 3: The concept - an embedding is text turned into a fixed-length vector (a point in meaning
  space) by an encoder. The SAME encoder runs on the question and on every passage so they share one
  space. Present `text-to-embedding.mmd`. Name the model: sentence-transformers `all-MiniLM-L6-v2`,
  384 dimensions, small and fast.
- Slide 4: The mechanic - cosine similarity is the ANGLE between two vectors: near 1 means very
  similar, near 0 unrelated. On L2-normalized vectors cosine is just the dot product, so we normalize
  once then multiply. Present `cosine-similarity-angle.mmd`.
- Slide 5: The payoff and the bridge - in code, `embed(["tachycardia", "fast heart rate", "tax
  return"])` then `cosine_sim` shows the medical pair scores high and the finance sentence scores low,
  with NO shared words. We add `medassist/rag/embeddings.py` (`embed`, `cosine_sim`, `EMBED_MODEL_ID`).
  Next video stores these vectors in a FAISS index so we can search the whole corpus at once instead
  of one pair at a time.

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_2/before/notebooks/embeddings_similarity.ipynb`
- **After notebook (solved)**:    `module_3/video_2/after/notebooks/embeddings_similarity.ipynb`
- **Before app (full copy)**:     `module_3/video_2/before/app/`  (== Video 1 after/app, == finished
  Module 2 app, byte-for-byte)
- **After app (full copy)**:      `module_3/video_2/after/app/`   (adds medassist/rag/__init__.py and
  medassist/rag/embeddings.py)
- **Before slides (HTML deck)**:  `module_3/video_2/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup | 3 min | Code (runnable) |
| Section 1: The problem - we can SEE meaning differs but cannot measure it | 4 min | Problem markdown + naive keyword-overlap demo (runnable) |
| Section 2: The embedding + cosine diagrams | 6 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - embed three sentences, score by cosine | 8 min | Beat 3, live-fill # None |
| Section 4: App build - medassist/rag/embeddings.py (embed, cosine_sim, EMBED_MODEL_ID) | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 3 | 3 min | Markdown |
| **Total** | **~33 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (turn text into embeddings and score meaning with cosine similarity), taught
with the full 4-beat arc. Setup cells are fully runnable in both before and after. Teaching code cells
are a bare `# None` in before; filled and runnable in after. The filled (after) version is summarized
under each `# None` cell so the builder can fill it correctly and runnably.

## Cell 0 - Markdown: Title and Overview

```markdown
# Embeddings and Similarity with Sentence Transformers 🧠

Last video we said it with a picture: keyword search misses meaning, because "heart attack" and
"myocardial infarction" share no words even though they mean the same thing. This video makes that
something you can RUN. We turn text into vectors (embeddings) and measure how close two meanings are
with a single number, cosine similarity.

In this video you will:
- Feel the gap: you can SEE that two phrases mean the same thing, but plain text gives you no number
  for it. Word overlap says they are unrelated.
- Learn what an embedding is: an encoder turns any text into a fixed-length vector (a point in meaning
  space), and the same encoder runs on everything so all points share one space.
- Learn cosine similarity: the angle between two vectors, near 1 for similar meaning and near 0 for
  unrelated, and that on normalized vectors it is just the dot product.
- Build `medassist/rag/embeddings.py` with `embed()` and `cosine_sim()`, the first piece of MedAssist's
  new retrieval brain, and watch a medical pair score high while a finance sentence scores low.

The big idea: meaning becomes geometry. Once text is a point in space, "find what means the same
thing" becomes "find the nearest point", which is the whole basis of everything Module 3 builds next.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

We install `sentence-transformers` (the embedding model) and use `numpy` (already on Colab) for the
vectors. There is NO OpenAI key in this video: embeddings come from a small model that runs locally on
the machine, separate from the chat model that answers. These setup cells are fully runnable; you fill
in only the teaching cells later.
```

## Cell 2 - Code: Installs

```python
!pip install -q sentence-transformers==5.6.0 numpy==1.26.4
```

## Cell 3 - Code: Imports + load the embedding model (runnable setup)

```python
import numpy as np
from sentence_transformers import SentenceTransformer

# The one shared embedding model MedAssist uses everywhere in retrieval (Video 3 FAISS, Video 5
# Haystack). Small (384-dim), fast, runs locally - no API key. Loading it once here is the setup.
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(EMBED_MODEL_ID)
print("model loaded:", EMBED_MODEL_ID)
```

## Cell 4 - Code: Medical sentence pairs to play with (runnable setup)

```python
# Clinical phrasing vs plain phrasing vs an unrelated sentence. Notice: the first two MEAN the same
# thing but share almost no words; the third shares no meaning at all. This is the whole point.
SENTENCES = [
    "tachycardia",                                    # clinical
    "the heart is beating very fast",                 # plain, same meaning, no shared words
    "high blood pressure",                            # plain
    "hypertension",                                   # clinical, same meaning as the line above
    "the quarterly tax return was filed on time",     # unrelated (finance)
]
for s in SENTENCES:
    print("-", s)
```

## Cell 5 - Markdown: Beat 1 - the problem (we can see it, we cannot measure it)

```markdown
## Section 1: The problem - we can SEE meaning differs, but we cannot measure it

Video 1 showed the gap as a picture. Now try to MEASURE it with plain text. The obvious move is to
count shared words: how many words do two sentences have in common? Run it and watch it fail.
"tachycardia" and "the heart is beating very fast" mean the same thing, but their word overlap is
ZERO, so word counting calls them unrelated, exactly the bug that made keyword file search miss the
right passage. We need a measure of MEANING, not words.

<!-- on camera: stress that word-overlap is not broken code, it is the wrong idea. Same meaning,
different words, scores zero. That is precisely why Module 2's file search missed passages. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# The naive "are these similar?" by shared words. Lowercase, split, intersect.
def word_overlap(a, b):
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return len(wa & wb) / max(len(wa | wb), 1)

print("tachycardia vs fast heart rate:", round(word_overlap(SENTENCES[0], SENTENCES[1]), 3))
print("hypertension vs high blood pressure:", round(word_overlap(SENTENCES[3], SENTENCES[2]), 3))
print("tachycardia vs tax return:", round(word_overlap(SENTENCES[0], SENTENCES[4]), 3))
# All three are ~0.0: same-meaning pairs score the SAME as the unrelated pair. Words cannot see meaning.
```

## Cell 7 - Markdown: Beat 2 - the embedding diagram

```markdown
## Section 2: From text to a point in meaning space (diagram first)

Before any code: an encoder reads a piece of text and emits a fixed-length vector, a point in a
"meaning space". The SAME encoder runs on every text, so two texts that mean the same thing land at
nearby points even when they share no words, and unrelated text lands far away.

<!-- DIAGRAM: text-to-embedding -->

The diagram shows three sentences entering one encoder (all-MiniLM-L6-v2) and coming out as three
384-number vectors: the two medical phrasings land close, the finance sentence lands far.
```

## Cell 8 - Markdown: Beat 2 - the cosine-similarity diagram

```markdown
The second diagram shows how we turn "nearby points" into a NUMBER: cosine similarity, the angle
between two vectors. A small angle (near 1) means similar meaning; a right angle (near 0) means
unrelated. And because we make the vectors unit length, the cosine is simply their dot product.

<!-- DIAGRAM: cosine-similarity-angle -->

The diagram shows three unit arrows from the origin: the two medical phrasings at a small angle
(cosine near 1), the finance sentence at a wide angle (cosine near 0), with the recipe "cos = a . b on
unit vectors" and the range -1 to 1.
```

## Cell 9 - Markdown: Beat 3 - isolated demo lead-in (embed and score)

```markdown
## Section 3: Isolated demo - embed three sentences and score them by cosine

Let's do the whole idea in isolation on three sentences. We embed them with the model (asking for
normalized, unit-length vectors), then score pairs with cosine similarity. With normalized vectors,
cosine is just the dot product, so the math is one line. Nothing here knows about MedAssist yet, it is
the raw embedding + cosine mechanic.

<!-- on camera: point out model.encode returns one row per sentence, normalize_embeddings=True makes
each row unit length, and that on unit vectors np.dot is the cosine. Show the medical pair beats the
finance pair. -->
```

## Cell 10 - Code: Beat 3 - embed three sentences (bare # None)

```python
# Embed three sentences and look at the vectors.
# 1. trio = ["tachycardia", "the heart is beating very fast", "the quarterly tax return was filed on time"]
# 2. vecs = model.encode(trio, convert_to_numpy=True, normalize_embeddings=True)   # (3, 384) unit-length rows
# 3. print vecs.shape and vecs.dtype to confirm (3, 384) float
# None
```

## Cell 11 - Markdown: Beat 3 - score the pairs

```markdown
Now score them. On unit-length vectors the cosine similarity is just the dot product, so comparing two
rows is one multiply. Score the clinical-vs-plain medical pair, then the medical-vs-finance pair, and
watch meaning win: the two heart phrasings score high (near 1) even with no shared words, while the
finance sentence scores low (near 0).

<!-- on camera: define cosine on unit vectors as np.dot(a, b), score row 0 vs row 1 (high) and row 0
vs row 2 (low). Tie it straight back to the word-overlap demo that scored both at zero. -->
```

## Cell 12 - Code: Beat 3 - cosine on the embeddings (bare # None)

```python
# Score the pairs with cosine similarity (dot product on unit-length rows).
# 1. def cos(a, b): return float(np.dot(a, b))           # rows are already unit length
# 2. print("tachycardia vs fast heart rate:", round(cos(vecs[0], vecs[1]), 3))   # expect ~0.5-0.7
# 3. print("tachycardia vs tax return:", round(cos(vecs[0], vecs[2]), 3))        # expect near 0
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build MedAssist's embeddings module

Now we add this to MedAssist for real, as the first piece of the new retrieval package
`medassist/rag/`. We write `medassist/rag/embeddings.py` with two functions the whole module will lean
on: `embed(texts)` returns a float32 (n, 384) array (L2-normalized by default), and `cosine_sim(a, b)`
returns the cosine similarity of two vectors. We pin the model id in one constant, `EMBED_MODEL_ID`, so
every later piece (the FAISS index in Video 3, the Haystack embedders in Video 5) uses the exact same
384-dim space. We also load the model LAZILY: importing the module does nothing heavy; the model loads
on the first `embed` call and is cached after.

<!-- on camera: emphasize this is the first medassist/rag/ file, that EMBED_MODEL_ID is the single
source of truth for the embedding space, and that lazy loading via a module-level _model singleton keeps
import cheap. Note Video 3's FAISS store will call this embed by exact name. -->
```

## Cell 14 - Code: Beat 4 - EMBED_MODEL_ID + lazy model loader (bare # None)

```python
# The shared model id and a lazy loader so importing the module loads nothing heavy.
# EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"   # the one 384-dim space, used everywhere
# _model = None                                               # module-level singleton
# def _get_model():
#     global _model
#     if _model is None: _model = SentenceTransformer(EMBED_MODEL_ID)
#     return _model
# None
```

## Cell 15 - Code: Beat 4 - embed() (bare # None)

```python
# embed(texts, normalize=True) -> float32 (len(texts), 384) array.
#   vecs = _get_model().encode(texts, convert_to_numpy=True, normalize_embeddings=normalize)
#   return vecs.astype("float32")
# With normalize=True the rows are unit length, so a dot product equals cosine (the recipe Video 3's
# FAISS IndexFlatIP relies on). normalize=False returns raw vectors.
# None
```

## Cell 16 - Code: Beat 4 - cosine_sim() (bare # None)

```python
# cosine_sim(a, b) -> float. Normalize defensively so it is correct even on raw vectors.
#   a = np.asarray(a, dtype="float32").ravel(); b = np.asarray(b, dtype="float32").ravel()
#   na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
#   if na == 0.0 or nb == 0.0: return 0.0
#   return float(np.dot(a, b) / (na * nb))
# None
```

## Cell 17 - Markdown: Beat 4 - run the real module

```markdown
Run the real functions exactly as MedAssist will: `embed` a small set of medical phrasings, then use
`cosine_sim` to confirm meaning wins. This is the same `embed` the FAISS index will call in the next
video to turn the whole corpus into searchable vectors.

<!-- on camera: embed the clinical/plain/finance trio with the real embed(), score with the real
cosine_sim(), and show tachycardia-vs-fast-heart-rate beats tachycardia-vs-tax-return. Mention that
the unit test asserts exactly this ranking. -->
```

## Cell 18 - Code: Beat 4 - exercise the module (bare # None)

```python
# Exercise the real functions (these are medassist.rag.embeddings.embed / cosine_sim).
#   v = embed(["tachycardia", "the heart is beating very fast", "the quarterly tax return was filed on time"])
#   print("medical pair:", round(cosine_sim(v[0], v[1]), 3))    # high
#   print("medical vs finance:", round(cosine_sim(v[0], v[2]), 3))  # low
#   assert cosine_sim(v[0], v[1]) > cosine_sim(v[0], v[2])       # meaning beats words
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: MedAssist can measure meaning

You built the first piece of MedAssist's retrieval brain. `embed()` turns text into a 384-dim vector
with sentence-transformers `all-MiniLM-L6-v2`, and `cosine_sim()` scores how close two meanings are.
Related medical phrasings score high even with no shared words, while an unrelated sentence scores low,
which is exactly the gap keyword search could not close. Meaning became geometry.

Production take-homes:
- Use the SAME model on the question and on every passage. Cosine is only meaningful between vectors
  from the one shared space. Mixing models or dimensions makes the scores nonsense. That is why we pin
  `EMBED_MODEL_ID` once and reuse it everywhere.
- Normalize for cosine. With L2-normalized (unit-length) vectors, cosine similarity is just the dot
  product, which is cheaper and is what FAISS `IndexFlatIP` uses next video. If you forget to
  normalize, inner product is not cosine and ranking drifts. (sentence-transformers also ships
  `util.cos_sim` if you keep raw vectors.)
- Watch the input length. `all-MiniLM-L6-v2` truncates at 256 word-piece tokens; anything longer is
  silently cut off, so a long document must be CHUNKED before embedding. That is precisely the job of
  the FAISS store in the next video, and a knob we tune with DeepEval later.
- Load the model once. The first `embed` call pays the model-load cost; cache it (our module-level
  `_model` singleton) so later calls and concurrent requests reuse it. Reloading per call is a common,
  silent latency bug.
- `all-MiniLM-L6-v2` is small, fast, and a fine teaching and starter model; for a production medical
  system you would benchmark domain or larger embedding models against your own questions before
  committing. We make that an evidence-driven choice with DeepEval in Video 9.

Next video: we stop comparing one pair at a time. We load the medical corpus, embed every chunk with
this same `embed`, and store the vectors in a FAISS index so MedAssist can find the nearest passages
to any question in milliseconds. That is the retrieval engine real RAG is built on.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (turn text into embeddings, score meaning with cosine)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 1 after/app == finished Module 2 app recorded (byte-for-byte); app_artifact_in == Video 1 app_artifact_out
- [ ] Colab setup: install (sentence-transformers 5.6.0 + numpy 1.26.4) + imports + model load, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (text-to-embedding, cosine-similarity-angle), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (embed three sentences + cosine, no MedAssist app)
- [ ] Beat 4 advances MedAssist: adds rag/__init__.py and rag/embeddings.py (embed, cosine_sim, EMBED_MODEL_ID, _get_model)
- [ ] Beat 4 references the prior app artifact: the new rag/ package sits alongside the Module 2 agent/tools/llm/app.py, none reimplemented; embed/EMBED_MODEL_ID are what Video 3 calls
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] No OpenAI/LiteLLM call in the notebook (embeddings are a local model); no faiss/pinecone (Videos 3/5)
- [ ] No corpus loaded this video; HF mirror MedRAG/textbooks named only as Video 3's input; cited Xiong et al. 2024
- [ ] Library versions pinned to web-verified current stable (sentence-transformers 5.6.0, numpy 1.26.4)
- [ ] Recording timing reasonable for one video (~33 min)
- [ ] Bridges to Video 3 (FAISS index over the corpus) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 - all-MiniLM-L6-v2 maps sentences to
   a 384-dimensional dense vector space; canonical usage is
   `model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"); embeddings =
   model.encode(sentences)`; the card normalizes embeddings with `F.normalize(..., p=2, dim=1)` for
   cosine. Confirms EMBED_MODEL_ID, the 384-dim shape, and the normalize-for-cosine recipe in embed().
2. https://sbert.net/docs/package_reference/SentenceTransformer.html (sentence-transformers docs) -
   `encode(texts, convert_to_numpy=True, normalize_embeddings=True)` returns a numpy array with one
   unit-length row per input; `util.cos_sim` is provided for raw vectors. Confirms embed()'s encode
   call shape and the take-home about cos_sim.
3. https://pypi.org/project/sentence-transformers/ - sentence-transformers is on the 5.x line (current
   in June 2026, compatible with Transformers v5); pins to 5.6.0 in the reference app; numpy 1.26 is a
   compatible pairing on the Colab torch/HF stack. Confirms the install pins in Cell 2.
4. https://www.pinecone.io/learn/vector-similarity/ - cosine similarity measures the angle between two
   vectors (magnitude-invariant), ranging -1 to 1; on normalized vectors the dot product equals cosine
   similarity. Confirms the cosine-as-angle diagram and the "dot product on unit vectors" recipe.
5. https://dejan.ai/blog/cosine-similarity-or-dot-product/ - dot product on normalized vectors is
   mathematically equivalent to cosine similarity and is computationally cheaper; the choice hinges on
   whether you normalize. Justifies normalize=True in embed() and the dot-product cosine in the demo.
6. https://generativeai.pub/understanding-all-minilm-l6-v2-model-for-sentence-embeddings - the model
   has a maximum sequence length of 256 word-piece tokens; longer input is truncated by default.
   Supports the "watch input length, chunk long documents" take-home and motivates Video 3 chunking.
7. https://huggingface.co/datasets/MedRAG/textbooks - MedRAG/textbooks is the 18 USMLE textbooks,
   125,847 chunks at most 1000 chars each; cite Xiong et al. 2024 (arXiv:2402.13178). Confirms the
   corpus facts named as Video 3's input (not loaded this video).
