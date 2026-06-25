# Module 3 Video 2: Embeddings and Similarity with Sentence Transformers - Build Plan

## Context

By the start of Module 3 MedAssist is a working LangGraph react agent (built across Module 2),
wired through LiteLLM, with mem0 memory, guardrails, observability, and a live Gradio chat window.
Among its tools is `file_search`, inherited from Module 1/2 (`medassist/tools/file_search.py`,
function `file_search(query, k, index)` backed by `build_index()`). That tool already embeds the
medical corpus with sentence-transformers and searches it with FAISS, but the learner has only ever
used it as a black box: text goes in, passages come out. They have never opened it up to SEE why
"tachycardia" finds a passage that says "fast heart rate" when the two phrases share no words.

This video opens that black box at its smallest piece. We add the first file of the Module 3 RAG
layer, `medassist/rag/embeddings.py`, with two functions: `embed(texts)` turns text into vectors
with meaning, and `cosine_sim(a, b)` scores how close two meanings are. This is the building block
everything else in Module 3 stands on (the FAISS index in v3, the retrieve tool in v4, the remote
store in v5 all reuse this same 384-dim space). The key insight the learner leaves with: an
embedding turns a sentence into a point in a 384-dimensional space so that similar meanings sit
close together, and cosine similarity is just the angle between two such points, so related medical
phrases score high even with zero shared words.

This is a script-level concept video. It produces no user-facing change in Gradio yet (the bot
behaves the same this video); the new file is the foundation the next videos build the retrieval
brain on. Module 3 Video 1 was a slides-only concept video (text-as-vectors) with no app delta, so
the app the learner starts this video with is exactly the finished Module 2 app.

**Coordination with Video 1**: Module 3 Video 1 is slides-only (representing text as vectors) and
adds NO app code, so `before/app/` of THIS video is byte-identical to Video 1's `after/app/`, which
is byte-identical to the finished Module 2 app. `app_artifact_in` is therefore the finished Module 2
app (the agent and its inherited tools), and v1 hands forward only the concept (matching meaning,
not words), not any code.

**Coordination with Video 3**: this video hands forward `embed()` and `cosine_sim()` from
`medassist/rag/embeddings.py`. Video 3 (faiss-index) reuses `embed()` to vectorize the whole corpus
and stores those vectors in a FAISS `IndexFlatIP(384)`, replacing one-pair-at-a-time `cosine_sim`
with index search at scale. The 384-dim space and the L2-normalized recipe established here are the
exact contract the FAISS store, the retrieve tool, and the remote Pinecone store all depend on.

**Key decisions:**
- **Environment**: local laptop plus Google Colab (Bedrock only in the epilogue and deploy work).
- **LLM**: OpenAI `gpt-4o-mini` (per manifest), via LiteLLM. This video does NOT call the LLM in its
  teaching cells (it is a pure embeddings + similarity script), but the setup cell loads the key and
  does a one-line LiteLLM smoke check so the notebook stays consistent with the course pattern.
- **Library choices**: `sentence-transformers` (5.6.x, current stable June 2026), `numpy`. torch,
  transformers, numpy are preinstalled on Colab; no numpy pin is needed in 2026. FAISS is NOT
  installed this video (it arrives in Video 3); keeping it out here keeps the concept clean.
- **Embedding model**: `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, about 22M params,
  max sequence length 256 tokens, trained with a contrastive cosine objective (so cosine is its
  native similarity). This is `EMBED_MODEL_ID` in `rag/embeddings.py`, the same model the FAISS
  store and the Haystack embedders use later, so every vector in MedAssist lives in one shared space.
- **Dataset / source choices**: no full corpus load this video. The teaching cells use a handful of
  hand-typed medical phrases so the concept is visible with no corpus noise. The corpus arrives in
  Video 3, referenced from the gitignored repo-root `assets/medical_textbooks/`.
- **App artifact**: carried IN = the finished Module 2 app (the agent `build_agent()` and its tools
  including the inherited `file_search`); produced OUT = the same app PLUS the new module
  `medassist/rag/embeddings.py` exposing `embed()` and `cosine_sim()` (and the new `medassist/rag/`
  package). The agent's behavior is unchanged this video; the file is the foundation v3+ builds on.
- **Diagram index**:
  - Concept 1 (text becomes a vector) -> `text-to-embedding.mmd`
  - Concept 1 (meaning becomes geometry) -> `embedding-space-clusters.mmd`
  - Concept 2 (cosine similarity is an angle) -> `cosine-similarity-angle.mmd`

## App Delta

What `before/app/` already contains (byte-for-byte equal to Video 1 `after/app/`, which equals the
finished Module 2 app):
- The LangGraph react agent in `medassist/agent/graph.py` (`build_agent()`, `DEFAULT_TOOLS`),
  routed through LiteLLM, with mem0 memory, guardrails (`guardrails/policy.py`), observability, and
  the inherited tools including `medassist/tools/file_search.py` (`file_search`, `build_index`).
- The Gradio chat app `app.py` (`respond()`), the live front end.
- `medassist/config` for provider and retrieval selection.
- There is NO `medassist/rag/` package yet.

What `after/app/` must add this video:
- A new package `medassist/rag/__init__.py` (a docstring-only package init that does nothing heavy;
  the embedding model is loaded lazily on first use).
- A new module `medassist/rag/embeddings.py` exposing exactly:
  - `EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"` (the shared 384-dim model id).
  - `embed(texts: list[str], normalize: bool = True) -> np.ndarray` returning a float32 array of
    shape `(len(texts), 384)`, using
    `SentenceTransformer(EMBED_MODEL_ID).encode(texts, convert_to_numpy=True, normalize_embeddings=normalize)`
    with the model lazy-loaded once via a module-level `_get_model()`.
  - `cosine_sim(a, b) -> float` returning cosine similarity; on L2-normalized vectors this is the
    dot product, but it normalizes defensively so it is correct for raw vectors too, returning 0.0
    when either vector has zero norm.
- This new file does not touch the agent graph, the tools, the guardrails, or `app.py`. The agent is
  unchanged this video. The file is the foundation the FAISS store (`rag/faiss_store.py`, v3) and the
  retrieve tool (`rag/retrieve.py`, v4) will import and build on by exact name (`embed`, `EMBED_MODEL_ID`).

The new code builds on the inherited app only by sharing the SAME embedding model id the Module 1/2
`file_search` already uses (`all-MiniLM-L6-v2`); it pulls that machinery into its own clean,
inspectable module so Module 3 can grow real retrieval from it.

This video uses notebooks and slides in addition to the app, so it is NOT a pure app-wiring video.
sub_folders = [app, notebooks, slides].

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group per concept.

- Slide 1 (hook): "MedAssist can already find a passage about a heart attack when you ask about
  myocardial infarction. How?" Title plus a one-line setup that this video opens the black box behind
  the file search and shows the machinery: embeddings and similarity.
- Slide 2 (the problem felt): "Words are not meaning." Show two phrases, "tachycardia" and "the
  heart is beating very fast," with zero shared words. A word-matching search sees no connection;
  a human sees the same meaning. We want the computer to see the meaning.
- Slide 3 (the concept plus which diagram): "Text becomes a vector." An embedding model maps a
  sentence to a point in a 384-dimensional space so that similar meanings land close together;
  carries diagrams `text-to-embedding` and `embedding-space-clusters`.
- Slide 4 (the mechanism): "Closeness is an angle." Cosine similarity measures the angle between two
  vectors: small angle (close meaning) scores near 1, a right angle (unrelated) scores near 0;
  carries diagram `cosine-similarity-angle`. On normalized vectors this is just a dot product.
- Slide 5 (bridge into the build): "The building block of real retrieval." We write `embed` and
  `cosine_sim` in `medassist/rag/embeddings.py` now; Video 3 reuses `embed` to vectorize the whole
  corpus into a FAISS index, and Video 4 turns it into the agent's retrieve tool. State the
  informational, not diagnostic, framing and one honest caveat: embeddings capture topic well but
  can miss negation (more on that in the wrap-up).

## Deliverables

- **Before notebook (unsolved)**: `module_3/video_2/before/notebooks/embeddings_similarity.ipynb`
- **After notebook (solved)**:    `module_3/video_2/after/notebooks/embeddings_similarity.ipynb`
- **Before app (full copy)**:     `module_3/video_2/before/app/`  (== Video 1 after/app == finished Module 2 app)
- **After app (full copy)**:      `module_3/video_2/after/app/`
- **Before slides (HTML deck)**:  `module_3/video_2/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, key, LiteLLM smoke) | 3 min | Code (runnable) |
| Section 1: Concept 1 - Text becomes a vector by meaning | 12 min | Problem + 2 Diagrams + 2 live-fill `# None` cells (isolated demo, then the app build) |
| Section 2: Concept 2 - Cosine similarity is the angle between meanings | 11 min | Problem + Diagram + 2 live-fill `# None` cells (isolated demo, then the app build) |
| Section 3: Wrap-up, caveats, and bridge to FAISS | 3 min | Markdown |
| **Total** | **~29 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook slug is `embeddings_similarity`. Setup cells (installs, imports, key) are fully runnable
in BOTH the before and after notebooks. Teaching cells are a bare `# None` in the before notebook;
the filled, runnable version shown under each cell is what the after notebook contains and what the
instructor types on camera.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Video 2: Embeddings and Similarity 🧭

MedAssist can already pull a passage about "myocardial infarction" when a user asks about a "heart
attack." Until now that has been a black box: text goes into `file_search`, passages come out. In
this notebook I open the box and show the smallest piece that makes it work: turning text into a
vector by MEANING, and scoring how close two meanings are.

We will:
- feel the gap between matching WORDS and matching MEANING,
- turn medical phrases into vectors with a small sentence-transformer (`all-MiniLM-L6-v2`, 384-dim),
- measure how similar two phrases are with cosine similarity, and
- package this as `embed()` and `cosine_sim()` in `medassist/rag/embeddings.py`, the building block
  the FAISS index (next video) and the agent's retrieve tool will stand on.

Learning objective: produce text embeddings with sentence-transformers and measure semantic
similarity.

Reminder on scope: MedAssist is informational, not diagnostic. It answers from a medical reference
corpus and never gives personalized diagnosis or dosing.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Setup

We install the embedding library, import what we need, and paste our OpenAI key. These cells are
plumbing and run as-is. Run them top to bottom before the teaching cells. We do NOT install FAISS
this video; the index arrives in the next one. Today is just embeddings and similarity.
```

## Cell 2 - Code: Installs (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
# torch, transformers and numpy are already on Colab; we add sentence-transformers and litellm.
# (No faiss this video - the index comes next video.)
!pip install -q sentence-transformers litellm
```

## Cell 3 - Code: Imports + OpenAI key via getpass + LiteLLM smoke (runnable in before and after)

```python
# Setup cell - runs as-is in both notebooks.
import getpass, os
import numpy as np
from sentence_transformers import SentenceTransformer
from litellm import completion

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key: ")

# Quick smoke check that the key works through LiteLLM (the same call MedAssist uses elsewhere).
# This video does not use the LLM in its teaching cells; this just confirms the environment.
_smoke = completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "Reply with OK."}])
print(_smoke.choices[0].message.content)
```

## Cell 4 - Markdown: Concept 1 - Beat 1 (Problem): words are not meaning

```markdown
## Section 1: Text becomes a vector by meaning

Let me show the problem before the fix. A learner asks about "tachycardia." The plain-language way
to say the same thing is "the heart is beating very fast." Those two phrases mean the same thing and
share NO words. Any search that compares words sees no connection at all, even though a clinician
would call them the same. We want the computer to compare MEANING, not spelling.

<!-- on camera: read the two phrases out loud, point out they share zero words, and ask "how would a
program know these match?" before showing the naive word check below. -->
```

## Cell 5 - Code: Beat 1 problem demo - naive word-overlap check (RUNNABLE, shows the bad result)

```python
# This cell RUNS in both notebooks - it is the pain, not a teaching gap. It is NOT a # None.
# A naive "match by words" check: how many words do two phrases share?
def shared_words(a, b):
    return set(a.lower().split()) & set(b.lower().split())

print("tachycardia vs fast heart:", shared_words("tachycardia", "the heart is beating very fast"))
print("tachycardia vs tax return:", shared_words("tachycardia", "the quarterly tax return was filed"))
# Both come back empty (or nearly). Word overlap cannot tell the medical match from the unrelated one.
```

## Cell 6 - Markdown: Concept 1 - Beat 2 (Diagrams): text becomes a vector, meaning becomes geometry

```markdown
Word matching compares spelling. What we want is to compare MEANING. An embedding model reads a
piece of text and emits a vector: a list of 384 numbers, a single point in a 384-dimensional space.
It is trained so that texts with similar meaning land close together, even when they use different
words. "tachycardia" and "the heart is beating very fast" end up as neighbors; the tax sentence
lands far away.

<!-- DIAGRAM: a single sentence ("tachycardia") flows into an encoder box (all-MiniLM-L6-v2) and out
comes a 384-number vector, shown as [0.02, -0.11, ...] of length 384. Emphasize: text in, fixed-size
vector out, same length for every input. -->

[View encoder diagram](diagrams/text-to-embedding.mmd)

<!-- DIAGRAM: a 2D picture of the embedding space with three labeled points - two heart phrases
clustered close together on one side, a finance sentence alone far away - showing that closeness in
the space means closeness in meaning. -->

[View space diagram](diagrams/embedding-space-clusters.mmd)

- Diagram slug: `text-to-embedding.mmd`
- Diagram path: `plans/module3/video_2/diagrams/text-to-embedding.mmd`
- Description: A `flowchart LR` chain:
  `TXT["text: 'tachycardia'"] --> ENC["encoder: all-MiniLM-L6-v2"] --> VEC["vector: [0.02, -0.11, ..., 0.07] (384 numbers)"]`.
  Annotate the ENC node "max ~256 tokens in" and the VEC node "always length 384." The whole point:
  any text in, one fixed-size vector out.
- Diagram slug: `embedding-space-clusters.mmd`
- Diagram path: `plans/module3/video_2/diagrams/embedding-space-clusters.mmd`
- Description: A 2D scatter rendered as a `flowchart` / graph with a labeled box "embedding space
  (384d, drawn in 2d)". Inside: two close points `A["tachycardia"]` and `B["heart beating fast"]`
  near each other with a short link labeled "close = similar meaning"; a third point
  `C["quarterly tax return"]` placed far away with a long dashed link to the cluster labeled
  "far = unrelated." The contrast (tight medical cluster vs distant finance point) is the message.
```

## Cell 7 - Markdown: Concept 1 - Beat 3 lead-in (isolated demo)

```markdown
Isolated demo of the idea, away from MedAssist and away from any index. We load the small embedding
model once and turn three short phrases into vectors. We just want to SEE the shape of what comes
out: one vector per phrase, each of length 384, all numbers.

<!-- on camera: stress that the SAME model must embed everything we ever compare, or the numbers do
not live in the same space and the comparison is meaningless. -->
```

## Cell 8 - Code: Concept 1 - Beat 3 (isolated demo) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# Load the small embedding model once. 384-dimensional vectors, about 22M params, fast on CPU.
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

phrases = [
    "tachycardia",
    "the heart is beating very fast",
    "the quarterly tax return was filed on time",
]
# convert_to_numpy gives a plain ndarray; one row per phrase.
vecs = model.encode(phrases, convert_to_numpy=True)
print(type(vecs), vecs.shape)        # <class 'numpy.ndarray'> (3, 384)
print(vecs[0][:8])                    # first 8 numbers of the 'tachycardia' vector
# Three phrases in, a (3, 384) array out: each phrase is now a point in the same 384d space.
```

## Cell 9 - Markdown: Concept 1 - Beat 4 lead-in (the app build): the embed() function

```markdown
That `model.encode(...)` call is exactly what MedAssist needs everywhere it works with text: the
corpus passages (next video), the user's question, an uploaded file. So we package it as the first
function of the Module 3 retrieval layer, `embed()`, in a new file `medassist/rag/embeddings.py`.
We pin the model id as `EMBED_MODEL_ID` so the FAISS store and the remote store all use the SAME
model and land in the SAME 384d space. We also return float32 (what FAISS will want) and offer
`normalize=True` so the vectors are unit length, which makes the similarity step in Concept 2 a
plain dot product.

<!-- on camera: say "this is the file the whole RAG layer imports" and name medassist/rag/embeddings.py
and EMBED_MODEL_ID out loud, so the continuity into the next videos is explicit. -->
```

## Cell 10 - Code: Concept 1 - Beat 4 (the embed() function) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# This is the body of medassist/rag/embeddings.py: embed(). The model is loaded lazily once so that
# importing the module does nothing heavy (the agent imports it at startup).
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"  # shared 384d model, used everywhere in RAG

_model = None
def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_ID)
    return _model

def embed(texts, normalize=True):
    # float32 (n, 384). normalize=True -> unit vectors, so a dot product equals cosine similarity.
    vecs = _get_model().encode(texts, convert_to_numpy=True, normalize_embeddings=normalize)
    return vecs.astype("float32")

out = embed(["tachycardia", "the heart is beating very fast"])
print(out.shape, out.dtype)                  # (2, 384) float32
print(round(float(np.linalg.norm(out[0])), 4))  # ~1.0 because normalize=True gives unit vectors
# embed() is now MedAssist's one way to turn any text into a vector. Next: score two vectors.
```

## Cell 11 - Markdown: Concept 2 - Beat 1 (Problem): we have vectors, now we need a score

```markdown
## Section 2: Cosine similarity is the angle between meanings

We can turn any text into a 384-number vector now. But a vector by itself does not tell us whether
two phrases mean the same thing. We need a single number: "how close are these two meanings?" One
tempting answer is straight-line (Euclidean) distance, but raw distance is sensitive to vector
length and is awkward to compare across phrases. What we actually care about is DIRECTION: do these
two vectors point the same way?

<!-- on camera: hold up two pens to show "same direction = same meaning" vs "right angle = unrelated"
before introducing cosine. -->
```

## Cell 12 - Markdown: Concept 2 - Beat 2 (Diagram): cosine is the angle

```markdown
Cosine similarity measures the angle between two vectors, ignoring their length. Two vectors pointing
the same way have a small angle and a cosine near 1 (very similar). Two vectors at a right angle have
a cosine of 0 (unrelated). Opposite directions give -1. Because `all-MiniLM-L6-v2` was trained with a
cosine objective, this is its native, intended way to compare. And here is the shortcut we set up in
Concept 1: if both vectors are unit length (normalized), the cosine is just their dot product.

<!-- DIAGRAM: two vectors from a shared origin. Pair 1 (two heart phrases) point almost the same way,
small angle theta, labeled "cos ~ 0.7, similar." Pair 2 (heart vs tax) point at a wide angle,
labeled "cos ~ 0.05, unrelated." A side note: "on unit vectors, cos = a . b (dot product)." -->

[View cosine diagram](diagrams/cosine-similarity-angle.mmd)

- Diagram slug: `cosine-similarity-angle.mmd`
- Diagram path: `plans/module3/video_2/diagrams/cosine-similarity-angle.mmd`
- Description: A 2D vector diagram (graph from a common origin O). Two close vectors
  `A["v(tachycardia)"]` and `B["v(heart beating fast)"]` with a small angle between them annotated
  `theta_small` and a label "cosine near 1: similar meaning." A third vector `C["v(tax return)"]`
  at a wide angle from A annotated `theta_wide` with a label "cosine near 0: unrelated." A caption
  box: "cosine ignores length, measures direction; on unit vectors cosine = dot product a . b."
```

## Cell 13 - Markdown: Concept 2 - Beat 3 lead-in (isolated demo)

```markdown
Isolated demo of cosine itself, on the three vectors we already made. We compute it the most
transparent way first, straight from the definition (dot product over the product of norms), so the
formula is visible. We expect the two heart phrases to score high against each other and both to
score low against the tax sentence.

<!-- on camera: type the formula out, then read the resulting numbers and connect them back to the
angle diagram - high number = small angle = same meaning. -->
```

## Cell 14 - Code: Concept 2 - Beat 3 (isolated demo) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# Cosine from its definition, so the mechanics are visible: dot product divided by the norms.
def cosine_from_scratch(a, b):
    a = np.asarray(a, dtype="float32").ravel()
    b = np.asarray(b, dtype="float32").ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

raw = model.encode(phrases, convert_to_numpy=True)   # the 3 phrases from Concept 1, raw (not normalized)
print("tachycardia vs heart-fast:", round(cosine_from_scratch(raw[0], raw[1]), 3))  # high
print("tachycardia vs tax return:", round(cosine_from_scratch(raw[0], raw[2]), 3))  # low
# Meaning beats words: the two heart phrases score clearly higher despite sharing zero words.
```

## Cell 15 - Markdown: Concept 2 - Beat 4 lead-in (the app build): the cosine_sim() function

```markdown
Now we add the second function of `medassist/rag/embeddings.py`: `cosine_sim(a, b)`. It is the same
formula, packaged for reuse, sitting right beside `embed()`. We normalize defensively inside it (so
it is correct even on raw vectors) and guard against a zero vector. With `embed()` and `cosine_sim()`
together, MedAssist can now score how related any two pieces of text are by meaning, which is the
"After" of this video: a script that scores similarity by meaning. We prove it on a small table of
medical phrase pairs against the same unrelated sentence.

<!-- on camera: name medassist/rag/embeddings.py and both functions (embed, cosine_sim), then run
the pair table and read the scores aloud, tying each back to the diagram. -->
```

## Cell 16 - Code: Concept 2 - Beat 4 (cosine_sim + the similarity table) - # None in before, filled in after

```python
# None
```

Filled (after notebook) reference:

```python
# This is the second function in medassist/rag/embeddings.py: cosine_sim().
def cosine_sim(a, b):
    a = np.asarray(a, dtype="float32").ravel()
    b = np.asarray(b, dtype="float32").ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

# The "After": score similarity by meaning. embed() once, then compare with cosine_sim().
pairs = [
    ("tachycardia", "the heart is beating very fast"),
    ("myocardial infarction", "a heart attack"),
    ("hypertension", "high blood pressure"),
    ("tachycardia", "the quarterly tax return was filed on time"),
]
for left, right in pairs:
    va, vb = embed([left, right])               # uses our own embed(): float32, normalized
    print(round(cosine_sim(va, vb), 3), "::", left, "<->", right)
# The medical synonym pairs score high; the medical-vs-finance pair scores low. Meaning, not words.
```

## Cell 17 - Markdown: Concept 2 - Beat 4 continued: the honest caveat (negation)

```markdown
One caveat worth feeling now, before we build a whole retrieval system on this. Embeddings capture
TOPIC very well but can miss small words that flip meaning, especially negation. "No evidence of
tumour" and "evidence of tumour" are about the same topic, so they can score deceptively high even
though they say opposite things. That is fine for finding relevant passages (our use this module),
but it is a reason we will MEASURE retrieval quality with DeepEval later instead of trusting the
score blindly.

<!-- on camera: run the negation pair, show the surprisingly high score, and say plainly "same topic,
opposite meaning - embeddings are about topic, not logic." -->
```

## Cell 18 - Code: Concept 2 - Beat 4 caveat demo (RUNNABLE, shows the negation gotcha)

```python
# This cell RUNS in both notebooks - it demonstrates a real limitation. It is NOT a # None.
neg_a, neg_b = embed(["no evidence of tumour", "evidence of tumour"])
print("negation pair cosine:", round(cosine_sim(neg_a, neg_b), 3))
# Notice it is HIGH: same topic, opposite meaning. Embeddings score topic, not logic. We will
# measure retrieval quality properly with DeepEval later in this module rather than trust this number.
```

## Cell 19 - Markdown: Wrap-up and bridge to FAISS

```markdown
## Wrap-up

MedAssist now has the building block of real retrieval. We turned text into vectors by meaning with
`embed()` and scored how close two meanings are with `cosine_sim()`, both living in
`medassist/rag/embeddings.py`. We saw the payoff directly: "tachycardia" and "fast heart rate" score
high even with zero shared words, while a finance sentence scores low. We also saw the honest limit:
embeddings are about topic, not logic, so negation can fool the raw score.

Right now we compare ONE pair at a time. The real corpus has tens of thousands of passages, and we
cannot loop `cosine_sim` over all of them for every question. In the next video we reuse this exact
`embed()` to vectorize the whole corpus once and store the vectors in a FAISS index, so a query finds
its nearest passages in milliseconds. After that (Video 4) we hand that search to the agent as a
`retrieve` tool, replacing the keyword-flavored file search with grounded, cited answers.

Take-home notes worth remembering: use the SAME embedding model on both sides of every comparison
(changing the model means re-embedding everything); keep vectors float32 and normalize them so cosine
is a cheap dot product; cosine measures direction (meaning), not length; and remember embeddings
capture topic, not negation, which is exactly why we measure with DeepEval later.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear (produce embeddings and measure semantic similarity)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (finished Module 2 app in; new `medassist/rag/__init__.py` + `medassist/rag/embeddings.py` with
      `embed()`, `cosine_sim()`, `EMBED_MODEL_ID` out)
- [ ] before/app == prior after/app recorded: byte-identical to Video 1 after/app, which equals the
      finished Module 2 app (Video 1 is slides-only, no app delta)
- [ ] Colab setup: install (sentence-transformers, litellm; no faiss this video) + imports + getpass
      + LiteLLM smoke, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Concept 1 carries diagrams `text-to-embedding` and `embedding-space-clusters`; Concept 2
      carries `cosine-similarity-angle`
- [ ] Every teaching code cell is a bare `# None` (Cells 8, 10, 14, 16); filled reference shown for
      the after notebook only
- [ ] Runnable (not `# None`) demo cells are clearly marked: Cell 5 (word overlap), Cell 18 (negation)
- [ ] Beat 3 is an isolated demo (toy phrases, no app); Beat 4 advances MedAssist (the rag/embeddings
      module functions)
- [ ] Beat 4 names the prior app artifact / module by exact name (the new `medassist/rag/embeddings.py`,
      `EMBED_MODEL_ID` shared with the inherited `file_search` model)
- [ ] app_artifact_in = finished Module 2 app (agent + inherited tools);
      app_artifact_out = same app + `medassist/rag/embeddings.py` (`embed`, `cosine_sim`, `EMBED_MODEL_ID`)
- [ ] Slides outline present (5-slide BEFORE deck)
- [ ] No full corpus load this video (phrases only); corpus arrives in Video 3 from gitignored assets/
- [ ] Library versions web-verified current stable (sentence-transformers 5.6.x; all-MiniLM-L6-v2 =
      384 dim, ~22M params, max 256 tokens); no numpy pin needed
- [ ] Key gotchas captured as narration cues (same model both sides, float32 + normalize, cosine =
      direction not length, embeddings miss negation)
- [ ] Recording timing reasonable (~29 min); a handful of phrases encodes instantly on camera
- [ ] Wrap-up bridges to Video 3 (FAISS index reuses `embed()`), Video 4 (retrieve tool), and DeepEval
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM (smoke only); sentence-transformers; no
      SageMaker, no boto3, no Bedrock (epilogue only)
- [ ] No branding (no Datatrainers, Pluralsight, or external training company)
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 - all-MiniLM-L6-v2 maps text to a
   384-dimensional dense vector space; about 22M params; fine-tuned with a contrastive objective that
   computes cosine similarity over sentence pairs, so cosine is its native similarity measure.
2. https://inferencebench.io/models/sentence-transformers/all-minilm-l6-v2/ - all-MiniLM-L6-v2 specs:
   embedding dimension 384, max sequence length 256 tokens, 6 layers, ~0.0227B (22M) parameters, dense
   model; fast on CPU, ideal for semantic search and similarity scoring.
3. https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html - cosine
   similarity is the default similarity function in sentence-transformers (SimilarityFunction.COSINE);
   `model.similarity()` computes pairwise similarities; STS ranks text pairs by similarity score.
4. https://www.aitude.com/top-5-sentence-transformer-embedding-mistakes-and-their-easy-fixes-for-better-nlp-results/
   - with `model.encode(texts, normalize_embeddings=True)` the vectors are unit length, so cosine
     similarity reduces to a dot product (`np.dot(a, b)`); index and query MUST use the same model.
5. https://pypi.org/project/sentence-transformers/ - sentence-transformers latest stable is 5.6.0
   (released June 16, 2026); requires Python 3.10+ and PyTorch 1.11.0+; installs cleanly on Colab via
   `pip install -U sentence-transformers` (pulls torch and transformers).
6. https://milvus.io/blog/choose-embedding-model-rag-2026.md - production pitfall: different embedding
   models produce incompatible vectors, so changing the embedding model forces a full re-index of the
   database; the embedding-model choice is one of the most crucial RAG architectural decisions.
7. https://www.sciencedirect.com/science/article/abs/pii/S0010482521002274 - clinical-embedding
   caveat: high semantic (cosine) similarity does not always mean clinical equivalence; embeddings can
   score "no evidence of tumour" and "evidence of tumour" as similar despite opposite meaning, so
   negation is a known limitation (motivates measuring retrieval quality, not trusting the raw score).
8. https://towardsdatascience.com/demystifying-cosine-similarity/ - cosine similarity measures the
   angle between two vectors and ignores magnitude: same direction approaches 1, orthogonal is 0,
   opposite is -1; this is why it is preferred over Euclidean distance for comparing text embeddings.



