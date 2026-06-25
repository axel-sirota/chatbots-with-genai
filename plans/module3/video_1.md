# Module 3 Video 1: Representing Text as Vectors - Build Plan

> Title (recording): "Representing Text as Vectors"
> Slug: text-as-vectors
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 2, MedAssist is a LangGraph react agent that the model drives itself: it reasons
in a loop, decides when to call a tool, and answers. As code, the inherited Module 2 app exposes
`agent/graph.py` `build_agent()` / `run_agent()` with a `DEFAULT_TOOLS` list, `tools/file_search.py`
`file_search()` (the file tool the agent calls), `tools/web_search.py` `web_search()`,
`tools/schemas.py` `tool_spec()`, `guardrails/policy.py` `check_input()` / `check_output()`,
`memory/mem0_store.py` plus the messages-list memory, `observability/trace.py` `trace()`,
`llm/client.py` `chat()` routed through LiteLLM, and `app.py` `respond()` driving the same Gradio
window from Module 1. In the COURSE NARRATIVE that file tool is the keyword file search: it matches
the WORDS in the question against the WORDS in the corpus, so when a patient asks in plain language
and the textbook uses clinical language, the words do not line up and the right passage is missed.

This video is the opening concept slide of Module 3. It writes no code. Its single job is to install
one mental model: searching by WORDS misses meaning, so to search by MEANING we turn text into
vectors, called embeddings, where passages with similar meaning sit close together no matter the
wording. That one shift, from matching words to matching meaning, is the whole basis of retrieval
augmented generation and the spine of everything Module 3 builds (embeddings, cosine similarity, a
FAISS index, a retrieve tool, remote Pinecone, local uploads, comparison, DeepEval scoring and
tuning).

The key insight the learner leaves with: an embedding is a point in a meaning space. Text with
similar meaning lands at nearby points even when it shares no words, so "find the closest points"
becomes "find the most relevant passages." The learner should FEEL the gap first: ask MedAssist a
question in everyday words and watch the keyword file search miss the textbook passage that says the
same thing in clinical terms ("heart attack" vs "myocardial infarction", "high blood pressure" vs
"hypertension", "kidney stones" vs "nephrolithiasis").

**Coordination with Module 2 (continuity)**: This is the first video of Module 3. Module 3's app dir
began as a byte-for-byte copy of the finished Module 2 app, so `before/app` of this video equals the
finished Module 2 `after/app`. This video adds no code, so `after/app` equals `before/app` equals the
finished Module 2 app. The continuity gate is satisfied: `app_artifact_in` equals the finished
Module 2 symbols and `app_artifact_out` is identical (no delta). This matches DoD row V1.0
("No app delta. before/app == after/app == the finished Module 2 app. No code, no test.").

**Coordination with Video 2 (embeddings-similarity)**: This video hands forward only the mental model
and the vocabulary, not code. Video 2 writes the first real Module 3 code, `medassist/rag/__init__.py`
and `medassist/rag/embeddings.py` with `embed(texts)` (sentence-transformers `all-MiniLM-L6-v2`,
384-dim) and `cosine_sim(a, b)`. Nothing here is a dependency Video 2 imports; the two diagrams
authored here (text into an encoder out as a vector; the 2D meaning-space cluster picture) are the
reference images the instructor calls back to when building `embed` and `cosine_sim`.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited from
  Module 2). Not called in this video. Named only when explaining that the model that ANSWERS is
  separate from the embedding model that turns text into vectors for SEARCH.
- **Library choices**: none installed or imported this video. The deck NAMES the Module 3 retrieval
  stack so the learner hears the vocabulary once: sentence-transformers (the embedding model
  `all-MiniLM-L6-v2`, 384-dim), cosine similarity, FAISS (local index), then Pinecone + Haystack
  (remote), and DeepEval (scoring/tuning). These are presented as the road ahead, not used here.
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is the thing the
  keyword file search already reads; named only when explaining what the new meaning-based search
  will reach into starting in Video 3.
- **App artifact**: carried IN = the finished Module 2 symbols [`build_agent`, `run_agent`,
  `DEFAULT_TOOLS`, `file_search`, `web_search`, `tool_spec`, `check_input`, `check_output`, `chat`,
  `trace`, `app.py` `respond`]; produced OUT = IDENTICAL (no app delta; this is a concept slide).
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `text_to_vector_encoder.mmd`
  - Diagram path: `plans/module3/video_1/diagrams/text_to_vector_encoder.mmd`
  - Description: The encoding mechanic. A sentence (for example "the patient had a heart attack")
    flows LEFT to RIGHT into an embedding model box labeled "encoder (sentence-transformers
    all-MiniLM-L6-v2)" and comes out as a fixed-length vector drawn as a short row of numbered boxes
    with a label "384 numbers (one vector)". A small caption notes "the individual numbers are not
    meant to be read; together they place the text at one point in meaning space" and a second
    caption notes "the SAME encoder is used on the question and on every passage, so they live in the
    same space". A faded second sentence ("a myocardial infarction occurred") enters the same encoder
    and produces a NEARBY vector, with a dotted bracket joining the two output vectors labeled "close
    = similar meaning, even with no shared words". This is the first teaching device of the video.
  - Diagram slug: `meaning_space_clusters.mmd`
  - Diagram path: `plans/module3/video_1/diagrams/meaning_space_clusters.mmd`
  - Description: The meaning space. A 2D scatter plot (x and y axes only, labeled "a flattened 2D
    view of the real 384-dim space") with three labeled clusters of points. Cluster A (heart): "heart
    attack", "myocardial infarction", "cardiac arrest symptoms" sit close together. Cluster B (blood
    pressure): "high blood pressure", "hypertension" sit close together, in a different region.
    A lone far-away point pair shows a KEYWORD trap: "cold" (the illness) and "cold" (low
    temperature) share the exact word but land in DIFFERENT regions, with a note "same word, different
    meaning, far apart". A dotted ring around the question point ("chest pain after exertion") shows
    its nearest neighbors are the heart cluster, with a caption "search by meaning = find the nearest
    points". A small footnote reads "real embeddings have 384 dimensions; this 2D picture is a
    projection (t-SNE / PCA), shown only so we can see the clustering". This is the second teaching
    device of the video.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an
omission. This matches DoD Video 1 (V1.0): "No app delta. before/app == after/app == the finished
Module 2 app. No code, no test."

What `before/app/` already contains (== finished Module 2 `after/app/`, byte-for-byte):
- `medassist/agent/graph.py` `build_agent()` / `run_agent()` and `DEFAULT_TOOLS` (the LangGraph react
  agent the model drives).
- `medassist/tools/file_search.py` `file_search(query, k=5)` and `build_index(...)` (the file tool
  the agent calls; the course narrative treats it as keyword matching that misses meaning, and
  Module 3 will replace it with semantic retrieval).
- `medassist/tools/web_search.py` `web_search(query)` and `medassist/tools/schemas.py` `tool_spec()`.
- `medassist/guardrails/policy.py` `check_input()` / `check_output()`.
- `medassist/memory/mem0_store.py` plus the messages-list memory; `medassist/observability/trace.py`
  `trace()`; `medassist/llm/client.py` `chat()` (routed through LiteLLM).
- `medassist/app.py` `respond(message, history)` and the Gradio `demo` (the running UI).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 2 app. The Module 3 code
  artifact chain begins in Video 2 with `medassist/rag/embeddings.py` `embed()` and `cosine_sim()`.

- **app_artifact_in** = [`build_agent`, `run_agent`, `DEFAULT_TOOLS`, `file_search`, `web_search`,
  `tool_spec`, `check_input`, `check_output`, `chat`, `trace`, `app.py` `respond`] (the finished
  Module 2 app, copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only).

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_3/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("searching by words misses meaning; turn text into vectors so
we can search by meaning"), taught with the two diagrams above. The deck is short (~12 slides)
because it is a concept opener: it frames the felt problem, delivers the two diagrams, seeds the
similarity idea, and maps the module. Full slide content, slide by slide, is below (this is the
descriptive content `/build-video` turns into the HTML deck; do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "Representing Text as Vectors"
- Body: "We finished Module 2 with a real agent. It reasons in a loop and decides for itself when to
  reach for a tool, including the file search that looks things up in our medical textbooks. In this
  module we fix what that file search is bad at. Before we write a line of retrieval code, let us see
  exactly where it falls short, because the fix, turning text into vectors, is the whole foundation
  of everything that follows."
- Visual: the MedAssist Gradio window from Module 2 with the agent answering, the file-search tool
  highlighted. No diagram.

### Slide 2 - Where we are on the journey
- Title: "From matching words to matching meaning"
- Body (two short lines):
  - "Module 2: the agent calls a file search that matches the WORDS in your question against the
    WORDS in the corpus."
  - "Module 3: we make it search by MEANING, so it finds the right passage even when the words are
    completely different."
- Visual: a two-box before/after strip (words box -> meaning box). No new diagram (callback only).

### Slide 3 - The problem, felt: the words do not line up
- Title: "Keyword search matches words, not meaning"
- Body: "Picture a patient asking MedAssist, in plain language, what to do about a heart attack. The
  textbook chapter that has the answer is titled myocardial infarction. A keyword search looks for
  the words heart and attack, finds none of them in that chapter, and walks right past the one
  passage we needed. The information was THERE. The words just did not match."
- Visual: a side-by-side card, LEFT the question "what to do about a heart attack", RIGHT the textbook
  passage "management of myocardial infarction", with a big red "no shared words -> missed" between
  them. No diagram yet (the diagrams are Slides 7 and 8).
- On-camera note: keep this concrete and felt. The learner should recognize the gap from the Module 2
  demo, where the file search the agent called is plain word matching.

### Slide 4 - The problem, felt: it happens everywhere in medicine
- Title: "Medicine is full of the same idea said two ways"
- Body: "This is not a one-off. Patients say high blood pressure; the books say hypertension. People
  say kidney stones; the chapter says nephrolithiasis. Someone types chest pain after climbing
  stairs; the relevant section never uses those exact words. Every one of these is a question a
  keyword search quietly fails, not because the answer is missing, but because it is phrased
  differently."
- Visual: a short two-column list of plain-language / clinical pairs (heart attack / myocardial
  infarction, high blood pressure / hypertension, kidney stones / nephrolithiasis), each joined by an
  equals sign and a "keyword search misses this" tag. No diagram.

### Slide 5 - Naming the problem
- Title: "This is the vocabulary mismatch problem"
- Body: "It has a name: the vocabulary mismatch problem. Keyword search scores a passage by how many
  of your exact words appear in it. If the writer used different words for the same idea, the score is
  zero and the passage is invisible, no matter how relevant it is. To search well we need to compare
  MEANING, not spelling."
- Visual: a single clean definition card "vocabulary mismatch: same meaning, different words ->
  keyword search scores it zero". No diagram.
- On-camera note: this is the hinge of the video; say the phrase clearly, it returns on every later
  slide.

### Slide 6 - The idea: turn text into vectors
- Title: "The fix: turn text into vectors"
- Body: "Here is the move that solves it. We run each piece of text through an embedding model, a
  neural network trained on more than a billion sentence pairs, and it gives back a vector, a fixed
  list of numbers, that stands for the MEANING of the text. Text that means the same thing comes out
  as nearby vectors, even with no shared words. That list of numbers is called an embedding."
- Body (second line): "You do not read the individual numbers. Think of the vector as coordinates
  that place the text at one point in a big meaning space."
- Visual: a sentence turning into a short row of numbers labeled "embedding (a vector)". The full
  picture is the next slide. No new diagram yet.

### Slide 7 - The first diagram: text into an encoder, out as a vector
- Title: "Text in, a vector out"
- Body: "Here is the encoding in one picture. The sentence goes into the embedding model, the encoder,
  and comes out as a vector of 384 numbers. The crucial detail: we run the SAME encoder over the
  question AND over every passage in the corpus, so they all live in the same space and can be
  compared. A second sentence that means the same thing comes out as a nearby vector, which is exactly
  what we wanted."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: text_to_vector_encoder -->`
  - [View diagram](video_1/diagrams/text_to_vector_encoder.mmd)
  - This is the first primary teaching device. Sentence -> encoder (sentence-transformers
    all-MiniLM-L6-v2) -> a 384-number vector; a second same-meaning sentence produces a nearby vector;
    captions note the numbers are not read individually and that the same encoder runs on both sides.
    Full description in the Diagram index above.
- On-camera note: stress "same encoder on both sides", it is why query and passage are comparable.

### Slide 8 - The second diagram: the meaning space
- Title: "A space where meaning is distance"
- Body: "Now picture every passage as a point placed by its vector. Sentences that mean the same thing
  cluster together: heart attack, myocardial infarction, and cardiac arrest symptoms all land in the
  same neighborhood. High blood pressure and hypertension cluster in another. And the word trap goes
  away: a cold the illness and cold the temperature share the exact word but land far apart, because
  their MEANINGS differ. To answer a question we drop it into the same space and look at what is
  nearby."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: meaning_space_clusters -->`
  - [View diagram](video_1/diagrams/meaning_space_clusters.mmd)
  - This is the second primary teaching device. A 2D meaning space with same-meaning clusters, a
    same-word-different-meaning pair sitting far apart, and the question landing next to its relevant
    cluster, with a footnote that the 2D view is a projection of the real 384-dim space. Full
    description in the Diagram index above.
- On-camera note: point at the projection footnote so nobody thinks meaning is only 2D.

### Slide 9 - Similarity is closeness
- Title: "Close vectors mean similar text"
- Body: "If meaning is position, then similarity is closeness. The usual way to measure it is cosine
  similarity, the angle between two vectors: point the same direction and the score is near one, point
  in unrelated directions and it drops toward zero. We will not derive the math today, just hold the
  picture: similar meaning, small angle, score near one. In the next video we actually compute it."
- Visual: two arrows from the origin at a small angle labeled "score near 1 (similar)" beside two at a
  wide angle labeled "score near 0 (unrelated)". No new diagram (a small inset sketch, not a .mmd).
- On-camera note: keep this light, it is the seed for Video 2 cosine_sim, not a lecture on linear
  algebra.

### Slide 10 - This is the foundation of RAG
- Title: "Why this is the whole foundation"
- Body: "This one idea, text as vectors plus closeness as similarity, is the foundation of retrieval
  augmented generation. The recipe for the rest of the module: embed every passage once, embed the
  question, find the nearest passages, and hand them to the model so it answers from real sources
  instead of guessing. The embedding model that does the SEARCH is separate from the chat model that
  writes the ANSWER, and that separation is the point."
- Visual: a compact strip, embed corpus -> embed question -> find nearest -> answer from passages,
  with a small note "search model and answer model are different". No new diagram (a labeled strip).

### Slide 11 - Honest note: keyword search is not useless
- Title: "When words DO matter"
- Body: "One honest caveat so you do not over-correct. Keyword matching still wins when the exact
  characters matter: a drug name, an ICD code, an exact dosage string. Meaning search can blur those.
  Real systems often run both and combine them, which is called hybrid search. We focus on meaning
  here because that is the gap MedAssist has today, but keep keyword search in your back pocket."
- Visual: a small two-row table, "exact code / name / dosage -> keyword wins" and "phrased
  differently -> meaning wins", with a "hybrid = both" tag. No new diagram.
- On-camera note: this keeps the teaching honest and pre-empts the sharp learner's objection.

### Slide 12 - Where we go next
- Title: "Next: compute embeddings and measure similarity"
- Body: "Enough concept. In the next video we make this real and runnable: we load the
  sentence-transformers model, turn medical sentences into 384-number vectors, and compute cosine
  similarity, watching related phrases score high even when they share no words. That is the first
  brick of MedAssist's new retrieval brain."
- Visual: the meaning-space diagram with a "you are here" marker and an arrow to "Video 2: embeddings
  and similarity". No new diagram (callback to the Slide 8 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_3/video_1/before/slides/` (the ~12-slide concept deck above;
  before side only, no after/slides)
- **Diagram 1**: `plans/module3/video_1/diagrams/text_to_vector_encoder.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module3/video_1/diagrams/meaning_space_clusters.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 2.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 5: the problem felt (words miss meaning) and naming it | 5 min | Slides (presented) |
| Slides 6 to 8: text as vectors, the two diagrams | 7 min | Slides + 2 diagrams |
| Slides 9 to 10: similarity as closeness, the RAG foundation | 4 min | Slides (presented) |
| Slides 11 to 12: honest keyword note, bridge to Video 2 | 3 min | Slides (presented) |
| **Total** | **~22 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The two teaching devices are the
text-to-vector encoder diagram (Slide 7) and the meaning-space cluster diagram (Slide 8), both
indexed in the Context section. The 4-beat arc, the bare `# None` rule, and Beat 4 app-continuity all
apply only when `notebooks` is a declared sub-folder, which it is not here. The next Module 3 video
that ships code is Video 2 (embeddings-similarity); the first concept notebook arrives with that
build (`embed`, `cosine_sim` in `medassist/rag/embeddings.py`).

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: explain why keyword search misses meaning and
      introduce embeddings (text as vectors) as the foundation of RAG (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished
      Module 2 symbols (no delta), with the reason (concept slide; Module 3 code starts in Video 2);
      matches DoD V1.0.
- [ ] before/app == prior after/app continuity recorded: Module 3 app dir is a byte-for-byte copy of
      the finished Module 2 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (12 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      text_to_vector_encoder.mmd and meaning_space_clusters.mmd, both under
      plans/module3/video_1/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 7 and 8) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 shows text -> encoder (all-MiniLM-L6-v2) -> 384-number vector, same encoder both
      sides; Diagram 2 shows same-meaning clusters, a same-word-different-meaning pair far apart, the
      question landing by its cluster, and a projection footnote.
- [ ] Problem-first framing present: the keyword file search misses the textbook passage that says
      the same thing in clinical terms (heart attack vs myocardial infarction); the gap is felt
      before embeddings are introduced.
- [ ] The vocabulary mismatch problem is named explicitly (Slide 5) and embeddings introduced as the
      fix (Slides 6 to 8).
- [ ] Similarity-as-closeness (cosine, light touch, no derivation) seeds Video 2 cosine_sim
      (Slide 9), and the RAG recipe (embed corpus, embed question, find nearest, answer) is stated
      (Slide 10).
- [ ] Honest keyword caveat present: exact codes / names / dosages still favor keyword; hybrid in
      production (Slide 11).
- [ ] Module 2 symbols named by exact name where referenced (the file_search tool the agent calls;
      build_agent / DEFAULT_TOOLS named in App Delta as carried in).
- [ ] Medical scope framed as informational, not diagnostic; plain-language vs clinical synonym pairs
      used as the motivating examples.
- [ ] Stack named matches the manifest (sentence-transformers all-MiniLM-L6-v2 384-dim, cosine, FAISS,
      Pinecone + Haystack, DeepEval; OpenAI gpt-4o-mini via LiteLLM inherited); no SageMaker /
      get_execution_role on the main track; Bedrock only named for the epilogue road, not used.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~22 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (compute embeddings and cosine similarity with sentence-transformers).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://dataquestio.medium.com/why-keyword-search-fails-and-how-embeddings-actually-understand-meaning-98a733425c01
   - keyword search matches token overlap, so "neural network training" never connects to
   "optimizing deep learning models" though they are the same topic; embeddings place semantically
   similar text close together in vector space and solve this. This is the Slide 3 to 5 felt-pain and
   the Slide 6 fix.
2. https://redis.io/blog/semantic-search-vs-keyword-search/ - keyword/BM25 search matches words not
   meaning and suffers the vocabulary mismatch problem ("car repair" vs "automobile maintenance"
   barely overlap but mean the same); semantic search compares meaning via embeddings. Names the
   "vocabulary mismatch problem" used on Slide 5.
3. https://www.pinecone.io/learn/vector-similarity/ - cosine similarity measures the angle between
   vectors independent of magnitude: near 1 means the vectors point the same direction (similar),
   toward 0 means unrelated. This is the Slide 9 similarity-as-closeness framing and the seed for
   Video 2 cosine_sim and Video 3 FAISS IndexFlatIP cosine.
4. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 - all-MiniLM-L6-v2 maps sentences to
   a 384-dimensional dense vector space, is a BERT-style encoder with mean pooling, was trained
   contrastively on over 1 billion sentence pairs, includes a normalize step for cosine, and remains
   the de-facto default embedding model for RAG tutorials in 2026. Grounds the 384-dim / "same
   encoder both sides" claims on Slides 6 to 8.
5. https://www.dataquest.io/blog/understanding-generating-and-visualizing-embeddings/ - because
   embeddings are high-dimensional (384) and humans cannot visualize them, t-SNE / PCA / UMAP reduce
   them to 2D for plotting, where semantically related text is positioned closer together. Justifies
   the Slide 8 meaning-space cluster diagram and its "this 2D view is a projection" footnote.
6. https://pmc.ncbi.nlm.nih.gov/articles/PMC8861757/ - clinical semantic search must overcome
   vocabulary differences where the same concept is referred to with different synonyms (layperson vs
   clinical terminology). Grounds the medical framing on Slides 3 to 4 (heart attack vs myocardial
   infarction, high blood pressure vs hypertension, kidney stones vs nephrolithiasis).
7. https://redis.io/blog/full-text-search-for-rag-the-precision-layer/ - keyword/BM25 still wins for
   exact matches such as product codes, technical abbreviations, and proper nouns, and pure vector
   search fails on exact identifiers; production systems often use hybrid (BM25 + vector). Grounds the
   honest caveat on Slide 11 (exact codes / names / dosages favor keyword; hybrid in production).
