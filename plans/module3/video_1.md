# Module 3 Video 1: Representing Text as Vectors - Build Plan

> Title (recording): "Representing Text as Vectors"
> Slug: text-as-vectors
> sub_folders: [slides]   (slides only; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Module 2, MedAssist is a LangGraph react agent that runs in the same Gradio window from
Module 1. As code it is: `agent/graph.py` `build_agent(tools, prompt)` and `run_agent(user_message)`
(the react agent built with `create_react_agent`), a `DEFAULT_TOOLS` list holding `web_search`,
`file_search`, and the small utilities (`utilities.calculator`, `utilities.now`, `utilities.bmi`),
`tools/file_search.py` `file_search(query, k, index)` plus `build_index(corpus_dir)` (the local
search over the MedQA corpus), `tools/schemas.py` `tool_spec(fn)`, `guardrails/policy.py`
`check_input` / `check_output` (refuse-to-diagnose), `memory/conversation.py` `SYSTEM_PROMPT` /
`new_conversation` / `add_user` / `add_assistant` plus mem0 in `memory/mem0_store.py`,
`observability/trace.py`, `config.py` `get_settings`, and `app.py` `respond(message, history)`
driving the Gradio chat.

This video is the opening concept slide of Module 3. It writes no code. Its single job is to install
one mental model: searching by WORDS misses meaning, and the fix is to turn text into VECTORS, called
embeddings, where two passages that mean the same thing land close together even when they share no
words. That one shift, from comparing the letters in a query to comparing the position of meanings in
a vector space, is the foundation the whole module (and all of RAG) is built on.

The key insight the learner leaves with: a piece of text can be turned into a list of numbers (a
vector) that captures its MEANING, so "closeness in that space" becomes "closeness in meaning". Once
text is a vector, similarity is just geometry: the angle between two vectors. Everything Module 3
builds (sentence-transformers embeddings in Video 2, the FAISS index in Video 3, the retrieve tool in
Video 4, remote Pinecone in Video 5, then evaluation and tuning with DeepEval) is a refinement of
this one idea. The learner should FEEL the gap first: the current MedAssist library lookup keys off
the words it sees, so a patient asking about "a heart attack" can miss a passage that only ever says
"myocardial infarction", because the words do not overlap even though the meaning is identical.

**Coordination with Module 2 (continuity)**: This is the first video of Module 3. Module 3's app dir
began as a byte-for-byte copy of the finished Module 2 app, so `before/app` of this video equals the
finished Module 2 `after/app`. This video adds no code, so `after/app` equals `before/app` equals the
finished Module 2 app. The continuity gate is satisfied: `app_artifact_in` equals the finished Module
2 symbols and `app_artifact_out` is identical (no delta).

**Coordination with Video 2 (embeddings-similarity)**: This video hands forward only the mental model
and the vocabulary (vector, embedding, embedding space, cosine similarity), not code. Video 2 writes
the first real Module 3 code, `medassist/rag/embeddings.py` with `embed(texts)` and `cosine_sim(a, b)`
built on sentence-transformers `all-MiniLM-L6-v2` (384-dim), turning the picture drawn here into
something the learner can run and measure. Nothing here is a dependency Video 2 imports; the
embedding-space diagram authored here is the reference image the instructor calls back to when
building `embed`.

**Key decisions:**
- **Environment**: local laptop + Google Colab is the course default, but THIS video runs nothing. It
  is a presented slide deck. No Colab, no installs, no keys, no live coding.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (from Module 2 on) so
  the provider is swappable. It is NOT called in this video; embeddings are a separate, smaller model
  (sentence-transformers), named on the bridge slide only, not used here.
- **Library choices**: none installed or imported this video. The closing roadmap NAMES the Module 3
  stack so the learner hears the vocabulary once: sentence-transformers (Video 2), FAISS (Video 3),
  the retrieve tool (Video 4), Pinecone + Haystack (Video 5), local file upload (Video 6), the
  local-vs-remote comparison (Video 7), and DeepEval (Videos 8 to 9).
- **Dataset / source choices**: none loaded. The medical corpus (MedQA via the HF mirror
  `MedRAG/textbooks`, referenced from repo-root `assets/medical_textbooks/`) is the library
  `file_search` already reads; named only when explaining what semantic retrieval will search.
- **App artifact**: carried IN = the finished Module 2 symbols [`agent/graph.py` `build_agent`,
  `run_agent`, `DEFAULT_TOOLS`; `tools/file_search.py` `file_search`, `build_index`;
  `tools/schemas.py` `tool_spec`; `guardrails/policy.py` `check_input`, `check_output`;
  `memory/conversation.py` `SYSTEM_PROMPT`, `new_conversation`, `add_user`, `add_assistant`;
  `config.py` `get_settings`; `app.py` `respond`]; produced OUT = IDENTICAL (no app delta; this is
  a concept slide).
- **Diagram index** (one concept, three supporting diagrams; the embedding-space scatter is the
  primary teaching device):
  - Diagram slug: `words_vs_meaning.mmd`
  - Diagram path: `plans/module3/video_1/diagrams/words_vs_meaning.mmd`
  - Description: A side-by-side Mermaid diagram contrasting word matching with meaning matching.
    LEFT (matching words): a query "heart attack" and a corpus passage that only says "myocardial
    infarction"; an overlap check on the literal tokens finds NO shared words, so the passage is
    MISSED (a red "no match" box), even though the two phrases mean the same thing. RIGHT (matching
    meaning): the same query and passage each pass through an encoder into a vector; the two vectors
    land CLOSE together in the space, so a closeness check returns a MATCH (a green "match" box). A
    caption under the figure reads "same meaning, different words: word search misses it, meaning
    search finds it". This is the felt-problem diagram for the video.
  - Diagram slug: `text_to_vector.mmd`
  - Diagram path: `plans/module3/video_1/diagrams/text_to_vector.mmd`
  - Description: A Mermaid flow of one sentence becoming a vector. A text box ("the patient had a
    myocardial infarction") flows into an ENCODER box (labeled "embedding model, e.g.
    all-MiniLM-L6-v2"), which emits a fixed-length list of numbers (a vector drawn as a row of ~6
    cells like [0.12, -0.47, 0.08, ...]) annotated "384 numbers, one point in space". A short note
    explains the output length is FIXED no matter how long the input is, so every passage becomes a
    point in the SAME space and can be compared. This is the "how text becomes numbers" teaching
    diagram (Slide 7).
  - Diagram slug: `embedding_space_neighbors.mmd`
  - Diagram path: `plans/module3/video_1/diagrams/embedding_space_neighbors.mmd`
  - Description: A 2D scatter (Mermaid) of an embedding space showing meaning as geometry. Points for
    related medical phrases cluster together: "heart attack", "myocardial infarction", and "cardiac
    arrest" sit in one tight cluster; "broken arm", "fracture", and "bone break" sit in a second
    cluster far away; an unrelated phrase "tax return" sits off on its own. A query point "chest pain
    and MI" is placed near the heart cluster, with a short arrow to its nearest neighbor and a label
    "closest in space = closest in meaning". A small inset shows the cosine angle between the query
    vector and a neighbor (a small angle for related, a wide angle for unrelated) with the note
    "similarity = the angle between the arrows, not the words they contain". This is the PRIMARY
    teaching device of the video (Slide 8): it is the picture the rest of Module 3 keeps coming back
    to.

## App Delta

This video has NO `app` sub-folder change. It is the slides-only concept opener for the module. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an
omission. (Confirmed against the Module 3 DoD: V1.0 reads "No app delta. before/app == after/app ==
the finished Module 2 app. No code, no test.")

What `before/app/` already contains (== finished Module 2 `after/app/`, byte-for-byte):
- `medassist/agent/graph.py` `build_agent(tools, prompt)`, `run_agent(user_message)`, and the
  `DEFAULT_TOOLS` list (`web_search`, `file_search`, `utilities.calculator`, `utilities.now`,
  `utilities.bmi`) (the LangGraph react agent that drives every turn).
- `medassist/tools/file_search.py` `file_search(query, k, index)` and `build_index(corpus_dir)` (the
  local library lookup over the MedQA corpus that Module 3 will replace with semantic `retrieve`).
- `medassist/tools/web_search.py` `web_search(query)` and `tools/schemas.py` `tool_spec(fn)`.
- `medassist/guardrails/policy.py` `check_input(text)` / `check_output(text)` (refuse-to-diagnose).
- `medassist/memory/conversation.py` `SYSTEM_PROMPT`, `new_conversation`, `add_user`, `add_assistant`,
  plus `memory/mem0_store.py` (persistent memory) and `observability/trace.py`.
- `medassist/config.py` `get_settings()` and `medassist/app.py` `respond(message, history)` and the
  Gradio `demo` (the running UI).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Module 2 app. The Module 3 code
  artifact chain begins in Video 2 with `medassist/rag/embeddings.py` (`embed`, `cosine_sim`).

- **app_artifact_in** = [`build_agent`, `run_agent`, `DEFAULT_TOOLS`, `file_search`, `build_index`,
  `web_search`, `tool_spec`, `check_input`, `check_output`, `SYSTEM_PROMPT`, `new_conversation`,
  `add_user`, `add_assistant`, `get_settings`, `app.py` `respond`] (the finished Module 2 app,
  copied in).
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; concept slide only).

(This is the demo/slide-only case named in CLAUDE.md: a slides-only concept video has only
`before/slides/`. sub_folders = [slides]. No notebook, so the 4-beat arc, the bare `# None` rule, and
Beat 4 app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_3/video_1/before/slides/`), presented on camera, not filled in.
There is no after/slides. One concept ("matching words misses meaning; turn text into vectors so
closeness in space means closeness in meaning"), taught with three supporting diagrams (the
words-vs-meaning contrast, the text-to-vector flow, and the embedding-space scatter, which is the
primary teaching device). The deck is short (~12 slides) because it is a concept opener: it frames
the felt problem, delivers the core picture, and maps the module. Full slide content, slide by slide,
is below (this is the descriptive content `/build-video` and `/build-slides` turn into the HTML deck;
do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "Representing Text as Vectors"
- Body: "MedAssist can already look things up in its medical library. But it looks them up by the
  WORDS in your question, and that quietly misses answers that are phrased differently. In this module
  we fix that by giving the assistant a way to search by MEANING. Before any code, let us be precise
  about the one idea the whole module rests on: turning text into numbers that capture what it means."
- Visual: the MedAssist Gradio window from Module 2 answering a library question. No diagram.

### Slide 2 - Where we are on the journey
- Title: "From an agent to an agent that truly retrieves"
- Body (two short lines):
  - "Modules 1 and 2: a chatbot, then an agent that decides to call tools, including a file_search
    over our medical library."
  - "Module 3: we replace that lookup with REAL retrieval, so the assistant finds the right passage
    by meaning and grounds its answer in it."
- Visual: a two-box before/after strip (agent with keyword file_search box -> agent with semantic
  retrieve box). No new diagram (callback only).

### Slide 3 - The problem, felt: same meaning, different words
- Title: "A patient and a textbook do not use the same words"
- Body: "A patient asks MedAssist about 'a heart attack'. The most relevant passage in the corpus
  never uses that phrase: it talks about a 'myocardial infarction'. To a search that matches words,
  those two share nothing, so the best passage is skipped. The information is right there in the
  library; the assistant just cannot find it, because it is looking for letters, not meaning."
- Visual: the query phrase next to the passage phrase, the literal shared-word count shown as ZERO,
  and a red "missed" stamp on the passage. No diagram yet (the contrast diagram is Slide 6).
- On-camera note: keep this concrete and felt. Synonyms, abbreviations (MI), and paraphrases are
  everywhere in medicine; word matching breaks on all of them.

### Slide 4 - The problem, felt: it is not just synonyms
- Title: "Paraphrase, abbreviation, and word order all break word matching"
- Body: "It is broader than one synonym pair. 'High blood pressure' and 'hypertension'. 'Kidney
  stones' and 'renal calculi'. 'Cannot catch my breath' and 'shortness of breath'. A reorder like
  'pain in the chest' versus 'chest pain'. Every one of these means the same thing and a word match
  can miss it. We do not want to hand-write a giant synonym table; we want the assistant to understand
  that two phrasings mean the same thing."
- Visual: a short two-column list of meaning-equal phrase pairs that share few or no words. No diagram.

### Slide 5 - The idea, stated plainly
- Title: "Turn text into a vector that captures its meaning"
- Body (the core line): "Here is the whole idea. We pass a piece of text through a small model that
  turns it into a list of numbers, called an embedding, or a vector. The model is trained so that text
  with similar MEANING produces similar numbers, no matter the exact words. Now every passage and
  every question is a point in the same space, and 'do these mean the same thing?' becomes 'are these
  two points close together?'."
- Body (second line): "That is the shift: from matching the words on the page to matching the meaning
  behind them. Embeddings are how we measure meaning with arithmetic."
- Visual: the three words text, embedding, vector arranged in a small left-to-right arrow. No full
  diagram yet.
- On-camera note: this is the sentence the whole module hangs on; say it slowly.

### Slide 6 - The contrast: word match versus meaning match
- Title: "Matching words versus matching meaning"
- Body: "Here is the difference in one picture. On the left, word matching: 'heart attack' and
  'myocardial infarction' share no words, so the passage is missed. On the right, meaning matching:
  both phrases become vectors, those vectors land close together, and the passage is found. Same
  library, same question; only the way we compare changed."
- Visual: a contrast diagram.
  - `<!-- DIAGRAM: words_vs_meaning -->`
  - [View diagram](video_1/diagrams/words_vs_meaning.mmd)
  - Left: literal token overlap finds no shared words -> red "no match". Right: both phrases encode to
    vectors that sit close -> green "match". Full description in the Diagram index above.

### Slide 7 - How a piece of text becomes numbers
- Title: "Text in, a fixed-length vector out"
- Body: "How does text turn into numbers? We feed it to an embedding model, a small neural network
  trained on huge amounts of text. Whatever you put in, a word, a sentence, a paragraph, it comes out
  as a fixed-length list of numbers. In Module 3 that length is 384. The length never changes with the
  input, so every passage becomes one point in the SAME 384-dimensional space, which is exactly what
  lets us compare them."
- Visual: the text-to-vector flow.
  - `<!-- DIAGRAM: text_to_vector -->`
  - [View diagram](video_1/diagrams/text_to_vector.mmd)
  - A sentence flows into an encoder ("embedding model, e.g. all-MiniLM-L6-v2") and out as a row of
    numbers labeled "384 numbers, one point in space". Full description in the Diagram index above.
- On-camera note: do not open the model up; the point is the contract (text in, fixed vector out), not
  the internals. Video 2 actually runs it.

### Slide 8 - The key picture: meaning is geometry
- Title: "Close in space means close in meaning"
- Body: "This is the picture to keep in your head for the whole module. Plot every passage as a point
  by its vector. Phrases that mean the same thing cluster together: 'heart attack', 'myocardial
  infarction', and 'cardiac arrest' sit in one neighborhood; 'broken arm', 'fracture', and 'bone
  break' sit in another, far away; something unrelated like 'tax return' sits off by itself. To answer
  a question, we drop the QUESTION into the same space and look at its nearest neighbors. Closest in
  space is closest in meaning."
- Visual: THE diagram of this video.
  - `<!-- DIAGRAM: embedding_space_neighbors -->`
  - [View diagram](video_1/diagrams/embedding_space_neighbors.mmd)
  - A 2D scatter with two tight clusters and one outlier, a query point near the heart cluster, an
    arrow to its nearest neighbor, and an inset showing the cosine angle (small = related, wide =
    unrelated). This is the primary teaching device of the video. Full description in the Diagram
    index above.
- On-camera note: this scatter is the mental model Videos 2 to 9 all build on; spend time here.

### Slide 9 - The famous example: meaning has structure
- Title: "Meaning even has direction: king - man + woman = queen"
- Body: "One striking result makes the point. In a good embedding space, the directions between points
  carry meaning too. The classic example from word vectors: take the vector for 'king', subtract
  'man', add 'woman', and you land right next to 'queen'. The space has learned a 'royalty' direction
  and a 'gender' direction. We will not do arithmetic like this in MedAssist, but it shows that these
  vectors are not random numbers; they encode real structure about meaning, which is why nearest
  neighbors find genuinely related passages."
- Visual: a small four-point sketch (king, man, woman, queen) with the subtract/add arrows landing on
  queen. A callback to the Slide 8 scatter. No new diagram (a labeled sketch).
- On-camera note: flag this as the famous word2vec/GloVe result; it is intuition, not something we run.

### Slide 10 - How we will measure closeness: cosine similarity
- Title: "We measure closeness by the angle between vectors"
- Body: "One practical detail before the build: how do we score 'close'? We use cosine similarity, the
  cosine of the ANGLE between two vectors. A small angle means the vectors point the same way, so the
  meanings are similar, and the score is near 1. A wide angle means unrelated, near 0. We care about
  direction, not length, which is why angle, not raw distance, is the natural measure. Video 2 makes
  this concrete with real numbers."
- Visual: two arrows from the origin with a small angle (high score) and a second pair with a wide
  angle (low score). A callback to the Slide 8 inset. No new diagram.

### Slide 11 - The road for this module
- Title: "What we will build on top of this one idea"
- Body (a compact ordered list, each item is the step built on embeddings):
  - "Produce real embeddings and score similarity with sentence-transformers (Video 2)."
  - "Store the whole corpus in a FAISS index and search it for nearest passages (Video 3)."
  - "Wire that search into the agent as a retrieve tool, so answers are grounded and cited (Video 4)."
  - "Go remote for the public corpus with Pinecone and Haystack (Video 5)."
  - "Let users attach their own files, indexed locally and kept private (Video 6)."
  - "Compare local versus remote retrieval and form a rule of thumb (Video 7)."
  - "Measure and then tune the whole RAG with DeepEval (Videos 8 to 9)."
- Visual: the module roadmap as a left-to-right strip, "you are here" on the first node. No new
  diagram (a labeled strip).

### Slide 12 - Where we go next
- Title: "Next: turn text into real embeddings and measure similarity"
- Body: "Enough concept. In the next video we stop drawing the picture and start running it: we load a
  small embedding model, turn medical sentences into 384-number vectors with sentence-transformers,
  and compute the cosine similarity between them, watching related phrases score high even when they
  share no words. That is the first piece of code in MedAssist's new retrieval brain."
- Visual: the embedding-space scatter with a "you are here" marker and an arrow to "Video 2:
  embeddings and similarity". No new diagram (callback to Slide 8).

## Deliverables

- **Before slides (HTML deck)**: `module_3/video_1/before/slides/` (the ~12-slide concept deck above;
  before side only, no after/slides)
- **Diagrams** (built by `/build-diagrams` from the Diagram index, rendered to PNG for the deck):
  - `plans/module3/video_1/diagrams/words_vs_meaning.mmd`
  - `plans/module3/video_1/diagrams/text_to_vector.mmd`
  - `plans/module3/video_1/diagrams/embedding_space_neighbors.mmd`

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-only concept video; the app is unchanged from finished Module 2.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are on the journey | 3 min | Slides (presented) |
| Slides 3 to 4: the problem felt (synonyms, paraphrase, abbreviation) | 4 min | Slides (presented) |
| Slides 5 to 6: the idea stated, the word-vs-meaning contrast diagram | 4 min | Slide + diagram |
| Slides 7 to 8: text-to-vector flow, the embedding-space picture | 6 min | Slide + diagram |
| Slides 9 to 10: king-queen structure, cosine similarity | 3 min | Slides (presented) |
| Slides 11 to 12: module roadmap, bridge to Video 2 | 2 min | Slides (presented) |
| **Total** | **~22 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-only concept video: sub_folders = [slides]. There is no concept
notebook for Video 1 (no before/notebooks, no after/notebooks), so there are no cells, no `# None`
teaching cells, and no 4-beat concept arc in notebook form. The teaching is carried by the deck above
and its three diagrams (the words-vs-meaning contrast on Slide 6, the text-to-vector flow on Slide 7,
and the embedding-space scatter on Slide 8, which is the primary teaching device), all indexed in the
Context section. The 4-beat arc, the bare `# None` rule, and Beat 4 app-continuity all apply only when
`notebooks` is a declared sub-folder, which it is not here. The next Module 3 video that ships code is
Video 2 (embeddings-similarity); the first concept notebook arrives with that build.

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: explain that text can be turned into vectors
      (embeddings) so closeness in space means closeness in meaning, and set up all of Module 3
      (slides-only concept video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (slides-only concept video per CLAUDE.md).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out == the finished
      Module 2 symbols (no delta), with the reason (concept slide; Module 3 code starts in Video 2),
      matching DoD row V1.0 (NO APP DELTA).
- [ ] before/app == prior after/app continuity recorded: Module 3 app dir is a byte-for-byte copy of
      the finished Module 2 app; this video changes nothing, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (12 slides), not just an outline.
- [ ] Three diagrams indexed in Context, each with all three fields (slug, path, description):
      words_vs_meaning.mmd, text_to_vector.mmd, embedding_space_neighbors.mmd, all under
      plans/module3/video_1/diagrams/.
- [ ] Each `<!-- DIAGRAM: ... -->` placeholder (Slides 6, 7, 8) matches a diagram-index entry
      (3 placeholders, 3 indexed diagrams).
- [ ] Diagrams cover: word match misses a synonym while meaning match finds it; text becoming a
      fixed-length 384 vector; an embedding space where related medical phrases cluster and the query
      finds nearest neighbors by cosine angle.
- [ ] Problem-first framing present: word matching misses synonyms, paraphrases, and abbreviations
      (heart attack vs myocardial infarction, hypertension, MI); the gap is felt before the idea.
- [ ] The embeddings idea stated plainly and cited (text -> fixed vector that encodes meaning;
      similar meaning -> similar vectors; the king - man + woman = queen structure; cosine = angle).
- [ ] Roadmap slide names the Module 3 build order (sentence-transformers -> FAISS -> retrieve tool
      -> Pinecone/Haystack -> local upload -> local-vs-remote -> DeepEval eval and tune).
- [ ] Module 2 symbols named by exact name where referenced (file_search, build_index, build_agent,
      DEFAULT_TOOLS; the keyword lookup Module 3 replaces with semantic retrieve).
- [ ] Medical scope framed as informational: examples are medical (MI, hypertension, renal calculi);
      no diagnosis is given on slides; the corpus is the MedQA library referenced from assets/.
- [ ] Stack named matches the manifest (embeddings via sentence-transformers all-MiniLM-L6-v2 384-dim;
      OpenAI gpt-4o-mini via LiteLLM for generation, named not used; no SageMaker / get_execution_role
      / boto3 on the main track).
- [ ] No branding (no Datatrainers / Pluralsight / external training-company names).
- [ ] Recording timing reasonable for one video (~22 min, within 20 to 40 for a concept opener).
- [ ] Wrap-up bridges to Video 2 (embeddings and similarity with sentence-transformers; cosine on
      real vectors).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators
      in authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 - The all-MiniLM-L6-v2 model card
   states it "maps sentences and paragraphs to a 384 dimensional dense vector space and can be used
   for tasks like clustering or semantic search", and shows the call shape
   `SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').encode(sentences)`. This pins the
   384-dimension claim on Slides 7 and 8 and the Module 3 stack reference.
2. https://unstructured.io/blog/comparing-vector-and-keyword-search-for-ai-applications - Keyword
   search relies on exact or fuzzy token overlap and breaks when the same meaning is phrased
   differently, whereas vector search compares embeddings to capture meaning and context beyond word
   overlap. This is the felt-problem framing on Slides 3, 4, and 6 (heart attack vs myocardial
   infarction).
3. https://www.informatics.ed.ac.uk/news-events/articles/2019/king-man-woman-queen.html - The
   University of Edinburgh writeup describes the word-embedding analogy phenomenon where
   "man is to king as woman is to queen" can be solved by vector arithmetic in word2vec/GloVe spaces,
   confirming that embedding directions carry semantic structure. This is the Slide 9
   king - man + woman = queen intuition.
4. https://www.sciencedirect.com/science/article/pii/S1532046418302296 - "The quest for better
   clinical word vectors" defines cosine similarity as the cosine of the angle between two vectors and
   "an effective way to gauge the similarity between two vectors", in a clinical-term context. This
   grounds the cosine-similarity-as-angle explanation on Slide 10 and the medical framing.
5. https://milvus.io/ai-quick-reference/what-is-the-optimal-chunk-size-for-rag-applications - The
   optimal chunk size for RAG balances context retention, retrieval accuracy, and compute, and chunk
   size should fit the embedding model's capacity. This supports framing embeddings (this video) as
   the foundation that later Module 3 videos (chunking, FAISS, tuning with DeepEval) build on.
6. https://medium.com/@gabriel.cassimiro/why-keyword-search-fails-and-how-embeddings-actually-work -
   To find similar documents we measure the cosine similarity between their embedding vectors, and
   vectors pointing in similar directions correspond to similar meaning. This reinforces the
   meaning-as-geometry picture on Slide 8 and the cosine framing on Slide 10.
