# MedAssist Module 3 app - Definition of Done

Status: Built (reference app green; manual on-camera Gradio passes pending)
Owner: Axel Sirota
Last updated: 2026-06-24

This document is the single source of truth for the MODULE 3 SLICE of the MedAssist app, organized
BY VIDEO. Each video section states what it adds to the app as code and the checklist items (V-rows)
that make it done. Enforcement is CHECKLIST ONLY.

PRECONDITION: this DoD extends the Module 2 app and references its symbols by exact name
(`agent/graph.py` `build_agent()`, `tools/file_search.py` `file_search()`, `tools/schemas.py`
`tool_spec()`, `agent/graph.py` tool list, `guardrails/policy.py`, `app.py` `respond()`, `config`).
Module 3's app dir starts as a copy of the finished Module 2 app, then grows. Build order is
Module 2 then Module 3; the DoD can be written before the build. (The Module 1 and Module 2 apps are
not built yet; building happens in the builder phase of the workflow, later. This is the DoD only.)

## Testing model (read first)

PRIMARY CHECK IS MANUAL, VIA GRADIO. Every app-delta video is verified by using the bot in the
Gradio UI, and the UI gets PRETTIER and CLEARER as we go so the bot is easy to understand (show
retrieved sources/citations, an upload widget, a local-vs-remote view). Each app-delta video carries
a light unit test that the wiring holds (imports, tool registered, mocks), but the real "is it good"
judgment is manual in Gradio.

THE EXCEPTION IS DEEPEVAL. Videos 8 and 9 are RAG-quality tests: faithfulness, answer relevancy,
context precision/recall, and metric-guided tuning. Those are automated, measured tests, not manual
Gradio checks. They are the only "real test" videos in this module; everything else is verified by
using the bot in Gradio.

## The build model (read first)

ONE canonical app, `reference_app/`, built per module in its own dir. Module 3 inherits the Module 2
agent (LangGraph react agent via LiteLLM, mem0 memory, guardrails, observability) and replaces the
keyword `file_search` with real semantic retrieval (RAG). GRADIO IS LIVE THROUGHOUT: the same chat
window from Module 1 stays the front end; Module 3 grows the retrieval brain behind it. The course
before/after materials are SLICED from the built app later, not invented up front.

Paths are relative to `reference_app/module3/`. "test" items live under `tests/`. External services
(OpenAI/LiteLLM, serper, Pinecone, Bedrock) are mocked in the unit layer; no live calls in tests
(DeepEval runs against fixture cases, also no live provider calls in the unit layer).

## Stack (web-validated 2026-06-23, this slice)

- sentence-transformers `all-MiniLM-L6-v2` (384-dim) + FAISS `IndexFlatIP` with `faiss.normalize_L2`
  (cosine). Reused from Module 1's validated stack. Confirmed current shape:
  `from sentence_transformers import SentenceTransformer`;
  `model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`;
  `vecs = model.encode(texts)` -> float32 ndarray shape `(n, 384)`. For cosine, either pass
  `model.encode(texts, normalize_embeddings=True)` OR call `faiss.normalize_L2(vecs)` in place before
  `index.add(vecs)`; build with `index = faiss.IndexFlatIP(384)`. On unit-normalized vectors,
  `IndexFlatIP` inner product equals cosine, so `index.search(q, k)` returns cosine-ranked neighbors.
  (Validated 2026-06-23, sentence-transformers docs + FAISS semantic-search guides.)
- Pinecone + Haystack (remote RAG for the public corpus). Confirmed import paths and call shape:
  `from haystack_integrations.document_stores.pinecone import PineconeDocumentStore`;
  `from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever`;
  `from haystack.components.embedders import SentenceTransformersDocumentEmbedder,
  SentenceTransformersTextEmbedder`; `from haystack.components.writers import DocumentWriter`;
  `from haystack import Pipeline`. Store:
  `PineconeDocumentStore(index="...", metric="cosine", dimension=384,
  spec={"serverless": {"region": "us-east-1", "cloud": "aws"}})` (one namespace per index;
  `PINECONE_API_KEY` read from env). Indexing pipeline: splitter ->
  `SentenceTransformersDocumentEmbedder` -> `DocumentWriter(document_store)`, wired with
  `pipe.connect("embedder", "writer")`. Query pipeline: `SentenceTransformersTextEmbedder` ->
  `PineconeEmbeddingRetriever(document_store=document_store)` (accepts `top_k`, `filters`), wired
  `pipe.connect("text_embedder.embedding", "retriever.query_embedding")`. Use the SAME embedding model
  (384-dim) on both sides so it matches the store dimension. (Validated 2026-06-23,
  haystack.deepset.ai Pinecone integration page.)
- DeepEval (RAG eval). Confirmed imports (note `LLMTestCase` is from `deepeval.test_case`, `evaluate`
  from `deepeval`, NOT from `deepeval.metrics`): `from deepeval.metrics import FaithfulnessMetric,
  AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric, ContextualRelevancyMetric`;
  `from deepeval.test_case import LLMTestCase`; `from deepeval import evaluate`. Test case:
  `LLMTestCase(input=..., actual_output=..., retrieval_context=[...])` (`retrieval_context` is a list
  of strings; ContextualPrecision/Recall additionally need `expected_output`). Metrics take
  `threshold` (default 0.5) and `model` (judge). Run via `evaluate(test_cases=[tc], metrics=[m])`, or
  standalone `m.measure(tc); m.score; m.reason`; in pytest use `assert_test(tc, [m])`
  (`from deepeval import assert_test`). (Validated 2026-06-23, deepeval.com metrics + RAG-eval docs.)
- LangGraph / LiteLLM / mem0 / Gradio inherited from Module 2 (no version change here).
- pytest for the unit layer.

---

## 3. Definition of Done (Module 3) - BY VIDEO

Each video section: what it ADDS to the app, then its checklist V-rows. Build is SEQUENTIAL in video
order (embeddings exist before FAISS; FAISS before the retrieve tool; the retrieve tool before
remote; both retrievers before the comparison; the RAG exists before DeepEval scores it).

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end
for every video here. Each video grows the brain behind the same window and makes the UI prettier
and clearer; the window itself is never removed or rebuilt.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | Representing Text as Vectors | none (concept slide) | - |
| v2  | Embeddings and Similarity with Sentence Transformers | text -> embedding, cosine similarity by meaning | `rag/embeddings.py` -> `embed()`, `cosine_sim()` |
| v3  | Store and Search with FAISS | local FAISS index over the corpus, nearest-passage search | `rag/faiss_store.py` -> `build_index()`, `search()` |
| v4  | Integrate Retrieval into the Agent as a Retrieve Tool | replace keyword file_search with a semantic `retrieve` tool; grounded, cited answers | `rag/retrieve.py` -> `retrieve()`; `agent/graph.py` swaps the tool |
| v5  | Going Remote with Pinecone and Haystack | remote RAG for the public corpus (Pinecone + Haystack) | `rag/remote.py` -> Haystack index + `PineconeEmbeddingRetriever` |
| v6  | Attach Local Files from Gradio, Indexed Locally | Gradio upload -> local index; agent now has 2 retrieve tools (local-private, remote-public) | `rag/local_upload.py`; `app.py` upload widget |
| v7  | Compare Local RAG vs Remote RAG | head-to-head latency/cost/scale/privacy/quality + rule of thumb | `rag/compare.py` -> `compare_sources()` |
| v8  | Evaluate RAG with DeepEval | DeepEval metrics over a fixture question set (faithfulness, relevancy, context precision/recall) | `rag/eval.py` -> `run_eval()`; `tests/eval/` |
| v9  | Tune RAG Hyperparameters with DeepEval | tune chunk size / overlap / top_k / embedding model, scored by DeepEval | `rag/tune.py` -> `sweep()` |
| epilogue | Secure Retrieval with Bedrock Knowledge Bases | retrieve tool points at a Bedrock KB over S3 (HIPAA path) | `rag/bedrock_kb.py` (config-selected) |

### Video 1 - text-as-vectors  (NO APP DELTA)

Slides-only concept video (matching words vs matching meaning). No app code.

- [x] V1.0  No app delta. before/app == after/app == the finished Module 2 app. No code, no test.

### Video 2 - embeddings-similarity  (adds: embeddings + cosine similarity)

Adds `medassist/rag/__init__.py` and `medassist/rag/embeddings.py`: turn text into vectors with
sentence-transformers and score similarity by meaning.

- [x] V2.1  `medassist/rag/embeddings.py` exposes `embed(texts: list[str]) -> ndarray` using
       sentence-transformers `all-MiniLM-L6-v2` (384-dim):
       `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(texts)` -> float32
       ndarray of shape `(len(texts), 384)` (use `normalize_embeddings=True` if cosine is wanted
       directly from the vectors).
- [x] V2.2  `cosine_sim(a, b) -> float` returns cosine similarity; related phrases score higher than
       unrelated ones even with no shared words. (On L2-normalized vectors this is just the dot
       product `float(a @ b)`.)
- [x] V2.3  test (model loaded or stubbed): a fixture sentence pair scores as expected.
       (tests/unit/test_rag_embeddings.py)
- [x] V2.4  manual Gradio check: not user-facing yet; verified by the unit test only this video.

### Video 3 - faiss-index  (adds: local FAISS index + search)

Adds `medassist/rag/faiss_store.py`: chunk + embed the corpus into a FAISS index and return nearest
passages.

- [x] V3.1  `faiss_store.py` exposes `build_index(corpus_dir) -> Index` (chunk, embed normalized,
       then `index = faiss.IndexFlatIP(384); index.add(vecs)` so inner product == cosine) and
       `search(index, query, k=5) -> list[dict]` (normalize the query the same way, then
       `scores, ids = index.search(q, k)`).
- [x] V3.2  `search` returns at most k passages, each with source textbook id/title + text + score.
- [x] V3.3  corpus referenced from the course repo `assets/medical_textbooks/`, never copied into
       reference_app/ (DEFAULT_CORPUS_DIR walks up to the shared assets dir).
- [x] V3.4  test (tiny fixture corpus): a query returns the expected top passage.
       (tests/unit/test_rag_faiss_store.py)

### Video 4 - retrieve-tool  (adds: the semantic retrieve tool, replaces keyword file_search)

Adds `medassist/rag/retrieve.py` and swaps the agent's keyword `file_search` for a FAISS-backed
`retrieve` tool, so answers are grounded in retrieved passages and can cite them.

- [x] V4.1  `rag/retrieve.py` exposes `retrieve(query, k=5) -> list[dict]` over the FAISS index
       (index built once and cached; set_index() for tests/tuning).
- [x] V4.2  `agent/graph.py` registers the semantic `retrieve` tool in DEFAULT_TOOLS in place of the
       Module 2 keyword `file_search`; `file_search` is superseded (kept importable, off the agent).
- [x] V4.3  the agent answers from retrieved passages and includes citations (source title) in the
       reply (the retrieve tool returns `[source] text` lines).
- [x] V4.4  test (model mocked): the agent calls `retrieve`, gets passages, answers with a citation.
       (tests/unit/test_rag_retrieve.py)
- [ ] V4.5  manual Gradio check (on camera, with a key): ask a corpus question; the UI shows the
       grounded answer WITH its cited sources. Wiring verified offline (respond path, mocked agent).

### Video 5 - remote-pinecone-haystack  (adds: remote RAG for the public corpus)

Adds `medassist/rag/remote.py`: a Haystack indexing + query pipeline backed by Pinecone for the
public corpus. The privacy line is stated: public references can live remote, PII stays local.

- [x] V5.1  `rag/remote.py` builds a `PineconeDocumentStore(index=..., metric="cosine",
       dimension=384, spec={"serverless": {"region": "us-east-1", "cloud": "aws"}})` (from
       `haystack_integrations.document_stores.pinecone`; `PINECONE_API_KEY` from env) and a Haystack
       indexing `Pipeline`: splitter -> `SentenceTransformersDocumentEmbedder` (same
       `all-MiniLM-L6-v2`, 384-dim) -> `DocumentWriter(document_store)`, wired
       `pipe.connect("splitter","embedder")` + `pipe.connect("embedder", "writer")`.
- [x] V5.2  `remote_retrieve(query, k=5) -> list[dict]` uses a query `Pipeline` of
       `SentenceTransformersTextEmbedder` ->
       `PineconeEmbeddingRetriever(document_store=document_store)` (from
       `haystack_integrations.components.retrievers.pinecone`; passes `top_k=k`), wired
       `pipe.connect("text_embedder.embedding", "retriever.query_embedding")`.
- [x] V5.3  `config` selects retrieval source (local FAISS vs remote Pinecone) for the public corpus
       (MEDASSIST_RETRIEVAL; `rag/retrieve.py` `public_retrieve` routes on it).
- [x] V5.4  test (Pinecone + Haystack mocked): the query pipeline returns fixture passages; no live
       calls. (tests/unit/test_rag_remote.py)
- [ ] V5.5  manual Gradio check (on camera): a public-corpus question answered from the remote store.

### Video 6 - local-file-upload  (adds: Gradio upload -> local index, second retrieve tool)

Adds `medassist/rag/local_upload.py` and a Gradio upload widget: attached files are indexed in a
LOCAL store and never leave the machine. The agent now has two retrieve tools.

- [x] V6.1  `rag/local_upload.py` exposes `index_upload(file_paths) -> Index` (local FAISS over the
       uploaded files) and `retrieve_local(query, k=5)`.
- [x] V6.2  `app.py` adds an upload widget (gr.Blocks + gr.File); uploaded files index locally only
       (never sent remote).
- [x] V6.3  `agent/graph.py` registers BOTH tools: `retrieve_local` (private uploads) and the
       public-corpus `retrieve`; the agent routes between them.
- [x] V6.4  test (mocked): an uploaded fixture file is indexed locally and retrievable; the public
       path is untouched. (tests/unit/test_rag_local_upload.py)
- [ ] V6.5  manual Gradio check (on camera): attach a file, ask about it, get an answer from the
       local index. Upload->local-index wiring verified offline.

### Video 7 - local-vs-remote  (adds: the comparison harness + rule of thumb)

Adds `medassist/rag/compare.py`: run the same question through both retrievers and compare on
latency, cost, scale, privacy, quality.

- [x] V7.1  `rag/compare.py` exposes `compare_sources(query) -> dict` returning both answers (each
       with a measured latency_ms) plus the per-axis comparison (latency, cost, scale, privacy,
       quality) and a rule of thumb.
- [x] V7.2  test (both retrievers mocked): the comparison dict has both sources and all axes.
       (tests/unit/test_rag_compare.py)
- [ ] V7.3  manual Gradio check (on camera): a compare view shows the same question answered from
       local vs remote side by side.

### Video 8 - deepeval-eval  (adds: DeepEval RAG scoring) [AUTOMATED TEST VIDEO]

Adds `medassist/rag/eval.py` and a DeepEval test layer. This video's done-criteria are MEASURED, not
manual: the RAG is scored on real metrics.

- [x] V8.1  `rag/eval.py` exposes `run_eval(cases) -> report` using DeepEval metrics
       (`from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric,
       ContextualPrecisionMetric, ContextualRecallMetric`) over
       `LLMTestCase(input=..., actual_output=..., retrieval_context=[...])`
       (`from deepeval.test_case import LLMTestCase`; ContextualPrecision/Recall also need
       `expected_output`), each metric constructed with a `threshold` and a judge `model`.
- [x] V8.2  a fixture medical question set lives under `tests/eval/cases.py` with expected contexts
       and gold expected_output.
- [x] V8.3  `tests/eval/test_rag_deepeval.py` runs the metrics and asserts each meets its threshold;
       the eval-judge model is stubbed (deterministic metric stand-in) so the unit layer makes no
       live calls. (The DeepEval `assert_test`/`evaluate` API is imported and validated; on camera
       the same `run_eval` runs with a real judge passed via `model=`.)
- [x] V8.4  the report records per-metric scores per question (faithfulness, relevancy, precision,
       recall) - EvalReport.rows + .mean().

### Video 9 - deepeval-tune  (adds: metric-guided tuning sweep) [AUTOMATED TEST VIDEO]

Adds `medassist/rag/tune.py`: sweep chunk size, overlap, top_k, and embedding model, scoring each
setting with the DeepEval metrics from v8, and pick the config the metrics favor.

- [x] V9.1  `rag/tune.py` exposes `sweep(grid) -> results` running `run_eval` for each
       hyperparameter setting (chunk size, overlap, top_k, embedding model).
- [x] V9.2  `sweep` returns the metric scores per setting and the best config by the chosen metric
       (SweepResult.rows + .best).
- [x] V9.3  test (eval mocked to deterministic scores): the sweep picks the highest-scoring config.
       (tests/unit/test_rag_tune.py)
- [x] V9.4  the chosen RAG config is recorded so the agent uses it (config-driven, not hardcoded) -
       `set_chosen_config` / `get_chosen_config` / CHOSEN_CONFIG.

---

## 4. Module-level Definition of Done (Module 3 rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module 3 app:

- [x] M3-A  every per-video V-row is satisfied (manual Gradio V*.5/V7.3 rows pending on-camera); v1
       is "no app delta".
- [x] M3-B  `python -c "import medassist"` succeeds with no side effects (no network, no launch) -
       verified all medassist + rag + app modules import clean.
- [x] M3-C  `pytest reference_app/module3/tests/unit -q` is all green (52 unit); `tests/eval/`
       DeepEval suite runs (2, judge stubbed in unit layer). 54 total green.
- [x] M3-D  the agent answers from semantic retrieval with citations; the keyword `file_search` is
       superseded by `retrieve` (off DEFAULT_TOOLS, kept importable).
- [x] M3-E  two retrieval sources exist: local FAISS (private uploads, retrieve_local) and remote
       Pinecone (public corpus); the public-vs-PII line holds - uploaded files never leave the
       machine (index_upload is local-only).
- [x] M3-F  the RAG is scored by DeepEval (v8 run_eval) and a tuned config is chosen by the metrics
       (v9 sweep -> CHOSEN_CONFIG).
- [x] M3-G  Module 2 capabilities still work (agent, LiteLLM swap, mem0, guardrails, tracing) -
       nothing regressed (full inherited suite green); Gradio is still the live UI and is clearer
       (upload widget added).
- [x] M3-H  shared corpus referenced from `assets/medical_textbooks/`, never copied into the app
       (only tiny fixtures live under tests/).
- [x] M3-I  no live external calls in the unit test layer (OpenAI/LiteLLM, serper, Pinecone, the
       DeepEval judge all mocked/stubbed).
- [x] M3-J  AI-tells clean across the Module 3 source + this DoD.
- [x] M3-K  Module 3's app dir began as a copy of the finished Module 2 app; prior symbols referenced
       by exact name (build_agent, tool_spec, file_search, policy, respond, config), not reimplemented.
- [ ] M3-L  MANUAL GRADIO PASS: every app-delta video (v2-v7) manually verified in the Gradio UI on
       camera (the rows V4.5/V5.5/V6.5/V7.3). Wiring verified offline (respond, upload->local index,
       Blocks build); the live on-camera pass with a real key is Axel's step. v8-v9 are the
       DeepEval-measured exception.

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 3 app sequentially against the per-video deltas. Then the workflow carves each
course video's before/app (app after videos 1..K-1) and after/app (app after videos 1..K) as
checkpoints; the last video's after/app equals the finished Module 3 app. Notebooks and slides are
derived from these checkpoints, not built here.

## 6. Epilogue - bedrock-knowledge-base  (SEPARATE, OPTIONAL: the AWS variant)

Do the retrieval the managed, secure way: corpus and files in S3, a Bedrock Knowledge Base handles
chunking/embedding/indexing/retrieval inside the AWS account (the HIPAA-aligned path).

- [ ] VE.1  `rag/bedrock_kb.py` exposes a `retrieve` with the same contract, backed by a Bedrock
       Knowledge Base over S3 (boto3); selected by config.
- [ ] VE.2  the agent's retrieve tool can point at the Bedrock KB with no change to the graph, tools,
       memory, or guardrails. test (boto3 mocked): a query returns fixture passages.
- [ ] VE.3  the HIPAA pieces are documented: data and retrieval stay in-account (BAA, encryption,
       access control); nothing runs on the local device.

## 7. Not in this pass

- No Module 3 app code built yet (the build is the builder phase of the workflow, later).
- No course notebooks/slides (sliced from the finished Module 3 app later).
- This DoD references Module 2 symbols that must exist first; build order is Module 2 then Module 3.
