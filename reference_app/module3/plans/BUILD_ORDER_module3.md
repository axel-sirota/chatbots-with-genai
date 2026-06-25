# Module 3 reference-app build order (sequential, against the DoD)

Derived straight from DEFINITION_OF_DONE_module3.md. v1 is NO-APP-DELTA (slides only), skipped.
Each slice: write the files/symbols the DoD names, a light unit test (externals mocked, RAG over the
tiny fixture corpus), run green, commit. Inherited Module 2 symbols referenced by exact name.

Validated 2026-06-24 (re-confirmed the DoD's 2026-06-23 patterns):
- pinecone-haystack 6.2.0: `from haystack_integrations.document_stores.pinecone import
  PineconeDocumentStore`; `from haystack_integrations.components.retrievers.pinecone import
  PineconeEmbeddingRetriever`. Indexing: DocumentSplitter -> SentenceTransformersDocumentEmbedder ->
  DocumentWriter, connect by component name. Query: SentenceTransformersTextEmbedder ->
  PineconeEmbeddingRetriever, connect "text_embedder.embedding" -> "retriever.query_embedding".
- pinecone 9.1.0 (package name `pinecone`, not pinecone-client).
- deepeval 4.0.7: `from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric,
  ContextualPrecisionMetric, ContextualRecallMetric`; `from deepeval.test_case import LLMTestCase`;
  `from deepeval import evaluate, assert_test`; custom judge via `model=` and
  `from deepeval.models.base_model import DeepEvalBaseLLM`. Metrics expose .measure(), .score, .reason.

## Slices

- v2 embeddings-similarity : medassist/rag/__init__.py, medassist/rag/embeddings.py
                             -> embed(texts), cosine_sim(a, b). test_embeddings.
- v3 faiss-index          : medassist/rag/faiss_store.py -> build_index(corpus_dir), search(index, q, k).
                             test_faiss_store (tiny fixture corpus).
- v4 retrieve-tool        : medassist/rag/retrieve.py -> retrieve(query, k); agent/graph.py swaps
                             keyword file_search for the semantic retrieve tool (file_search kept
                             importable, off the agent). test_retrieve + test_agent_retrieve (mocked).
- v5 remote-pinecone      : medassist/rag/remote.py -> build_remote_index, remote_retrieve(query, k);
                             config selects local vs remote for the public corpus. test_remote (mocked).
- v6 local-file-upload    : medassist/rag/local_upload.py -> index_upload(paths), retrieve_local(q, k);
                             app.py upload widget; agent gets retrieve_local + public retriever.
                             test_local_upload (mocked).
- v7 local-vs-remote      : medassist/rag/compare.py -> compare_sources(query). test_compare (mocked).
- v8 deepeval-eval        : medassist/rag/eval.py -> run_eval(cases); tests/eval/ fixture set +
                             tests/eval/test_rag_deepeval.py (judge mocked, no live calls).
- v9 deepeval-tune        : medassist/rag/tune.py -> sweep(grid). test_tune (eval mocked to scores).

## Module-wide gates (rollup M3-*)
import medassist clean (no side effects); full pytest tests/unit green; tests/eval runs (judge
mocked); corpus from assets/medical_textbooks/ never copied; no live external calls in units;
AI-tells clean; no __pycache__ committed.
