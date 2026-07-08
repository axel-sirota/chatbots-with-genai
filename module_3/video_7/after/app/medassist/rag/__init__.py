"""medassist.rag - the retrieval (RAG) layer for MedAssist.

Module 3 turns the Module 1/2 keyword-ish file_search into real semantic retrieval. The pieces grow
in order: embeddings (text -> vector by meaning), a local FAISS index over the corpus, a retrieve
tool the agent calls, a remote Pinecone+Haystack store for the public corpus, local file uploads,
a local-vs-remote comparison, and DeepEval scoring + tuning.

Importing this package does nothing heavy: the embedding model is loaded lazily on first use.
"""
