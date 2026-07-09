"""medassist.rag.remote - remote RAG for the public corpus (Pinecone + Haystack).

Video 5 (remote-pinecone-haystack). The local FAISS index lives on one machine and rebuilds on every
start; that does not scale to a shared, always-on public library. Haystack + Pinecone moves the public
corpus into a managed serverless vector store: index it once, query it from anywhere.

The privacy line: PUBLIC reference material can live in the remote store; PII (a patient's uploaded
file) never leaves the machine and stays in the local FAISS index (video 6). config selects which
store answers public-corpus questions.

Validated 2026-06-24 against pinecone-haystack 6.2.0 / haystack-ai 2.30.2:
- PineconeDocumentStore + PineconeEmbeddingRetriever from haystack_integrations.*
- indexing pipeline: DocumentSplitter -> SentenceTransformersDocumentEmbedder -> DocumentWriter
- query pipeline:    SentenceTransformersTextEmbedder -> PineconeEmbeddingRetriever
- same 384-dim all-MiniLM-L6-v2 on both sides so it matches the store dimension.
"""

from __future__ import annotations

from haystack import Document, Pipeline
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

from medassist.config import get_settings
from medassist.rag.embeddings import EMBED_MODEL_ID

# The store dimension must match the embedding model (all-MiniLM-L6-v2 -> 384).
EMBED_DIM = 384


def build_document_store() -> PineconeDocumentStore:
    """Create the Pinecone document store for the public corpus (cosine, 384-dim, serverless).

    PINECONE_API_KEY is read from the environment by the integration; the index name and serverless
    region come from config. dimension is only used when the index is first created.
    """
    s = get_settings()
    return PineconeDocumentStore(
        index=s.pinecone_index,
        metric="cosine",
        dimension=EMBED_DIM,
        spec={"serverless": {"region": s.pinecone_region, "cloud": s.pinecone_cloud}},
    )


def build_indexing_pipeline(document_store: PineconeDocumentStore) -> Pipeline:
    """Indexing pipeline: splitter -> SentenceTransformersDocumentEmbedder -> DocumentWriter.

    Splits documents into passages, embeds them with the shared 384-dim model, and writes them to the
    Pinecone store. Run with pipe.run({"splitter": {"documents": [...]}}).
    """
    pipe = Pipeline()
    pipe.add_component("splitter", DocumentSplitter(split_by="sentence", split_length=4))
    pipe.add_component("embedder", SentenceTransformersDocumentEmbedder(model=EMBED_MODEL_ID))
    pipe.add_component("writer", DocumentWriter(document_store=document_store))
    pipe.connect("splitter", "embedder")
    pipe.connect("embedder", "writer")
    return pipe


def build_query_pipeline(document_store: PineconeDocumentStore) -> Pipeline:
    """Query pipeline: SentenceTransformersTextEmbedder -> PineconeEmbeddingRetriever.

    Embeds the query with the same 384-dim model and fetches the nearest documents from Pinecone.
    """
    pipe = Pipeline()
    pipe.add_component("text_embedder", SentenceTransformersTextEmbedder(model=EMBED_MODEL_ID))
    pipe.add_component("retriever", PineconeEmbeddingRetriever(document_store=document_store))
    pipe.connect("text_embedder.embedding", "retriever.query_embedding")
    return pipe


def build_remote_index(texts: list[str], sources: list[str], document_store=None) -> PineconeDocumentStore:
    """Index a list of public-corpus passages into the Pinecone store via the indexing pipeline.

    Each text becomes a Haystack Document carrying its source in meta. Returns the document store so
    callers can query it.
    """
    document_store = document_store or build_document_store()
    docs = [Document(content=t, meta={"source": src}) for t, src in zip(texts, sources)]
    pipe = build_indexing_pipeline(document_store)
    pipe.run({"splitter": {"documents": docs}})
    return document_store


def remote_retrieve(query: str, k: int = 5, document_store=None) -> list[dict]:
    """Return up to k public-corpus passages from the remote Pinecone store.

    Each result is {"source", "text", "score"}. Uses the query pipeline (text embedder ->
    PineconeEmbeddingRetriever with top_k=k).
    """
    document_store = document_store or build_document_store()
    pipe = build_query_pipeline(document_store)
    result = pipe.run({"text_embedder": {"text": query}, "retriever": {"top_k": k}})
    docs = result["retriever"]["documents"]
    return [
        {
            "source": (d.meta or {}).get("source", "public"),
            "text": d.content,
            "score": float(d.score) if d.score is not None else 0.0,
        }
        for d in docs
    ]
