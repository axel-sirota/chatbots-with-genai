"""medassist.rag.bedrock_kb - public-corpus retrieval from a Bedrock Knowledge Base.

Module 4 epilogue (whole-medassist-bedrock). The Bedrock Knowledge Base ingests the same MedQA
corpus the local FAISS index and the Pinecone store serve (see the Module 3 epilogue for the S3
upload + KB build). This module queries it via the bedrock-agent-runtime Retrieve API and maps
results to the SAME {"source", "text", "score"} contract faiss_store.search and remote.remote_retrieve
already return, so public_retrieve and the agent's retrieve tool do not change.
"""

from __future__ import annotations

import os

import boto3

from medassist.config import get_settings


def _kb_id() -> str:
    """The Knowledge Base id comes from config (MEDASSIST_BEDROCK_KB_ID), like every other backend."""
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set; cannot query the Bedrock Knowledge Base.")
    return kb_id


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    """Return up to k passages from the Bedrock Knowledge Base for query.

    Same result shape as every other public-corpus backend: {"source", "text", "score"}.
    """
    kb_id = _kb_id()
    client = boto3.client("bedrock-agent-runtime")
    resp = client.retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}},
    )
    results = []
    for item in resp.get("retrievalResults", []):
        uri = item.get("location", {}).get("s3Location", {}).get("uri", "knowledge-base")
        results.append(
            {
                "source": os.path.basename(uri),
                "text": item["content"]["text"],
                "score": float(item.get("score", 0.0)),
            }
        )
    return results
