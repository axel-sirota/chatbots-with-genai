"""medassist.rag.bedrock_kb - public-corpus retrieval from a Bedrock Knowledge Base (Module 7 epilogue).

Keeps the Space's public-corpus retrieval in-account: queries the bedrock-agent-runtime Retrieve API
over the same MedQA corpus (uploaded once to S3) and shapes each result into the same {source, text,
score} contract every other retriever (faiss_store.search, remote.remote_retrieve) returns, so
public_retrieve's "bedrock" branch, the served respond(), and the grounding policy never change.
"""

from __future__ import annotations

import os

import boto3

from medassist.config import get_settings


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    """Query the Bedrock Knowledge Base and return up to k passages as {source, text, score}."""
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set; cannot query the Bedrock Knowledge Base.")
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
