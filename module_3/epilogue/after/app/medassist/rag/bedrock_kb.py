"""medassist.rag.bedrock_kb - the managed, in-account retrieval backend.

Epilogue (bedrock-kb). MedAssist's public-corpus retrieval already routes through a single switch,
public_retrieve, on config.retrieval_source. This module adds a NEW backend behind that switch: a
managed Amazon Bedrock Knowledge Base over S3, reached via the bedrock-agent-runtime Retrieve API.
bedrock_retrieve returns the SAME {"source", "text", "score"} shape faiss_store.search and
remote.remote_retrieve return, so public_retrieve and the agent's retrieve tool do not change.

The corpus, the embedding model (amazon.titan-embed-text-v2:0), and the vector index all live inside
the AWS account: nothing runs on the local device. This is the HIPAA-aligned path.
"""

from __future__ import annotations

import os

import boto3

from medassist.config import get_settings


def _kb_id() -> str:
    """The Knowledge Base id from config (MEDASSIST_BEDROCK_KB_ID), like every other backend."""
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set; cannot query the Bedrock Knowledge Base.")
    return kb_id


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    """Return up to k passages from the Bedrock Knowledge Base, mapped to the shared passage contract.

    Calls the bedrock-agent-runtime Retrieve API against the configured Knowledge Base id. Each
    retrievalResults item is mapped to {"source", "text", "score"}: the basename of the S3 URI becomes
    the source, content.text becomes text, score passes through. Same shape as faiss_store.search and
    remote.remote_retrieve, so callers do not change.
    """
    kb_id = _kb_id()
    client = boto3.client("bedrock-agent-runtime", region_name=get_settings().aws_region)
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


def build_knowledge_base(name: str, role_arn: str, embedding_model_arn: str, vector_store_config: dict):
    """Create a Bedrock Knowledge Base (documented helper, NOT on the agent path).

    Uses the bedrock-agent client. Shown on camera to make the KB build reproducible from code; the
    agent only ever needs bedrock_retrieve.
    """
    agent = boto3.client("bedrock-agent", region_name=get_settings().aws_region)
    return agent.create_knowledge_base(
        name=name,
        roleArn=role_arn,
        knowledgeBaseConfiguration={
            "type": "VECTOR",
            "vectorKnowledgeBaseConfiguration": {"embeddingModelArn": embedding_model_arn},
        },
        storageConfiguration=vector_store_config,
    )["knowledgeBase"]


def start_ingestion(kb_id: str, data_source_id: str):
    """Start an ingestion job so Bedrock chunks and embeds the S3 corpus (documented helper)."""
    agent = boto3.client("bedrock-agent", region_name=get_settings().aws_region)
    return agent.start_ingestion_job(knowledgeBaseId=kb_id, dataSourceId=data_source_id)["ingestionJob"]
