"""medassist.rag.bedrock_kb - the researcher's public-corpus retrieval, backed by a Bedrock Knowledge
Base (Module 6 epilogue: both-agents-bedrock).

Both MedAssist agents already share one LiteLLM model seam (agent.graph._model_string()); this module
closes the other in-account gap: the researcher's public-corpus retrieval. bedrock_retrieve queries a
Bedrock Knowledge Base (built over the same MedQA corpus already uploaded to S3 in the earlier Bedrock
epilogues) through the bedrock-agent-runtime Retrieve API, and shapes each result into the SAME
{"source", "text", "score"} contract every other retriever (faiss_store.search, remote.remote_retrieve)
returns - so rag.retrieve.public_retrieve's "bedrock" branch, the researcher's remote_retrieve, the
ResearchBrief citations, and the delegate_to_researcher handoff never change.

Validated 2026-06-24 against the Bedrock Agent Runtime Retrieve API: retrieve(knowledgeBaseId,
retrievalQuery={"text": ...}, retrievalConfiguration={"vectorSearchConfiguration":
{"numberOfResults": k}}) returns retrievalResults, each with content.text, location.s3Location.uri, and
score.
"""

from __future__ import annotations

import os

import boto3

from medassist.config import get_settings


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    """Query the Bedrock Knowledge Base and return up to k passages as {"source", "text", "score"}.

    kb_id comes from config.get_settings().bedrock_kb_id (MEDASSIST_BEDROCK_KB_ID). Raises RuntimeError
    if no Knowledge Base id is configured, so a missing KB fails loudly rather than silently returning
    no passages. Same result shape as every other retriever, so callers do not special-case this path.
    """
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
