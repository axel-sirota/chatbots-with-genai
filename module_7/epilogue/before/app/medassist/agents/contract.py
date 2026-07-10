"""medassist.agents.contract - the typed handoff between the chatbot and the researcher (Module 6 v3/v7).

We draw the boundary BEFORE any wiring. The two agents do not pass loose prose back and forth; they
exchange two typed objects:

  ResearchRequest  - what the conversational CHATBOT hands to the researcher: the question, plus the
                     conversation context and any focus/constraints that scope the dig.
  ResearchBrief    - what the RESEARCHER hands back: a synthesized answer plus the citations that back
                     it, so the chatbot can fold a grounded, cited result into its reply.

Both are Pydantic v2 BaseModel subclasses (validated 2026-06-24 against pydantic 2.13.4). Across the
agent boundary the chatbot serializes the request with model_dump() (or model_dump(mode="json") for a
JSON-safe payload) and the researcher's output is parsed back with ResearchBrief.model_validate(...),
which raises pydantic.ValidationError on a malformed brief (missing required field, wrong type) so a bad
brief is REJECTED, not silently used. v7 enforces this round-trip in the delegate path.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """One source backing a research finding: where it came from and the supporting snippet.

    source  - the source label (a textbook name, a URL, a retrieval source tag).
    snippet - the passage text that supports the finding (kept short).
    """

    source: str = Field(description="The source label: a textbook name, a URL, or a retrieval tag.")
    snippet: str = Field(default="", description="The supporting passage text (kept short).")


class ResearchRequest(BaseModel):
    """What the chatbot hands to the researcher when a question needs a deep dig.

    question - the user's question to research (required).
    context  - relevant conversation context so the researcher understands the ask (optional).
    focus    - an optional narrowing of what the researcher should concentrate on.
    max_sources - how many sources the brief should aim to cite (a soft target).
    """

    question: str = Field(description="The user's question to research (required).")
    context: str = Field(default="", description="Relevant conversation context for the researcher.")
    focus: str = Field(default="", description="An optional narrowing of the research focus.")
    max_sources: int = Field(default=5, description="A soft target for how many sources to cite.")


class ResearchBrief(BaseModel):
    """What the researcher hands back: a synthesized answer plus the citations that back it.

    question  - the question that was researched (echoed back for traceability).
    summary   - the researcher's synthesized answer (required: the substance of the brief).
    citations - the sources backing the summary (web + remote RAG); may be empty only if nothing was
                found, in which case the chatbot treats the brief as low-confidence.
    confidence - the researcher's self-reported confidence in the brief (0.0 to 1.0).
    """

    question: str = Field(description="The question that was researched (echoed back).")
    summary: str = Field(description="The researcher's synthesized answer (required).")
    citations: list[Citation] = Field(
        default_factory=list, description="The sources backing the summary (web + remote RAG)."
    )
    confidence: float = Field(default=0.5, description="The researcher's confidence, 0.0 to 1.0.")

    def cited_sources(self) -> list[str]:
        """The list of source labels cited in this brief (for weaving citations into the reply)."""
        return [c.source for c in self.citations]
