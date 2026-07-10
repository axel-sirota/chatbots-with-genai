"""Fixture task set for the specialist-vs-generalist comparison (Module 5 v11: measure...).

Each case carries the question, the retrieved context, the gold answer, and BOTH outputs being
compared: the SPECIALIST-backed answer (grounded, condensed by the LoRA summarizer) and the
GENERALIST-backed answer (the general model doing the same job, here looser/less grounded), plus the
measured cost of each. The specialist answers stay faithful to the retrieved context and cost less;
the generalist answers drift and cost more. Tiny, offline, deterministic so the comparison runs in CI.
"""

from __future__ import annotations

from medassist.specialists.compare_eval import CompareCase

SPECIALIST_CASES: list[CompareCase] = [
    CompareCase(
        question="What is a normal resting heart rate for a healthy adult?",
        retrieval_context=[
            "The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute.",
        ],
        specialist_output="A normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute.",
        generalist_output="Your heart rate depends on many things and can vary quite a lot day to day.",
        expected_output="60 to 100 beats per minute.",
        specialist_cost_usd=0.0008,
        generalist_cost_usd=0.0042,
    ),
    CompareCase(
        question="What is tachycardia?",
        retrieval_context=[
            "Tachycardia is a resting heart rate above 100 beats per minute and can have many causes.",
        ],
        specialist_output="Tachycardia is a resting heart rate above 100 beats per minute with many causes.",
        generalist_output="Tachycardia is when your heart feels like it is doing something unusual.",
        expected_output="A resting heart rate above 100 beats per minute.",
        specialist_cost_usd=0.0007,
        generalist_cost_usd=0.0039,
    ),
    CompareCase(
        question="How does insulin regulate blood glucose?",
        retrieval_context=[
            "Insulin lowers blood glucose by signaling cells to take up glucose from the bloodstream.",
        ],
        specialist_output="Insulin lowers blood glucose by signaling cells to take up glucose from the blood.",
        generalist_output="Insulin is a hormone that is involved with sugar in some way in the body.",
        expected_output="Insulin signals cells to take up glucose, lowering blood glucose.",
        specialist_cost_usd=0.0009,
        generalist_cost_usd=0.0045,
    ),
]
