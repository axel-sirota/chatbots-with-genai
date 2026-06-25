"""Fixture medical question set for the DeepEval RAG suite (video 8: deepeval-eval).

Each case carries the question, the answer the RAG produced, the retrieval context it was grounded on,
and the gold expected answer (Contextual Precision/Recall need it). These are tiny, offline, and
deterministic so the suite runs in CI without the full corpus or any live call.
"""

from __future__ import annotations

from medassist.rag.eval import EvalCase

EVAL_CASES: list[EvalCase] = [
    EvalCase(
        question="What is a normal resting heart rate for a healthy adult?",
        actual_output="A normal resting heart rate for a healthy adult is 60 to 100 beats per minute.",
        retrieval_context=[
            "The normal resting heart rate for healthy adults ranges from 60 to 100 beats per minute.",
        ],
        expected_output="60 to 100 beats per minute.",
    ),
    EvalCase(
        question="What is tachycardia?",
        actual_output="Tachycardia is a resting heart rate above 100 beats per minute.",
        retrieval_context=[
            "Tachycardia is a resting heart rate above 100 beats per minute and can have many causes.",
        ],
        expected_output="A resting heart rate above 100 beats per minute.",
    ),
    EvalCase(
        question="How is blood pressure recorded?",
        actual_output="Blood pressure is recorded as systolic over diastolic, for example 120 over 80 mmHg.",
        retrieval_context=[
            "Blood pressure is recorded as systolic over diastolic, for example 120 over 80 millimeters of mercury.",
        ],
        expected_output="Systolic over diastolic, for example 120 over 80 mmHg.",
    ),
]
