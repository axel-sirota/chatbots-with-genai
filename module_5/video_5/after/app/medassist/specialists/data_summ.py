"""medassist.specialists.data_summ - prepare the summarization dataset (Module 5 v3).

The LoRA summarizer (v4) is a FLAN-T5 seq2seq model, so its training data is input/target pairs:
a medical passage (input) and its short summary (target). This module loads such pairs and tokenizes
them into exactly the shape the Seq2SeqTrainer expects:

  - `input_ids` / `attention_mask` from the source passage (with the T5 "summarize: " task prefix),
  - `labels` from the target summary, produced via the tokenizer's `text_target=...` path so the
    decoder side is tokenized correctly for seq2seq.

In production this loads a real medical summarization set (MeQSum or a PubMed subset) via HF
`datasets.load_dataset(...)`. In the unit layer it loads a TINY built-in fixture so the test is
offline and fast; the tokenized shape is identical either way, which is what the trainer cares about.
"""

from __future__ import annotations

# The T5 task prefix: FLAN-T5 is instruction-tuned, so the summarization task is cued in the input.
SUMM_PREFIX = "summarize: "

# A tiny offline fixture of medical passage -> short summary pairs (stands in for MeQSum / PubMed in
# the unit layer). Real training swaps this for datasets.load_dataset(...).
_FIXTURE_PAIRS: list[dict] = [
    {
        "text": (
            "The patient is a 54 year old man presenting with crushing substernal chest pain "
            "radiating to the left arm, shortness of breath, and diaphoresis for the past hour."
        ),
        "summary": "Man with chest pain radiating to the left arm, dyspnea, and sweating.",
    },
    {
        "text": (
            "Type 2 diabetes mellitus is a chronic condition in which the body becomes resistant "
            "to insulin, leading to elevated blood glucose that is managed with diet, exercise, "
            "and medication such as metformin."
        ),
        "summary": "Type 2 diabetes is insulin resistance managed with lifestyle and metformin.",
    },
    {
        "text": (
            "Community acquired pneumonia presents with fever, productive cough, and pleuritic "
            "chest pain; a chest x-ray confirms consolidation and empiric antibiotics are started."
        ),
        "summary": "Pneumonia: fever, cough, chest pain; x-ray confirms it and antibiotics begin.",
    },
    {
        "text": (
            "Hypertension is often asymptomatic but raises the long term risk of stroke and heart "
            "disease, so it is treated with lifestyle change and antihypertensive medication."
        ),
        "summary": "Hypertension is silent but risky; treat with lifestyle and medication.",
    },
]


def load_summ_data(
    tokenizer=None,
    pairs: list[dict] | None = None,
    max_input_length: int = 256,
    max_target_length: int = 64,
):
    """Load and format medical summarization data into tokenized input/target pairs.

    Returns a HF `datasets.Dataset`. When `tokenizer` is given, the dataset is tokenized via
    `.map(preprocess, batched=True)` producing `input_ids`, `attention_mask`, and `labels` (the
    target tokenized through `text_target=`), ready for the Seq2SeqTrainer. When `tokenizer` is None
    the raw `text`/`summary` columns are returned so the pairs can be inspected.

    `pairs` overrides the built-in fixture (e.g. rows from `datasets.load_dataset(...)` mapped to
    {"text", "summary"}); the fixture keeps the unit layer offline.
    """
    from datasets import Dataset

    rows = pairs if pairs is not None else _FIXTURE_PAIRS
    dataset = Dataset.from_list([{"text": r["text"], "summary": r["summary"]} for r in rows])

    if tokenizer is None:
        return dataset

    def preprocess(batch: dict) -> dict:
        model_inputs = tokenizer(
            [SUMM_PREFIX + t for t in batch["text"]],
            max_length=max_input_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["summary"],
            max_length=max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)
