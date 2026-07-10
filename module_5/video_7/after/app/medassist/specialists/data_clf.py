"""medassist.specialists.data_clf - prepare the classification dataset (Module 5 v6).

The LoRA classifier (v7) is an encoder (DistilBERT) with a classification head, so its training data is
text/label pairs: a medical question (text) and an integer class label. This module loads such pairs,
defines the explicit label set, and tokenizes the text into the shape the Trainer expects (`input_ids`
/ `attention_mask` plus an integer `label` column), with id2label / label2id maps for the head.

The label set routes a question the way Module 4's routing expects (so the classifier can later assist
agent/routing.route_source): the labels are the three retrieval sources.

In production this loads a real medical text-classification set via HF `datasets.load_dataset(...)`. In
the unit layer it loads a TINY built-in fixture so the test is offline and fast; the tokenized shape
and the label maps are identical either way.
"""

from __future__ import annotations

# The explicit label set: the three retrieval sources the classifier tags a question with, so it can
# assist agent/routing.route_source (local uploads / remote public corpus / current web).
LABELS = ["local", "remote", "web"]
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

# A tiny offline fixture of medical question -> source-label pairs (stands in for a real medical
# classification set in the unit layer). Real training swaps this for datasets.load_dataset(...).
_FIXTURE_ROWS: list[dict] = [
    {"text": "What does my uploaded lab report say about my cholesterol?", "label": "local"},
    {"text": "Summarize the patient note I attached.", "label": "local"},
    {"text": "What is in my document about my blood pressure?", "label": "local"},
    {"text": "What is a normal resting heart rate for an adult?", "label": "remote"},
    {"text": "How does insulin regulate blood glucose?", "label": "remote"},
    {"text": "What are the symptoms of pneumonia?", "label": "remote"},
    {"text": "What is the latest CDC guidance on flu vaccines this season?", "label": "web"},
    {"text": "Is there a current recall on this medication?", "label": "web"},
    {"text": "What is the most recent news on the measles outbreak?", "label": "web"},
]


def load_clf_data(tokenizer=None, rows: list[dict] | None = None, max_length: int = 64):
    """Load and format medical classification data into tokenized text/label pairs.

    Returns (dataset, labels). When `tokenizer` is given, the dataset is tokenized via
    `.map(tokenize, batched=True)` and carries `input_ids`, `attention_mask`, and an integer `label`
    column ready for the Trainer. When `tokenizer` is None the raw `text` plus integer `label` columns
    are returned so the pairs and the label set can be inspected.

    `rows` overrides the built-in fixture (e.g. rows from `datasets.load_dataset(...)` mapped to
    {"text", "label"} where label is one of LABELS); the fixture keeps the unit layer offline. The
    returned `labels` is the explicit LABELS list, matching ID2LABEL / LABEL2ID for the head.
    """
    from datasets import Dataset

    source_rows = rows if rows is not None else _FIXTURE_ROWS
    # Map string labels to the integer ids the classification head learns.
    int_rows = [{"text": r["text"], "label": LABEL2ID[r["label"]]} for r in source_rows]
    dataset = Dataset.from_list(int_rows)

    if tokenizer is None:
        return dataset, list(LABELS)

    def tokenize(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = dataset.map(tokenize, batched=True)
    return tokenized, list(LABELS)
