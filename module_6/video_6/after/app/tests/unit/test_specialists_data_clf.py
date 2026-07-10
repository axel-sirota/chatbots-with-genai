"""Unit test for the classification data prep (Module 5 v6: classification-data).

V6.1 / V6.2 / V6.3: the loader returns correctly-shaped text/label pairs plus the explicit label set.
Without a tokenizer the raw text + integer label rows and the label list are inspectable; with the
(cached, offline) DistilBERT tokenizer the rows carry input_ids + label for the Trainer.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from medassist.specialists import data_clf


def test_label_set_is_explicit_and_inspectable():
    """V6.2: the label set is explicit and round-trips through id2label/label2id."""
    assert data_clf.LABELS == ["local", "remote", "web"]
    for i, label in data_clf.ID2LABEL.items():
        assert data_clf.LABEL2ID[label] == i


def test_raw_pairs_are_inspectable():
    """V6.1/V6.2: without a tokenizer the loader returns text + integer-label rows and the label set."""
    ds, labels = data_clf.load_clf_data()
    assert labels == data_clf.LABELS
    assert len(ds) >= 6
    row = ds[0]
    assert set(row.keys()) == {"text", "label"}
    assert isinstance(row["label"], int)
    assert 0 <= row["label"] < len(labels)


def test_tokenized_pairs_have_trainer_shape():
    """V6.1/V6.3: with a tokenizer the rows carry input_ids + label for the classifier Trainer."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    ds, labels = data_clf.load_clf_data(tokenizer=tok)
    cols = set(ds.column_names)
    assert {"input_ids", "attention_mask", "label"} <= cols
    assert len(ds[0]["input_ids"]) > 0
    assert labels == data_clf.LABELS
