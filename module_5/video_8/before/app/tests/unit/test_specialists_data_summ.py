"""Unit test for the summarization data prep (Module 5 v3: summarization-data).

V3.1 / V3.2 / V3.3: the loader returns correctly-shaped input/target pairs. Without a tokenizer the
raw text/summary pairs are inspectable; with the (cached, offline) FLAN-T5 tokenizer the rows carry
the tokenized input_ids + labels the seq2seq trainer expects.
"""

from __future__ import annotations

import os

import pytest

from medassist.specialists import data_summ

# Keep the tokenizer load fully offline (the base is cached in the shared venv).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def test_raw_pairs_are_inspectable():
    """V3.2: without a tokenizer the loader returns inspectable text/summary pairs."""
    ds = data_summ.load_summ_data()
    assert len(ds) >= 4
    row = ds[0]
    assert set(row.keys()) == {"text", "summary"}
    assert row["text"] and row["summary"]


def test_tokenized_pairs_have_trainer_shape():
    """V3.1/V3.3: with a tokenizer the rows carry input_ids + labels for the seq2seq trainer."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
    ds = data_summ.load_summ_data(tokenizer=tok)
    cols = set(ds.column_names)
    assert {"input_ids", "attention_mask", "labels"} <= cols
    # the raw text/summary columns are dropped after tokenization (trainer shape only).
    assert "text" not in cols and "summary" not in cols
    row = ds[0]
    assert len(row["input_ids"]) > 0
    assert len(row["labels"]) > 0
