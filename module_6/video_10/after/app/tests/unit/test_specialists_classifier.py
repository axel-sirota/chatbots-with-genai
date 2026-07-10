"""Unit test for isolated classifier inference (Module 5 v8: check-classifier).

V8.1 / V8.2: classify() loads the LoRA classifier (PeftModel.from_pretrained over the cached encoder)
and returns a label from the label set plus a confidence score for a fixture question. Uses a tiny
adapter smoke-trained on the fixture so the load path is real; no live provider call (a local encoder).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from medassist.specialists import classifier, data_clf, train_classifier

ENCODER = "distilbert-base-uncased"


def _train_tiny_adapter(tmp_path, name="classifier_adapter"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ENCODER)
    data, labels = data_clf.load_clf_data(tokenizer=tok)
    out_dir = str(tmp_path / name)
    cfg = train_classifier.ClassifierTrainConfig(encoder=ENCODER, max_steps=2)
    train_classifier.train_classifier(data, labels, out_dir, config=cfg)
    return out_dir, labels


def test_classify_returns_label_from_set_and_score(tmp_path):
    """V8.1/V8.2: classify returns a label from the label set and a confidence in [0, 1]."""
    out_dir, labels = _train_tiny_adapter(tmp_path)

    label, conf = classifier.classify(
        "What is a normal resting heart rate?", out_dir, labels, encoder=ENCODER
    )
    assert label in labels
    assert 0.0 <= conf <= 1.0


def test_load_classifier_is_cached(tmp_path):
    """The loaded model is cached per (encoder, adapter_dir, num_labels)."""
    out_dir, labels = _train_tiny_adapter(tmp_path, name="classifier_adapter2")
    first = classifier.load_classifier(out_dir, labels, encoder=ENCODER)
    second = classifier.load_classifier(out_dir, labels, encoder=ENCODER)
    assert first is second
