"""Smoke-train test for the LoRA classifier (Module 5 v7: finetune-classifier).

V7.1 / V7.2 / V7.3: smoke-train a DistilBERT classifier for a few steps on the tiny fixture, assert
the adapters + classification head are saved, and assert it reloads via PeftModel.from_pretrained.
This is a SMOKE-TRAIN (a few steps, CPU), NOT a full GPU run.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from medassist.specialists import data_clf, train_classifier

ENCODER = "distilbert-base-uncased"


def test_classifier_smoke_train_saves_and_reloads_adapters(tmp_path):
    """V7.1/V7.2/V7.3: a few-step LoRA train saves the adapter + head and it reloads."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(ENCODER)
    data, labels = data_clf.load_clf_data(tokenizer=tok)

    out_dir = str(tmp_path / "classifier_adapter")
    cfg = train_classifier.ClassifierTrainConfig(encoder=ENCODER, max_steps=2)
    returned = train_classifier.train_classifier(data, labels, out_dir, config=cfg)
    assert returned == out_dir

    files = set(os.listdir(out_dir))
    assert "adapter_config.json" in files
    assert "adapter_model.safetensors" in files

    # It reloads against a fresh base via PeftModel.from_pretrained (V7.2).
    fresh = AutoModelForSequenceClassification.from_pretrained(
        ENCODER,
        num_labels=len(labels),
        id2label={i: l for i, l in enumerate(labels)},
        label2id={l: i for i, l in enumerate(labels)},
    )
    reloaded = PeftModel.from_pretrained(fresh, out_dir)
    assert reloaded is not None
    # LoRA adapter parameters are present after reload (injected into the frozen encoder).
    lora_params = [p.numel() for n, p in reloaded.named_parameters() if "lora_" in n]
    assert lora_params, "no LoRA adapter parameters found after reload"
    # the classification head is saved with the adapter (modules_to_save for SEQ_CLS).
    head_params = [n for n, _ in reloaded.named_parameters() if "classifier" in n]
    assert head_params, "no classification head parameters found after reload"
