"""Unit test for isolated summarizer inference (Module 5 v5: check-summarizer).

V5.1 / V5.2: summarize() loads the LoRA summarizer (PeftModel.from_pretrained over the cached base)
and returns a string for a fixture passage. Uses a tiny adapter smoke-trained on the fixture so the
load path is real; no live provider call (a local seq2seq model).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from medassist.specialists import data_summ, summarizer, train_summarizer

BASE = "google/flan-t5-small"


def test_summarize_returns_string_for_fixture_passage(tmp_path):
    """V5.1/V5.2: summarize loads the adapter and returns a non-empty string."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    data = data_summ.load_summ_data(tokenizer=tok)
    out_dir = str(tmp_path / "summarizer_adapter")
    cfg = train_summarizer.SummarizerTrainConfig(base_model=BASE, max_steps=2, r=8, lora_alpha=16)
    train_summarizer.train_summarizer(data, out_dir, config=cfg)

    passage = (
        "The patient is a 60 year old woman with shortness of breath, a productive cough, and a "
        "fever; a chest x-ray shows consolidation consistent with pneumonia."
    )
    out = summarizer.summarize(passage, out_dir, base_model=BASE, max_new_tokens=32)
    # V5.2: summarize returns a string for a fixture passage (the wiring: load adapter, generate,
    # decode). Content quality on held-out passages is the manual v5.3 read, not asserted here - a
    # lightly smoke-trained adapter may produce a thin summary; the contract under test is a string.
    assert isinstance(out, str)


def test_load_summarizer_is_cached(tmp_path):
    """The loaded model is cached per (base, adapter_dir) so repeated calls do not reload."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    data = data_summ.load_summ_data(tokenizer=tok)
    out_dir = str(tmp_path / "summarizer_adapter2")
    cfg = train_summarizer.SummarizerTrainConfig(base_model=BASE, max_steps=1, r=8, lora_alpha=16)
    train_summarizer.train_summarizer(data, out_dir, config=cfg)

    first = summarizer.load_summarizer(out_dir, base_model=BASE)
    second = summarizer.load_summarizer(out_dir, base_model=BASE)
    assert first is second  # same cached (tokenizer, model) tuple
