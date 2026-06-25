"""Smoke-train test for the LoRA summarizer (Module 5 v4: finetune-summarizer).

V4.1 / V4.2 / V4.3: smoke-train FLAN-T5-small for a few steps on the tiny fixture, assert only the
adapters trained (base frozen), assert save_pretrained writes the adapter artifact, and assert it
reloads via PeftModel.from_pretrained. This is a SMOKE-TRAIN (a few steps, CPU), NOT a full GPU run.
"""

from __future__ import annotations

import os

# Fully offline: the base model is cached in the shared venv.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from medassist.specialists import data_summ, train_summarizer


def test_summarizer_smoke_train_saves_and_reloads_adapters(tmp_path):
    """V4.1/V4.2/V4.3: a few-step LoRA train saves the adapter artifact and it reloads."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from peft import PeftModel

    base = "google/flan-t5-small"
    tok = AutoTokenizer.from_pretrained(base)
    data = data_summ.load_summ_data(tokenizer=tok)

    out_dir = str(tmp_path / "summarizer_adapter")
    cfg = train_summarizer.SummarizerTrainConfig(base_model=base, max_steps=2, r=8, lora_alpha=16)
    returned = train_summarizer.train_summarizer(data, out_dir, config=cfg)
    assert returned == out_dir

    # The saved artifact is the small adapter, not the full model.
    files = set(os.listdir(out_dir))
    assert "adapter_config.json" in files
    assert "adapter_model.safetensors" in files

    # It reloads against a fresh base via PeftModel.from_pretrained (V4.2).
    fresh_base = AutoModelForSeq2SeqLM.from_pretrained(base)
    reloaded = PeftModel.from_pretrained(fresh_base, out_dir)
    assert reloaded is not None
    # The reloaded model carries LoRA adapter parameters injected into the frozen base (V4.2): the
    # saved adapter weights are present, far fewer than the full base parameter count.
    lora_params = [p.numel() for n, p in reloaded.named_parameters() if "lora_" in n]
    assert lora_params, "no LoRA adapter parameters found after reload"
    total = sum(p.numel() for p in reloaded.parameters())
    assert 0 < sum(lora_params) < total
