"""medassist.specialists.summarizer - isolated summarizer inference (Module 5 v5).

Load the LoRA summarizer trained in v4 (the base FLAN-T5 plus the saved adapters) and summarize a
medical passage. This is the specialist checked on its own (v5) before the agent delegates to it (v9).

Loading follows the validated PEFT inference path:
    base  = AutoModelForSeq2SeqLM.from_pretrained(base_model)
    model = PeftModel.from_pretrained(base, adapter_dir)
then model.generate(...) and tokenizer.decode(..., skip_special_tokens=True).

The loaded model is cached per (base_model, adapter_dir) so repeated calls do not reload the weights.
No live provider call is involved (a local seq2seq model); the unit layer tiny-trains an adapter and
asserts summarize returns a string.
"""

from __future__ import annotations

from medassist.specialists.data_summ import SUMM_PREFIX

# Cache of loaded (tokenizer, model) keyed by (base_model, adapter_dir) so inference does not reload.
_LOADED: dict[tuple[str, str], tuple] = {}


def load_summarizer(adapter_dir: str, base_model: str = "google/flan-t5-small") -> tuple:
    """Load the LoRA summarizer (tokenizer, model) from a saved adapter dir, cached.

    Returns (tokenizer, model) where model is a PeftModel wrapping the frozen base with the trained
    adapters. Cached per (base_model, adapter_dir).
    """
    key = (base_model, adapter_dir)
    if key in _LOADED:
        return _LOADED[key]

    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForSeq2SeqLM.from_pretrained(base_model)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    _LOADED[key] = (tokenizer, model)
    return _LOADED[key]


def summarize(
    text: str,
    adapter_dir: str,
    base_model: str = "google/flan-t5-small",
    max_new_tokens: int = 64,
    min_new_tokens: int = 4,
) -> str:
    """Summarize a medical passage with the fine-tuned LoRA summarizer; return the summary string.

    Loads the adapter (cached), prepends the T5 task prefix, runs model.generate, and decodes the
    output with skip_special_tokens=True. min_new_tokens keeps the decoder from emitting an empty
    sequence (a real concern with a lightly trained adapter). A local model, so no live provider call.
    """
    import torch

    tokenizer, model = load_summarizer(adapter_dir, base_model=base_model)
    inputs = tokenizer(SUMM_PREFIX + text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
