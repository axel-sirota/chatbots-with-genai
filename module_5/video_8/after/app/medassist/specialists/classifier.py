"""medassist.specialists.classifier - isolated classifier inference (Module 5 v8).

Load the LoRA classifier trained in v7 (the encoder plus the saved adapters and head) and predict a
label and confidence for a question. This is the specialist checked on its own (v8) before the agent
delegates routing to it (v9, v10).

Loading follows the validated PEFT inference path:
    base  = AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=N, id2label, label2id)
    model = PeftModel.from_pretrained(base, adapter_dir)
then a forward pass, softmax(logits) for the score, and id2label[argmax] for the label.

The loaded model is cached per (encoder, adapter_dir, num_labels). No live provider call is involved
(a local encoder); the unit layer tiny-trains an adapter and asserts classify returns a label + score.
"""

from __future__ import annotations

# Cache of loaded (tokenizer, model, id2label) keyed by (encoder, adapter_dir, num_labels).
_LOADED: dict[tuple[str, str, int], tuple] = {}


def load_classifier(
    adapter_dir: str,
    labels: list[str],
    encoder: str = "distilbert-base-uncased",
) -> tuple:
    """Load the LoRA classifier (tokenizer, model, id2label) from a saved adapter dir, cached.

    Returns (tokenizer, model, id2label). Cached per (encoder, adapter_dir, num_labels).
    """
    key = (encoder, adapter_dir, len(labels))
    if key in _LOADED:
        return _LOADED[key]

    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(encoder)
    base = AutoModelForSequenceClassification.from_pretrained(
        encoder,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    _LOADED[key] = (tokenizer, model, id2label)
    return _LOADED[key]


def classify(
    text: str,
    adapter_dir: str,
    labels: list[str],
    encoder: str = "distilbert-base-uncased",
) -> tuple[str, float]:
    """Classify a question with the fine-tuned LoRA classifier; return (label, confidence).

    Loads the adapter (cached), runs a forward pass, softmaxes the logits for the confidence, and
    maps argmax through id2label for the label. A local model, so no live provider call.
    """
    import torch
    import torch.nn.functional as F

    tokenizer, model, id2label = load_classifier(adapter_dir, labels, encoder=encoder)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = F.softmax(logits, dim=-1)[0]
    idx = int(probs.argmax())
    return id2label[idx], float(probs[idx])
