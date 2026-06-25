"""medassist.specialists.train_classifier - fine-tune the classifier with LoRA (Module 5 v7).

The second of the two fine-tuning shapes: an ENCODER (DistilBERT) with a classification head, adapted
with LoRA (TaskType.SEQ_CLS). The encoder body is frozen; the LoRA adapters on the attention q/v
projections train, and PEFT keeps the new classification head trainable too (its modules_to_save for
SEQ_CLS), since the head is randomly initialized and must be learned. The result is saved as an
adapter artifact (adapter_config.json + adapter_model.safetensors, plus the saved head) that reloads
against a fresh base via PeftModel.from_pretrained.

Validated 2026-06-24 against peft 0.19.1 + transformers 5.12.1:
  - AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=N, id2label, label2id).
  - LoraConfig(task_type=TaskType.SEQ_CLS, target_modules=["q_lin","v_lin"], r=8, lora_alpha=16,
    lora_dropout=0.1) then get_peft_model. peft 0.19 does not auto-infer target_modules for
    distilbert, so the attention lin names are given explicitly.
  - transformers 5.x TrainingArguments use `eval_strategy` (not evaluation_strategy) and `use_cpu`
    (not no_cuda); the smoke path passes report_to=[], save_strategy="no", and a few max_steps.

The unit layer SMOKE-TRAINS on a tiny fixture for a few steps and asserts the adapter saves + reloads;
it is NOT a full GPU training run. Pass encoder="distilbert-base-uncased" for the smoke fixture.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ClassifierTrainConfig:
    """LoRA + training knobs for the classifier. Defaults are the smoke-train fixture settings."""

    encoder: str = "distilbert-base-uncased"
    target_modules: tuple = ("q_lin", "v_lin")
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    learning_rate: float = 1e-3
    per_device_train_batch_size: int = 2
    num_train_epochs: float = 1.0
    max_steps: int = 0  # >0 caps training to a few steps (smoke-train); 0 uses num_train_epochs.


def train_classifier(
    data, labels: list[str], out_dir: str, config: ClassifierTrainConfig | None = None
) -> str:
    """Fine-tune an encoder classifier with LoRA adapters + head and save them to out_dir.

    data is a tokenized HF Dataset from specialists.data_clf.load_clf_data(tokenizer=...). labels is
    the explicit label set (its length is num_labels and it builds id2label / label2id for the head).
    The encoder is loaded with a classification head and wrapped with a SEQ_CLS LoRA config (encoder
    frozen, adapters + head trainable); a Trainer runs trainer.train(); model.save_pretrained(out_dir)
    writes the adapter artifact (adapters + saved head). Returns out_dir.

    Reload the result with:
        base = AutoModelForSequenceClassification.from_pretrained(config.encoder, num_labels=len(labels))
        model = PeftModel.from_pretrained(base, out_dir)
    """
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    cfg = config or ClassifierTrainConfig()
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.encoder,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        target_modules=list(cfg.target_modules),
        r=cfg.r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
    )
    model = get_peft_model(model, lora)
    # Confirms only the adapters + head train (encoder body frozen). Printed for the on-camera read.
    model.print_trainable_parameters()

    collator = DataCollatorWithPadding(tokenizer)

    args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps if cfg.max_steps > 0 else -1,
        learning_rate=cfg.learning_rate,
        report_to=[],
        use_cpu=True,
        save_strategy="no",
        logging_steps=1,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=data,
        data_collator=collator,
    )
    trainer.train()

    model.save_pretrained(out_dir)
    return out_dir
