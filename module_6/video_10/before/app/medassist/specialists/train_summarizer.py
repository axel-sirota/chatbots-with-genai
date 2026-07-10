"""medassist.specialists.train_summarizer - fine-tune the summarizer with LoRA (Module 5 v4).

The first of the two fine-tuning shapes: a SEQ2SEQ model (FLAN-T5) adapted with LoRA. The base model
is frozen; only the small LoRA adapter matrices on the attention q/v projections train. The result is
saved as an adapter artifact (adapter_config.json + adapter_model.safetensors) that reloads against a
fresh base via PeftModel.from_pretrained.

Validated 2026-06-24 against peft 0.19.1 + transformers 5.12.1:
  - LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q","v"], r=16, lora_alpha=32,
    lora_dropout=0.05, bias="none") then get_peft_model(base, config). peft 0.19 does not auto-infer
    target_modules, so they are named explicitly (T5 attention exposes q and v projections).
  - transformers 5.x TrainingArguments use `eval_strategy` (not evaluation_strategy) and `use_cpu`
    (not no_cuda); the smoke path passes report_to=[], save_strategy="no", and a few max_steps.
  - DataCollatorForSeq2Seq(tokenizer, model, label_pad_token_id=-100) pads inputs and labels.

The unit layer SMOKE-TRAINS on a tiny fixture for a few steps and asserts the adapter saves + reloads;
it is NOT a full GPU training run. Pass base="google/flan-t5-small" for the smoke fixture.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SummarizerTrainConfig:
    """LoRA + training knobs for the summarizer. Defaults are the smoke-train fixture settings."""

    base_model: str = "google/flan-t5-small"
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 1e-3
    per_device_train_batch_size: int = 2
    num_train_epochs: float = 1.0
    max_steps: int = 0  # >0 caps training to a few steps (smoke-train); 0 uses num_train_epochs.


def train_summarizer(data, out_dir: str, config: SummarizerTrainConfig | None = None) -> str:
    """Fine-tune a FLAN-T5 summarizer with LoRA adapters and save them to out_dir.

    data is a tokenized HF Dataset from specialists.data_summ.load_summ_data(tokenizer=...). The base
    seq2seq model is loaded and wrapped with a SEQ_2_SEQ_LM LoRA config (base frozen, adapters
    trainable); a Seq2SeqTrainer runs trainer.train(); model.save_pretrained(out_dir) writes the
    adapter artifact. Returns out_dir.

    The base is frozen and only the adapters train, which print_trainable_parameters() confirms (a
    small fraction). Reload the result with:
        base = AutoModelForSeq2SeqLM.from_pretrained(config.base_model)
        model = PeftModel.from_pretrained(base, out_dir)
    """
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    cfg = config or SummarizerTrainConfig()

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.base_model)

    lora = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        target_modules=["q", "v"],
        r=cfg.r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora)
    # Confirms only the adapters train (base frozen). Printed for the on-camera read.
    model.print_trainable_parameters()

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)

    args = Seq2SeqTrainingArguments(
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

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=data,
        data_collator=collator,
    )
    trainer.train()

    model.save_pretrained(out_dir)
    return out_dir
