"""medassist.specialists - the Module 5 fine-tuned specialists.

Module 5 fills the OPTIONAL specialist slots the Module 4 agent left open (build_medassist(specialists=))
with two small PEFT/LoRA fine-tuned models:

  - a seq2seq SUMMARIZER (FLAN-T5 + LoRA, TaskType.SEQ_2_SEQ_LM) that condenses retrieved passages,
  - an encoder CLASSIFIER (DistilBERT + LoRA, TaskType.SEQ_CLS) that tags / routes a question.

The package is built up sequentially across the module's videos:
  v2  baseline      -> generalist_baseline()  (the slow/costly generalist to beat)
  v3  data_summ     -> load_summ_data()        (summarization input/target pairs)
  v4  train_summarizer -> train_summarizer()   (LoRA seq2seq, adapters saved)
  v5  summarizer    -> summarize()             (load adapters, summarize a passage)
  v6  data_clf      -> load_clf_data()         (classification text/label pairs + label set)
  v7  train_classifier -> train_classifier()   (LoRA encoder + head, adapters saved)
  v8  classifier    -> classify()              (load adapters, label + confidence)
  v11 compare_eval  -> compare_specialists()   (DeepEval specialist vs generalist)

Importing this package has NO side effects (no model download, no training): the heavy transformers /
peft / datasets imports live INSIDE the functions that need them, so `import medassist` stays clean.
"""

from __future__ import annotations
