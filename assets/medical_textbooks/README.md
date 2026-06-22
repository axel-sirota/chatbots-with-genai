# Medical Textbooks Corpus (MedQA / MedRAG)

This folder holds the medical knowledge corpus MedAssist uses for its retrieval
features (the file-search function in Module 1 Video 6, and the Bedrock Knowledge
Base in the Module 1 epilogue). The raw text files are NOT committed to git. Only
this README and the `.gitignore` are tracked.

## What this corpus is

18 widely used English medical textbooks, the reference set used by the United
States Medical Licensing Examination (USMLE). It originates from the MedQA project
(Jin et al., "What Disease Does This Patient Have?").

The textbooks (English set, ~85 MB total):

- Anatomy_Gray
- Biochemistry_Lippincott
- Cell_Biology_Alberts
- First_Aid_Step1
- First_Aid_Step2
- Gynecology_Novak
- Histology_Ross
- Immunology_Janeway
- InternalMed_Harrison
- Neurology_Adams
- Obstentrics_Williams
- Pathology_Robbins
- Pathoma_Husain
- Pediatrics_Nelson
- Pharmacology_Katzung
- Physiology_Levy
- Psichiatry_DSM-5
- Surgery_Schwartz

## How to obtain it

The corpus is mirrored on Hugging Face, pre-chunked and ready to load:

- Hugging Face dataset: `MedRAG/textbooks`
  (https://huggingface.co/datasets/MedRAG/textbooks)
- ~125,847 chunks, each at most 1000 characters, split with LangChain
  `RecursiveCharacterTextSplitter`. Fields per row: `id`, `title`, `content`,
  `contents` (title + content concatenated, for BM25).

```python
from datasets import load_dataset
ds = load_dataset("MedRAG/textbooks", split="train")
```

The raw plain-text source set (18 `.txt` files) comes from the MedQA release
(https://github.com/jind11/MedQA). Drop the `en/*.txt` files directly into this
folder for local file-search work; they will be ignored by git.

## License and use

- The MedQA code/packaging is MIT licensed (https://github.com/jind11/MedQA).
- The 18 textbooks themselves are COPYRIGHTED source materials, made available
  for research use. The Hugging Face mirror shows no explicit license tag.
- Because of this, the raw text is NEVER committed to this repository and is NEVER
  redistributed by it. Learners load the corpus from the Hugging Face mirror above.

## Citation

Xiong et al. 2024, "Benchmarking Retrieval-Augmented Generation for Medicine",
arXiv:2402.13178 (https://arxiv.org/abs/2402.13178).
