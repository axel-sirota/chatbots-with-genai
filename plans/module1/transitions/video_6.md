# Transition: Module 1, Video 6 (file-search)

You are a build agent working in your OWN git worktree. Build ONLY this video. Touch ONLY the files
this video owns. Do not push, do not merge, do not switch branches. The master merges.

## What to build

- Video: 6, slug `file-search`, title "Video 6: Build a Simple File Search over the Medical Files"
- Research plan (your full spec, read it first): `plans/module1/video_6.md`
- sub_folders: `[app, notebooks, slides]`
  - `before/app/`: byte-identical to Video 5's `after/app/` (`medassist_app` + `web_search`).
  - `after/app/`: the same app plus a `file_search` function over the MedQA corpus (the seed for
    RAG). Use the validated FAISS recipe from the plan: sentence-transformers all-MiniLM-L6-v2
    (384d), recursive chunks (~500 char / 100 overlap, or reuse the HF 1000-char chunks),
    faiss.normalize_L2 + IndexFlatIP for cosine, metadata store (id/title), retrieve k=10 then top
    3-5.
  - `before/notebooks/` + `after/notebooks/`: concept notebook unsolved + solved, cell-for-cell.
  - `before/slides/`: the concept deck.

## Corpus

- MedQA 18-textbook set, referenced from the gitignored `assets/medical_textbooks/` (raw .txt never
  committed). Learner load path is the HF mirror `MedRAG/textbooks` (Xiong et al. 2024,
  arXiv:2402.13178). The corpus is symlinked into your worktree at `assets/` by `worktree.sh`.

## App artifact continuity

- app_artifact_in:  `[medassist_app, web_search]`  (== Video 5 `app_artifact_out`)
- app_artifact_out: `[medassist_app, web_search, file_search]`
- Beat 4 must reference `medassist_app` and `web_search` by exact name.

## Files you own (touch ONLY these)

- `module_1/video_6/before/`
- `module_1/video_6/after/`
- `plans/module1/video_6/diagrams/`

## How to run

Run `/build-video 6` in BLANKET-GO mode (autonomous: straight through, no human 5-cell checkpoints),
but still run validation and the AI-tells scan at every batch boundary.

## Self-verify before reporting done

- `before/app/` equals Video 5 `after/app/` byte-for-byte.
- AI-tells clean. before teaching cells bare `# None`; setup cells runnable. after every `# None`
  filled + runnable; before/after cell-for-cell parity.
- `after/app/` imports and smoke-runs; `file_search` exists by exact name.
- The corpus is referenced from `assets/`, never copied into `after/app/`.
- Each concept has all 4 beats + a diagram placeholder.

## Hard rules

- Sequential tool calls only.
- Create and commit only; never delete outside your owned files. No `rm` of anything you did not
  create in this worktree. Use absolute worktree paths.
- Zero AI-tells in authored content.
