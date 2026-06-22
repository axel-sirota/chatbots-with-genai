# 01 - Repo Structure (for recording)

This is the structure of the repo as it serves a recorded course. See `diagrams/artifact-model.mmd`.

## The canonical tree

```
chatbots-with-genai/
  CLAUDE.md                                  the authoritative model + house rules
  new_version/plans/MedAssist_Module_<N>.md  source design (upstream, human-authored)
  plans/
    CORE_TECHNOLOGIES_AND_DECISIONS.md       the course manifest (read first by every command)
    module<N>/
      INDEX.md                               per-module status index (research/verified/card/build)
      video_<K>.md                           per-video build plan (the research output)
      video_<K>/diagrams/<slug>.mmd          per-video Mermaid diagrams (built by /build-diagrams)
      tasks/video_<K>.card.yaml              per-video task card (built by /workflow-plan, GATE 2)
  assets/
    medical_textbooks/                       shared corpus, gitignored (raw text never committed)
  module_<N>/
    video_<K>/
      before/
        app/                                 full runnable copy == prior video after/app
        notebooks/                           concept notebook, UNSOLVED (teaching cells bare # None)
        slides/                              HTML concept deck (presented, not filled)
      after/
        app/                                 full runnable copy, after this video's work
        notebooks/                           same notebook, SOLVED (every # None filled, runnable)
    epilogue/
      before/                                the module's app on OpenAI
      after/                                 the same app migrated to Bedrock
```

## The full-copy rule (and its one exception)

The app is a FULL copy in every `before/` and `after/`, so any video folder runs on its own.

> `before/app` of video K is byte-identical to `after/app` of video K-1.

Copy it with `cp -R`; never retype it. This is the app spine: the only state that flows across
videos.

The ONE exception is data. Datasets and corpora are large, so they live ONCE at `assets/` and are
referenced by the apps, not copied per video. Code is always copied; data is shared.

## The sub_folders rule

A video has only the sub-folders it uses. It omits any it does not.

- A demo/slide-only video (e.g. video 1, the finished-product tour) has only `before/slides/`.
- A pure app-wiring video has only `app/` (no notebooks, no slides).
- There is NEVER an `after/slides/`. Slides are presented, not filled in, so they have no after copy.

Each video declares its sub_folders in its plan and (later) its card. The build creates only the
declared folders.

## Notebook rules (unsolved vs solved)

- `before/notebooks/` teaching cells are a bare `# None` (the maximum blank canvas). No
  `# YOUR CODE`, no tiers, no signature-only stubs. Setup cells (pip install, imports, key load)
  are ALWAYS fully runnable in both before and after; only the conceptual/teaching code is `# None`.
- `after/notebooks/` is the SAME notebook cell for cell, with every `# None` filled and runnable.
  It is the instructor's on-camera fill reference.
- Concept notebooks are diagram-first: a Mermaid diagram explains the concept before any code.

See [02-SKELETON-STRATEGY.md](02-SKELETON-STRATEGY.md) for why the `# None` cell is the heart of the
recording model.

## The gitignored corpus pattern

`assets/medical_textbooks/` is tracked as a folder but its contents are not committed. The pattern,
in `assets/medical_textbooks/.gitignore`:

```
*
!.gitignore
!README.md
```

One file does both jobs: it keeps the folder in git and ignores everything dropped into it except
itself and the README. The committed `README.md` documents provenance, the 18 titles, the Hugging
Face mirror (`MedRAG/textbooks`) as the learner load path, and the license note (MedQA packaging is
MIT; the textbooks are copyrighted, research-use only; never redistributed by this repo). The raw
`.txt` corpus is present locally for building but never committed.

## Plans vs artifacts

Keep the two straight:

- `plans/module<N>/...` holds the PLAN of the course (research output, cards, index, diagram
  sources). It is the specification.
- `module_<N>/...` holds the ARTIFACTS (the actual app, notebooks, slides). It is the product.

Research and audit work in `plans/`. Build works in `module_<N>/`.
