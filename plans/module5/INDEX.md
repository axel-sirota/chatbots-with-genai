# Module 5: Fine-Tuned Specialists - INDEX

Research status index for Module 5. Owned by /run-research-module.
All 12 per-video research plans are written, verified, and merged. Research focused on the TEACHING
SLICE (the M5 reference app is already built); each plan's app-delta is taken from the built
reference_app/module5 code by exact symbol name.

| id          | slug                              | research plan                    | research | verified | card  | build |
|-------------|-----------------------------------|-----------------------------------|----------|----------|-------|-------|
| m5-v1       | finetuning-peft                   | plans/module5/video_1.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v2       | generalist-wrong-tool             | plans/module5/video_2.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v3       | summarization-data                | plans/module5/video_3.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v4       | finetune-summarizer               | plans/module5/video_4.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v5       | check-summarizer                  | plans/module5/video_5.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v6       | classification-data               | plans/module5/video_6.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v7       | finetune-classifier                | plans/module5/video_7.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v8       | check-classifier                  | plans/module5/video_8.md          | [x]      | [x]      | [x]   | [x]   |
| m5-v9       | delegate-specialists              | plans/module5/video_9.md          | [x]      | [x]      | [x]   | [ ]   |
| m5-v10      | delegation-policy                 | plans/module5/video_10.md         | [x]      | [x]      | [x]   | [ ]   |
| m5-v11      | measure-specialist-vs-generalist  | plans/module5/video_11.md         | [x]      | [x]      | [x]   | [ ]   |
| m5-epilogue | specialists-aws                   | plans/module5/video_epilogue.md   | [x]      | [x]      | [x]   | [ ]   |

## Build note

The Module 5 reference app (reference_app/module5/) is built and green (110 tests; requires the
`datasets`/`peft` packages declared in reference_app/module5/requirements.txt, installed into the
shared venv on 2026-07-09). These research plans drive the COURSE before/after slicing
(/build-module 5) from the built reference app. Module 5 is the fine-tuning module: PEFT/LoRA
fine-tunes a FLAN-T5 summarizer and a DistilBERT classifier as optional specialist slots on
build_medassist, a delegation policy routes trivial/summarize/classify work to them instead of the
generalist model, and video 11 measures specialist vs generalist quality/cost/latency.

## Card note

Cards + transitions were produced by /workflow-plan 5 (plans/module5/tasks/*.card.yaml,
plans/module5/transitions/*.md, both present and validated via load_wave.py: problems=[],
overlaps={}, continuity chain holds v1 through the epilogue). This INDEX.md was reconstructed on
2026-07-09 (missing from the original /workflow-plan 5 run despite the cards/transitions
completing normally) to give /build-module 5 its build-column tracker before starting the build.

## Next step

/build-module 5 slices the course before/after videos FROM the built reference app (sequential
MODULE mode; parallel-safe across modules).
