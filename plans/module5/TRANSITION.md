# Module 5 build brief (TRANSITION)

## Module identity

- Module number: 5
- Title: Fine-Tuning Specialists with PEFT/LoRA (the MedAssist summarizer + classifier specialists)
- Worktree: wf/module_5  (absolute: /Users/axelsirota/repos/chatbots-with-genai/wf/module_5)
- Branch: module_5
- Video count: 11 numbered videos plus 1 epilogue (12 build units total)

This module fills the optional specialist slots Module 4 left open. It fine-tunes two small
specialists with PEFT/LoRA (a seq2seq FLAN-T5 summarizer and an encoder classifier), checks each in
isolation, teaches the integrated agent to delegate the right task to the right specialist, and
proves with DeepEval numbers that they earned their place. Gradio stays the live front end
throughout. The course before/after materials are SLICED from the built reference_app/module5; this
brief never builds app code by hand.

## How to read this brief

Each video K below lists: id, slug, title, the card sub_folders, the app artifact carried in then
out (app_artifact_in to app_artifact_out from the card), and the DoD declared files/symbols that
define this video's delta (the exact set slice_gate.py checks). Paths under declared files are
relative to medassist/ inside the sliced app. The build runs the videos strictly in the order shown.

## The ordered video list

### Video 1 (genesis, slides-only)
- id: m5-v1
- slug: finetuning-peft
- title: Fine-Tuning and PEFT
- sub_folders: slides
- app carry: in == out (NO APP DELTA: before/app == after/app == finished Module 4 app)
- DoD declared files: (none)
- DoD declared symbols: (none)
- note: concept-only deck (fine-tuning, PEFT/LoRA, seq2seq vs encoder-classifier shapes). No app, no
  notebooks, no after side. This is the module-opener; prev=0.

### Video 2
- id: m5-v2
- slug: generalist-wrong-tool
- title: When the Generalist Is the Wrong Tool
- sub_folders: app, notebooks, slides
- app carry: in [build_medassist, chat, budget, route_source, respond, config] to out
  [specialists package, generalist_baseline, TaskResult]
- DoD declared files: specialists/__init__.py, specialists/baseline.py, tests/unit/test_baseline.py
- DoD declared symbols: generalist_baseline, TaskResult
- note: adds the generalist baseline to beat (felt pain: the generalist is slow and costly on
  summarize plus classify). This is the genesis APP video of the module (v1 had no app), so
  before/app[2] is the finished Module 4 app sliced from the reference app.

### Video 3
- id: m5-v3
- slug: summarization-data
- title: Prepare the Summarization Data
- sub_folders: app, notebooks, slides
- app carry: in [generalist_baseline, TaskResult, specialists, chat, build_medassist, config] to out
  [load_summ_data, SUMM_PREFIX]
- DoD declared files: specialists/data_summ.py, tests/unit/test_data_summ.py
- DoD declared symbols: load_summ_data, SUMM_PREFIX

### Video 4
- id: m5-v4
- slug: finetune-summarizer
- title: Fine-Tune the Summarizer with LoRA
- sub_folders: app, notebooks, slides
- app carry: in [load_summ_data, SUMM_PREFIX, specialists, build_medassist, config] to out
  [train_summarizer, SummarizerTrainConfig, summarizer adapter artifact]
- DoD declared files: specialists/train_summarizer.py, tests/unit/test_train_summarizer.py
- DoD declared symbols: train_summarizer, SummarizerTrainConfig

### Video 5
- id: m5-v5
- slug: check-summarizer
- title: Check the Summarizer on Its Own
- sub_folders: app, notebooks, slides
- app carry: in [train_summarizer, SummarizerTrainConfig, load_summ_data, SUMM_PREFIX,
  build_medassist, config] to out [summarize, load_summarizer]
- DoD declared files: specialists/summarizer.py, tests/unit/test_summarizer.py
- DoD declared symbols: summarize, load_summarizer

### Video 6
- id: m5-v6
- slug: classification-data
- title: Prepare the Classification Data
- sub_folders: app, notebooks, slides
- app carry: in [summarize, train_summarizer, load_summ_data, specialists, route_source,
  build_medassist, config] to out [load_clf_data, LABELS, ID2LABEL, LABEL2ID]
- DoD declared files: specialists/data_clf.py, tests/unit/test_data_clf.py
- DoD declared symbols: load_clf_data, LABELS, ID2LABEL, LABEL2ID

### Video 7
- id: m5-v7
- slug: finetune-classifier
- title: Fine-Tune the Classifier with LoRA
- sub_folders: app, notebooks, slides
- app carry: in [load_clf_data, LABELS] to out [train_classifier, ClassifierTrainConfig]
- DoD declared files: specialists/train_classifier.py, tests/unit/test_train_classifier.py
- DoD declared symbols: train_classifier, ClassifierTrainConfig

### Video 8
- id: m5-v8
- slug: check-classifier
- title: Check the Classifier on Its Own
- sub_folders: app, notebooks, slides
- app carry: in [train_classifier, ClassifierTrainConfig, load_clf_data, LABELS, ID2LABEL,
  route_source, build_medassist, config] to out [classify, load_classifier]
- DoD declared files: specialists/classifier.py, tests/unit/test_classifier.py
- DoD declared symbols: classify, load_classifier

### Video 9
- id: m5-v9
- slug: delegate-specialists
- title: Delegate to the Specialists from the Agent
- sub_folders: app, notebooks, slides
- app carry: in [classify, load_classifier] to out [specialist_tools registered into the agent]
- DoD declared files: specialists/specialist_tools.py, agent/medassist.py, tests/unit/test_specialist_tools.py
- DoD declared symbols: specialist_tools
- note: registers summarize and classify as structured tools by exact name into the Module 4 tool
  registry, filling the optional specialist slots. agent/medassist.py is MODIFIED (not new); the
  slice is the build_medassist registration delta plus the new specialist_tools module.

### Video 10
- id: m5-v10
- slug: delegation-policy
- title: When to Delegate and to Which Specialist
- sub_folders: app, notebooks, slides
- app carry: in [build_medassist, specialist_tools, summarize, classify, route_source, LABELS, chat,
  run_eval, respond] to out [delegation_policy, DelegationPlan plus internal helpers]
- DoD declared files: agent/delegation.py, tests/unit/test_delegation.py
- DoD declared symbols: delegation_policy, DelegationPlan, _is_trivial, _context_length,
  _SUMMARIZE_MIN_CHARS, _INLINE_CUES

### Video 11 (automated test video)
- id: m5-v11
- slug: measure-specialist-vs-generalist
- title: Did It Help, Measure Specialist vs Generalist
- sub_folders: app, notebooks, slides
- app carry: in [run_eval, EvalCase, EvalReport, generalist_baseline, specialist_tools,
  build_medassist, delegation_policy, config] to out [plus compare_specialists, CompareCase,
  CompareReport, SPECIALIST_CASES]
- DoD declared files: specialists/compare_eval.py, tests/eval/specialist_cases.py, tests/unit/test_compare_eval.py
- DoD declared symbols: compare_specialists, CompareCase, CompareReport, SPECIALIST_CASES
- note: the DeepEval-measured exception (reuses Module 3 rag/eval.run_eval). This is the last
  NUMBERED video; pass --last to slice_gate only on the epilogue, the final build unit.

### Epilogue
- id: m5-epilogue
- slug: specialists-aws
- title: Serve the Specialists Inside AWS
- sub_folders: app, notebooks, slides
- app carry: in [all Module 5 symbols above] to out [plus the AWS serving symbols]
- DoD declared files: specialists/aws_serving.py, config.py, tests/unit/test_aws_serving.py
- DoD declared symbols: merge_summarizer_for_bedrock, import_summarizer_to_bedrock, bedrock_summarize,
  deploy_classifier_to_sagemaker, sagemaker_classify, serving_backend, DEFAULT_SPECIALIST_BACKEND,
  MEDASSIST_SPECIALIST_BACKEND, bedrock_summarizer_arn, sagemaker_classifier_endpoint, aws_region
- note: summarizer goes to Bedrock Custom Model Import (FLAN-T5 is a supported import architecture);
  the encoder classifier is NOT importable, so it is served from a SageMaker endpoint. config-selected
  backend. This is the LAST build unit: run the module-level audit and DoD reconcile after it.

## THE BUILD LOOP (the heart)

Run per video K, in the order above, strictly sequential (one video fully done and audited before
the next starts). Build-level parallelism is forbidden; the only parallelism is BETWEEN modules
(separate worktrees). For each video K:

1. BUILD video K. Run /build-video K in BLANKET-GO mode inside the wf/module_5 worktree
   (autonomous, no human 5-cell checkpoints; validation plus AI-tells scan still run at every batch
   boundary). The build:
   - Slices before/app[K] then after/app[K] from reference_app/module5 per the card diff. before/app
     is carried from after/app[K-1] byte-for-byte (continuity); after/app is before/app PLUS exactly
     this video's DoD delta, the delta files sliced verbatim from the built reference app at this
     video's state.
   - Builds the concept notebook: before with bare # None teaching cells plus fully runnable setup
     (imports, key load), after with every # None filled and cell-for-cell parity with before.
   - If the card's sub_folders includes slides, /build-video MUST delegate to /build-slides 5 K (an
     offline Dometrain Reveal deck: vendored reveal plus embedded diagram PNGs, NO CDN, NO live
     mermaid). before/slides only, never after/slides.
   - Builds ONLY the card's sub_folders for that video. Cleans runtime junk (__pycache__,
     .pytest_cache, .ipynb_checkpoints) before committing.

2. COMMIT video K on branch module_5: build(m5 K): <slug>. The commit is the durable checkpoint and
   the resume point; git is the source of truth, not any agent return value.

3. AUDIT video K AGAINST ITS CARD. Two gates, deterministic first:
   - DRIFT GATE: run slice_gate.py (the deterministic drift-vs-card gate) with the DoD declared files
     and symbols for video K. PASS iff exit 0 AND the printed problems array is EMPTY. Soft notes
     (the slides-only or genesis continuity note, the no-per-video-snapshot checkpoint note) are NOT
     failures.
   - TEACHING-LAYER CHECK: review the committed tree against the card plus the DoD V-rows (only the
     card sub_folders built, no after/slides, notebooks unsolved-then-solved with parity, slides
     offline Dometrain, AI-tells clean). Codex may assist; otherwise audit directly.

4. DECIDE:
   - If video K MATCHES its card (both drift and teaching checks pass), CONTINUE to video K+1.
   - If NOT, STOP at this video. Do not advance: a broken video corrupts every later carry (the next
     before/app would inherit the bad after/app). The history up to the last good video is clean and
     committed; fix the problem and resume from git.

5. Repeat until the LAST build unit (the epilogue). Then the module is done: run one module-level
   audit (slice_gate with --last on the epilogue) plus the DoD-increment reconcile against the
   Module 5 rollup (M5-A through M5-L), and FINISH.

## The continuity rule

- before/app[K] == after/app[K-1] byte-for-byte (runtime artifacts excluded). The app is a sequential
  chain: each video's starting app is the previous video's finished app, never re-sliced or guessed.
- Slides-only videos (video 1) have no app at all, so continuity is vacuous for them. The first app
  video (video 2) has no prior after/app to carry, so its before/app is the finished Module 4 app
  sliced from the reference app at video 2's state.
- The build is sequential WITHIN the module precisely because of this carry. Parallelism is only
  BETWEEN modules, each in its own worktree.

## Resume rule

The last build(m5 K): <slug> commit on branch module_5 is the resume point. Never rebuild a committed
video. To resume after a stop or interruption, find the last build(m5 ...) commit, confirm its audit
passed, and start the BUILD step for the next video in the order above. A committed video is frozen;
only an unbuilt or failed-audit video is worked.
