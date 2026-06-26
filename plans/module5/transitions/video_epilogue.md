# Transition - Module 5 Epilogue: Serve the Specialists Inside AWS

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m5-epilogue
- slug: specialists-aws
- title: Serve the Specialists Inside AWS
- research plan (read it first, it is the cell-by-cell skeleton): plans/module5/video_epilogue.md

## Continuity (app artifacts)
- app_artifact_in:  [summarize, load_summarizer, classify, load_classifier, LABELS, train_summarizer,
  train_classifier, specialist_tools, build_medassist, run_medassist, default_tools, delegation_policy,
  route_source, compare_specialists, get_settings, DEFAULT_MODEL_ID, respond]
  (carried IN from video_11 after/app: the two fine-tuned specialists and their training entry points,
  the integrated agent that wires them in through specialist_tools, the delegation policy, the source
  router, the v11 DeepEval comparison, config, and the Gradio respond seam)
- app_artifact_out: [summarize, load_summarizer, classify, load_classifier, LABELS, train_summarizer,
  train_classifier, specialist_tools, build_medassist, run_medassist, default_tools, delegation_policy,
  route_source, compare_specialists, get_settings, DEFAULT_MODEL_ID, respond,
  merge_summarizer_for_bedrock, import_summarizer_to_bedrock, bedrock_summarize,
  deploy_classifier_to_sagemaker, sagemaker_classify, serving_backend, DEFAULT_SPECIALIST_BACKEND,
  MEDASSIST_SPECIALIST_BACKEND, bedrock_summarizer_arn, sagemaker_classifier_endpoint, aws_region]
  (the SAME carried-in artifacts PLUS the new medassist/specialists/aws_serving.py functions and the
  config additions; specialist_tools gains a backend branch by name; no specialist inference body
  -- summarize, classify -- and no agent/delegation/routing body is rewritten)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_5/epilogue/before/
- module_5/epilogue/after/
- plans/module5/epilogue/diagrams/

## What to do
1. Read plans/module5/video_epilogue.md fully.
2. Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video_11 after/app byte-for-byte (the two specialists run locally). after/app adds
   medassist/specialists/aws_serving.py (the merge + Bedrock import + invoke_model path for the
   summarizer, the SageMaker deploy + invoke_endpoint path for the classifier, and serving_backend),
   the backend branch in specialist_tools by exact name, and the config additions. Build the concept
   notebook (before = bare # None teaching cells, after = filled + runnable) and the before/slides
   deck exactly per the plan.

## Self-verify before reporting done
- before/app == video_11 after/app byte-for-byte (the carried-in chain holds; do not re-slice or guess).
- after/app imports and smoke-runs; the agent answers with the local backend unchanged.
- after/app produces app_artifact_out by exact name: aws_serving.merge_summarizer_for_bedrock,
  import_summarizer_to_bedrock, bedrock_summarize, deploy_classifier_to_sagemaker, sagemaker_classify,
  serving_backend, plus config DEFAULT_SPECIALIST_BACKEND / MEDASSIST_SPECIALIST_BACKEND /
  bedrock_summarizer_arn / sagemaker_classifier_endpoint / aws_region. summarizer.summarize,
  classifier.classify, build_medassist, run_medassist, delegation_policy, route_source stay untouched.
- Beat 4 of every concept references app_artifact_in by exact name (serving_backend / specialist_backend;
  specialist_tools summarize/classify; summarizer.summarize / classifier.classify; run_medassist) and
  never reinvents the specialists.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (install boto3 + sagemaker, imports, AWS
  creds via getpass, Region) runnable in both notebooks.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app; no model weights committed (the merged
  Safetensors goes to S3, tiny fixtures live under tests/).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_5/epilogue plans/module5/epilogue && git commit.
