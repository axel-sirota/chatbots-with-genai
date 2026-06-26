# Transition - Module 8 Epilogue: The HIPAA-Ready MedAssist (E1/E2/E3)

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-epilogue
- slug: hipaa_ready_medassist
- title: The HIPAA-Ready MedAssist (E1/E2/E3)
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_epilogue.md

## Continuity (app artifacts)
This epilogue is config plus compliance controls over the finished Module 8 deployed app. It is NOT an
agent rewrite. before/app == after/app of video_11 byte-for-byte (the deployed brain plus the
terraform stack). The OUT set is the SAME carried-in artifacts PLUS the in-account delta this video adds.

- app_artifact_in (carried IN, must already exist in before/app, verified present in reference_app/module8/medassist):
  chat, chat_with_tools, public_retrieve, retrieve, get_index, set_index, _model_string, build_agent,
  run_agent, classify, load_classifier, audit_handler, audit_context, get_settings, Settings,
  DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, respond, terraform/alb.tf, terraform/secrets.tf,
  terraform/iam.tf, terraform/monitoring.tf, terraform/backend.tf

- app_artifact_out (produced OUT = the SAME artifacts above, PLUS the delta this video builds):
  bedrock_retrieve (new medassist/rag/bedrock_kb.py), the "bedrock" branch in public_retrieve,
  classify_remote (new medassist/specialists/sagemaker_classifier.py), the endpoint branch in classify,
  config additions bedrock_kb_id / classifier_endpoint / aws_region (DEFAULT_MODEL_ID settable to a
  bedrock/... string), and Terraform terraform/kms.tf, the HTTPS 443 listener added to terraform/alb.tf,
  terraform/cloudtrail.tf, the scoped sagemaker:InvokeEndpoint added to terraform/iam.tf, and
  terraform/HIPAA_CHECKLIST.md. No agent / routing / policy / memory / guardrail / trace body is rewritten.

DISCREPANCY NOTE (plan vs reference code): the OUT delta above is NOT yet present anywhere in
reference_app/module8/ (no bedrock_kb.py, no sagemaker_classifier.py, no "bedrock" branch, no
bedrock_kb_id / classifier_endpoint / aws_region in config.py, no kms.tf / cloudtrail.tf /
HIPAA_CHECKLIST.md / 443 listener / sagemaker:InvokeEndpoint in terraform). This is EXPECTED: the
Module 8 DoD section 7 ("Not in this pass") states the epilogue app/infra code is not built in the
reference-app pass. The reference app is the IN baseline only. The OUT set above is therefore the BUILD
TARGET this video produces, taken from the research plan's "produced OUT" set and the DoD epilogue rows
VE1.0 / VE2.1 / VE2.2 / VE3.1 / VE3.2 / VE3.3; build it per the plan's App Delta and AFTER-fill cells.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/epilogue/before/
- module_8/epilogue/after/
- plans/module8/epilogue/diagrams/

## What to do
1. Read plans/module8/video_epilogue.md fully (it is the cell-by-cell skeleton, the App Delta, the
   slides outline, and the 3 diagram index entries).
2. Run /build-video epilogue in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation plus the AI-tells scan at every batch boundary.
3. before/app is the finished Module 8 deployed app (== video_11 after/app). after/app adds ONLY the
   three config seams pointed at AWS plus the compliance controls: medassist/rag/bedrock_kb.py
   (bedrock_retrieve), the "bedrock" branch in public_retrieve, medassist/specialists/sagemaker_classifier.py
   (classify_remote), the endpoint branch in classify, the config additions, and the Terraform
   kms.tf / HTTPS listener / cloudtrail.tf / scoped sagemaker:InvokeEndpoint / HIPAA_CHECKLIST.md.
   Each new retrieval/classifier path returns the SAME contract the existing one returns, so routing,
   the grounding policy, mem0, and the agent graph do not change.
4. Build the concept notebook (before = bare # None teaching cells at Cells 9, 11, 15, 17, 21, 23;
   after = filled + runnable per the AFTER-fill blocks) and the 8-slide before/slides deck per the plan.

## Self-verify before reporting done
- before/app == video_11 after/app byte-for-byte (the carried-in deployed brain plus the terraform stack).
- after/app imports and smoke-runs with boto3 + Bedrock + SageMaker + the AWS/Terraform CLIs mocked;
  no external model/retrieval endpoint is reached.
- after/app produces the app_artifact_out delta by exact name: bedrock_retrieve, classify_remote, the
  "bedrock" branch in public_retrieve, the endpoint branch in classify, config bedrock_kb_id /
  classifier_endpoint / aws_region, and terraform kms.tf / the 443 HTTPS listener / cloudtrail.tf / the
  scoped sagemaker:InvokeEndpoint / HIPAA_CHECKLIST.md.
- Beat 4 of every concept references the app_artifact_in by EXACT name (config.model_id / _model_string;
  public_retrieve / retrieval_source / get_settings; classify / classifier_endpoint; audit_handler /
  build_agent; terraform secrets.tf / alb.tf / iam.tf / monitoring.tf) and never reinvents the agent.
- before notebook teaching cells are bare # None; setup cells (install boto3 + langchain-aws, imports,
  AWS creds via getpass, both AWS_REGION_NAME and AWS_DEFAULT_REGION) are fully runnable in both notebooks.
- after notebook: every # None filled and runnable; before/after notebooks have cell-for-cell parity.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- Datasets referenced from assets/medical_textbooks/, never copied into the app or the image.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. The orchestrator commits.
- Sequential tool calls only. Never delete outside your owned files; create only.
