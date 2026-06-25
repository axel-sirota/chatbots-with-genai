# Module 5 Video epilogue: Serve the Specialists Inside AWS - Cell-by-Cell Plan

slug: `specialists-aws`
sub_folders: [app, notebooks, slides]

## Context

MedAssist at the end of Module 5 has TWO fine-tuned specialists living behind the one integrated
agent. The summarizer is a FLAN-T5 adapted with LoRA (`medassist/specialists/train_summarizer.py`
`train_summarizer()` writes the adapter; `medassist/specialists/summarizer.py` `summarize(text,
adapter_dir, base_model="google/flan-t5-small")` loads it via
`PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(base), adapter_dir)` and
`model.generate(...)`). The classifier is a DistilBERT encoder plus a classification head adapted
with LoRA (`medassist/specialists/train_classifier.py` `train_classifier()`;
`medassist/specialists/classifier.py` `classify(text, adapter_dir, labels,
encoder="distilbert-base-uncased") -> (label, confidence)` over `LABELS = ["local","remote","web"]`
from `medassist/specialists/data_clf.py`). Both are wired into the integrated agent by exact name
through `medassist/agent/medassist.py` `specialist_tools(summarizer_dir, classifier_dir,
classifier_labels=None)` (the structured `@tool("summarize")` and `@tool("classify")` functions) and
`build_medassist(tools=None, specialists=None)`, which fills the Module 4 optional specialist slots.
The same Gradio window from Module 1 is still the front end via `medassist/app.py` `respond`, the
delegation policy lives in `medassist/agent/delegation.py` `delegation_policy()`, and the v11 DeepEval
comparison `medassist/specialists/compare_eval.py` `compare_specialists()` already showed the
specialists beat the generalist on quality and cost.

Both specialists run on the laptop today. This epilogue serves them inside the AWS account, and the
single insight the learner leaves with is this: NOT EVERY MODEL TAKES THE SAME PATH. The FLAN-T5
summarizer is a supported Bedrock Custom Model Import architecture (Flan is an encoder-decoder T5, a
generative family), so its LoRA adapter is MERGED into the base and imported onto Bedrock, then
called through the same model API the agent already uses (`bedrock-runtime` `invoke_model`). The
DistilBERT classifier is a bare encoder plus a classification head, which is NOT a Bedrock-importable
architecture (Custom Model Import supports the generative families Llama, Mistral/Mixtral, Flan,
Granite, not a bare encoder classifier), so it is served from a SageMaker real-time endpoint and the
agent calls it as a tool. Nothing runs on the laptop; nothing leaves the account.

The key insight the learner leaves with: the shape of a model decides where it can be served. A
generative seq2seq adapter merges into a base and rides Bedrock Custom Model Import on the same
on-demand `invoke_model` path the chat model uses; a discriminative encoder + head does not fit that
import surface and is deployed as a managed SageMaker endpoint instead. A new `aws_serving.py`
config switch points `summarize` and `classify` at the in-account backends with one config value
each, and because `specialist_tools` reaches them through the same `summarizer.summarize` /
`classifier.classify` seam by name, the agent graph, the delegation policy, and Gradio do not change.

**Coordination with Video 11**: `before/app` of this epilogue equals `after/app` of video_11
byte-for-byte (the master reconciles this). It carries IN the exact artifacts Module 5 produced:
`medassist.specialists.summarizer.summarize` / `load_summarizer`,
`medassist.specialists.classifier.classify` / `load_classifier`,
`medassist.specialists.data_clf.LABELS`,
`medassist.specialists.train_summarizer.train_summarizer`,
`medassist.specialists.train_classifier.train_classifier`,
`medassist.agent.medassist.specialist_tools` / `build_medassist` / `run_medassist` / `default_tools`,
`medassist.agent.delegation.delegation_policy`,
`medassist.agent.routing.route_source`,
`medassist.specialists.compare_eval.compare_specialists`,
`medassist.config.get_settings` / `DEFAULT_MODEL_ID`,
`medassist.app.respond`. Beat 4 of every concept adds the in-account serving backend keyed by these
exact names; it never reinvents the specialists. `app_artifact_in` of this epilogue equals
`app_artifact_out` of video_11.

**Coordination with Module 6**: this epilogue closes Module 5. Both specialists now run in-account,
each by the path its architecture allows. It names that the same in-account discipline (a model on
Bedrock, a discriminative model on a SageMaker endpoint, both behind the one agent) is what the later
deployment modules build on; it does not build those here.

**Key decisions:**
- **Environment**: local + Google Colab; this epilogue uses AWS through boto3 (the `bedrock` control
  client for the import job, `bedrock-runtime` `invoke_model` for the imported summarizer, and
  `sagemaker-runtime` `invoke_endpoint` for the classifier) and the SageMaker Python SDK
  (`HuggingFaceModel.deploy`) for the endpoint. The heavy steps (the import job, the endpoint deploy)
  are EXPLAINED and shown as the call shape; the app-code delta the learner ships is the
  `aws_serving.py` backend switch, which is what the unit layer tests with boto3 + the SageMaker SDK
  mocked. No console clickops in the teaching cells.
- **LLM**: unchanged on the main answer path (OpenAI via LiteLLM, or Claude on Bedrock from the
  Module 4 epilogue). This epilogue moves the two SPECIALISTS in-account, not the chat model. The
  imported summarizer is called through `bedrock-runtime` `invoke_model` against the imported model
  ARN; on-demand throughput.
- **Library choices**: peft (`merge_and_unload()` + `save_pretrained()` writes the merged Safetensors
  weights, already pinned 0.19.x) + boto3 (`!pip install -q -U boto3`, the `bedrock`,
  `bedrock-runtime`, and `sagemaker-runtime` clients; ships in 1.43.x) + sagemaker
  (`!pip install -q -U sagemaker`, the `HuggingFaceModel` deploy SDK). The app's transformers / peft /
  torch / langgraph / gradio are unchanged for the local path and the non-AWS build.
- **Credentials / region**: boto3 and the SageMaker SDK read `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY`, and the Region from the environment (boto3 reads `AWS_DEFAULT_REGION`).
  Keep the getpass habit from the OpenAI key, applied to the AWS credentials. Custom Model Import is
  available in us-east-1, us-east-2, us-west-2, and eu-central-1; pick a covered Region for the HIPAA
  path. Do NOT pass an `api_key` for AWS; it breaks the AWS credential chain.
- **Dataset / source choices**: no new dataset. The two saved LoRA adapter dirs from v4 / v7 are the
  inputs; the summarizer adapter is merged into `google/flan-t5-base` and the classifier adapter into
  `distilbert-base-uncased`. Tiny fixtures live under `tests/`; no model weights are committed.
- **App artifact**: carried IN = [summarize, load_summarizer, classify, load_classifier, LABELS,
  train_summarizer, train_classifier, specialist_tools, build_medassist, run_medassist, default_tools,
  delegation_policy, route_source, compare_specialists, get_settings, DEFAULT_MODEL_ID, respond];
  produced OUT = the SAME artifacts PLUS new `medassist/specialists/aws_serving.py`
  (`merge_summarizer_for_bedrock`, `import_summarizer_to_bedrock`, `bedrock_summarize`,
  `deploy_classifier_to_sagemaker`, `sagemaker_classify`, `serving_backend`) and config additions
  (`DEFAULT_SPECIALIST_BACKEND` / `MEDASSIST_SPECIALIST_BACKEND`, `bedrock_summarizer_arn`,
  `sagemaker_classifier_endpoint`, `aws_region`). No specialist inference body
  (`summarizer.summarize`, `classifier.classify`), no agent/tool/delegation/routing body is rewritten.
- **Diagram index** (one entry per concept, diagrams are the primary teaching device):
  - Diagram slug: `two_specialists_one_account.mmd`
  - Diagram path: `plans/module5/video_epilogue/diagrams/two_specialists_one_account.mmd`
  - Description: two columns. LEFT "on the laptop today" (what Module 5 built): the one integrated
    agent (`run_medassist` -> graph -> `specialist_tools` -> `summarizer.summarize` /
    `classifier.classify`) reaches BOTH specialists, but both LoRA models load and run on the laptop
    (a `flan-t5` adapter and a `distilbert` adapter loaded with `PeftModel.from_pretrained`). RIGHT
    "in your AWS account" (this epilogue): the SAME agent and the SAME two `@tool`s, but `summarize`
    now calls a Bedrock imported model and `classify` now calls a SageMaker endpoint; a trust boundary
    box labeled "your AWS account" wraps Bedrock, SageMaker, S3, and the model artifacts. Annotate
    that ONLY the serving backend changed: the agent graph, `specialist_tools`, the delegation policy,
    and Gradio boxes are identical on both sides.
  - Diagram slug: `model_shape_decides_the_path.mmd`
  - Diagram path: `plans/module5/video_epilogue/diagrams/model_shape_decides_the_path.mmd`
  - Description: a decision split keyed on model SHAPE. TOP: the FLAN-T5 summarizer (encoder-decoder,
    a generative seq2seq family = Flan) -> "merge the LoRA adapter into the base"
    (`PeftModel.from_pretrained(...).merge_and_unload()` then `save_pretrained` to Safetensors) ->
    upload to S3 -> `bedrock` `create_model_import_job` (Custom Model Import supports Llama, Mistral,
    Flan, Granite) -> an imported model ARN called with `bedrock-runtime` `invoke_model` (on-demand).
    BOTTOM: the DistilBERT classifier (a bare encoder + classification HEAD, discriminative, NOT a
    supported import architecture) -> "X Custom Model Import" -> instead deploy a SageMaker real-time
    endpoint (`HuggingFaceModel.deploy`) -> call it with `sagemaker-runtime` `invoke_endpoint`.
    Annotate the rule: Custom Model Import takes generative decoder / seq2seq families; a bare encoder
    classifier does not fit that surface, so it is a managed endpoint. The shape of the model decides
    the path.
  - Diagram slug: `one_config_switch_in_account.mmd`
  - Diagram path: `plans/module5/video_epilogue/diagrams/one_config_switch_in_account.mmd`
  - Description: the config seam that absorbs the swap, plus the boundary. SEAM (top):
    `config.specialist_backend` (`"local"` or `"aws"`) selects what `aws_serving.serving_backend`
    returns; `specialist_tools`' `summarize` / `classify` call `aws_serving.bedrock_summarize` /
    `aws_serving.sagemaker_classify` on `"aws"` and fall through to `summarizer.summarize` /
    `classifier.classify` on `"local"`, returning the SAME string contract so the agent graph and
    `delegation_policy` do not change. BOUNDARY (bottom): a trust boundary around Bedrock (the imported
    summarizer), SageMaker (the classifier endpoint), S3, and the merged artifacts, labeled "your AWS
    account"; the arrow to the laptop is crossed out. Labels: both specialists run in-account; Bedrock
    and SageMaker are HIPAA eligible under a signed AWS BAA in a covered Region; encrypt at rest with
    KMS; reach the services over VPC endpoints / PrivateLink so PHI stays off the public network;
    scope the IAM roles least-privilege (the import job role to the S3 prefix, the endpoint role to the
    model); CloudTrail for the audit trail. This is the in-account boundary VE.3 documents.

## App Delta

What `before/app/` already contains (== video_11 `after/app/`, byte-for-byte):
- `medassist/specialists/summarizer.py` - `load_summarizer(adapter_dir, base_model="google/flan-t5-small")`,
  `summarize(text, adapter_dir, base_model=..., max_new_tokens=64, min_new_tokens=4) -> str` (loads the
  LoRA adapter, prepends `SUMM_PREFIX`, `model.generate`, decodes).
- `medassist/specialists/classifier.py` - `load_classifier(adapter_dir, labels,
  encoder="distilbert-base-uncased")`, `classify(text, adapter_dir, labels, encoder=...) -> (label,
  confidence)` (forward pass, softmax, `id2label[argmax]`).
- `medassist/specialists/data_clf.py` - `LABELS = ["local","remote","web"]`, `load_clf_data()`.
- `medassist/specialists/train_summarizer.py` - `train_summarizer(data, out_dir, config=None)` (LoRA
  SEQ_2_SEQ_LM on FLAN-T5, `model.save_pretrained(out_dir)` writes the adapter).
- `medassist/specialists/train_classifier.py` - `train_classifier(data, labels, out_dir, config=None)`
  (LoRA SEQ_CLS on DistilBERT, head kept via `modules_to_save`, adapter saved).
- `medassist/agent/medassist.py` - `specialist_tools(summarizer_dir, classifier_dir,
  classifier_labels=None)` (the `@tool("summarize")` / `@tool("classify")` wrappers calling
  `summarizer_mod.summarize` / `classifier_mod.classify`), `build_medassist(tools=None,
  specialists=None)`, `run_medassist(user_message)`, `default_tools()`.
- `medassist/agent/delegation.py` - `delegation_policy(question, context)`.
- `medassist/agent/routing.py` - `route_source(question)`.
- `medassist/specialists/compare_eval.py` - `compare_specialists(cases)`.
- `medassist/config.py` - `get_settings()` returns `Settings(model_id, ..., retrieval_source, ...)`;
  `DEFAULT_MODEL_ID = "openai/gpt-4o-mini"` (overridable via `MEDASSIST_MODEL_ID`).
- `medassist/app.py` - `respond(message, history)` drives `run_medassist`; the Gradio UI; no
  auto-launch on import.

What `after/app/` must add this video (two in-account serving backends, no specialist/agent rewrite):
- New `medassist/specialists/aws_serving.py`:
  - `merge_summarizer_for_bedrock(adapter_dir, base_model="google/flan-t5-base", out_dir) -> out_dir`
    loads `PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(base_model), adapter_dir)`,
    calls `.merge_and_unload()` to fold the LoRA adapter into the base, and
    `merged.save_pretrained(out_dir, safe_serialization=True)` plus `tokenizer.save_pretrained(out_dir)`
    so the artifact is the full merged Safetensors weights Custom Model Import requires.
  - `import_summarizer_to_bedrock(s3_uri, role_arn, model_name, region) -> import_job_arn` builds a
    `boto3.client("bedrock")` and calls `create_model_import_job(jobName=..., importedModelName=...,
    roleArn=role_arn, modelDataSource={"s3DataSource": {"s3Uri": s3_uri}})`; FLAN-T5 is a supported
    architecture (Flan = encoder-decoder T5). Returns the job arn (the imported model ARN is read from
    the completed job).
  - `bedrock_summarize(text, model_arn, region) -> str` builds a `boto3.client("bedrock-runtime")` and
    calls `invoke_model(modelId=model_arn, body=json.dumps({"prompt": SUMM_PREFIX + text, ...}))`,
    parses the JSON body, and returns the summary string. Same `summarize(text) -> str` contract.
  - `deploy_classifier_to_sagemaker(merged_dir_s3, role_arn, endpoint_name, region) -> endpoint_name`
    builds a `sagemaker.huggingface.HuggingFaceModel(model_data=merged_dir_s3, role=role_arn,
    transformers_version=..., pytorch_version=..., py_version=...)` and calls `.deploy(initial_instance
    _count=1, instance_type=..., endpoint_name=endpoint_name)`. The bare encoder + head is NOT a
    Bedrock-importable architecture, so it is a managed endpoint.
  - `sagemaker_classify(text, endpoint_name, labels, region) -> (label, confidence)` builds a
    `boto3.client("sagemaker-runtime")` and calls `invoke_endpoint(EndpointName=endpoint_name,
    ContentType="application/json", Body=json.dumps({"inputs": text}))`, parses the label + score, and
    returns `(label, confidence)`. Same `classify(text) -> (label, confidence)` contract.
  - `serving_backend() -> str` reads `get_settings().specialist_backend` (`"local"` or `"aws"`).
- Edit `medassist/agent/medassist.py` `specialist_tools` so the `summarize` / `classify` `@tool`
  bodies branch on `aws_serving.serving_backend()` BY EXACT NAME: on `"aws"` call
  `aws_serving.bedrock_summarize(text, get_settings().bedrock_summarizer_arn, ...)` and
  `aws_serving.sagemaker_classify(text, get_settings().sagemaker_classifier_endpoint, labels, ...)`;
  on `"local"` keep the existing `summarizer_mod.summarize(text, summarizer_dir)` /
  `classifier_mod.classify(text, classifier_dir, labels)`. The `@tool` names, descriptions, and
  args_schema do not change, so `build_medassist`, the delegation policy, and the agent graph do not
  change.
- Edit `medassist/config.py`: add `DEFAULT_SPECIALIST_BACKEND = "local"` (overridable via
  `MEDASSIST_SPECIALIST_BACKEND`), read `MEDASSIST_BEDROCK_SUMMARIZER_ARN`,
  `MEDASSIST_SAGEMAKER_CLASSIFIER_ENDPOINT`, and the AWS Region from the environment, and add
  `specialist_backend` / `bedrock_summarizer_arn` / `sagemaker_classifier_endpoint` / `aws_region` to
  `Settings`.
- `medassist/specialists/summarizer.py` (`summarize` / `load_summarizer`),
  `medassist/specialists/classifier.py` (`classify` / `load_classifier`), `agent/delegation.py`
  (`delegation_policy`), `agent/routing.py` (`route_source`), `compare_eval.py`
  (`compare_specialists`), and `app.py` (`respond`) are all UNCHANGED. They reach the specialists
  through `specialist_tools` by name; flipping config to `"aws"` is what re-points them.
- `app_artifact_in` = [summarize, load_summarizer, classify, load_classifier, LABELS,
  train_summarizer, train_classifier, specialist_tools, build_medassist, run_medassist, default_tools,
  delegation_policy, route_source, compare_specialists, get_settings, DEFAULT_MODEL_ID, respond]
- `app_artifact_out` = the SAME artifacts PLUS `aws_serving.merge_summarizer_for_bedrock`,
  `aws_serving.import_summarizer_to_bedrock`, `aws_serving.bedrock_summarize`,
  `aws_serving.deploy_classifier_to_sagemaker`, `aws_serving.sagemaker_classify`,
  `aws_serving.serving_backend`, the backend branch in `specialist_tools`, and config
  `DEFAULT_SPECIALIST_BACKEND` / `MEDASSIST_SPECIALIST_BACKEND` / `bedrock_summarizer_arn` /
  `sagemaker_classifier_endpoint` / `aws_region`. No specialist inference body and no agent/delegation
  body rewritten.

This mirrors the DoD epilogue rows VE.1 (`aws_serving.py` merges the summarizer LoRA into the FLAN-T5
base with `merge_and_unload()`, saves Safetensors, uploads to S3, runs a Bedrock Custom Model Import
job; FLAN-T5 is supported; the agent calls it via the same model API `invoke_model`), VE.2 (the
encoder classifier is NOT a Bedrock-importable architecture - Custom Model Import supports Llama,
Mistral/Mixtral, Flan, Granite - so it is a SageMaker endpoint; the agent calls it as a tool; test
with boto3 + SageMaker mocked, both paths resolve), and VE.3 (config points the agent at the Bedrock
summarizer + SageMaker classifier; both run in-account; the agent behaves the same).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Problem-first sequence (the
pain of two specialists stuck on a laptop, the in-account picture, why the model shape decides the
path, the merge-and-import path, the SageMaker path, the one config switch, the trust boundary, the
payoff):

- Slide 1: Title - "MedAssist Module 5 Epilogue: Serve the Specialists Inside AWS". One line: the same
  two fine-tuned specialists, now served in-account, each by the path its architecture allows.
- Slide 2 (the pain): "Our two specialists only run on a laptop". Module 5 fine-tuned a summarizer and
  a classifier and proved (v11 DeepEval) they beat the generalist, but both load and run locally with
  `PeftModel.from_pretrained`. A hospital or insurer cannot ship PHI to a laptop; the specialists have
  to run inside the account, with the data. Felt problem, no code.
- Slide 3 (the in-account picture): "Put both specialists in your account". Carries the
  `two_specialists_one_account` diagram: the same agent and the same two `@tool`s, but `summarize`
  points at Bedrock and `classify` points at SageMaker; a trust boundary wraps Bedrock, SageMaker,
  S3, and the artifacts. Only the serving backend changed.
- Slide 4 (the surprise): "But they cannot take the same path". Carries the
  `model_shape_decides_the_path` diagram: the FLAN-T5 summarizer is a generative seq2seq family (Flan),
  a SUPPORTED Custom Model Import architecture; the DistilBERT classifier is a bare encoder + head,
  NOT a supported import architecture. Custom Model Import takes Llama, Mistral, Flan, Granite -
  generative families, not a discriminative encoder. The shape of the model decides the path.
- Slide 5 (the Bedrock path): "Merge the adapter, import the summarizer". The LoRA adapter is folded
  into the base with `PeftModel.from_pretrained(...).merge_and_unload()`, saved as full Safetensors
  weights, uploaded to S3, and imported with `bedrock` `create_model_import_job`. The agent then calls
  it through the same model API it already uses, `bedrock-runtime` `invoke_model`, on-demand. Import is
  available in us-east-1, us-east-2, us-west-2, eu-central-1.
- Slide 6 (the SageMaker path): "Deploy the classifier as an endpoint". The encoder + head is deployed
  with `HuggingFaceModel.deploy()` to a SageMaker real-time endpoint and called with
  `sagemaker-runtime` `invoke_endpoint`. Same `(label, confidence)` contract, a different in-account
  service because of the model shape.
- Slide 7 (one config switch): "One switch flips both backends". `config.specialist_backend`
  (`"local"` or `"aws"`) selects what `serving_backend` returns; `specialist_tools`' `summarize` /
  `classify` call the AWS backends on `"aws"` and the local specialists on `"local"`, returning the
  SAME contract, so the agent graph, the delegation policy, and Gradio do not change. Carries the
  `one_config_switch_in_account` diagram.
- Slide 8 (trust boundary + bridge): "Why a medical team picks in-account, and what is next". Both
  specialists run inside the account; Bedrock and SageMaker are HIPAA eligible under a signed AWS BAA
  in a covered Region; encrypt at rest with KMS; reach the services over VPC endpoints / PrivateLink;
  scope the IAM roles least-privilege; CloudTrail for the audit trail. This is VE.3. The whole agent
  and both specialists now run in-account; the later deployment modules harden that boundary. That is
  where we go next.

## Deliverables

- **Before notebook (unsolved)**: `module_5/epilogue/before/notebooks/specialists_aws.ipynb`
- **After notebook (solved)**:    `module_5/epilogue/after/notebooks/specialists_aws.ipynb`
- **Before app (full copy)**:     `module_5/epilogue/before/app/`  (== video_11 after/app)
- **After app (full copy)**:      `module_5/epilogue/after/app/`
- **Before slides (HTML deck)**:  `module_5/epilogue/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab setup (install boto3 + sagemaker, AWS creds + Region via getpass) | 4 min | Code (runnable) |
| Section 1: Concept 1 - two specialists stuck on a laptop, the in-account picture | 9 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - the model shape decides the path (merge + Bedrock import) | 13 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept 3 - the classifier on SageMaker, one config switch, the boundary | 10 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~24 cells)

Notebook file: `specialists_aws.ipynb`. The before notebook ships every teaching code cell as a bare
`# None`; the after notebook fills each one with the runnable reference shown under "AFTER fill".
Setup cells (installs, imports, credentials) are fully runnable in BOTH notebooks. This is the Module 5
AWS epilogue: the two fine-tuned specialists already exist behind the agent through
`specialist_tools`, so the teaching cells are about SERVING each one in-account by the path its
architecture allows (the summarizer merged + imported onto Bedrock, the classifier on a SageMaker
endpoint) and flipping one config value, not about retraining or rewriting the agent.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 5 Epilogue: Serve the Specialists Inside AWS 🏥☁️

## What we build in this video

We take the TWO fine-tuned specialists we built in Module 5 (a FLAN-T5 summarizer and a DistilBERT
classifier, both wired into the agent through `specialist_tools`) and serve them inside our own AWS
account. The twist is that they cannot take the same path. The summarizer is a generative seq2seq
model (Flan), a supported Bedrock Custom Model Import architecture, so we MERGE its LoRA adapter into
the base and import it onto Bedrock, then call it through the same model API the agent already uses.
The classifier is a bare encoder plus a classification head, which Custom Model Import does not
support, so we deploy it as a SageMaker real-time endpoint and call it as a tool. We add ONE module,
`medassist/specialists/aws_serving.py`, and ONE config switch. The agent graph, `specialist_tools`,
the delegation policy, and Gradio do not change.

## Learning objectives

By the end of this video you will be able to:
- Explain why a medical team serves its fine-tuned specialists inside its own AWS account, and what
  stays in-account on the Bedrock and SageMaker paths.
- Decide where a model can be served from its SHAPE: a generative seq2seq adapter merges into a base
  and rides Bedrock Custom Model Import; a discriminative encoder + head goes to a SageMaker endpoint.
- Merge a LoRA adapter into its base with `merge_and_unload()`, save full Safetensors weights, and run
  a Bedrock `create_model_import_job`, then call the imported model with `invoke_model`.
- Deploy the encoder classifier to a SageMaker endpoint and call it with `invoke_endpoint`, then flip
  one config value so the agent uses the in-account backends with no graph edit.

MedAssist is informational, not diagnostic. It answers from the medical corpus and never gives
personalized diagnosis or dosing. The corpus is OCR-derived textbook text, so minor scanning artifacts
are expected.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We install boto3 (the `bedrock`, `bedrock-runtime`, and `sagemaker-runtime` clients) and the SageMaker
Python SDK (`HuggingFaceModel.deploy`), then set our AWS credentials and Region with getpass, the same
habit we used for the OpenAI key. peft (already in the app) does the adapter merge. These setup cells
are fully written and runnable. Only the teaching cells later are left blank for me to fill on camera.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# The app already depends on transformers, peft, torch, langgraph, gradio.
# For the in-account serving paths we add:
#   boto3      - the bedrock (import job), bedrock-runtime (invoke_model), and
#                sagemaker-runtime (invoke_endpoint) clients
#   sagemaker  - the HuggingFaceModel deploy SDK for the classifier endpoint
!pip install -q -U boto3 sagemaker
```

## Cell 3 - Code: Imports, AWS credentials via getpass, Region (fully runnable, both notebooks)

```python
import os
import json
import getpass
import boto3

# Keep the same getpass habit we used for the OpenAI key, now applied to AWS credentials.
# Never hardcode these in a notebook. boto3 and the SageMaker SDK read them from the environment.
os.environ["AWS_ACCESS_KEY_ID"] = getpass.getpass("AWS Access Key ID: ")
os.environ["AWS_SECRET_ACCESS_KEY"] = getpass.getpass("AWS Secret Access Key: ")

# Custom Model Import is available in us-east-1, us-east-2, us-west-2, eu-central-1. Pick a covered
# Region for the HIPAA path. boto3 reads AWS_DEFAULT_REGION. Do NOT set an api_key for AWS - it breaks
# the AWS credential chain.
REGION = "us-east-1"
os.environ["AWS_DEFAULT_REGION"] = REGION

# Resources you created in this account (shown as the call shape below; fill for live demos):
S3_MODEL_URI = "s3://REPLACE_WITH_YOUR_BUCKET/medassist/summarizer-merged/"
IMPORT_ROLE_ARN = "arn:aws:iam::REPLACE:role/REPLACE-bedrock-import-role"
SUMMARIZER_MODEL_ARN = "arn:aws:bedrock:us-east-1:REPLACE:imported-model/REPLACE"
CLASSIFIER_ENDPOINT = "medassist-classifier"
print("Region:", REGION)
print("boto3 version:", boto3.__version__)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🔁

Our two specialists work, and v11 proved they beat the generalist, but they still load and run on a
laptop. We are going to serve BOTH inside our AWS account so the data never leaves it. We will:

1. See exactly where the two specialists run today and why a laptop is not where PHI belongs.
2. Discover that the two models cannot take the same path: the summarizer (generative seq2seq) rides
   Bedrock Custom Model Import; the classifier (encoder + head) does not fit that surface and goes to
   a SageMaker endpoint.
3. Add one module (`aws_serving.py`) with both backends and one config switch, then flip it so the
   agent uses the in-account specialists with no change to the graph or the delegation policy.

Because `specialist_tools` reaches the specialists through `summarizer.summarize` and
`classifier.classify` by name, pointing them at AWS is one config value, not a new agent.
```

## Cell 5 - Markdown: Concept 1, Beat 1 (Problem) - two specialists stuck on a laptop

```markdown
## Concept 1: Two specialists, still stuck on a laptop 💻

### The problem

Module 5 gave MedAssist two fine-tuned helpers and `specialist_tools` wired them into the agent: the
`summarize` tool calls `summarizer.summarize` and the `classify` tool calls `classifier.classify`.
But both load their LoRA adapters with `PeftModel.from_pretrained` and run on the local machine. For a
hospital or insurer, the question is not "are the specialists good" (v11 already answered that) but
"where do they run and where does the patient text go". A laptop is the wrong answer. Let's look at
exactly where the two tools send their work today, so we can feel what moving them in-account takes.

<!-- on camera: open agent/medassist.py specialist_tools; point at summarizer_mod.summarize and
classifier_mod.classify; say "both of these run locally - we need them inside the account" -->
```

## Cell 6 - Code: Concept 1, Beat 1 (optional naive code, fully runnable) - show the two local calls

```python
# Show that both specialists run locally today: specialist_tools wraps the two local inference calls.
import inspect
from medassist.agent import medassist

src = inspect.getsource(medassist.specialist_tools)
print("summarize calls summarizer.summarize locally :", "summarizer_mod.summarize" in src)
print("classify  calls classifier.classify locally  :", "classifier_mod.classify" in src)
# Both are local PeftModel.from_pretrained loads. Moving them in-account is a serving change behind the
# same two @tool wrappers - the agent that calls them never has to know.
```

## Cell 7 - Markdown: Concept 1, Beat 2 (Diagram) - two specialists, one account

```markdown
### How the in-account picture differs

<!-- DIAGRAM: two columns. LEFT "on the laptop today" (what Module 5 built): the one integrated agent
(run_medassist -> graph -> specialist_tools -> summarizer.summarize / classifier.classify) reaches
both specialists, but both LoRA models load and run on the laptop (a flan-t5 adapter and a distilbert
adapter loaded with PeftModel.from_pretrained). RIGHT "in your AWS account" (this epilogue): the SAME
agent and the SAME two @tools, but summarize now calls a Bedrock imported model and classify now calls
a SageMaker endpoint; a trust boundary box labeled "your AWS account" wraps Bedrock, SageMaker, S3,
and the model artifacts. Only the serving backend changed: the agent graph, specialist_tools, the
delegation policy, and Gradio boxes are identical on both sides -->

[View diagram: two specialists, one account](diagrams/two_specialists_one_account.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the same agent on both sides. Only the two specialist backends move into the
account: the summarizer to Bedrock, the classifier to SageMaker.
```

## Cell 8 - Markdown: Concept 1, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: confirm our account can reach Bedrock and SageMaker

Before we touch MedAssist, let's just open the AWS clients we will use and list what is already in the
account: the Bedrock imported models and the SageMaker endpoints. This proves our credentials and
Region work and shows the two services we are about to serve from, no app code involved.

<!-- on camera: boto3.client("bedrock").list_imported_models(); boto3.client("sagemaker").list_endpoints();
say "these are the two in-account homes for our two specialists" -->
```

## Cell 9 - Code: Concept 1, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Open the two AWS clients and list what is already in the account, standalone (no MedAssist app here).
import boto3

bedrock = boto3.client("bedrock")              # the control plane: imported models, import jobs
sagemaker = boto3.client("sagemaker")          # the control plane: endpoints

imported = bedrock.list_imported_models().get("modelSummaries", [])
endpoints = sagemaker.list_endpoints().get("Endpoints", [])
print("Bedrock imported models :", [m["modelName"] for m in imported] or "(none yet)")
print("SageMaker endpoints     :", [e["EndpointName"] for e in endpoints] or "(none yet)")
# Both reached AWS with the credential chain (no api_key passed). These are the two in-account homes.
```

## Cell 10 - Markdown: Concept 1, Beat 4 (app-build lead-in) - add the config backend switch

```markdown
### Now we add this to MedAssist: a specialist-backend config switch

We add one config value, `specialist_backend` (`"local"` or `"aws"`), and a tiny
`aws_serving.serving_backend()` that reads it. Nothing else changes yet. This is the seam every later
cell hangs on: `specialist_tools` will branch on this value to call either the local specialists or
the in-account ones. We do NOT touch `summarizer.summarize`, `classifier.classify`, or the agent
graph; we only add the switch the next concepts wire up.

<!-- on camera: set MEDASSIST_SPECIALIST_BACKEND=local then aws; call serving_backend(); show it reads
config by name; say "this one value decides where the specialists run" -->
```

## Cell 11 - Code: Concept 1, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Add the specialist-backend switch in config and read it through aws_serving.serving_backend.
import os
from medassist.config import get_settings
from medassist.specialists import aws_serving

os.environ["MEDASSIST_SPECIALIST_BACKEND"] = "local"
print("backend (default):", get_settings().specialist_backend, "->", aws_serving.serving_backend())

os.environ["MEDASSIST_SPECIALIST_BACKEND"] = "aws"
print("backend (flipped):", get_settings().specialist_backend, "->", aws_serving.serving_backend())
# specialist_tools / build_medassist / the agent graph are untouched: they will read this switch by name.
```

## Cell 12 - Markdown: Concept 2, Beat 1 (Problem) - the two models cannot take the same path

```markdown
## Concept 2: The model shape decides the path 🧭

### The problem

The obvious plan is "import both specialists onto Bedrock and be done". It does not work. Bedrock
Custom Model Import supports the GENERATIVE families - Llama, Mistral/Mixtral, Flan, Granite. Our
FLAN-T5 summarizer is a Flan encoder-decoder, so it qualifies. But our classifier is a bare DistilBERT
encoder with a classification head: a discriminative model, not a generative one, and Custom Model
Import does not take that shape. So the summarizer goes one way (merge the adapter, import onto
Bedrock) and the classifier goes another (a SageMaker endpoint). The shape of the model decides the
path. Let's start with the summarizer's path, the one Bedrock supports.

<!-- on camera: say "you cannot import a classifier head into Bedrock"; list the supported families;
contrast generative seq2seq vs a discriminative encoder; "shape decides the path" -->
```

## Cell 13 - Markdown: Concept 2, Beat 2 (Diagram) - model shape decides the path

```markdown
### Why the two paths differ

<!-- DIAGRAM: a decision split keyed on model SHAPE. TOP: the FLAN-T5 summarizer (encoder-decoder, a
generative seq2seq family = Flan) -> "merge the LoRA adapter into the base"
(PeftModel.from_pretrained(...).merge_and_unload() then save_pretrained to Safetensors) -> upload to
S3 -> bedrock create_model_import_job (Custom Model Import supports Llama, Mistral, Flan, Granite) ->
an imported model ARN called with bedrock-runtime invoke_model (on-demand). BOTTOM: the DistilBERT
classifier (a bare encoder + classification HEAD, discriminative, NOT a supported import architecture)
-> X Custom Model Import -> instead deploy a SageMaker real-time endpoint (HuggingFaceModel.deploy) ->
call it with sagemaker-runtime invoke_endpoint. Annotate the rule: Custom Model Import takes generative
decoder / seq2seq families; a bare encoder classifier does not fit that surface, so it is a managed
endpoint -->

[View diagram: model shape decides the path](diagrams/model_shape_decides_the_path.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram is the whole lesson of this epilogue: a generative seq2seq adapter can be merged and
imported; a discriminative encoder + head cannot, so it is served as a managed endpoint instead.
```

## Cell 14 - Markdown: Concept 2, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: merge the LoRA adapter into the base and save Safetensors

Custom Model Import needs the FULL merged weights, not a LoRA adapter. Let's prove the merge in
isolation: load the base FLAN-T5, wrap it with the saved adapter via `PeftModel.from_pretrained`, call
`merge_and_unload()` to fold the adapter into the base, and `save_pretrained(..., safe_serialization
=True)`. The output is a plain Safetensors model directory - exactly what we upload to S3 for the
import job.

<!-- on camera: PeftModel.from_pretrained(base, adapter_dir).merge_and_unload(); save_pretrained with
safe_serialization=True; ls the dir to show model.safetensors and config; "no adapter, full weights" -->
```

## Cell 15 - Code: Concept 2, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Merge the summarizer LoRA adapter into the FLAN-T5 base and save full Safetensors, standalone.
import os
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE = "google/flan-t5-base"            # the production base (flan-t5-small was the smoke fixture)
ADAPTER_DIR = "summarizer_adapter"      # the LoRA adapter saved in v4
MERGED_DIR = "summarizer_merged"

base = AutoModelForSeq2SeqLM.from_pretrained(BASE)
merged = PeftModel.from_pretrained(base, ADAPTER_DIR).merge_and_unload()   # fold adapter into base
merged.save_pretrained(MERGED_DIR, safe_serialization=True)                # full Safetensors weights
AutoTokenizer.from_pretrained(BASE).save_pretrained(MERGED_DIR)
print("merged artifact:", sorted(os.listdir(MERGED_DIR)))                  # model.safetensors + config
# This directory (full weights, no adapter) is what Bedrock Custom Model Import requires.
```

## Cell 16 - Markdown: Concept 2, Beat 4 (app-build lead-in) - add the Bedrock import + invoke path

```markdown
### Now we add this to MedAssist: merge_summarizer_for_bedrock + import + bedrock_summarize

Now the real change for the summarizer. We add to `medassist/specialists/aws_serving.py`:
`merge_summarizer_for_bedrock(adapter_dir, base_model, out_dir)` doing the merge we just proved;
`import_summarizer_to_bedrock(s3_uri, role_arn, model_name, region)` calling `bedrock`
`create_model_import_job` (FLAN-T5 is supported); and `bedrock_summarize(text, model_arn, region)`
calling `bedrock-runtime` `invoke_model` against the imported ARN and returning the summary string -
the SAME `summarize(text) -> str` contract. Then `specialist_tools`' `summarize` @tool branches on
`serving_backend()`: on `"aws"` it calls `bedrock_summarize`; on `"local"` it keeps
`summarizer.summarize`. The @tool name, description, and args_schema do not change.

<!-- on camera: write bedrock_summarize calling invoke_model(modelId=arn, body=...); add the 'aws'
branch in specialist_tools' summarize; stress the agent graph and delegation policy do not change -->
```

## Cell 17 - Code: Concept 2, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# medassist/specialists/aws_serving.py: import the merged summarizer and call it via the same model API.
import json
import boto3
from medassist.specialists.data_summ import SUMM_PREFIX


def import_summarizer_to_bedrock(s3_uri, role_arn, model_name, region="us-east-1"):
    bedrock = boto3.client("bedrock", region_name=region)
    resp = bedrock.create_model_import_job(
        jobName=f"{model_name}-import",
        importedModelName=model_name,
        roleArn=role_arn,                                     # least-privilege: S3 read on the prefix
        modelDataSource={"s3DataSource": {"s3Uri": s3_uri}},  # the merged Safetensors dir in S3
    )
    return resp["jobArn"]                                     # the imported model ARN is read on completion


def bedrock_summarize(text, model_arn, region="us-east-1"):
    rt = boto3.client("bedrock-runtime", region_name=region)
    resp = rt.invoke_model(                                   # same model API the chat path uses
        modelId=model_arn,
        body=json.dumps({"prompt": SUMM_PREFIX + text, "max_tokens": 64}),
    )
    return json.loads(resp["body"].read())["outputs"][0]["text"]


# And the one branch in agent/medassist.specialist_tools' summarize @tool (the 'local' branch stays):
#     if aws_serving.serving_backend() == "aws":
#         return aws_serving.bedrock_summarize(text, get_settings().bedrock_summarizer_arn)
#     return summarizer_mod.summarize(text, summarizer_dir)
# The @tool name/description/args_schema, build_medassist, and delegation_policy do not change.
print("bedrock_summarize defined; same summarize(text) -> str contract as the local specialist")
```

## Cell 18 - Markdown: Concept 3, Beat 1 (Problem) - the classifier still has no in-account home

```markdown
## Concept 3: The classifier on SageMaker, one switch, the boundary ✅

### The problem

The summarizer is on Bedrock now, but the classifier is the model Bedrock would not take. It still
runs on the laptop, and a wired-but-unproven path is not a deployment. We need an in-account home for a
bare encoder + head, and we need the agent to use BOTH in-account specialists with one config value,
not a code change at every call site. SageMaker real-time endpoints are exactly the home for a
discriminative model: deploy with `HuggingFaceModel.deploy()`, call with `invoke_endpoint`. Then the
`specialist_backend` switch flips both at once, and we draw the trust boundary that is the whole point.

<!-- on camera: say "the classifier needs a managed endpoint, not an import"; HuggingFaceModel.deploy;
invoke_endpoint; then flip the one switch; "both specialists in-account, one config value" -->
```

## Cell 19 - Markdown: Concept 3, Beat 2 (Diagram) - one config switch, in-account

```markdown
### Why this matters: one switch, both in-account, behind a boundary

<!-- DIAGRAM: the config seam that absorbs the swap, plus the boundary. SEAM (top):
config.specialist_backend ("local" or "aws") selects what aws_serving.serving_backend returns;
specialist_tools' summarize / classify call aws_serving.bedrock_summarize / aws_serving.sagemaker_classify
on "aws" and fall through to summarizer.summarize / classifier.classify on "local", returning the SAME
string contract so the agent graph and delegation_policy do not change. BOUNDARY (bottom): a trust
boundary around Bedrock (the imported summarizer), SageMaker (the classifier endpoint), S3, and the
merged artifacts, labeled "your AWS account"; the arrow to the laptop is crossed out. Labels: both
specialists run in-account; Bedrock and SageMaker are HIPAA eligible under a signed AWS BAA in a
covered Region; encrypt at rest with KMS; reach the services over VPC endpoints / PrivateLink so PHI
stays off the public network; scope the IAM roles least-privilege; CloudTrail for the audit trail -->

[View diagram: one config switch, in-account](diagrams/one_config_switch_in_account.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This is the payoff for a medical team: both fine-tuned specialists run inside their own AWS account,
each by the path its architecture allows, behind one config switch. That is the trust boundary VE.3
documents.
```

## Cell 20 - Markdown: Concept 3, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: call a SageMaker endpoint and shape the result

Let's call a SageMaker endpoint directly and shape its result into our classifier contract, standalone.
We open the `sagemaker-runtime` client, `invoke_endpoint` with our endpoint name and a question, parse
the JSON response, and return `(label, confidence)`. This is the exact mapping `sagemaker_classify`
will do, proven in isolation before we wire it into the app.

<!-- on camera: client.invoke_endpoint(EndpointName, ContentType="application/json", Body=...); parse
the top label and score; return (label, confidence); "same shape classify() already returns" -->
```

## Cell 21 - Code: Concept 3, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Call a SageMaker endpoint and shape results into (label, confidence), standalone (no app here).
import json
import boto3

rt = boto3.client("sagemaker-runtime")
resp = rt.invoke_endpoint(
    EndpointName=CLASSIFIER_ENDPOINT,
    ContentType="application/json",
    Body=json.dumps({"inputs": "Is there a recall on this blood pressure medication?"}),
)
preds = json.loads(resp["Body"].read())          # HF DLC returns [{"label": ..., "score": ...}, ...]
top = max(preds, key=lambda p: p["score"])
print("label:", top["label"], "confidence:", round(float(top["score"]), 2))
# Same (label, confidence) shape the local classifier.classify returns.
```

## Cell 22 - Markdown: Concept 3, Beat 4 (app-build lead-in) - add sagemaker_classify and flip the switch

```markdown
### Now we add this to MedAssist: sagemaker_classify, then run the agent on the AWS backend

Finally we add `deploy_classifier_to_sagemaker(merged_dir_s3, role_arn, endpoint_name, region)` (the
`HuggingFaceModel.deploy()` call) and `sagemaker_classify(text, endpoint_name, labels, region)` (the
mapping we just proved) to `aws_serving.py`, and add the `"aws"` branch to `specialist_tools`'
`classify` @tool. Then we flip `MEDASSIST_SPECIALIST_BACKEND` to `"aws"`, point config at the imported
summarizer ARN and the endpoint name, and call `run_medassist` once: the same agent now classifies and
summarizes using the in-account specialists. We do NOT touch the agent graph, `delegation_policy`, or
`run_medassist`; we only flip config.

<!-- on camera: write sagemaker_classify; add the 'aws' branch in classify; set the config values;
call run_medassist; say "same agent, both specialists now in-account, one switch" -->
```

## Cell 23 - Code: Concept 3, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# sagemaker_classify in aws_serving.py, then run the integrated agent on the AWS backend.
import os
import json
import boto3
from medassist.agent.medassist import run_medassist


def sagemaker_classify(text, endpoint_name, labels, region="us-east-1"):
    rt = boto3.client("sagemaker-runtime", region_name=region)
    resp = rt.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Body=json.dumps({"inputs": text}),
    )
    preds = json.loads(resp["Body"].read())
    top = max(preds, key=lambda p: p["score"])
    return top["label"], float(top["score"])           # same (label, confidence) contract


# Flip the switch and point config at the in-account backends, then run the SAME agent.
os.environ["MEDASSIST_SPECIALIST_BACKEND"] = "aws"
os.environ["MEDASSIST_BEDROCK_SUMMARIZER_ARN"] = SUMMARIZER_MODEL_ARN
os.environ["MEDASSIST_SAGEMAKER_CLASSIFIER_ENDPOINT"] = CLASSIFIER_ENDPOINT

answer = run_medassist("Summarize what the textbooks say about managing type 2 diabetes.")
print(answer[:200])
# specialist_tools' classify -> sagemaker_classify, summarize -> bedrock_summarize; the graph and the
# delegation policy never changed. Both specialists now run inside the AWS account.
```

## Cell 24 - Markdown: Wrap-up and bridge to the deployment modules

```markdown
## What MedAssist can do now, and what comes next 🎯

We served BOTH fine-tuned specialists inside our own AWS account, and the lesson is that the shape of
the model decided the path. The FLAN-T5 summarizer is a generative seq2seq family (Flan), so we merged
its LoRA adapter into the base with `merge_and_unload()`, saved full Safetensors, imported it with
`bedrock` `create_model_import_job`, and called it through the same `invoke_model` API the chat model
uses. The DistilBERT classifier is a bare encoder + head, which Custom Model Import does not support,
so we deployed it as a SageMaker endpoint and called it with `invoke_endpoint`. We added one module,
`medassist/specialists/aws_serving.py`, and one config switch (`specialist_backend`); the agent graph,
`specialist_tools`, the delegation policy, and Gradio all ran unchanged.

Two take-homes to remember:
- The shape decides the path: Custom Model Import takes generative decoder / seq2seq families (Llama,
  Mistral, Flan, Granite); a discriminative encoder + classification head does not fit that surface and
  belongs on a managed endpoint. Check the model family before you pick the service.
- Lock the boundary: Bedrock and SageMaker are HIPAA eligible under a signed AWS BAA in a covered
  Region (Custom Model Import runs in us-east-1, us-east-2, us-west-2, eu-central-1); encrypt at rest
  with KMS, reach the services over VPC endpoints / PrivateLink so PHI stays off the public network,
  scope the import-job and endpoint IAM roles least-privilege, and turn on CloudTrail for the audit
  trail.

The whole agent and both specialists now run in-account. The later deployment modules take this
in-account discipline and harden it into a HIPAA-ready, container-and-Terraform deployment. That is
where we go next.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (aws_serving.merge_summarizer_for_bedrock / import_summarizer_to_bedrock / bedrock_summarize /
      deploy_classifier_to_sagemaker / sagemaker_classify / serving_backend, the backend branch in
      specialist_tools, config DEFAULT_SPECIALIST_BACKEND / MEDASSIST_SPECIALIST_BACKEND /
      bedrock_summarizer_arn / sagemaker_classifier_endpoint / aws_region; summarizer.summarize,
      classifier.classify, build_medassist, run_medassist, delegation_policy untouched)
- [ ] Colab setup: install (Cell 2: boto3 + sagemaker) + imports + AWS creds via getpass + Region
      (Cell 3, AWS_DEFAULT_REGION), all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 DIAGRAM cells, 3 matching index entries)
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 21, 23)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (serving_backend / specialist_backend;
      specialist_tools' summarize/classify; summarizer.summarize / classifier.classify; run_medassist)
- [ ] app_artifact_in / app_artifact_out stated in App Delta
- [ ] Slides outline present (8-slide before-side deck)
- [ ] No new dataset; the two saved LoRA adapter dirs from v4/v7 are the inputs; the merged Safetensors
      goes to S3; no model weights committed
- [ ] Library versions: boto3 current 1.43.x (bedrock / bedrock-runtime / sagemaker-runtime clients) +
      sagemaker SDK (HuggingFaceModel.deploy) (`!pip install -q -U boto3 sagemaker`); peft 0.19.x
      merge_and_unload + save_pretrained(safe_serialization=True)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to the later deployment modules (harden the in-account boundary) in the wrap-up
- [ ] before/app == video_11 after/app recorded; app_artifact_in == video_11 app_artifact_out
- [ ] The model SHAPE decides the path: summarizer (generative seq2seq Flan) -> Bedrock Custom Model
      Import + invoke_model; classifier (encoder + head, not importable) -> SageMaker endpoint +
      invoke_endpoint; no specialist inference or agent/delegation body rewritten
- [ ] SageMaker appears legitimately (this is the AWS epilogue, where SageMaker is allowed); the
      summarizer is called through bedrock-runtime invoke_model, the classifier through
      sagemaker-runtime invoke_endpoint; no api_key passed for AWS; boto3 reads AWS_DEFAULT_REGION

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html - Bedrock
   Custom Model Import imports a customized open-source FOUNDATION model (the fine-tuned-weights or
   adaptation pattern, base config retained), is available in us-east-1 / us-east-2 / us-west-2 /
   eu-central-1, and the imported model is called with on-demand throughput via InvokeModel /
   InvokeModelWithResponseStream. This pins the summarizer path and the invoke_model call.
2. https://aws.amazon.com/about-aws/whats-new/ (Custom Model Import announcement, mirrored on
   aws.amazon.com and cmani.medium.com) - Custom Model Import supports the generative architectures
   Llama, Mistral/Mixtral, Flan (T5), and more; FLAN-T5 is a Flan encoder-decoder, so the summarizer
   qualifies. This is the "summarizer is importable" half of the teaching insight.
3. https://docs.sea-lion.ai/ (Amazon Bedrock Custom Model Import) + AWS docs - Custom Model Import is
   scoped to generative decoder / seq2seq families; a bare encoder + classification head (DistilBERT)
   is NOT a supported import architecture, so the classifier cannot be imported and must be served
   another way. This is the "classifier is NOT importable" half (VE.2).
4. https://huggingface.co/docs/peft (merge_and_unload) confirmed via the PEFT issue/discussion threads
   - PeftModel.merge_and_unload() folds the LoRA adapter matrices into the base weights and returns the
   plain base transformers model; save_pretrained(safe_serialization=True) then writes the full merged
   Safetensors weights. Custom Model Import needs the full merged weights, not the adapter (VE.1).
5. https://www.philschmid.de/sagemaker-huggingface-deploy (Going Production: Hugging Face Transformers
   with Amazon SageMaker) + github.com/huggingface/notebooks - a Hugging Face model is served on
   SageMaker by building a HuggingFaceModel and calling .deploy(initial_instance_count, instance_type,
   endpoint_name) to create a real-time endpoint. This is the classifier deployment path (VE.2).
6. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/sagemaker-runtime/client/invoke_endpoint.html
   - the sagemaker-runtime invoke_endpoint(EndpointName, ContentType, Body) call returns the model
   response Body; the HF DLC text-classification handler returns a list of {"label", "score"} dicts, so
   sagemaker_classify maps the top entry to (label, confidence), matching the local classify contract.
7. https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html (Code
   samples for custom model import) - the boto3 bedrock client create_model_import_job takes jobName,
   importedModelName, roleArn, and modelDataSource={"s3DataSource": {"s3Uri": ...}}, returns the job
   arn, and the imported model ARN is read from the completed job; the role must have S3 read on the
   model prefix. This pins import_summarizer_to_bedrock.
8. https://aws.amazon.com/compliance/hipaa-eligible-services-reference/ + the AWS HIPAA-on-Bedrock
   guidance - both Amazon Bedrock and Amazon SageMaker are HIPAA eligible under a signed AWS BAA;
   customer content is encrypted at rest in-Region, and PHI workloads keep resources in private subnets
   reached over VPC endpoints / PrivateLink with KMS encryption and CloudTrail logging. These are the
   in-account trust-boundary take-homes (VE.3, slide 8).
