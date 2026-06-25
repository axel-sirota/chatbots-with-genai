# Module 8 Video epilogue: The HIPAA-Ready MedAssist - Cell-by-Cell Plan

slug: `hipaa_ready_medassist`
sub_folders: [app, notebooks, slides]

## Context

MedAssist at the end of Module 8 is a finished, deployed product. The whole bot brain was built over
Modules 1-7 (two agents, RAG, fine-tuned specialists, persistent memory, guardrails, observability,
and an optional Langfuse audit trail), and Module 8 shipped it for real: the same Gradio window from
Module 1 is now a container on AWS ECS Fargate behind an Application Load Balancer, with the entire
stack defined in Terraform, secrets in Secrets Manager, two least-privilege IAM roles, and a Grafana
monitoring stack. The agent brain itself is UNCHANGED by Module 8; the module added deployability and
operability, not new reasoning. The exact symbols that are deployed and now extended in this epilogue
are: the model call layer `medassist/llm/client.py` `chat()` / `chat_with_tools()` (every model call
routes through LiteLLM, so the provider is just a string); public-corpus retrieval
`medassist/rag/retrieve.py` `public_retrieve()` (routes on `get_settings().retrieval_source` between
the local FAISS index and the remote Pinecone store); the agent path
`medassist/agent/graph.py` `_model_string()` (reads `get_settings().model_id` and converts the first
`/` to `:`); the fine-tuned classifier `medassist/specialists/classifier.py` `classify()` /
`load_classifier()`; the durable audit trail `medassist/observability/langfuse_audit.py`
`audit_handler()` / `audit_context()`; the runtime settings `medassist/config.py` `get_settings()` /
`Settings` (currently `model_id`, `retrieval_source`, the OpenAI/serper/pinecone keys); and the
deploy/infra layer `terraform/` (`alb.tf` with an HTTP-only listener today, `secrets.tf` using the
default Secrets Manager KMS key, `iam.tf` with the two scoped roles, `monitoring.tf` with the
CloudWatch log group + alarms + Grafana workspace, `backend.tf` with encrypted remote state).

Two seams from the earlier modules make this epilogue a configuration-and-policy change, not a
rewrite. The MODEL seam (Module 2): every model call goes through LiteLLM keyed by
`config.DEFAULT_MODEL_ID`, so the model becomes Claude on Bedrock by setting one provider-prefixed
string. The RETRIEVAL seam (Module 3): `public_retrieve` branches on `config.retrieval_source`, so
adding a `"bedrock"` branch points public retrieval at a Bedrock Knowledge Base. The SPECIALIST seam
(Module 5): `classifier.classify()` loads a local adapter today, so pointing a thin loader at a
SageMaker endpoint serves the same classifier in-account. This epilogue points ALL THREE seams at AWS
(E2), then adds the COMPLIANCE controls that make an in-account deployment defensible (E3): KMS
encryption at rest plus an HTTPS listener for in-transit encryption, the v7 least-privilege roles kept
tight, an audit trail that joins the Langfuse traces with AWS CloudTrail/CloudWatch logging, and a
markdown HIPAA checklist (BAA, encryption, access control, audit trail) as the capstone deliverable.

The key insight the learner leaves with: once the model, retrieval, and specialists are all behind a
swappable config layer, running the WHOLE system inside one AWS account is a handful of config strings,
and HIPAA-readiness is then a matter of three controls layered on top, encryption, least-privilege
access, and an audit trail, plus the legal BAA. Module 8 already put the APP in-account on ECS; this
epilogue brings the MODEL, the RETRIEVAL, and the SPECIALIST in-account too and closes the compliance
story, so nothing in the request path leaves the account and every action is encrypted, scoped, and
recorded. That is what a regulated medical deployment actually requires, and it is the course capstone.

**Coordination with Video 11**: `before/app` of this epilogue equals `after/app` of video_11
byte-for-byte (the master reconciles this). It carries IN the exact artifacts the finished Module 8 app
produced: `medassist.llm.client.chat` / `chat_with_tools`, `medassist.rag.retrieve.public_retrieve` /
`retrieve` / `get_index` / `set_index`, `medassist.agent.graph._model_string` / `build_agent` /
`run_agent`, `medassist.specialists.classifier.classify` / `load_classifier`,
`medassist.observability.langfuse_audit.audit_handler` / `audit_context`,
`medassist.config.get_settings` / `Settings` / `DEFAULT_MODEL_ID` / `DEFAULT_RETRIEVAL_SOURCE`,
`medassist.app.respond`, and the `terraform/` stack (`alb.tf`, `secrets.tf`, `iam.tf`,
`monitoring.tf`, `backend.tf`). Beat 4 of every concept changes config, adds one thin backend module,
or adds Terraform encryption/audit resources keyed by these exact names; it never reinvents the agent.
`app_artifact_in` of this epilogue equals `app_artifact_out` of video_11.

**Coordination after the course**: this epilogue is the course capstone; there is no next module. The
wrap-up names that everything in the MedAssist request path now runs inside one AWS account, encrypted,
scoped, and audited, and points the learner at the operational follow-ups (the on-camera apply with AWS
credentials, signing the AWS BAA via AWS Artifact, and the periodic compliance review).

**Key decisions:**
- **Environment**: local + Google Colab for the notebook; the epilogue uses AWS Bedrock through LiteLLM
  (the model), boto3 (the Knowledge Base Retrieve client and the SageMaker runtime), and Terraform (the
  encryption/HTTPS/audit controls). The KB build (S3 upload, create KB, ingestion) and the SageMaker
  endpoint deploy were shown in earlier module epilogues; the app-code delta the learner ships here is
  the `"bedrock"` retrieval branch, a thin SageMaker classifier loader path, and the config + Terraform
  changes, which is what the unit/smoke layers test with boto3, LiteLLM, and the AWS/Terraform CLIs
  mocked. No console clickops in the teaching cells.
- **LLM**: Claude on Bedrock via LiteLLM. Config model string
  `bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0` (a cross-region inference profile id; the `us.`
  prefix is REQUIRED or Bedrock raises a ValidationException about on-demand throughput). On the agent
  path the same id is read through `_model_string()`, which converts the first `/` to `:` giving
  `bedrock:us.anthropic...` (resolved by langchain-aws ChatBedrockConverse, which supports Claude tool
  calling, so the react agent runs unchanged). LiteLLM uses the Bedrock converse route.
- **Library choices**: litellm (already pinned) + boto3 (`!pip install -q -U boto3`; the
  `bedrock-agent-runtime` Retrieve client and the `sagemaker-runtime` invoke_endpoint client; ships in
  1.43.x) + langchain-aws (`!pip install -q -U langchain-aws`, the Bedrock chat-model provider for the
  agent path). The app's langgraph / faiss / sentence-transformers / haystack / mem0 / peft /
  transformers / gradio / langfuse are unchanged. Terraform >= 1.11 (the S3 backend native lockfile is
  already in `backend.tf`); the AWS provider for the new KMS, ACM/HTTPS listener, and CloudTrail
  resources.
- **Credentials / region**: boto3 and LiteLLM read `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and
  the Region from the environment. NOTE: LiteLLM reads `AWS_REGION_NAME` (not `AWS_REGION`); boto3 reads
  `AWS_DEFAULT_REGION`; we set both to the same covered Region. Keep the getpass habit from the OpenAI
  key, applied to the AWS credentials. Do NOT pass an `api_key` for Bedrock; it breaks the AWS
  credential chain. The model, the KB, and the endpoint must live in a HIPAA-covered Region.
- **Dataset / source choices**: the SAME MedQA 18-textbook corpus the local FAISS index uses,
  referenced from repo-root `assets/medical_textbooks/` (not copied). For the KB path the corpus was
  uploaded ONCE to S3 and the KB ingests it from there (as the Module 3 epilogue showed). Tiny fixtures
  live under `tests/`. No corpus is ever copied into the image (`.dockerignore` excludes `assets/`).
- **App artifact**: carried IN = [chat, chat_with_tools, public_retrieve, retrieve, _model_string,
  build_agent, run_agent, classify, load_classifier, audit_handler, audit_context, get_settings,
  Settings, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, respond, terraform/alb.tf, terraform/secrets.tf,
  terraform/iam.tf, terraform/monitoring.tf, terraform/backend.tf]; produced OUT = the SAME artifacts,
  PLUS new `medassist/rag/bedrock_kb.py` `bedrock_retrieve`, a `"bedrock"` branch in `public_retrieve`,
  new `medassist/specialists/sagemaker_classifier.py` `classify_remote`, config additions
  (`bedrock_kb_id` / `MEDASSIST_BEDROCK_KB_ID`, `classifier_endpoint` / `MEDASSIST_CLASSIFIER_ENDPOINT`,
  `aws_region`, `DEFAULT_MODEL_ID` settable to a `bedrock/...` string), and Terraform compliance
  resources (a customer-managed KMS key on the secrets / log group, an HTTPS ACM listener on the ALB, a
  CloudTrail trail) plus a `terraform/HIPAA_CHECKLIST.md`. No agent / routing / policy / memory /
  guardrail / trace body is rewritten.
- **Diagram index** (one entry per concept, diagrams are the primary teaching device):
  - Diagram slug: `medassist_all_in_account.mmd`
  - Diagram path: `plans/module8/video_epilogue/diagrams/medassist_all_in_account.mmd`
  - Description: two columns inside a trust-boundary box. LEFT "Module 8 today": a box "your AWS
    account" wraps the ECS Fargate task running the Gradio app (the request path enters via the ALB),
    but THREE arrows still leave the account: the model call goes to the OpenAI API, public-corpus
    retrieval goes to Pinecone (or a laptop FAISS index), and the classifier loads a local adapter. The
    app/ECS/ALB are in-account; the brain's three backends are not. RIGHT "this epilogue (E2)": the SAME
    app on the SAME ECS task, but the model arrow now points to Claude on Bedrock, the retrieval arrow
    to a Bedrock Knowledge Base, and the classifier arrow to a SageMaker endpoint, ALL inside the "your
    AWS account" boundary. Annotate that only config changed: `llm.client.chat`,
    `rag.retrieve.public_retrieve`, and `specialists.classify` are reached by name through config; the
    LangGraph graph, routing, policy, memory, and guardrails boxes are identical on both sides.
  - Diagram slug: `medassist_three_config_seams.mmd`
  - Diagram path: `plans/module8/video_epilogue/diagrams/medassist_three_config_seams.mmd`
  - Description: the three config seams that absorb the in-account swap. SEAM 1 (model):
    `config.DEFAULT_MODEL_ID` flows to two consumers - `llm.client.chat` ->
    `litellm.completion(model="bedrock/us.anthropic...")` (the converse route, used as-is), and
    `agent.graph._model_string` converts the first `/` to `:` giving `bedrock:us.anthropic...` for the
    langchain-aws provider on the react-agent path. SEAM 2 (retrieval): `config.retrieval_source`
    selects `public_retrieve`'s branch - "local" FAISS, "remote" Pinecone, or the NEW "bedrock" branch
    calling `bedrock_kb.bedrock_retrieve` -> `bedrock-agent-runtime` Retrieve. SEAM 3 (specialist):
    `config.classifier_endpoint` selects `classify`'s backend - the local adapter (`load_classifier`)
    or the NEW `sagemaker_classifier.classify_remote` -> `sagemaker-runtime` invoke_endpoint. Annotate
    the gotchas: the `us.` inference-profile prefix is required; LiteLLM reads AWS_REGION_NAME (not
    AWS_REGION); do not pass api_key for Bedrock; the endpoint Region must match the boto3 client. All
    three seams feed the unchanged agent.
  - Diagram slug: `medassist_hipaa_controls.mmd`
  - Diagram path: `plans/module8/video_epilogue/diagrams/medassist_hipaa_controls.mmd`
  - Description: the HIPAA control layers over the in-account stack (E3). A central "your AWS account"
    box holds the ECS task, Bedrock, the KB + S3, and the SageMaker endpoint, then four labeled rings
    around it. ENCRYPTION: a customer-managed KMS key encrypts Secrets Manager and the CloudWatch log
    group at rest; an ACM certificate on an HTTPS (443) ALB listener encrypts in transit (replacing the
    HTTP-only listener). ACCESS: the two v7 least-privilege roles (execution role: pull image + read
    secrets + kms:Decrypt + logs; task role: only the specific bedrock:InvokeModel, bedrock:Retrieve,
    and sagemaker:InvokeEndpoint actions, scoped, no `*`). AUDIT: CloudTrail records every AWS API call
    (who invoked the model, who read a secret) and the Langfuse `audit_handler` records every agent step
    (who asked what, which sources, what it cost), joined into one who-did-what trail. BAA: a legal ring
    labeled "AWS BAA via AWS Artifact + HIPAA-eligible services in a covered Region" wraps it all.
    Annotate: HIPAA-eligible is not the same as HIPAA-compliant - the customer configures the controls.

## App Delta

What `before/app/` already contains (== video_11 `after/app/`, byte-for-byte):
- `medassist/llm/client.py` - `chat(messages)` and `chat_with_tools(messages, tools)` route every
  model call through `litellm.completion(model=get_settings().model_id, ...)`; swapping provider is a
  config-only change.
- `medassist/rag/retrieve.py` - `retrieve(query, k)` (local FAISS via `get_index`/`set_index`) and
  `public_retrieve(query, k)` routing on `get_settings().retrieval_source` ("remote" ->
  `remote.remote_retrieve`, else local `retrieve`).
- `medassist/agent/graph.py` - `_model_string()` (reads `get_settings().model_id`, converts the first
  `/` to `:`, prefixes `openai:` if no provider), `build_agent`, `run_agent`, the tool wrappers.
- `medassist/specialists/classifier.py` - `load_classifier(adapter_dir, labels, encoder)` and
  `classify(...)` load the LoRA adapter locally and return a label + confidence (cached per adapter).
- `medassist/observability/langfuse_audit.py` - `audit_handler()` (the LangChain/LangGraph callback
  that captures every step under one durable trace), `audit_context(...)`, `audit_metadata(...)`.
- `medassist/config.py` - `get_settings()` returns `Settings(model_id, ..., retrieval_source,
  pinecone_*)`; `DEFAULT_MODEL_ID = "openai/gpt-4o-mini"` (overridable via `MEDASSIST_MODEL_ID`);
  `DEFAULT_RETRIEVAL_SOURCE = "local"` (overridable via `MEDASSIST_RETRIEVAL`); `require_secret(name)`.
- `medassist/app.py` - `respond(message, history)` drives the two-agent chatbot; the Gradio UI.
- `terraform/alb.tf` - the ALB with an HTTP (port 80) listener and the `/health` target-group check.
- `terraform/secrets.tf` - Secrets Manager entries for the OpenAI + serper keys (default KMS key).
- `terraform/iam.tf` - the execution role (ECR pull + secrets read + kms:Decrypt + logs) and the task
  role (scoped `bedrock:InvokeModel` + `bedrock:Retrieve`, no `*`).
- `terraform/monitoring.tf` - the CloudWatch log group, two alarms, and the Grafana workspace.
- `terraform/backend.tf` - encrypted remote S3 state with native `use_lockfile` locking.

What `after/app/` must add this video (three seams pointed at AWS + the compliance controls, no agent
rewrite):
- New `medassist/rag/bedrock_kb.py`:
  - `bedrock_retrieve(query, k=5) -> list[dict]` builds a `bedrock-agent-runtime` client and calls
    `retrieve(knowledgeBaseId=get_settings().bedrock_kb_id, retrievalQuery={"text": query},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}})`, then maps each
    `retrievalResults` item to `{"source": basename(item["location"]["s3Location"]["uri"]),
    "text": item["content"]["text"], "score": float(item.get("score", 0.0))}`. Same shape as
    `faiss_store.search` and `remote.remote_retrieve`, so `public_retrieve` and the agent's `retrieve`
    tool do not change.
- Edit `medassist/rag/retrieve.py` `public_retrieve` to add a `"bedrock"` branch BY EXACT NAME: if
  `get_settings().retrieval_source == "bedrock"`, lazily import `medassist.rag.bedrock_kb` and return
  `bedrock_kb.bedrock_retrieve(query, k=k)`; the existing "remote" and local branches are unchanged.
- New `medassist/specialists/sagemaker_classifier.py`:
  - `classify_remote(text, labels) -> dict` builds a `sagemaker-runtime` client and calls
    `invoke_endpoint(EndpointName=get_settings().classifier_endpoint, ContentType="application/json",
    Body=json.dumps({"inputs": text}))`, parses the JSON response, and returns the SAME
    `{"label": ..., "score": ...}` shape `classify` returns, so the agent's routing assist is unchanged.
- Edit `medassist/specialists/classifier.py` `classify` to add an in-account branch BY EXACT NAME: if
  `get_settings().classifier_endpoint`, lazily import `sagemaker_classifier` and return
  `classify_remote(text, labels)`; otherwise the existing local-adapter path is unchanged.
- Edit `medassist/config.py`: add `bedrock_kb_id` (read `MEDASSIST_BEDROCK_KB_ID`),
  `classifier_endpoint` (read `MEDASSIST_CLASSIFIER_ENDPOINT`), and `aws_region` (read
  `AWS_DEFAULT_REGION`) to `Settings`; `retrieval_source` may now be "local", "remote", or "bedrock";
  `DEFAULT_MODEL_ID` may be set to a `bedrock/...` string (the existing override already supports it).
- Terraform compliance additions (E3), each named over the existing files:
  - `terraform/kms.tf` (NEW): a customer-managed `aws_kms_key` + alias; `terraform/secrets.tf` and the
    `terraform/monitoring.tf` log group reference its ARN for encryption at rest (replacing the default
    AWS-owned key).
  - `terraform/alb.tf` (EDIT): add an `aws_lb_listener` on port 443 with `protocol = "HTTPS"`, an
    `ssl_policy`, and an ACM `certificate_arn` (encryption in transit), forwarding to the existing
    target group; the port-80 listener is changed to a redirect-to-HTTPS.
  - `terraform/cloudtrail.tf` (NEW): an `aws_cloudtrail` trail (multi-region, log validation on) writing
    to an encrypted S3 bucket, recording the management/data events that form the AWS side of the audit.
  - `terraform/iam.tf` (kept tight): the v7 roles are unchanged except the task role now also carries the
    scoped `sagemaker:InvokeEndpoint` on the specific endpoint ARN (still no `*`).
  - `terraform/HIPAA_CHECKLIST.md` (NEW): the capstone markdown checklist (BAA via AWS Artifact,
    encryption at rest + in transit, least-privilege access, end-to-end audit trail, HIPAA-eligible
    services in a covered Region), mapping each item to the resource that satisfies it.
- `medassist/agent/graph.py` (`_model_string` already handles a `bedrock/...` string),
  `agent/routing.py`, `agents/medassist.py`, `agents/researcher.py`, `guardrails/policy.py`,
  `observability/trace.py`, `observability/langfuse_audit.py`, and `app.py` are all UNCHANGED. They
  reach the model through LiteLLM/`_model_string`, retrieval through `public_retrieve`, and the
  classifier through `classify` by name; flipping config to Bedrock/KB/SageMaker is what re-points them.
- `app_artifact_in` = [chat, chat_with_tools, public_retrieve, retrieve, _model_string, build_agent,
  run_agent, classify, load_classifier, audit_handler, audit_context, get_settings, Settings,
  DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, respond, terraform/alb.tf, terraform/secrets.tf,
  terraform/iam.tf, terraform/monitoring.tf, terraform/backend.tf]
- `app_artifact_out` = the SAME artifacts PLUS `bedrock_kb.bedrock_retrieve`, the `"bedrock"` branch in
  `public_retrieve`, `sagemaker_classifier.classify_remote`, the endpoint branch in `classify`, config
  `bedrock_kb_id` / `classifier_endpoint` / `aws_region` (plus `DEFAULT_MODEL_ID` set to a `bedrock/...`
  string), and Terraform `kms.tf` / the HTTPS listener in `alb.tf` / `cloudtrail.tf` / the scoped
  `sagemaker:InvokeEndpoint` in `iam.tf` / `HIPAA_CHECKLIST.md`. No body rewrite of any agent path.

This mirrors the DoD epilogue rows VE2.1 (`config` points the model at `bedrock/...`, retrieval at the
Bedrock KB, and the classifier at the SageMaker endpoint via the swappable LiteLLM/config layer with no
agent change), VE2.2 (the app runs end to end on the in-account config; test with boto3 + Bedrock +
SageMaker mocked), VE3.1 (KMS at rest + an HTTPS listener in transit; access stays least-privilege),
VE3.2 (the audit trail combines Langfuse traces with AWS CloudTrail/CloudWatch logging), and VE3.3 (the
markdown HIPAA checklist as the capstone deliverable).

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Problem-first sequence (the
pain of a deployed app whose brain still leaves the account, the all-in-account picture, the three
config seams, the compliance controls, the audit trail, the BAA, the payoff):

- Slide 1: Title - "MedAssist Module 8 Epilogue: The HIPAA-Ready MedAssist". One line: the app already
  runs in our AWS account on ECS; now we bring the model, retrieval, and specialist in-account too and
  close the compliance story, the configuration a regulated medical deployment actually ships.
- Slide 2 (the pain): "The app is in-account, but the brain still leaves it three times". Module 8 put
  the Gradio app on ECS behind an ALB, but the model call still goes to the OpenAI API, public-corpus
  retrieval still hits Pinecone, and the classifier still loads a local adapter. For a hospital or
  insurer the request path, where the model runs, where the medical text lives, and what each AWS action
  records, is the hard part. Felt problem, no code.
- Slide 3 (the all-in-account picture): "Put the whole request path in your account". Carries the
  `medassist_all_in_account` diagram: the same app on the same ECS task, but the model arrow points to
  Claude on Bedrock, retrieval to a Bedrock Knowledge Base, and the classifier to a SageMaker endpoint,
  all inside the trust boundary. Only config changed.
- Slide 4 (three config seams): "Three seams we already built absorb the swap". Carries the
  `medassist_three_config_seams` diagram: Module 2 put the model behind LiteLLM (`DEFAULT_MODEL_ID`),
  Module 3 put public retrieval behind one switch (`public_retrieve` on `retrieval_source`), Module 5
  put the classifier behind `classify`. We set the model string to `bedrock/us.anthropic...`, add a
  `"bedrock"` retrieval branch, and add an endpoint branch in `classify`. The agent does not change.
- Slide 5 (the gotchas): "Three Bedrock details that bite". The `us.` inference-profile prefix is
  required (or a ValidationException about on-demand throughput); LiteLLM reads `AWS_REGION_NAME` (not
  `AWS_REGION`), boto3 reads `AWS_DEFAULT_REGION`; do not pass an `api_key` for Bedrock or it breaks the
  AWS credential chain. The SageMaker endpoint Region must match the boto3 client.
- Slide 6 (encryption + access): "Encrypt everything, scope everyone". Carries part of the
  `medassist_hipaa_controls` diagram: a customer-managed KMS key encrypts Secrets Manager and the
  CloudWatch logs at rest, an ACM HTTPS listener encrypts in transit (replacing HTTP), and the two v7
  least-privilege roles stay tight (the task role only invokes the specific Bedrock model, retrieves
  from the specific KB, and invokes the specific SageMaker endpoint, never `*`).
- Slide 7 (audit trail + BAA): "Record who did what, and sign the paper". The audit trail joins
  CloudTrail (every AWS API call) with the Langfuse `audit_handler` (every agent step: who asked what,
  which sources, what it cost) into one who-did-what record. HIPAA-eligible is not HIPAA-compliant: the
  customer signs the AWS BAA via AWS Artifact and configures the controls; use only HIPAA-eligible
  services in a covered Region.
- Slide 8 (the checklist + payoff): "The capstone checklist". Carries the `medassist_hipaa_controls`
  diagram in full and the `HIPAA_CHECKLIST.md` items (BAA, encryption at rest + in transit,
  least-privilege access, end-to-end audit trail, eligible services in a covered Region), each mapped to
  the resource that satisfies it. The whole MedAssist request path now runs inside one AWS account,
  encrypted, scoped, and audited. That is the finished, HIPAA-ready product, and it is where the course
  ends.

## Deliverables

- **Before notebook (unsolved)**: `module_8/epilogue/before/notebooks/hipaa_ready_medassist.ipynb`
- **After notebook (solved)**:    `module_8/epilogue/after/notebooks/hipaa_ready_medassist.ipynb`
- **Before app (full copy)**:     `module_8/epilogue/before/app/`  (== video_11 after/app)
- **After app (full copy)**:      `module_8/epilogue/after/app/`
- **Before slides (HTML deck)**:  `module_8/epilogue/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab setup (install boto3 + langchain-aws, AWS creds + Region via getpass) | 4 min | Code (runnable) |
| Section 1: Concept 1 - the app is in-account but the brain leaves it three times | 11 min | Problem + Diagram + 2 live-fill cells |
| Section 2: Concept 2 - point model, retrieval, AND the classifier at AWS with config | 13 min | Problem + Diagram + 2 live-fill cells |
| Section 3: Concept 3 - encrypt, scope, and audit; the HIPAA checklist | 10 min | Problem + Diagram + 2 live-fill cells |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook file: `hipaa_ready_medassist.ipynb`. The before notebook ships every teaching code cell as a
bare `# None`; the after notebook fills each one with the runnable reference shown under "AFTER fill".
Setup cells (installs, imports, credentials) are fully runnable in BOTH notebooks. This is the Module 8
HIPAA-ready capstone epilogue: the model is already behind LiteLLM, public retrieval is already behind
`public_retrieve`, and the classifier is already behind `classify`, so the teaching cells are about
pointing ALL THREE seams at AWS and layering the compliance controls, not about rewriting the agent.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist Module 8 Epilogue: The HIPAA-Ready MedAssist 🏥🔒

## What we build in this video

We take the finished, DEPLOYED MedAssist from Module 8 (the Gradio app already runs as a container on
AWS ECS Fargate behind a load balancer, with Terraform, Secrets Manager, scoped IAM roles, and
Grafana) and finish the in-account story. We point the THREE remaining outbound seams at AWS: the model
becomes Claude on Bedrock (through LiteLLM), public-corpus retrieval becomes a Bedrock Knowledge Base,
and the fine-tuned classifier becomes a SageMaker endpoint. Then we add the HIPAA-readiness controls:
KMS encryption at rest, an HTTPS listener for encryption in transit, the least-privilege roles kept
tight, an audit trail that joins the Langfuse traces with AWS CloudTrail, and a markdown HIPAA
checklist. The agent brain, the routing, the policy, memory, and the guardrails do not change.

## Learning objectives

By the end of this video you will be able to:
- Explain why a medical team runs the whole request path (model, retrieval, and specialist) inside its
  own AWS account, and what stays in-account on the Bedrock/KB/SageMaker path.
- Point MedAssist's model, public retrieval, and classifier at AWS through config, adding one thin
  backend module per seam with no change to the agent graph.
- Add the HIPAA-readiness controls in Terraform: a customer-managed KMS key for encryption at rest, an
  ACM HTTPS listener for encryption in transit, and the least-privilege roles kept scoped.
- Build the audit trail by joining CloudTrail (every AWS API call) with the Langfuse audit handler
  (every agent step), and assemble the capstone HIPAA checklist (BAA, encryption, access, audit).

MedAssist is informational, not diagnostic. It answers from the medical corpus and never gives
personalized diagnosis or dosing. The corpus is OCR-derived textbook text, so minor scanning artifacts
are expected.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup (Colab) ⚙️

We install boto3 (the `bedrock-agent-runtime` Retrieve client for the Knowledge Base and the
`sagemaker-runtime` client for the classifier endpoint) and langchain-aws (the Bedrock chat-model
provider the LangGraph agent path uses), then set our AWS credentials and Region with getpass, the same
habit we used for the OpenAI key. LiteLLM is already in the app. These setup cells are fully written and
runnable. Only the teaching cells later are left blank for me to fill on camera.
```

## Cell 2 - Code: Installs (fully runnable, both notebooks)

```python
# The app already depends on litellm, langgraph, faiss, sentence-transformers, haystack, mem0, peft,
# transformers, gradio, langfuse. For the in-account AWS path we add:
#   boto3          - bedrock-agent-runtime Retrieve (the Knowledge Base) AND sagemaker-runtime
#                    invoke_endpoint (the classifier endpoint)
#   langchain-aws  - the Bedrock chat-model provider used on the LangGraph react-agent path
# LiteLLM (already installed) uses boto3 to reach Bedrock for the direct model calls (the converse route).
!pip install -q -U boto3 langchain-aws
```

## Cell 3 - Code: Imports, AWS credentials via getpass, Region (fully runnable, both notebooks)

```python
import os
import getpass
import boto3

# Keep the same getpass habit we used for the OpenAI key, now applied to AWS credentials.
# Never hardcode these in a notebook. boto3 and LiteLLM both read them from the environment.
os.environ["AWS_ACCESS_KEY_ID"] = getpass.getpass("AWS Access Key ID: ")
os.environ["AWS_SECRET_ACCESS_KEY"] = getpass.getpass("AWS Secret Access Key: ")

# Gotcha: LiteLLM reads AWS_REGION_NAME; boto3 reads AWS_DEFAULT_REGION. We set BOTH to the same
# covered Region for the HIPAA path. Do NOT set an api_key for Bedrock - it breaks the AWS credential chain.
REGION = "us-east-1"
os.environ["AWS_REGION_NAME"] = REGION       # LiteLLM (the model call)
os.environ["AWS_DEFAULT_REGION"] = REGION    # boto3 (the Knowledge Base + SageMaker calls)

# Resources you created in this account (earlier module epilogues showed the builds). Set them for demos.
KB_ID = "REPLACE_WITH_YOUR_KNOWLEDGE_BASE_ID"
CLASSIFIER_ENDPOINT = "REPLACE_WITH_YOUR_SAGEMAKER_ENDPOINT_NAME"
# The Bedrock Claude model string. The us. prefix is a cross-region inference profile and is REQUIRED,
# or Bedrock raises a ValidationException about on-demand throughput.
BEDROCK_MODEL = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
print("Region:", REGION)
print("boto3 version:", boto3.__version__)
```

## Cell 4 - Markdown: What are we building today?

```markdown
## What are we building today? 🔁

MedAssist is already DEPLOYED: the Gradio app runs as a container on AWS ECS Fargate behind a load
balancer, all defined in Terraform. But the bot's brain still reaches OUTSIDE our AWS account three
times: the model call goes to the OpenAI API, public-corpus retrieval hits Pinecone, and the classifier
loads a local adapter. We are going to finish the in-account story and make it HIPAA-ready. We will:

1. See exactly which three arrows still leave the account, and why that is the hard part for regulated
   medical data.
2. Point the model at Claude on Bedrock, public retrieval at a Bedrock Knowledge Base, and the
   classifier at a SageMaker endpoint, all through config plus one thin backend module per seam.
3. Add the HIPAA-readiness controls in Terraform (KMS at rest, an HTTPS listener in transit, the scoped
   roles kept tight), join CloudTrail with the Langfuse audit trail, and write the capstone HIPAA
   checklist.

Because the model is already behind LiteLLM, retrieval behind `public_retrieve`, and the classifier
behind `classify`, this is config plus controls, not a new agent.
```

## Cell 5 - Markdown: Concept 1, Beat 1 (Problem) - the app is in-account but the brain leaves it three times

```markdown
## Concept 1: The app is in-account, but the brain still leaves it three times 🚪

### The problem

Module 8 put the Gradio app inside our AWS account: it runs as a container on ECS Fargate behind an
ALB. But three calls in the request path still leave the account: every model call goes to the OpenAI
API through LiteLLM, public-corpus retrieval goes to Pinecone, and the fine-tuned classifier loads a
local adapter (not in-account at all once deployed). For a hospital or insurer, the question is not "is
the agent good" but "does any part of the request path touch a service we do not control". Let's look at
exactly which config values control those three arrows, so we can feel what bringing them in-account
takes.

<!-- on camera: open config.py; point at DEFAULT_MODEL_ID (the model arrow), retrieval_source (the
retrieval arrow), and the classifier path (the specialist arrow); say "these are the three things that
still leave the account" -->
```

## Cell 6 - Code: Concept 1, Beat 1 (optional naive code, fully runnable) - show the three arrows that leave

```python
# Show the config values that send work OUTSIDE the AWS account today (the request path's three seams).
from medassist.config import get_settings

s = get_settings()
print("model goes to     :", s.model_id)          # openai/gpt-4o-mini -> the OpenAI API (out of account)
print("public retrieval  :", s.retrieval_source)  # 'remote' -> Pinecone (out of account), or 'local' (a laptop)
print("classifier        :", "local adapter (not in-account once deployed)")
# All three are reached by name through config (llm.client.chat, rag.retrieve.public_retrieve,
# specialists.classify). The agent never hardcodes a provider, so moving them in-account is config, not a rewrite.
```

## Cell 7 - Markdown: Concept 1, Beat 2 (Diagram) - all in-account

```markdown
### How the all-in-account picture differs

<!-- DIAGRAM: two columns inside a trust-boundary box. LEFT "Module 8 today": a box "your AWS account"
wraps the ECS Fargate task running the Gradio app (the request path enters via the ALB), but THREE
arrows still leave the account: the model call goes to the OpenAI API, public-corpus retrieval goes to
Pinecone (or a laptop FAISS index), and the classifier loads a local adapter. RIGHT "this epilogue (E2)":
the SAME app on the SAME ECS task, but the model arrow now points to Claude on Bedrock, the retrieval
arrow to a Bedrock Knowledge Base, and the classifier arrow to a SageMaker endpoint, ALL inside the
"your AWS account" boundary. Only config changed: llm.client.chat, rag.retrieve.public_retrieve, and
specialists.classify are reached by name through config; the LangGraph graph, routing, policy, memory,
and guardrails boxes are identical on both sides -->

[View diagram: all in-account](../../../../plans/module8/video_epilogue/diagrams/medassist_all_in_account.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows the same app on both sides. Only the three outbound arrows move: the model to Bedrock,
retrieval to a Knowledge Base, the classifier to a SageMaker endpoint, all inside the account.
```

## Cell 8 - Markdown: Concept 1, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: confirm our account can reach Claude on Bedrock

Before we touch MedAssist, let's just call Claude on Bedrock directly through LiteLLM, with the model
string and the credentials we set up. We send one tiny message and read the reply. This proves our
account can reach the model in-account, no app code involved.

<!-- on camera: call litellm.completion(model=BEDROCK_MODEL, messages=[...]); read the reply; stress
the us. prefix and AWS_REGION_NAME; say "this is the model, in our account" -->
```

## Cell 9 - Code: Concept 1, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Call Claude on Bedrock directly through LiteLLM, standalone (no MedAssist app here).
import litellm

resp = litellm.completion(
    model=BEDROCK_MODEL,  # bedrock/us.anthropic.claude-haiku-4-5-... (the us. profile prefix is required)
    messages=[{"role": "user", "content": "In one sentence, what is a normal resting heart rate?"}],
)
print(resp.choices[0].message.content)
# This reached Bedrock in our account using the AWS credential chain (no api_key passed).
```

## Cell 10 - Markdown: Concept 1, Beat 4 (app-build lead-in) - point the model config at Bedrock

```markdown
### Now we add this to MedAssist: point the model config at Bedrock

Now we make the deployed agent use that model. We set `MEDASSIST_MODEL_ID` to our Bedrock string and
confirm both consumers pick it up: `llm.client.chat` passes `get_settings().model_id` straight to
`litellm.completion`, and `agent.graph._model_string()` reads the same value and converts the first `/`
to `:`, giving `bedrock:us.anthropic...` for the langchain-aws provider. We do NOT touch
`chat`, `build_agent`, or any tool. Flipping the config string is the whole change for the model seam.

<!-- on camera: set MEDASSIST_MODEL_ID=BEDROCK_MODEL; call _model_string() and show it returns
bedrock:us.anthropic...; say "the graph never changed; config re-pointed the model" -->
```

## Cell 11 - Code: Concept 1, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Point MedAssist's model at Bedrock via config; both the direct and agent paths read it by name.
import os
from medassist.config import get_settings
from medassist.agent import graph

os.environ["MEDASSIST_MODEL_ID"] = BEDROCK_MODEL  # the one switch for the model seam

print("config model_id     :", get_settings().model_id)     # bedrock/us.anthropic.claude-haiku-4-5-...
print("agent model string  :", graph._model_string())       # bedrock:us.anthropic... (first / -> :)
# llm.client.chat and build_agent are untouched: they read the model through config/_model_string by name.
```

## Cell 12 - Markdown: Concept 2, Beat 1 (Problem) - retrieval and the classifier still are not in-account

```markdown
## Concept 2: Point retrieval AND the classifier at AWS too 🗂️🧠

### The problem

The model is on Bedrock now, but `public_retrieve` still answers public-corpus questions from Pinecone
or a local index, and `classify` still loads a local adapter. To run the WHOLE request path in-account
we need public retrieval to come from a Bedrock Knowledge Base over our corpus in S3, and the classifier
to come from a SageMaker endpoint that serves the fine-tuned model. We already have both from earlier
module epilogues; what is missing in this app is the query/invoke path and the config branch that route
`public_retrieve` and `classify` there. Crucially, each new path must return the SAME contract the
existing one returns (`{source, text, score}` passages; a `{label, score}` classification), so routing,
the grounding policy, and the agent do not change.

<!-- on camera: open retrieve.py public_retrieve and classifier.py classify; show each already branches;
say "we add a 'bedrock' branch and an endpoint branch the same way; nothing downstream changes" -->
```

## Cell 13 - Markdown: Concept 2, Beat 2 (Diagram) - the three config seams

```markdown
### The three config seams that absorb the swap

<!-- DIAGRAM: the three config seams. SEAM 1 (model): config.DEFAULT_MODEL_ID flows to two consumers -
llm.client.chat -> litellm.completion(model="bedrock/us.anthropic...") (the converse route, used as-is),
and agent.graph._model_string converts the first / to : giving bedrock:us.anthropic... for the
langchain-aws provider. SEAM 2 (retrieval): config.retrieval_source selects public_retrieve's branch -
"local" FAISS, "remote" Pinecone, or the NEW "bedrock" branch calling bedrock_kb.bedrock_retrieve ->
bedrock-agent-runtime Retrieve. SEAM 3 (specialist): config.classifier_endpoint selects classify's
backend - the local adapter (load_classifier) or the NEW sagemaker_classifier.classify_remote ->
sagemaker-runtime invoke_endpoint. Annotate the gotchas: the us. inference-profile prefix is required;
LiteLLM reads AWS_REGION_NAME (not AWS_REGION); do not pass api_key for Bedrock; the endpoint Region
must match the boto3 client. All three seams feed the unchanged agent -->

[View diagram: the three config seams](../../../../plans/module8/video_epilogue/diagrams/medassist_three_config_seams.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

The diagram shows all three seams were built earlier (LiteLLM in Module 2, public_retrieve in Module 3,
classify in Module 5). The epilogue just sets config values; everything downstream reads them by name.
```

## Cell 14 - Markdown: Concept 2, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: query the Knowledge Base and invoke the SageMaker endpoint

Let's exercise the two new backends directly, standalone. First we query the Bedrock Knowledge Base and
shape its results into our `{source, text, score}` passage contract. Then we invoke the SageMaker
classifier endpoint and read back the `{label, score}` it returns. These are the exact mappings
`bedrock_retrieve` and `classify_remote` will do, proven in isolation before we wire them into the app.

<!-- on camera: client.retrieve(knowledgeBaseId, retrievalQuery, retrievalConfiguration); map content.text,
basename(location.s3Location.uri), score; then sm.invoke_endpoint(EndpointName, Body=json); parse label+score -->
```

## Cell 15 - Code: Concept 2, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Exercise both new backends standalone (no app here): the KB Retrieve, then the SageMaker endpoint.
import os
import json
import boto3

# 1) Bedrock Knowledge Base -> {source, text, score} passages.
kb = boto3.client("bedrock-agent-runtime")
r = kb.retrieve(
    knowledgeBaseId=KB_ID,
    retrievalQuery={"text": "What is hypertension?"},
    retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 3}},
)
for item in r.get("retrievalResults", []):
    uri = item.get("location", {}).get("s3Location", {}).get("uri", "knowledge-base")
    print(round(float(item.get("score", 0.0)), 3), os.path.basename(uri), "->", item["content"]["text"][:70])

# 2) SageMaker endpoint -> {label, score} for the classifier.
sm = boto3.client("sagemaker-runtime")
resp = sm.invoke_endpoint(
    EndpointName=CLASSIFIER_ENDPOINT,
    ContentType="application/json",
    Body=json.dumps({"inputs": "What is a normal resting heart rate for an adult?"}),
)
payload = json.loads(resp["Body"].read())
print("classifier ->", payload)  # same {label, score} shape classify returns locally
```

## Cell 16 - Markdown: Concept 2, Beat 4 (app-build lead-in) - add the two backends and the config branches

```markdown
### Now we add this to MedAssist: bedrock_retrieve + classify_remote plus the config branches

Now the real change. We add `medassist/rag/bedrock_kb.py` with `bedrock_retrieve(query, k)` (the KB
mapping we just proved, reading the KB id from `get_settings().bedrock_kb_id`) and
`medassist/specialists/sagemaker_classifier.py` with `classify_remote(text, labels)` (the endpoint
invoke, reading the name from `get_settings().classifier_endpoint`). Then we add a `"bedrock"` branch to
`rag/retrieve.public_retrieve` and an endpoint branch to `specialists/classifier.classify`. The
existing branches are unchanged. Because each new path returns the same contract, the agent's `retrieve`
tool, `dispatch_retrieval`, `grounding_policy`, and the routing assist do not change.

<!-- on camera: write bedrock_retrieve and classify_remote reading get_settings(); add the 'bedrock'
branch to public_retrieve and the endpoint branch to classify; stress nothing downstream changes -->
```

## Cell 17 - Code: Concept 2, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# medassist/rag/bedrock_kb.py: the same passage contract, backed by the Bedrock Knowledge Base.
import os
import json
import boto3
from medassist.config import get_settings


def bedrock_retrieve(query: str, k: int = 5) -> list[dict]:
    kb_id = get_settings().bedrock_kb_id
    if not kb_id:
        raise RuntimeError("MEDASSIST_BEDROCK_KB_ID is not set; cannot query the Bedrock Knowledge Base.")
    client = boto3.client("bedrock-agent-runtime")
    resp = client.retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}},
    )
    results = []
    for item in resp.get("retrievalResults", []):
        uri = item.get("location", {}).get("s3Location", {}).get("uri", "knowledge-base")
        results.append(
            {
                "source": os.path.basename(uri),
                "text": item["content"]["text"],
                "score": float(item.get("score", 0.0)),
            }
        )
    return results


# medassist/specialists/sagemaker_classifier.py: the same {label, score}, backed by a SageMaker endpoint.
def classify_remote(text: str, labels: list[str]) -> dict:
    endpoint = get_settings().classifier_endpoint
    if not endpoint:
        raise RuntimeError("MEDASSIST_CLASSIFIER_ENDPOINT is not set; cannot invoke the SageMaker endpoint.")
    client = boto3.client("sagemaker-runtime")
    resp = client.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="application/json",
        Body=json.dumps({"inputs": text}),
    )
    payload = json.loads(resp["Body"].read())
    return {"label": payload["label"], "score": float(payload["score"])}


# And the two config branches (existing branches stay):
#   rag/retrieve.public_retrieve:
#       if get_settings().retrieval_source == "bedrock":
#           from medassist.rag import bedrock_kb
#           return bedrock_kb.bedrock_retrieve(query, k=k)
#   specialists/classifier.classify:
#       if get_settings().classifier_endpoint:
#           from medassist.specialists import sagemaker_classifier
#           return sagemaker_classifier.classify_remote(text, labels)
# The retrieve tool, dispatch_retrieval, grounding_policy, and the routing assist call these by name,
# so they do not change.
print("bedrock_retrieve + classify_remote defined; KB:", os.environ.get("MEDASSIST_BEDROCK_KB_ID"),
      "endpoint:", os.environ.get("MEDASSIST_CLASSIFIER_ENDPOINT"))
```

## Cell 18 - Markdown: Concept 3, Beat 1 (Problem) - in-account is not yet HIPAA-ready

```markdown
## Concept 3: Encrypt, scope, and audit; the HIPAA checklist ✅

### The problem

Every backend is in-account now, but in-account is not the same as HIPAA-ready. A compliance reviewer
will ask three fair questions: is the data encrypted at rest and in transit, can every identity touch
only what it needs, and is there a durable record of who did what. Our deploy is close: Secrets Manager
and CloudWatch logs use the default AWS-owned key, the ALB still listens on plain HTTP, and we have
Langfuse traces but no AWS-side audit. We close the gap with three controls we add in Terraform plus the
audit trail we already started, and then we write the capstone HIPAA checklist. HIPAA-eligible services
do not make us compliant; configuring these controls is what does.

<!-- on camera: say "in-account is not HIPAA-ready"; open alb.tf (HTTP only) and secrets.tf (default
key); say "we add KMS, an HTTPS listener, and an audit trail, then write the checklist" -->
```

## Cell 19 - Markdown: Concept 3, Beat 2 (Diagram) - the HIPAA control layers

```markdown
### Why this matters: encryption, access, audit, and the BAA

<!-- DIAGRAM: the HIPAA control layers over the in-account stack (E3). A central "your AWS account" box
holds the ECS task, Bedrock, the KB + S3, and the SageMaker endpoint, then four labeled rings around it.
ENCRYPTION: a customer-managed KMS key encrypts Secrets Manager and the CloudWatch log group at rest;
an ACM certificate on an HTTPS (443) ALB listener encrypts in transit (replacing the HTTP-only listener).
ACCESS: the two v7 least-privilege roles (execution role: pull image + read secrets + kms:Decrypt + logs;
task role: only the specific bedrock:InvokeModel, bedrock:Retrieve, and sagemaker:InvokeEndpoint actions,
scoped, no *). AUDIT: CloudTrail records every AWS API call (who invoked the model, who read a secret)
and the Langfuse audit_handler records every agent step (who asked what, which sources, what it cost),
joined into one who-did-what trail. BAA: a legal ring labeled "AWS BAA via AWS Artifact + HIPAA-eligible
services in a covered Region" wraps it all. Annotate: HIPAA-eligible is not the same as HIPAA-compliant -
the customer configures the controls -->

[View diagram: the HIPAA control layers](../../../../plans/module8/video_epilogue/diagrams/medassist_hipaa_controls.mmd)
> Diagram coming via /build-diagrams - the file above will contain the Mermaid source once built.

This is the payoff for a medical team: the model, retrieval, and specialist all in-account, encrypted at
rest and in transit, reachable only by least-privilege roles, and recorded end to end. That is the
HIPAA-ready boundary VE3 documents.
```

## Cell 20 - Markdown: Concept 3, Beat 3 (isolated demo lead-in)

```markdown
### Isolated demo: read the in-transit and at-rest knobs, and one Langfuse step

Let's look at the two encryption knobs as plain values, standalone: the ALB listener protocol (HTTP
today, HTTPS after) and whether a secret references a customer-managed KMS key. Then we attach the
Langfuse `audit_handler` to one tiny agent run so a single step lands as an auditable observation. This
is the audit half in isolation, before we assemble the full checklist.

<!-- on camera: print the listener protocol + a placeholder kms_key_arn (the at-rest/in-transit knobs);
then run one agent turn with config={"callbacks": [audit_handler()]}; say "that step is now on the audit trail" -->
```

## Cell 21 - Code: Concept 3, Beat 3 (isolated demo, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# Look at the encryption knobs as values, and put one agent step on the Langfuse audit trail, standalone.
from medassist.observability.langfuse_audit import audit_handler
from medassist.agent.graph import build_agent

# The two encryption knobs we will set in Terraform (shown here as the values they become).
listener_protocol_before, listener_protocol_after = "HTTP", "HTTPS"        # in transit (ALB listener)
secret_kms_key_arn = "arn:aws:kms:us-east-1:<acct>:key/<customer-managed>"  # at rest (Secrets Manager + logs)
print("in transit :", listener_protocol_before, "->", listener_protocol_after)
print("at rest    :", secret_kms_key_arn)

# Put one agent step on the durable audit trail (who-did-what), using the handler we built in Module 6.5.
agent = build_agent()
agent.invoke(
    {"messages": [{"role": "user", "content": "What does insulin do?"}]},
    config={"callbacks": [audit_handler()]},   # Langfuse captures this step as an auditable observation
)
print("one agent step recorded on the Langfuse audit trail")
```

## Cell 22 - Markdown: Concept 3, Beat 4 (app-build lead-in) - add KMS + HTTPS + CloudTrail and the checklist

```markdown
### Now we add this to MedAssist: the Terraform controls and the HIPAA checklist

Finally we add the controls to the deploy. In Terraform we add `kms.tf` (a customer-managed KMS key) and
reference its ARN from `secrets.tf` and the `monitoring.tf` log group (encryption at rest); we add an
HTTPS `aws_lb_listener` on 443 with an ACM certificate to `alb.tf` and redirect HTTP to it (encryption
in transit); and we add `cloudtrail.tf` (a multi-region trail to an encrypted bucket) for the AWS side
of the audit. The v7 roles stay scoped (the task role only gains the specific `sagemaker:InvokeEndpoint`).
Then we write `terraform/HIPAA_CHECKLIST.md` mapping each requirement to the resource that satisfies it.
We do NOT change the agent; this is deploy policy plus a document.

<!-- on camera: write the kms key + the 443 HTTPS listener + cloudtrail; show the task role InvokeEndpoint;
fill the HIPAA_CHECKLIST.md rows; say "eligible is not compliant - these controls are what make it ready" -->
```

## Cell 23 - Code: Concept 3, Beat 4 (app build, bare # None in before)

```python
# None
```

AFTER fill (the on-camera reference in `after/notebooks/`):

```python
# The Terraform compliance delta (shown as the HCL we add) plus the capstone checklist. No agent change.
KMS_TF = '''
# terraform/kms.tf - a customer-managed key for encryption at rest (Secrets Manager + CloudWatch logs).
resource "aws_kms_key" "medassist" {
  description             = "MedAssist at-rest encryption (secrets + logs)"
  enable_key_rotation     = true
  deletion_window_in_days = 30
}
resource "aws_kms_alias" "medassist" {
  name          = "alias/${var.project_name}"
  target_key_id = aws_kms_key.medassist.key_id
}
'''  # secrets.tf: aws_secretsmanager_secret { kms_key_id = aws_kms_key.medassist.arn }
     # monitoring.tf: aws_cloudwatch_log_group { kms_key_id = aws_kms_key.medassist.arn }

HTTPS_TF = '''
# terraform/alb.tf (add) - encryption in transit: HTTPS listener + redirect HTTP -> HTTPS.
resource "aws_lb_listener" "https" {
  load_balancer_arn = aws_lb.app.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.acm_certificate_arn
  default_action { type = "forward"  target_group_arn = aws_lb_target_group.app.arn }
}
'''  # the port-80 listener changes its default_action to type = "redirect" (-> HTTPS 443)

CLOUDTRAIL_TF = '''
# terraform/cloudtrail.tf - the AWS side of the audit trail (every API call, who-did-what).
resource "aws_cloudtrail" "medassist" {
  name                          = "${var.project_name}-trail"
  s3_bucket_name                = aws_s3_bucket.audit.id
  is_multi_region_trail         = true
  enable_log_file_validation    = true
  kms_key_id                    = aws_kms_key.medassist.arn
}
'''  # iam.tf task role also gains a scoped statement: actions=["sagemaker:InvokeEndpoint"],
     # resources=["arn:aws:sagemaker:${var.aws_region}:*:endpoint/${var.project_name}-classifier"]  (no *)

HIPAA_CHECKLIST = """
# MedAssist HIPAA readiness checklist (capstone)
- [x] Business Associate Agreement signed with AWS via AWS Artifact (eligible != compliant).
- [x] Only HIPAA-eligible services used (ECS/Fargate, Bedrock, SageMaker, KMS, Secrets Manager,
      CloudTrail, CloudWatch, S3) in a covered Region.
- [x] Encryption at rest: customer-managed KMS key on Secrets Manager and the CloudWatch log group.
- [x] Encryption in transit: ACM certificate on an HTTPS (443) ALB listener; HTTP redirects to HTTPS.
- [x] Least-privilege access: distinct execution and task roles; task role scoped to the specific
      bedrock:InvokeModel, bedrock:Retrieve, and sagemaker:InvokeEndpoint actions/resources (no *).
- [x] Audit trail: CloudTrail (every AWS API call) joined with the Langfuse audit_handler (every
      agent step: who asked what, which sources, what it cost).
"""
print("Terraform controls + HIPAA_CHECKLIST.md authored; agent, routing, policy, memory unchanged.")
```

## Cell 24 - Markdown: Wrap-up and the finished course

```markdown
## What MedAssist is now: the finished, HIPAA-ready product 🎯

We finished the in-account story. We changed three config seams: the model became Claude on Bedrock
through LiteLLM, public-corpus retrieval became a Bedrock Knowledge Base through one new module
(`medassist/rag/bedrock_kb.py`) and a `"bedrock"` branch, and the fine-tuned classifier became a
SageMaker endpoint through one new module (`medassist/specialists/sagemaker_classifier.py`) and an
endpoint branch in `classify`. The LangGraph graph, the tools, the routing, the grounding policy, mem0,
and the guardrails ran unchanged, because each new backend returns the same contract. Then we made it
HIPAA-ready: a customer-managed KMS key for encryption at rest, an ACM HTTPS listener for encryption in
transit, the two least-privilege roles kept tight, an audit trail joining CloudTrail with the Langfuse
audit handler, and a capstone HIPAA checklist. The whole MedAssist request path now runs inside one AWS
account, encrypted, scoped, and recorded.

Two take-homes to remember:
- Eligible is not compliant: AWS publishes the HIPAA-eligible service list and provides KMS, IAM, and
  CloudTrail, but YOU sign the BAA via AWS Artifact, choose a covered Region, keep PHI off the public
  network (VPC endpoints / PrivateLink for the bedrock-runtime, sagemaker-runtime, and CloudWatch Logs
  services), and configure the controls. The shared-responsibility line is yours to hold.
- Prove the boundary, do not assume it: rerun the production probe set on the in-account build and check
  that no service in the request path is outside the account, that every secret and log is on the
  customer-managed key, and that the same question lands on BOTH the CloudTrail and the Langfuse trail.

That is MedAssist, finished: built incrementally across eight modules from a single scripted OpenAI call
into a deployed, monitored, HIPAA-ready medical assistant whose model, retrieval, and specialist all run
inside one AWS account. The next step is the on-camera apply with real AWS credentials, signing the BAA,
and the periodic compliance review, the operational follow-ups a real team owns from here.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (Cell 0 has title with emoji + objectives)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (bedrock_kb.bedrock_retrieve, the "bedrock" branch in public_retrieve,
      sagemaker_classifier.classify_remote, the endpoint branch in classify, config bedrock_kb_id /
      classifier_endpoint / aws_region, DEFAULT_MODEL_ID as a bedrock/... string; Terraform kms.tf, the
      HTTPS listener in alb.tf, cloudtrail.tf, the scoped sagemaker:InvokeEndpoint in iam.tf,
      HIPAA_CHECKLIST.md; chat, public_retrieve, classify, audit_handler, _model_string untouched)
- [ ] Colab setup: install (Cell 2: boto3 + langchain-aws) + imports + AWS creds via getpass + Region
      (Cell 3, both AWS_REGION_NAME and AWS_DEFAULT_REGION), all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 DIAGRAM cells, 3 matching index entries)
- [ ] Every teaching code cell is a bare `# None` (Cells 9, 11, 15, 17, 21, 23)
- [ ] Beat 3 is an isolated demo; Beat 4 advances MedAssist
- [ ] Beat 4 references the prior app artifact by exact name (config.model_id / _model_string;
      public_retrieve / retrieval_source / get_settings; classify / classifier_endpoint;
      audit_handler / build_agent; terraform secrets.tf / alb.tf / iam.tf / monitoring.tf)
- [ ] app_artifact_in / app_artifact_out stated in App Delta
- [ ] Slides outline present (8-slide before-side deck)
- [ ] Dataset referenced from assets/medical_textbooks/ (same MedQA corpus), uploaded once to S3 for the
      KB (as in the Module 3 epilogue); no copy into the app or the image
- [ ] Library versions: boto3 current 1.43.x (bedrock-agent-runtime Retrieve + sagemaker-runtime
      invoke_endpoint) + langchain-aws (Bedrock provider) (`!pip install -q -U boto3 langchain-aws`);
      model bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0 (us. inference-profile prefix required);
      Terraform >= 1.11
- [ ] Recording timing reasonable for one video (~38 min)
- [ ] Bridges to the finished course (the on-camera apply, the BAA, the compliance review) in the wrap-up
- [ ] before/app == video_11 after/app recorded; app_artifact_in == video_11 app_artifact_out
- [ ] Three config seams (model via LiteLLM, retrieval via public_retrieve, classifier via classify):
      no agent / tool / routing / policy / memory / guardrail / trace body rewritten
- [ ] SageMaker appears ONLY here in the AWS epilogue (in-account specialist), reached via boto3
      sagemaker-runtime invoke_endpoint; the model via LiteLLM, the KB via boto3 bedrock-agent-runtime;
      LiteLLM reads AWS_REGION_NAME, boto3 reads AWS_DEFAULT_REGION; no api_key passed for Bedrock
- [ ] HIPAA controls: KMS at rest, ACM HTTPS in transit, least-privilege roles, CloudTrail + Langfuse
      audit trail, the HIPAA_CHECKLIST.md capstone; HIPAA-eligible is not HIPAA-compliant noted

# RESEARCH VALIDATED (June 2026)

1. https://aws.amazon.com/blogs/industries/hipaa-compliance-for-generative-ai-solutions-on-aws/ - AWS
   architects SageMaker AI, Bedrock, and Q Business so customers can deploy in conformance with HIPAA;
   HIPAA-eligible is NOT the same as HIPAA-compliant (customers must configure and implement controls);
   AWS offers 166+ HIPAA-eligible services and provides KMS, access controls, and encryption while the
   customer owns security IN the cloud (shared responsibility). This is the E3 framing and the checklist.
2. https://docs.litellm.ai/docs/providers/bedrock - LiteLLM addresses Bedrock with a `bedrock/<model>`
   model string over boto3 / the AWS credential chain (the converse route for supported models); it
   reads `AWS_REGION_NAME` (not `AWS_REGION`) and you must NOT pass an `api_key` for Bedrock. This is the
   model seam (Cell 3, Cell 11) and the gotchas slide.
3. https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html - Claude models
   on Bedrock require a cross-region inference profile; prefix the model id with `us.`, `eu.`, or `apac.`
   (e.g. `us.anthropic.claude-haiku-4-5-20251001-v1:0`) or invocation fails with a ValidationException
   that on-demand throughput is not supported. This pins the exact model string the plan uses.
4. https://docs.langchain.com/oss/python/integrations/chat/bedrock - langchain-aws ChatBedrockConverse
   (the `bedrock:` provider resolved by `_model_string`) is built on the Bedrock converse API and
   supports native Claude tool calling, so `create_react_agent` runs unchanged on Bedrock; install with
   `pip install langchain-aws boto3`. This is why the agent path needs no rewrite.
5. https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Retrieve.html - the
   Retrieve API takes knowledgeBaseId, retrievalQuery={"text": ...}, and
   retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": k}}; each retrievalResults
   item carries content.text, location.s3Location.uri, and score, mapping exactly to MedAssist's
   {source, text, score} contract so public_retrieve and the retrieve tool do not change (Cell 15/17).
6. https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-test-endpoints.html - after a
   SageMaker model is deployed to a real-time endpoint, you send inference with the sagemaker-runtime
   InvokeEndpoint API (boto3 `invoke_endpoint(EndpointName, ContentType, Body)`); the Region of the
   boto3 client must match the endpoint Region. This is the specialist seam (Cell 15/17), the
   classify_remote path, and the scoped sagemaker:InvokeEndpoint IAM statement.
7. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/secrets-envvar-secrets-manager.html - an
   ECS task references secrets by ARN via the `secrets` block (`valueFrom`) and the EXECUTION role needs
   secretsmanager:GetSecretValue plus kms:Decrypt; a customer-managed KMS key on the secret means the
   key never enters the image or the task definition. This is the at-rest encryption + least-privilege
   wiring (kms.tf, secrets.tf, iam.tf).
8. https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/lb_listener - an
   aws_lb_listener with protocol = "HTTPS", an ssl_policy, and certificate_arn (from ACM) terminates
   TLS at the ALB (encryption in transit); a port-80 listener can use a redirect default_action to force
   HTTPS. This is the in-transit control added to alb.tf.
9. https://docs.aws.amazon.com/awscloudtrail/latest/userguide/cloudtrail-create-and-update-a-trail.html
   - a multi-region CloudTrail with log file validation, writing to an encrypted S3 bucket, records the
   management (and optionally data) API calls that form the AWS side of the audit trail (who invoked the
   model, who read a secret), complementing the application-level Langfuse trace. This is cloudtrail.tf.
10. https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/cloudwatch-logs-and-interface-VPC.html -
    CloudWatch Logs supports interface VPC endpoints (PrivateLink), and Bedrock/SageMaker runtime do too,
    so PHI can stay off the public network with private connectivity from the tasks to the in-account
    services. This is the "keep PHI off the public network" take-home in the wrap-up and slides 6-8.
```
