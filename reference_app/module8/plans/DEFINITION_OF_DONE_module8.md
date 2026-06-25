# MedAssist Module 8 app - Definition of Done

Status: Built (offline-verifiable rows green; live-cloud / manual rows are on-camera)
Owner: Axel Sirota
Last updated: 2026-06-25

This document is the single source of truth for the MODULE 8 SLICE of the MedAssist app, organized
BY VIDEO. Each video section states what it adds to the app (here mostly DEPLOY/INFRA files, not the
bot's brain) and the checklist items (V-rows) that make it done. Enforcement is CHECKLIST ONLY.

NOTE: no research found for module 8 - this DoD was written in FALLBACK mode (outline + a focused
per-video web-validation pass on the NEW infra Docker, ECR, ECS/Fargate, ALB, VPC, IAM, Secrets
Manager, Terraform, and Grafana). Run /run-research-module 8 for the deeper version.

PRECONDITION: this DoD extends the prior module's app (Module 7, or Module 6.5/6 if Module 7 is not
yet written) and references the INHERITED APP by exact name, NOT any deploy files (Module 8 is the
first deploy module). Module 8 is INFRA/DEPLOY: it ships the EXISTING MedAssist - it does NOT change
the bot's brain. The inherited symbols it packages and serves are the finished agent app:
`agents/medassist.py` `build_medassist()`, `agents/researcher.py` `build_researcher()`/`research()`,
`agent/graph.py` `build_agent()`, `observability/trace.py` `trace` (and, if Module 6.5 is included,
`observability/langfuse_audit.py` `audit_handler()`), `app.py` `respond()` + the Gradio launch, and
`config`. Module 8's app dir starts as a copy of the finished prior-module app, then ADDS deploy
artifacts alongside it (a `Dockerfile`, a `deploy/` script dir, a `terraform/` dir). Build order is
the prior module then Module 8; the DoD can be written before the build. (The Module 1-7 apps are not
built yet; building happens in the builder phase of the workflow, later. This is the DoD only.)

## Testing model (read first)

PRIMARY CHECK IS MANUAL VERIFICATION, not automated tests. This module produces infrastructure, and
infra steps cannot be unit-tested: they are verified by running them. The manual checks are the spine
of done here:
- the container RUNS LOCALLY and serves the same Gradio app as the laptop version;
- `terraform plan` is CLEAN (no errors, the diff is the expected stack);
- after `terraform apply` the ALB URL SERVES the app;
- Grafana SHOWS metrics, logs, and the probe traffic in real time.
Where authored CODE exists (the `Dockerfile`, the build/push script, the Terraform that is just HCL,
a small env/health helper in the app) a light SMOKE check is added (the Dockerfile builds; the script
runs against a mocked aws/docker CLI; `terraform validate` and `terraform fmt -check` pass on the
HCL). There is NO DeepEval in this module; v11 is the manual Gradio/probe scorecard against the prior
production-less baseline, watched live in Grafana.

TERRAFORM HOUSE RULES (baked into the V-rows below, from the repo CLAUDE.md):
- run `terraform init` for new modules;
- every `plan` writes to a gitignored `terraform/terraform_plans/{datetime}.tfplan`;
- every `apply` runs against a SAVED plan file (never a bare `apply`);
- NEVER run `terraform destroy` yourself - the teardown video DOCUMENTS the destroy flow; Axel runs
  any real destroy by hand;
- NEVER delete the Terraform state or any `.tfstate` file.

## The build model (read first)

ONE canonical app, `reference_app/`, built per module in its own dir. Module 8 does NOT add a new
capability to the bot; it adds DEPLOYABILITY and OPERABILITY: the existing MedAssist is packaged as a
container, pushed to a registry, and stood up on AWS ECS Fargate behind an Application Load Balancer
with its whole stack defined in Terraform, secrets in Secrets Manager, a least-privilege task role,
and a Grafana monitoring stack. GRADIO IS LIVE THROUGHOUT: the same chat window that has been the
front end since Module 1 is exactly what gets containerized and served behind the load balancer. The
window is never removed or rebuilt; it is now reachable at a production URL. Course before/after
materials are SLICED from the built app later.

Paths are relative to `reference_app/module8/`. Authored deploy artifacts live OUTSIDE the
`medassist/` package: `Dockerfile` (repo root of the module app), `deploy/` (the build/push script),
`terraform/` (the HCL stack). "test"/"smoke" items live under `tests/`. AWS, Docker, and Terraform
CLIs are mocked in the smoke layer; no live cloud calls in tests.

## 1. What we are building (Module 8 slice)

The prior module left MedAssist as a fully built agent app (two agents, RAG, specialists, memory,
guardrails, observability, optionally a Langfuse audit trail) that runs only on a laptop behind a
local Gradio window. The felt pain: a regulated medical product cannot ship as "run this script on my
machine" - it needs a reproducible, monitored, least-privilege cloud deployment. Module 8 ships
MedAssist the way a real product ships: containerize it, push the image to a registry, define the
entire AWS stack as code with Terraform, go live behind a load balancer with secrets and tight
permissions, then watch it with Grafana and prove it on the probe set in production.

Scope IN (Module 8), each tied to a video below:
- a `Dockerfile` that packages the inherited Gradio app, runnable locally (v2).
- a `deploy/` build-and-push script that creates an ECR repo and pushes the versioned image (v3).
- a `terraform/` project: provider, remote state (S3 + DynamoDB lock), variables (v4).
- Terraform for the VPC (public + private subnets, security groups) and the ECS cluster (v5).
- Terraform for the ECS task definition, the ECS service, and the ALB with a health check (v6).
- Terraform for Secrets Manager + a least-privilege task role and execution role (v7).
- the `plan` -> saved tfplan -> `apply` go-live flow reaching the ALB URL (v8).
- a Grafana + metrics/logs monitoring stack with dashboards and alerts (v9).
- update / roll back / DOCUMENTED teardown operations (v10).
- the production probe scorecard watched live in Grafana (v11).

Scope OUT (later / epilogue):
- moving the model, retrieval, and specialists fully in-account on Bedrock/KB/SageMaker - that is the
  HIPAA-ready epilogue (Section 6), not the main track.
- changing the bot's brain in any way (Module 8 deploys the EXISTING app; no agent/RAG/memory edits).
- a CI/CD pipeline beyond the local build/push script and the manual plan/apply flow.

## 2. Architecture (Module 8 slice)

### 2.1 Layout (prior-module package PLUS this module's deploy additions)

```
reference_app/module8/
  medassist/                         INHERITED, UNCHANGED (the agent app being deployed)
    agents/medassist.py              build_medassist()        (inherited)
    agents/researcher.py             build_researcher(), research()  (inherited)
    agent/graph.py                   build_agent()            (inherited)
    observability/trace.py           trace                    (inherited)
    observability/langfuse_audit.py  audit_handler()          (inherited if Module 6.5 included)
    app.py                           respond(), Gradio launch (inherited; now containerized)
    config                           (inherited; reads keys from env / Secrets Manager)
    health.py                        NEW (small: a health endpoint/probe for the ALB check, v6)
  Dockerfile                         NEW (v2: packages the Gradio app)
  .dockerignore                      NEW (v2)
  requirements.txt                   INHERITED (pinned; copied into the image)
  deploy/
    build_and_push.sh                NEW (v3: ECR create + login + build + tag + push)
  terraform/
    provider.tf                      NEW (v4: aws provider, region)
    backend.tf                       NEW (v4: S3 remote state + DynamoDB lock)
    variables.tf                     NEW (v4)
    vpc.tf                           NEW (v5: VPC, public/private subnets, security groups)
    ecs_cluster.tf                   NEW (v5: the Fargate cluster)
    ecs_service.tf                   NEW (v6: task definition + service)
    alb.tf                           NEW (v6: ALB, target group, listener, health check)
    secrets.tf                       NEW (v7: Secrets Manager entries)
    iam.tf                           NEW (v7: task role + execution role, least privilege)
    monitoring.tf                    NEW (v9: CloudWatch log group, metrics, Grafana wiring)
    outputs.tf                       NEW (v6/v8: alb_dns_name, etc.)
    terraform_plans/                 NEW, GITIGNORED (saved {datetime}.tfplan files)
  tests/
    smoke/                           NEW (Dockerfile builds; push script vs mocked CLI; tf validate/fmt)
```

### 2.2 Flow (end state - the production topology)

```
learner browser
   -> ALB (public subnets, HTTP/HTTPS listener, health check on /)
   -> Target Group (IP targets, awsvpc ENIs)
   -> ECS Service (Fargate, desired count) in PRIVATE subnets
   -> Task (container = the ECR image of the Gradio MedAssist app, port 7860)
        |- secrets injected from Secrets Manager via the EXECUTION role (valueFrom ARNs)
        |- task ROLE scoped to only the AWS actions the app needs
        |- the inherited agent brain runs unchanged behind the same Gradio window
   -> CloudWatch logs + metrics  -> Grafana dashboards (latency, error rate, cost) + alerts

build path:  docker build -> docker tag -> aws ecr get-login-password | docker login
             -> docker push -> ECR (versioned image) -> ECS pulls it
infra path:  terraform init -> terraform plan -out terraform_plans/{datetime}.tfplan
             -> terraform apply terraform_plans/{datetime}.tfplan -> stack live
```

### 2.3 Stack (web-validated 2026-06-23, this slice)

- Docker + Gradio (validated): a `Dockerfile` from a slim Python base, `WORKDIR`, copy the app,
  `RUN pip install --no-cache-dir -r requirements.txt` (pinned), `EXPOSE 7860` (Gradio's default
  port), set `ENV GRADIO_SERVER_NAME=0.0.0.0` so the app binds outside the container, and
  `CMD ["python", "app.py"]`. Run locally with `docker run -p 7860:7860 ...` and confirm it behaves
  like the laptop app. Source: gradio.app Deploying Gradio With Docker
  (https://www.gradio.app/main/guides/deploying-gradio-with-docker).
- AWS ECR (validated): create the repo with `aws ecr create-repository --repository-name <name>`;
  authenticate with `aws ecr get-login-password --region <region> | docker login --username AWS
  --password-stdin <acct>.dkr.ecr.<region>.amazonaws.com` (token valid 12h); tag with
  `docker tag <image> <acct>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>` and `docker push`.
  Source: AWS ECR userguide push-an-image
  (https://docs.aws.amazon.com/AmazonECR/latest/userguide/docker-push-ecr-image.html) and
  get-login-password CLI reference
  (https://docs.aws.amazon.com/cli/latest/reference/ecr/get-login-password.html).
- AWS ECS on Fargate + ALB + VPC (validated): the task definition declares the container image, CPU,
  memory, port mappings, log config, and a `healthCheck`; with the `awsvpc` network mode (required for
  Fargate) the ALB target group uses IP targets bound to the tasks' ENIs. The ALB sits in PUBLIC
  subnets, tasks run in PRIVATE subnets; the ALB security group allows inbound on the listener port,
  the task security group allows inbound only from the ALB security group on the container port. A
  health-check grace period lets a task start before the service judges it unhealthy. Source: AWS ECS
  service definition parameters
  (https://docs.aws.amazon.com/AmazonECS/latest/developerguide/service_definition_parameters.html)
  and create-alb-auto-register (https://repost.aws/knowledge-center/create-alb-auto-register).
- Terraform for the stack (validated): structure as `provider.tf` (aws provider + region),
  `backend.tf` (S3 remote state + DynamoDB locking), `variables.tf`, then resource files for VPC
  (public/private subnets across AZs), ALB, ECS cluster, ECS service + task definition, IAM, and
  `outputs.tf` (e.g. the ALB DNS name). Workflow: `terraform init`, `terraform plan` (reviewable
  diff), `terraform apply` against a saved plan. Source: terraform-aws-modules/ecs registry
  (https://registry.terraform.io/modules/terraform-aws-modules/ecs/aws/latest) and a production
  ECS/Fargate/Terraform walkthrough
  (https://medium.com/@neamulkabiremon/build-a-production-grade-aws-ecs-fargate-cluster-with-terraform-modular-scalable-ci-cd-ready-07b0c5d40e6f).
- Secrets Manager + least-privilege IAM (validated): the task definition references secrets by ARN
  via the `secrets` block (`valueFrom` = the Secrets Manager ARN) so plaintext never enters the task
  definition or image. The EXECUTION role needs `secretsmanager:GetSecretValue` and `kms:Decrypt`
  (and ECR pull + CloudWatch logs); the TASK role gets only the app-runtime actions it actually needs
  (the specific Bedrock / S3 / Knowledge Base actions, nothing more). Two distinct roles: execution
  role for the agent to fetch image/secrets/logs, task role for the app's own AWS calls. Source: AWS
  ECS task execution IAM role
  (https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_execution_IAM_role.html) and
  pass Secrets Manager secrets to ECS
  (https://docs.aws.amazon.com/AmazonECS/latest/developerguide/secrets-envvar-secrets-manager.html).
- Grafana + monitoring (validated): point Grafana at CloudWatch as a data source (and optionally
  Prometheus via a CloudWatch exporter) to build ECS dashboards for latency, error rate, and cost,
  with prebuilt AWS/ECS dashboards available; alert rules fire on high error rate / high latency.
  Logs and metrics are viewed side by side; the earlier request traces connect into the same view.
  Source: Grafana Cloud AWS CloudWatch metrics + preconfigured ECS dashboard
  (https://grafana.com/docs/grafana-cloud/monitor-infrastructure/monitor-cloud-provider/aws/cloudwatch-metrics/metric-dashboards/aws-ecs-dashboard/)
  and the Grafana AWS CloudWatch data source docs
  (https://grafana.com/docs/grafana/latest/datasources/aws-cloudwatch/).
- The inherited agent app (LangGraph, LiteLLM, mem0, RAG, guardrails, observability, optional
  Langfuse audit) is UNCHANGED here; Module 8 only packages and serves it. pytest for the smoke layer.

## 3. Definition of Done (Module 8) - BY VIDEO

Each video section: what it ADDS to the app (mostly deploy/infra files), then its checklist V-rows.
Build is SEQUENTIAL in video order (the image before the registry; the registry before Terraform;
the Terraform project skeleton before resources; network/cluster before service/ALB; service before
secrets/IAM; everything before apply/go-live; live before monitoring; monitoring before operations;
all before the scored production run).

GRADIO IS LIVE THROUGHOUT. The Gradio chat UI exists from Module 1 and stays the running front end -
it is exactly what gets containerized in v2 and served behind the ALB from v8 on. The window is never
removed or rebuilt; by the end it is reachable at a production URL.

### Summary (what each video teaches + adds)

| video | title (teaching beat) | functionality added | files / functions |
|-------|-----------------------|----------------------|-------------------|
| v1  | Production on AWS, the Moving Parts | none (concept slide) | - |
| v2  | Containerize MedAssist with Docker | the Gradio app packaged as a local container image | `Dockerfile`, `.dockerignore`, `medassist/health.py` |
| v3  | Push the Image to Amazon ECR | a versioned image in ECR ready for ECS to pull | `deploy/build_and_push.sh` |
| v4  | Terraform Basics for This Stack | the Terraform project: provider, remote state, variables | `terraform/provider.tf`, `terraform/backend.tf`, `terraform/variables.tf` |
| v5  | Define the Network and the ECS Cluster | VPC, subnets, security groups, Fargate cluster as code | `terraform/vpc.tf`, `terraform/ecs_cluster.tf` |
| v6  | Define the Service, Task, and Load Balancer | task definition, ECS service, ALB with health check | `terraform/ecs_service.tf`, `terraform/alb.tf`, `terraform/outputs.tf` |
| v7  | Wire Secrets and Least Privilege IAM | secrets in Secrets Manager + scoped task/execution roles | `terraform/secrets.tf`, `terraform/iam.tf` |
| v8  | terraform apply and Go Live | plan -> saved tfplan -> apply; MedAssist live at the ALB URL | (uses v4-v7 HCL; `terraform/terraform_plans/`) |
| v9  | Monitoring with Grafana and the Stack | metrics/logs into Grafana; latency/error/cost dashboards + alerts | `terraform/monitoring.tf` |
| v10 | Update, Roll Back, and Tear Down | ship a new image, roll back, DOCUMENTED teardown flow | `deploy/build_and_push.sh` (re-tag), runbook in `terraform/` |
| v11 | The Production MedAssist, Scored and Observed | probe set against the production URL, watched live in Grafana | `eval/probes.py` (prod target), scorecard |
| epilogue | The HIPAA-Ready MedAssist (E1/E2/E3) | model+retrieval+specialists in-account; encryption/access/audit | `config` (Bedrock/KB/SageMaker), `terraform/` (KMS, encryption, audit) |

### Video 1 - production-moving-parts  (NO APP DELTA)

Slides-only concept video: shipping for real needs a registry (ECR), a place to run the container
(ECS on Fargate), a network (VPC), a load balancer (ALB), secrets (Secrets Manager), and least
privilege (IAM) - all reproducible, which is why we define them as code with Terraform rather than
clicking the console. Maps the pieces before any build.

- [x] V1.0  No app delta. before/app == after/app == the finished prior-module app. No code, no test.

### Video 2 - dockerize-medassist  (adds: the Dockerfile + local container)

Adds a `Dockerfile`, a `.dockerignore`, and a small `medassist/health.py` so the inherited Gradio app
becomes a container image that runs anywhere Docker runs and exposes a health endpoint for the later
ALB check. The brain is untouched; only the packaging is new.

- [x] V2.1  `Dockerfile` exists: slim Python base, `WORKDIR`, copy the app + pinned `requirements.txt`,
       `RUN pip install --no-cache-dir -r requirements.txt`, `EXPOSE 7860`,
       `ENV GRADIO_SERVER_NAME=0.0.0.0`, `CMD ["python", "app.py"]`.
- [x] V2.2  `medassist/health.py` exposes a simple health check the ALB target group can probe (a
       lightweight route/endpoint returning OK), wired into the app's launch.
- [x] V2.3  smoke (no cloud): `docker build` of the `Dockerfile` succeeds (or, in CI, the Dockerfile
       lints/parses and `requirements.txt` is pinned); `import medassist` still succeeds inside.
- [ ] V2.4  MANUAL CHECK: `docker run -p 7860:7860 <image>` serves the SAME Gradio MedAssist as the
       laptop version (a question answers identically in the browser).

### Video 3 - push-to-ecr  (adds: the build-and-push script + ECR repo)

Adds `deploy/build_and_push.sh`: create the ECR repository, authenticate Docker to it, build, tag,
and push a versioned image, so AWS has an image ECS can pull. The bridge from local container to cloud.

- [x] V3.1  `deploy/build_and_push.sh` runs, in order: `aws ecr create-repository` (idempotent),
       `aws ecr get-login-password | docker login --password-stdin`, `docker build`, `docker tag` to
       `<acct>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>`, and `docker push`.
- [x] V3.2  the image tag is VERSIONED (e.g. a git sha or build number), not only `latest`, so ECS can
       pin a specific version and roll back.
- [x] V3.3  smoke (aws + docker CLI mocked): the script invokes create-repo, login, build, tag, and
       push in the right order with the right registry URI; no live AWS call.
- [ ] V3.4  MANUAL CHECK: after running the script the image and its tag are visible in ECR.

### Video 4 - terraform-basics  (adds: the Terraform project skeleton)

Adds `terraform/provider.tf`, `terraform/backend.tf`, and `terraform/variables.tf`: the AWS provider,
remote state (S3 + DynamoDB lock), and variables, plus the plan/apply discipline, before any resource
is defined. Grounds infrastructure as code.

- [x] V4.1  `terraform/provider.tf` declares the `aws` provider + region; `terraform/variables.tf`
       declares the stack variables (region, image URI, names, cpu/memory, desired count).
- [x] V4.2  `terraform/backend.tf` configures REMOTE state on S3 with a DynamoDB lock table (state is
       not local-only).
- [x] V4.3  `terraform/terraform_plans/` is created and GITIGNORED; the documented workflow is
       `terraform init` -> `terraform plan -out terraform_plans/{datetime}.tfplan` -> `terraform apply
       terraform_plans/{datetime}.tfplan` (HOUSE RULE: plan to a saved file, apply the saved file).
- [x] V4.4  smoke: `terraform fmt -check` and `terraform validate` pass on the HCL (after
       `terraform init`); no apply.
- [ ] V4.5  MANUAL CHECK: `terraform init` succeeds and `terraform plan` runs cleanly on the skeleton.

### Video 5 - network-and-cluster  (adds: VPC + ECS cluster in Terraform)

Adds `terraform/vpc.tf` (VPC, public and private subnets across AZs, security groups) and
`terraform/ecs_cluster.tf` (the Fargate cluster). Each resource is explained as it is added.

- [x] V5.1  `terraform/vpc.tf` defines a VPC, PUBLIC subnets (for the ALB) and PRIVATE subnets (for the
       tasks) across at least two AZs, and security groups (ALB SG inbound on the listener port; task
       SG inbound only from the ALB SG on the container port).
- [x] V5.2  `terraform/ecs_cluster.tf` defines the ECS cluster that will run the service on Fargate.
- [x] V5.3  smoke: `terraform validate` passes with the VPC + cluster resources present.
- [ ] V5.4  MANUAL CHECK: `terraform plan -out terraform_plans/{datetime}.tfplan` shows the VPC,
       subnets, security groups, and cluster as the expected additions.

### Video 6 - service-task-alb  (adds: task definition + service + ALB)

Adds `terraform/ecs_service.tf` (the task definition running the ECR image with env + log config, and
the ECS service that keeps it running) and `terraform/alb.tf` (the ALB, target group with IP targets,
listener, and a health check), plus the ALB DNS name in `terraform/outputs.tf`. The core of serving
the container to the internet.

- [x] V6.1  `terraform/ecs_service.tf` defines the task definition (container = the ECR image, port
       7860, `awsvpc` network mode, cpu/memory, CloudWatch log config) and the ECS Fargate service
       (desired count, the private subnets, the task SG).
- [x] V6.2  `terraform/alb.tf` defines the ALB in the public subnets, a target group with IP targets
       and a health check (the `medassist/health.py` path), and a listener forwarding to it; the
       service registers with the target group with a health-check grace period.
- [x] V6.3  `terraform/outputs.tf` outputs `alb_dns_name` (the URL where the app will be reachable).
- [x] V6.4  smoke: `terraform validate` passes with the task, service, ALB, target group, and listener
       present.
- [ ] V6.5  MANUAL CHECK: `terraform plan` shows the task/service/ALB path as the expected additions.

### Video 7 - secrets-and-iam  (adds: Secrets Manager + least-privilege roles)

Adds `terraform/secrets.tf` (the API keys / AWS access moved into Secrets Manager) and
`terraform/iam.tf` (a task EXECUTION role scoped to pull the image, read the secrets, and write logs;
a task ROLE scoped to only the specific Bedrock / S3 / Knowledge Base actions the app needs). Secrets
leave the image; permissions stay tight.

- [x] V7.1  `terraform/secrets.tf` defines Secrets Manager entries for the keys; the task definition
       references them via the `secrets` block (`valueFrom` = the secret ARN), so no plaintext key is
       in the task definition or image.
- [x] V7.2  `terraform/iam.tf` defines the EXECUTION role with `secretsmanager:GetSecretValue`,
       `kms:Decrypt`, ECR pull, and CloudWatch logs ONLY, and a separate TASK role scoped to the
       specific Bedrock / S3 / Knowledge Base actions the app makes - nothing broader.
- [x] V7.3  the two roles are DISTINCT (execution role for fetch image/secrets/logs; task role for the
       app's own AWS calls); no wildcard `*` on actions or resources beyond what is needed.
- [x] V7.4  smoke: `terraform validate` passes; a check confirms the policies are scoped (no `"Action":
       "*"` / `"Resource": "*"` in the task role).
- [ ] V7.5  MANUAL CHECK: `terraform plan` shows the secrets and the two scoped roles as expected.

### Video 8 - apply-and-go-live  (adds: the go-live flow; the app live behind the ALB)

No new HCL files; this video RUNS the stack. `terraform plan` to review, write the saved tfplan,
`terraform apply` the saved plan to create everything, then hit the ALB URL to see production
MedAssist respond. The whole environment comes up from code.

- [x] V8.1  the go-live flow is `terraform init` (if needed) -> `terraform plan -out
       terraform_plans/{datetime}.tfplan` (reviewed) -> `terraform apply terraform_plans/{datetime}.tfplan`
       (HOUSE RULE: apply a SAVED plan, never a bare apply).
- [ ] V8.2  after apply, the `alb_dns_name` output is the live URL; the ECS service reaches a steady,
       healthy desired count (the ALB health check passes).
- [x] V8.3  smoke: a check asserts the apply targets a saved `terraform_plans/*.tfplan` file (the flow,
       not a live apply, in tests).
- [ ] V8.4  MANUAL CHECK: opening the ALB URL serves the production Gradio MedAssist and a question
       answers correctly (the SAME app, now in the cloud).

### Video 9 - grafana-monitoring  (adds: the Grafana + metrics/logs stack)

Adds `terraform/monitoring.tf`: collect metrics and logs (CloudWatch log group + metrics, optionally a
Prometheus/CloudWatch exporter), stand up Grafana with dashboards for latency, error rate, and cost,
connect the earlier request traces, and add a couple of alerts for the failure modes that matter.

- [x] V9.1  `terraform/monitoring.tf` defines the CloudWatch log group + metrics for the service and
       wires Grafana (CloudWatch data source; optionally Prometheus via a CloudWatch exporter).
- [x] V9.2  Grafana dashboards cover latency, error rate, and cost; the earlier request traces connect
       into the same view.
- [x] V9.3  at least two alerts exist for the failure modes that matter (e.g. high error rate, high
       latency).
- [x] V9.4  smoke: `terraform validate` passes with the monitoring resources present.
- [ ] V9.5  MANUAL CHECK: Grafana SHOWS the MedAssist dashboard with live latency/error/cost panels.

### Video 10 - update-rollback-teardown  (adds: the everyday operations)

Ships a new image version through the stack (re-tag + push + a new task definition revision + a
service update), practices rolling back to the previous version, and DOCUMENTS a clean teardown so an
experiment does not keep billing. HOUSE RULE: this video documents the destroy flow; the model NEVER
runs `terraform destroy` and NEVER deletes any `.tfstate` - Axel runs any real destroy himself.

- [x] V10.1 the UPDATE flow is documented + scripted: `deploy/build_and_push.sh` pushes a new versioned
       image, Terraform registers a new task definition revision, and the service rolls to it.
- [x] V10.2 the ROLLBACK flow is documented: point the service back at the prior versioned image / task
       definition revision (which is why v3 versions the tag), redeploy.
- [x] V10.3 the TEARDOWN is DOCUMENTED ONLY (the `terraform destroy` command + ordering written into a
       runbook); the build does NOT run destroy and does NOT touch `.tfstate`.
- [x] V10.4 smoke (aws/docker mocked): the update path produces a new versioned tag and a service
       update call; no live cloud call, no destroy executed.
- [ ] V10.5 MANUAL CHECK: a version swap is visible on the live service and a rollback restores the
       prior version (run by Axel, not by the model).

### Video 11 - production-scored-observed  (adds: the production scorecard, watched live)

Runs the full probe set against the PRODUCTION ALB URL and watches it land on the Grafana dashboard in
real time, so correctness and operability are shown together. The finished, deployed, monitored
MedAssist.

- [x] V11.1 `eval/probes.py` can target the production ALB URL (a configurable base URL); a markdown
       scoreboard records the probe results against production.
- [x] V11.2 smoke (HTTP + cloud mocked): the probe runner hits the configured production URL and emits
       the scoreboard; no live call in the test layer.
- [ ] V11.3 MANUAL CHECK: the probe set passes against the production URL AND the requests appear live
       in Grafana (latency/error/cost panels move as the probes run).

---

## 4. Module-level Definition of Done (Module 8 rollup)

The module is done when EVERY per-video box is ticked and ALL of the following hold over the merged
Module 8 app:

- [x] M8-A  every per-video V-row is satisfied; v1 is "no app delta". (All OFFLINE-verifiable rows
       ticked; the live-cloud / manual rows are the on-camera steps - see M8-N.)
- [x] M8-B  `python -c "import medassist"` succeeds with no side effects (no network, no launch); the
       inherited brain is UNCHANGED.
- [x] M8-C  `pytest reference_app/module8/tests/smoke -q` is all green (Dockerfile lints, the push
       script runs against mocked CLIs, terraform fmt -check + validate pass, IAM no-wildcard scan,
       health smoke, prod probe runner mocked). 28 smoke passed.
- [ ] M8-D  the inherited Gradio MedAssist runs as a CONTAINER (built and run locally) and is served
       on AWS ECS Fargate behind an ALB at a reachable URL. (PACKAGING + HCL verified offline:
       Dockerfile lints, terraform validate green; the live docker run + apply NEEDS AWS CREDS - on
       camera.)
- [x] M8-E  the ENTIRE stack is defined as code in `terraform/` (VPC, subnets, security groups, ECS
       cluster, task definition, service, ALB + health check, Secrets Manager, IAM roles, monitoring).
- [x] M8-F  TERRAFORM HOUSE RULES hold: `terraform init` for new modules; every `plan` writes a
       gitignored `terraform/terraform_plans/{datetime}.tfplan`; every `apply` runs a SAVED plan; the
       build NEVER runs `terraform destroy` and NEVER deletes any `.tfstate`. (Encoded in RUNBOOK.md +
       asserted by the ops smoke; no apply/destroy run in this build. NOTE: backend uses S3-native
       use_lockfile, the current best practice, in place of the deprecated DynamoDB lock.)
- [x] M8-G  secrets live in Secrets Manager (referenced by ARN via `valueFrom`), never in the image;
       the task role is least-privilege (no wildcard actions/resources beyond what the app needs), and
       execution and task roles are distinct. (HCL + no-wildcard smoke green; actually creating the
       secrets/roles is the on-camera apply.)
- [ ] M8-H  Grafana shows dashboards for latency, error rate, and cost with at least two alerts; the
       production probe set passes against the ALB URL and the traffic is visible in Grafana. (the
       monitoring HCL + 2 alarms + Grafana workspace are defined and validate green; the live dashboard
       + probe-against-prod are on camera.)
- [x] M8-I  prior-module capabilities still work (two-agent flow, RAG, specialists, memory, guardrails,
       observability, optional Langfuse audit) - nothing regressed; Gradio is still the live UI, now at
       a production URL. (inherited unit suite green: 164 passed; the deploy layer only wraps.)
- [x] M8-J  shared corpora/datasets referenced from `assets/`, never copied into the image or the app.
       (.dockerignore excludes assets/; no corpus copied into medassist/.)
- [x] M8-K  no live external/cloud calls in the smoke test layer (aws/docker/terraform CLIs mocked).
- [x] M8-L  AI-tells clean across the Module 8 source + this DoD.
- [x] M8-M  Module 8's app dir began as a copy of the finished prior-module app (Module 7); the
       inherited brain is referenced/served by exact name, not reimplemented (Module 8 adds deploy
       files alongside it: Dockerfile, deploy/, terraform/, medassist/health.py + deploy/prod_probe.py).
- [ ] M8-N  MANUAL VERIFICATION PASS: container runs locally; `terraform plan` is clean; the ALB URL
       serves the app; Grafana shows live metrics; the production probe scorecard passes. (NEEDS AWS
       CREDENTIALS - on camera; intentionally NOT run in this reference build.)

---

## 5. How this becomes the course videos (later step, not now)

Build this one Module 8 app sequentially against the per-video deltas (image, then registry, then the
Terraform stack resource by resource, then go-live, then monitoring, then operations, then the scored
production run). Then the workflow carves each course video's before/app (app after videos 1..K-1) and
after/app (app after videos 1..K) as checkpoints; the last video's after/app equals the finished
Module 8 app (the deployed, monitored production MedAssist). Notebooks and slides are derived from
these checkpoints, not built here.

## 6. Epilogue - The HIPAA-Ready MedAssist  (SEPARATE: the AWS in-account capstone)

This is the COURSE CAPSTONE, not a single optional video: the outline gives it three videos
(E1 slide, E2, E3). Module 8 already runs the APP on ECS in-account; the epilogue brings the MODEL,
RETRIEVAL, and SPECIALISTS in-account too and closes the compliance story. (Module 8's main track is
itself the AWS production module, so this epilogue is the HIPAA-readiness extension rather than a
generic "move to Bedrock" epilogue.)

### Video E1 - everything-inside-the-account  (NO APP DELTA)

Slides-only: the production stack already runs the app on ECS, and the per-module epilogues moved the
model, retrieval, and specialists into AWS; this slide assembles the full picture (nothing leaves the
account) and names what HIPAA additionally asks for (a business associate agreement, encryption,
access control, an audit trail).

- [ ] VE1.0  No app delta. before/app == after/app == the finished Module 8 production app. No code.

### Video E2 - all-in-account  (adds: model + retrieval + specialists in-account)

Point the production app at Claude on Bedrock, the Bedrock Knowledge Base, and the SageMaker-hosted
classifier (all via the already-swappable LiteLLM/config layer), so every model and data call happens
inside the account. Combined with the ECS deployment, the entire system is in-account.

- [ ] VE2.1  `config` points the agent model(s) at `bedrock/...` (via LiteLLM), retrieval at the
       Bedrock Knowledge Base, and the classifier at the SageMaker endpoint; the agent logic is
       unchanged.
- [ ] VE2.2  test (boto3 + Bedrock + SageMaker mocked): the app runs end to end on the in-account
       config; no external model/retrieval endpoint is reached.
- [ ] VE2.3  MANUAL CHECK: a production question answers with model, retrieval, and specialist all
       served inside the account (no external service in the request path).

### Video E3 - audit-encryption-access  (adds: the compliance controls)

Close the compliance story: encryption at rest and in transit (KMS), least-privilege access, an audit
trail from the Langfuse traces + AWS logging, and the business associate agreement that underpins PHI
handling. The deployment is defensible, not just functional.

- [ ] VE3.1  `terraform/` adds encryption at rest (KMS on the relevant resources) and enforces
       in-transit encryption (HTTPS listener); access stays least-privilege (the v7 scoped roles).
- [ ] VE3.2  the audit trail combines the Langfuse traces (if Module 6.5 is included) with AWS logging
       (CloudWatch / CloudTrail) into a record of who asked what and what the system did.
- [ ] VE3.3  a markdown HIPAA checklist documents the relevant pieces (BAA, encryption, access control,
       audit trail) as the capstone deliverable.
- [ ] VE3.4  MANUAL CHECK: the in-account system shows encryption, least-privilege access, and an
       end-to-end audit trail in place.

## 7. Not in this pass

- No Module 8 app/infra code built yet (the build is the builder phase of the workflow, later); no
  real AWS resources created, no real `terraform apply`, no real `docker push`.
- No course notebooks/slides (sliced from the finished Module 8 app later).
- This DoD references the prior-module app's symbols, which must exist first; build order is the prior
  module then Module 8.
- No `terraform destroy` is ever run by the build, and no `.tfstate` is ever deleted (house rule).
- Module 8 does NOT change the bot's brain; any agent/RAG/memory change belongs to an earlier module.
