# Module 8 Build Brief (TRANSITION)

This is the per-module build brief for MedAssist Module 8. It describes HOW the module gets built,
video by video, in continuity order. It does not build anything. The runnable encoding of this brief
is `.claude/workflows/build-module8.workflow.js`; this file is the human-readable spine for it.

## Module identity

- Module number: 8
- Module title: Ship MedAssist to Production on AWS (MedAssist Module 8: the finished agent app is
  containerized with Docker, pushed to ECR, stood up on ECS Fargate behind an ALB with the whole
  stack defined in Terraform, secrets in Secrets Manager, least-privilege IAM, monitored in Grafana,
  then scored live in production). Module 8 is INFRA/DEPLOY only: it ships the EXISTING bot and does
  NOT change the brain.
- Worktree: `wf/module_8` (work ONLY inside this worktree; never touch the main checkout).
- Branch: `wf/module_8` (the per-module build branch; never push, never merge from here).
- Video count: 11 numbered videos plus 1 epilogue (the HIPAA-Ready capstone, E1/E2/E3) = 12 build
  units.
- Source of truth for app code: the BUILT reference app at `reference_app/module8/`. Videos are
  SLICED from it; app and infra code are never re-invented.
- Spine documents: `reference_app/module8/plans/DEFINITION_OF_DONE_module8.md` (the by-video DoD,
  authoritative for the video list and each video's declared file/symbol delta) and the per-video
  cards under `plans/module8/tasks/video_*.card.yaml` (the per-video contract: slug, sub_folders,
  app_artifact_in/out).
- Course-dir note: the gate and workflow address course slices under `module_8/` (with underscore)
  and the reference app / plans under `module8` (no underscore), exactly as Module 1 does.

## The ordered video list

Each entry lists, in continuity order: K, id, slug, title, sub_folders, app_artifact_in to out, and
the DoD declared files/symbols that define this video's delta (what the audit checks against).

### Video 1 - production-moving-parts (NO APP DELTA, slides-only)
- id: m8-v1
- title: Production on AWS, the Moving Parts
- sub_folders: [slides]
- app_artifact_in: (the finished prior-module agent app)  to  app_artifact_out: (unchanged, same set)
- DoD declared files: (none, no app code)
- DoD declared symbols: (none)
- Note: this is the concept tour that maps the pieces (ECR, ECS/Fargate, VPC, ALB, Secrets Manager,
  IAM, Terraform) before any build. Build ONLY `before/slides/`. There is no app, no notebook, no
  `after/` side. prev = 0 (genesis of the module's build chain); the first APP DELTA appears in
  video 2. before/app[1] == after/app[1] == the finished prior-module app (no delta).

### Video 2 - dockerize-medassist (adds the Dockerfile + .dockerignore + health endpoint)
- id: m8-v2
- title: Containerize MedAssist with Docker
- sub_folders: [app, notebooks, slides]
- app_artifact_in: (the inherited agent app)  to
  app_artifact_out: [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH,
  requirements.txt, ... inherited brain]
- DoD declared files: Dockerfile, .dockerignore, medassist/health.py
- DoD declared symbols: health_status, mount_health, HEALTH_PATH
  (V2.1 slim-Python Dockerfile: WORKDIR, copy app + pinned requirements.txt, pip install --no-cache,
  EXPOSE 7860, ENV GRADIO_SERVER_NAME=0.0.0.0, CMD ["python","app.py"]; V2.2 medassist/health.py
  exposes a health endpoint wired into launch; V2.3 smoke: docker build / Dockerfile parses,
  `import medassist` succeeds inside.)
- prev = 1 (slides-only predecessor). This is the GENESIS app of the module: video 1 is slides-only
  so there is no prior after/app to carry. before/app[2] is the inherited finished prior-module app;
  after/app[2] adds the deploy delta. Continuity holds vacuously at this video.

### Video 3 - push-to-ecr (adds the build-and-push script)
- id: m8-v3
- title: Push the Image to Amazon ECR
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [Dockerfile, .dockerignore, health_status, ...]  to
  app_artifact_out: [..., build_and_push.sh]
- DoD declared files: deploy/build_and_push.sh
- DoD declared symbols: (none - shell script, no Python symbols)
  (V3.1 build_and_push.sh runs ecr create-repository, get-login-password | docker login, build, tag
  to <acct>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>, push; V3.2 the tag is VERSIONED, not only
  latest; V3.3 smoke with aws + docker CLIs mocked - right order, right registry URI, no live AWS.)
- prev = 2.

### Video 4 - terraform-basics (adds the Terraform project skeleton)
- id: m8-v4
- title: Terraform Basics for This Stack
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [..., build_and_push.sh]  to
  app_artifact_out: [..., provider.tf, backend.tf, variables.tf]
- DoD declared files: terraform/provider.tf, terraform/backend.tf, terraform/variables.tf
- DoD declared symbols: (none - HCL, no Python symbols)
  (V4.1 provider.tf aws provider + region, variables.tf declares region/image URI/names/cpu/memory/
  desired count; V4.2 backend.tf remote state on S3 with a lock; V4.3 terraform_plans/ created and
  GITIGNORED, plan-to-saved-file then apply-the-saved-file house rule; V4.4 smoke: fmt -check +
  validate pass after init.)
- prev = 3.

### Video 5 - network-and-cluster (adds the VPC + ECS cluster HCL)
- id: m8-v5
- title: Define the Network and the ECS Cluster
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [..., provider.tf, backend.tf, variables.tf]  to
  app_artifact_out: [..., vpc.tf, ecs_cluster.tf]
- DoD declared files: terraform/vpc.tf, terraform/ecs_cluster.tf
- DoD declared symbols: (none - HCL)
  (V5.1 vpc.tf: VPC, public subnets for the ALB, private subnets for the tasks across >=2 AZs, ALB
  and task security groups; V5.2 ecs_cluster.tf: the Fargate cluster; V5.3 smoke: validate passes
  with VPC + cluster present.)
- prev = 4.

### Video 6 - service-task-alb (adds the task definition + service + ALB + outputs)
- id: m8-v6
- title: Define the Service, Task, and Load Balancer
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [aws_vpc.main, aws_subnet.private/public, aws_security_group.task/alb,
  aws_ecs_cluster.main, var.image_uri, var.container_port, var.task_cpu, var.task_memory,
  var.desired_count, medassist/health.py]  to
  app_artifact_out: [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app,
  aws_lb_target_group.app, aws_lb_listener.http, alb_dns_name, ecs_cluster_name, ecs_service_name,
  task_definition_arn]
- DoD declared files: terraform/ecs_service.tf, terraform/alb.tf, terraform/outputs.tf
- DoD declared symbols: (none - HCL)
  (V6.1 ecs_service.tf: task definition = the ECR image on port 7860, awsvpc network mode, cpu/memory,
  CloudWatch log config, plus the Fargate service in the private subnets with the task SG; V6.2 alb.tf:
  ALB in public subnets, target group with IP targets + a health check on the health.py path, listener
  forwarding, grace period; V6.3 outputs.tf: alb_dns_name; V6.4 smoke: validate passes.)
- prev = 5.

### Video 7 - secrets-and-iam (adds Secrets Manager + the two least-privilege roles)
- id: m8-v7
- title: Wire Secrets and Least Privilege IAM
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app, ...]  to
  app_artifact_out: [..., aws_secretsmanager_secret.openai, aws_secretsmanager_secret.serper,
  aws_secretsmanager_secret_version.openai, aws_secretsmanager_secret_version.serper,
  aws_iam_role.execution, aws_iam_role.task, aws_iam_role_policy.execution_secrets,
  aws_iam_role_policy.task_runtime, aws_iam_role_policy_attachment.execution_managed]
- DoD declared files: terraform/secrets.tf, terraform/iam.tf
- DoD declared symbols: (none - HCL)
  (V7.1 secrets.tf: Secrets Manager entries, referenced from the task definition via the secrets
  block valueFrom = secret ARN, no plaintext in image; V7.2 iam.tf: an EXECUTION role with
  secretsmanager:GetSecretValue + kms:Decrypt + ECR pull + CloudWatch logs ONLY, and a separate TASK
  role scoped to the specific Bedrock / S3 / Knowledge Base actions; V7.3 the two roles are DISTINCT,
  no wildcard; V7.4 smoke: validate passes + no-wildcard scan on the task role.)
- prev = 6.

### Video 8 - apply-and-go-live (NO new HCL; RUNS the stack, slides-only build unit)
- id: m8-v8
- title: terraform apply and Go Live
- sub_folders: [slides]
- app_artifact_in: (the full v7 HCL stack)  to  app_artifact_out: (unchanged, same set)
- DoD declared files: (none - this video runs the existing HCL; no new authored file delta)
- DoD declared symbols: (none)
  (V8.1 go-live flow: init -> plan -out terraform_plans/{datetime}.tfplan -> apply the SAVED plan,
  never a bare apply; V8.2 after apply the alb_dns_name is the live URL and the service reaches a
  healthy steady desired count; V8.3 smoke: a check asserts apply targets a saved tfplan; V8.4 manual:
  the ALB URL serves the production Gradio MedAssist.)
- prev = 7. This is a SLIDES-ONLY build unit (no app delta, no notebook): the card's sub_folders is
  [slides]. before/app == after/app of video 7; continuity holds, the app chain passes through
  unchanged.

### Video 9 - grafana-monitoring (adds the monitoring HCL: log group, alarms, Grafana, roles)
- id: m8-v9
- title: Monitoring with Grafana and the Stack
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [aws_lb.app, aws_lb_target_group.app, aws_lb_listener.http, aws_ecs_cluster.main,
  aws_ecs_service.app, aws_ecs_task_definition.app, var.project_name, var.log_retention_days,
  alb_dns_name, ...]  to
  app_artifact_out: [aws_cloudwatch_log_group.app, aws_cloudwatch_metric_alarm.high_error_rate,
  aws_cloudwatch_metric_alarm.high_latency, aws_grafana_workspace.main, aws_iam_role.grafana,
  aws_iam_role_policy.grafana_cloudwatch]
- DoD declared files: terraform/monitoring.tf
- DoD declared symbols: (none - HCL)
  (V9.1 monitoring.tf: CloudWatch log group + metrics for the service, Grafana wired with a CloudWatch
  data source; V9.2 dashboards for latency, error rate, cost, request traces connecting in; V9.3 at
  least two alerts for the failure modes that matter; V9.4 smoke: validate passes with monitoring
  resources present.)
- prev = 8 (carry from the v8 after/app, which equals v7's stack byte-for-byte).

### Video 10 - update-rollback-teardown (adds the ops runbook + ops smoke)
- id: m8-v10
- title: Update, Roll Back, and Tear Down
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [aws_cloudwatch_log_group.app, ...monitoring...]  to
  app_artifact_out: [runbook_ops_sections, test_ops_flow]
- DoD declared files: terraform/RUNBOOK.md (ops sections), tests/smoke ops-flow test
- DoD declared symbols: (none - markdown runbook + a mocked ops smoke test)
  (V10.1 UPDATE flow documented + scripted: build_and_push.sh pushes a new versioned image, Terraform
  registers a new task-def revision, the service rolls to it; V10.2 ROLLBACK flow documented: point
  the service back at the prior versioned image / task-def revision; V10.3 TEARDOWN is DOCUMENTED ONLY -
  the destroy command + ordering in a runbook; the build NEVER runs destroy and NEVER touches .tfstate;
  V10.4 smoke aws/docker mocked: the update path produces a new versioned tag + a service-update call,
  no destroy executed.)
- prev = 9. HOUSE RULE encoded here: no `terraform destroy` is run by the build, no `.tfstate` is
  deleted.

### Video 11 - production-scored-observed (adds the production probe runner + prod scoreboard)
- id: m8-v11
- title: The Production MedAssist, Scored and Observed
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [run_probes_against, scoreboard_markdown, PROBES, alb_dns_name]  to
  app_artifact_out: [run_production_probes, production_scoreboard_markdown, resolve_prod_url,
  PROD_URL_ENV]
- DoD declared files: eval/probes.py (prod target additions), deploy/prod_probe.py
- DoD declared symbols: run_production_probes, production_scoreboard_markdown, resolve_prod_url,
  PROD_URL_ENV
  (V11.1 probes.py can target the production ALB URL via a configurable base URL; a markdown scoreboard
  records the probe results against production; V11.2 smoke HTTP + cloud mocked: the runner hits the
  configured prod URL and emits the scoreboard, no live call.)
- prev = 10. This is the LAST numbered video: its after/app is the FINISHED Module 8 production app.

### Epilogue - hipaa_ready_medassist (E1/E2/E3: in-account model/retrieval/specialists + compliance)
- id: m8-epilogue
- title: The HIPAA-Ready MedAssist (E1/E2/E3)
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [chat, chat_with_tools, public_retrieve, retrieve, get_index, set_index,
  _model_string, build_agent, run_agent, classify, load_classifier, audit_handler, audit_context,
  get_settings, Settings, DEFAULT_MODEL_ID, DEFAULT_RETRIEVAL_SOURCE, respond, terraform/alb.tf,
  terraform/secrets.tf, terraform/iam.tf, terraform/monitoring.tf, terraform/backend.tf]  to
  app_artifact_out: [...inherited..., bedrock_retrieve, classify_remote, bedrock_kb_id,
  classifier_endpoint, aws_region, terraform/kms.tf, terraform/cloudtrail.tf,
  terraform/HIPAA_CHECKLIST.md]
- DoD declared files: config (Bedrock/KB/SageMaker points), terraform/kms.tf,
  terraform/cloudtrail.tf, terraform/HIPAA_CHECKLIST.md
- DoD declared symbols: bedrock_retrieve, classify_remote, bedrock_kb_id, classifier_endpoint,
  aws_region
  (E1 slides-only assembly slide, NO APP DELTA within the epilogue's opening beat; E2 points the
  config model/retrieval/classifier at Bedrock + the Bedrock Knowledge Base + the SageMaker endpoint
  via the swappable LiteLLM/config layer, the agent logic unchanged; E3 adds KMS encryption,
  CloudTrail/Langfuse audit trail, and the HIPAA checklist.) The epilogue is audited with `--last`
  (after/app reconciles against the full reference app).
- prev = 11. Optional HIPAA-ready compliance capstone; same brain, in-account + compliance controls.

## The build loop (the heart)

For each video K, in the order above, do these steps. Never advance to K+1 until K both BUILDS and
AUDITS clean. A broken video corrupts every later carry, so a failure STOPS the loop at that video.

### Step 1: BUILD video K
Run `/build-video K` in BLANKET-GO mode (autonomous, no human 5-cell checkpoints, but validation and
the AI-tells scan still run at every batch boundary) inside `wf/module_8` on branch `wf/module_8`.
Building means:
- Slice `before/app[K]` and `after/app[K]` from the BUILT reference app `reference_app/module8/` per
  the card diff. Carry `before/app[K]` from `after/app[K-1]` byte-for-byte (CARVE, do not retype).
  For video 2 (genesis app) there is no prior after/app to carry: before/app is the inherited finished
  prior-module app, and after/app adds this video's DoD delta. Module 8 is INFRA/DEPLOY: most deltas
  are deploy/infra files (Dockerfile, deploy/, terraform/) ADDED alongside the unchanged brain, never
  edits to the agent.
- Build the concept notebook when the card declares `notebooks`: the BEFORE notebook ships every
  teaching cell as a bare `# None` with a runnable setup; the AFTER notebook fills every `# None`
  with the real, runnable implementation, cell-for-cell identical to the BEFORE.
- When the card's sub_folders includes `slides`, `/build-video` MUST delegate to `/build-slides 8 K`:
  an OFFLINE Dometrain Reveal deck (vendored reveal + embedded diagram PNGs, NO CDN, NO live mermaid).
  Slides are `before/slides/` only - there is NEVER an `after/slides/`. Videos 1 and 8 are SLIDES-ONLY
  build units (sub_folders [slides]): they build only before/slides, no app, no notebook, no after/ side.
- Build ONLY the card's sub_folders. Invent no sub-folder a video does not declare.
- Clean runtime junk (no __pycache__, no .pytest_cache, no .ipynb_checkpoints tracked).

### Step 2: COMMIT video K
Commit on `wf/module_8` with message `build(m8 K): <slug>` (for the epilogue, `build(m8 epilogue):
hipaa_ready_medassist`). The commit is the durable checkpoint; git is the source of truth, not any
agent return value.

### Step 3: AUDIT video K AGAINST ITS CARD
Two checks, deterministic first:
- DRIFT GATE (deterministic): run `slice_gate.py` with the DoD declared files/symbols for video K:
  `PY GATE wf/module_8 8 K prevK --course-dir wf/module_8 --venv PY --declared-files "<files>"
  --declared-symbols "<symbols>"` (the epilogue adds `--last`). PASS = exit 0 AND the printed
  `problems` array is empty. Soft notes (the slides-only genesis-continuity note for the genesis app,
  the slides-only pass-through for videos 1 and 8, the no-per-video-snapshot checkpoint note) are NOT
  failures.
- TEACHING-LAYER CHECK (vs the card + DoD V-rows): only the card's declared sub_folders built; the
  notebook (if any) is bare `# None` in before and filled in after with cell-for-cell parity; slides
  present and offline when declared; the infra/deploy artifacts match the DoD video-K delta; AI-tells
  clean (no em/en dash, no Unicode multiply, no bare --- in prose). Reported as drift_pass + codex_pass.

### Step 4: gate the advance
- If video K MATCHES its card (both checks pass) -> CONTINUE to video K+1.
- If NOT -> STOP at this video. Do not advance (a broken video poisons every later carry). The
  history up to the last good video is clean and committed; fix the video, then resume from git.

### Step 5: finish
Repeat through the LAST video (the epilogue, audited with --last). When every video passed, run one
module-level audit plus the DoD-increment reconcile (the finished after/app of video 11 equals the
finished Module 8 reference app; the epilogue reconciles --last), then FINISH.

## The continuity rule

- `before/app[K]` == `after/app[K-1]`, byte-for-byte (excluding runtime artifacts).
- Slides-only videos (video 1 and video 8) have no app delta of their own; the app chain passes
  through them unchanged (before == after == the prior after/app). The first APP DELTA is video 2.
- The build is SEQUENTIAL within the module: each before/app is carried forward, never re-sliced or
  guessed. This is exactly why the module cannot be a per-video parallel swarm.
- Parallelism is only BETWEEN modules (each module in its own `wf/module_<N>` worktree, disjoint
  files). Inside Module 8 it is strictly one video at a time.

## Resume rule

The last `build(m8 K)` commit on `wf/module_8` is the resume point. Never rebuild a committed video;
pick up from the next video after the last good commit. Because git is the durable checkpoint, a
skipped agent return or a compaction mid-run does not lose work: re-read the commit log, find the
last `build(m8 K)`, and continue from K+1.
