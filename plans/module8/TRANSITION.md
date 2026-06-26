# Module 8 Build Brief (TRANSITION) 🎬

This is the per-module build brief for MedAssist Module 8. It describes HOW the module gets built,
video by video, in continuity order. It does not build anything. The runnable encoding of this brief
is `.claude/workflows/build-module8.workflow.js`; this file is the human-readable spine for it.

Module 8 is the PRODUCTION-ON-AWS module: it does NOT change the bot's brain. It ships the EXISTING
MedAssist (the finished prior-module agent app) by packaging it as a container, pushing it to ECR,
defining the whole AWS stack in Terraform, going live behind an ALB with secrets and least-privilege
IAM, watching it in Grafana, and scoring the probe set against the production URL. The app code that
gets deployed is INHERITED and UNCHANGED; every video's delta is a DEPLOY/INFRA artifact (a
Dockerfile, a push script, Terraform HCL, a runbook, a prod probe runner) added ALONGSIDE the
inherited `medassist/` package.

## Module identity

- Module number: 8
- Module title: Production on AWS (MedAssist Module 8: the finished agent app is containerized,
  pushed to ECR, stood up on ECS Fargate behind an ALB with the whole stack in Terraform, secrets in
  Secrets Manager, least-privilege IAM, Grafana monitoring, and a production probe scorecard).
- Worktree: `wf/module_8` (work ONLY inside this worktree; never touch the main checkout).
- Branch: `module_8` (the per-module build branch; never push, never merge from here).
- Video count: 11 numbered videos plus 1 epilogue = 12 build units.
- Source of truth for app + infra code: the BUILT reference app at `reference_app/module8/`. Videos
  are SLICED from it; code is never re-invented.
- Spine documents: `reference_app/module8/plans/DEFINITION_OF_DONE_module8.md` (the by-video DoD,
  authoritative for the video list and each video's declared file/symbol delta) and the per-video
  cards under `plans/module8/tasks/video_*.card.yaml` (the per-video contract: slug, sub_folders,
  app_artifact_in/out).

## The ordered video list

Each entry lists, in continuity order: K, id, slug, title, sub_folders, app_artifact_in to out, and
the DoD declared files/symbols that define this video's delta (what the audit checks against). For
Module 8 the "symbols" are mostly Terraform resource addresses and shell/markdown artifacts rather
than Python defs, so several videos declare files only (the gate's symbol check is a no-op when no
.py symbols are added).

### Video 1 - production-moving-parts (NO APP DELTA, slides-only)
- id: m8-v1
- title: Production on AWS, the Moving Parts
- sub_folders: [slides]
- app_artifact_in: [the finished prior-module app]  to  app_artifact_out: [the same app, unchanged]
- DoD declared files: (none, no app/infra code; concept slide only)
- DoD declared symbols: (none)
- Note: concept tour of the moving parts (ECR, ECS/Fargate, VPC, ALB, Secrets Manager, IAM,
  Terraform). Build ONLY `before/slides/`. There is no app, no notebook, no `after/` side for this
  video. prev = 0 (treated as the module genesis for the gate); the first infra delta appears in v2.
  The inherited app already exists; v1 simply does not touch it.

### Video 2 - dockerize-medassist (adds the Dockerfile + .dockerignore + health endpoint)
- id: m8-v2
- title: Containerize MedAssist with Docker
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [inherited agent app]  to
  app_artifact_out: [Dockerfile, .dockerignore, medassist/health.py, requirements.txt (inherited)]
- DoD declared files: Dockerfile, .dockerignore, medassist/health.py
- DoD declared symbols: health_status, mount_health, HEALTH_PATH
  (V2.1 Dockerfile slim base + EXPOSE 7860 + GRADIO_SERVER_NAME=0.0.0.0; V2.2 health.py wired into
  launch; V2.3 docker build / import smoke; V2.4 MANUAL: docker run serves the same Gradio app)
- prev = 1 (slides-only predecessor; this is the GENESIS infra delta of the module - continuity
  holds as a soft note, before/app[2] is the inherited app carried into the module).

### Video 3 - push-to-ecr (adds the build-and-push script)
- id: m8-v3
- title: Push the Image to Amazon ECR
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [Dockerfile, .dockerignore, health.py]  to
  app_artifact_out: [..., deploy/build_and_push.sh]
- DoD declared files: deploy/build_and_push.sh
- DoD declared symbols: (none; build_and_push.sh is a shell script, no Python symbols)
  (V3.1 create-repo -> login -> build -> tag -> push order; V3.2 VERSIONED tag, not only latest;
  V3.3 smoke with aws+docker CLI mocked; V3.4 MANUAL: image visible in ECR)
- prev = 2.

### Video 4 - terraform-basics (adds the Terraform project skeleton)
- id: m8-v4
- title: Terraform Basics for This Stack
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [..., build_and_push.sh]  to
  app_artifact_out: [..., terraform/provider.tf, terraform/backend.tf, terraform/variables.tf]
- DoD declared files: terraform/provider.tf, terraform/backend.tf, terraform/variables.tf
- DoD declared symbols: (none; HCL, no Python symbols)
  (V4.1 provider + variables; V4.2 REMOTE state on S3 with a lock; V4.3 gitignored
  terraform/terraform_plans/ + the plan-to-saved-file workflow; V4.4 fmt -check + validate; V4.5
  MANUAL: init + plan run cleanly)
- prev = 3.

### Video 5 - network-and-cluster (adds the VPC + ECS cluster HCL)
- id: m8-v5
- title: Define the Network and the ECS Cluster
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [..., provider.tf, backend.tf, variables.tf]  to
  app_artifact_out: [..., terraform/vpc.tf, terraform/ecs_cluster.tf]
- DoD declared files: terraform/vpc.tf, terraform/ecs_cluster.tf
- DoD declared symbols: (none; HCL)
  (V5.1 VPC + public/private subnets across >=2 AZs + ALB SG / task SG; V5.2 the Fargate cluster;
  V5.3 validate; V5.4 MANUAL: plan shows the VPC/subnets/SG/cluster additions)
- prev = 4.

### Video 6 - service-task-alb (adds the task definition + service + ALB + outputs)
- id: m8-v6
- title: Define the Service, Task, and Load Balancer
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [vpc/subnets/SGs/cluster + image_uri/port/cpu/memory/desired_count vars]  to
  app_artifact_out: [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app,
  aws_lb_target_group.app, aws_lb_listener.http, alb_dns_name + ecs/task outputs]
- DoD declared files: terraform/ecs_service.tf, terraform/alb.tf, terraform/outputs.tf
- DoD declared symbols: (none; HCL)
  (V6.1 task def = ECR image, port 7860, awsvpc, cpu/memory, log config + the Fargate service in the
  private subnets; V6.2 ALB in public subnets, IP-target target group, health check on the health.py
  path, listener; V6.3 outputs alb_dns_name; V6.4 validate; V6.5 MANUAL: plan shows the
  task/service/ALB path)
- prev = 5.

### Video 7 - secrets-and-iam (adds Secrets Manager + the two scoped roles)
- id: m8-v7
- title: Wire Secrets and Least Privilege IAM
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [task def + service + ALB + outputs]  to
  app_artifact_out: [aws_secretsmanager_secret.openai/serper (+versions),
  aws_iam_role.execution/task, the scoped role policies]
- DoD declared files: terraform/secrets.tf, terraform/iam.tf
- DoD declared symbols: (none; HCL)
  (V7.1 secrets referenced by ARN via valueFrom, no plaintext in the task def/image; V7.2 EXECUTION
  role = GetSecretValue + kms:Decrypt + ECR pull + CloudWatch logs ONLY, TASK role scoped to the
  app's specific Bedrock/S3/KB actions; V7.3 the two roles are DISTINCT, no wildcards; V7.4 validate
  + no-wildcard scan; V7.5 MANUAL: plan shows the secrets + two scoped roles)
- prev = 6.

### Video 8 - apply-and-go-live (NO new HCL; the go-live flow, slides-only delta)
- id: m8-v8
- title: terraform apply and Go Live
- sub_folders: [slides]
- app_artifact_in: [the full v7 HCL stack]  to  app_artifact_out: [the same stack, unchanged]
- DoD declared files: (none; this video RUNS the v4-v7 HCL, it adds no HCL file - only the
  gitignored terraform/terraform_plans/ working dir, which is not committed app code)
- DoD declared symbols: (none)
  (V8.1 init -> plan -out terraform_plans/{datetime}.tfplan -> apply the SAVED plan; V8.2 the
  alb_dns_name is the live URL, the service reaches a healthy desired count; V8.3 smoke asserts apply
  targets a SAVED tfplan; V8.4 MANUAL: the ALB URL serves the production Gradio app)
- Note: SLIDES-ONLY delta. The card's app_artifact_in == app_artifact_out (the stack is unchanged;
  this video runs it). Build ONLY `before/slides/`; no app, no notebook, no `after/` side. prev = 7;
  continuity for v9 is carried from v7's after/app (v8 adds nothing to app code).

### Video 9 - grafana-monitoring (adds the monitoring HCL + Grafana wiring)
- id: m8-v9
- title: Monitoring with Grafana and the Stack
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [the live stack + the inherited trace/observability symbols]  to
  app_artifact_out: [aws_cloudwatch_log_group.app, aws_cloudwatch_metric_alarm.high_error_rate /
  high_latency, aws_grafana_workspace.main, aws_iam_role.grafana (+policy)]
- DoD declared files: terraform/monitoring.tf
- DoD declared symbols: (none; HCL)
  (V9.1 CloudWatch log group + metrics + Grafana CloudWatch data source; V9.2 dashboards for
  latency/error/cost with the earlier traces connected; V9.3 >=2 alerts; V9.4 validate; V9.5 MANUAL:
  Grafana shows the live dashboard)
- prev = 8. CONTINUITY NOTE: because v8 is slides-only (no app delta), before/app[9] carries from
  the after/app of the last app-bearing video (v7). The workflow encodes prev=8 for naming but the
  build carries the v7 after/app forward (v8 has no after/app of its own).

### Video 10 - update-rollback-teardown (adds the ops runbook + ops smoke)
- id: m8-v10
- title: Update, Roll Back, and Tear Down
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [the monitoring stack]  to
  app_artifact_out: [runbook_ops_sections, test_ops_flow]
- DoD declared files: terraform/RUNBOOK.md, deploy/build_and_push.sh (re-tag for a new version),
  tests/smoke/test_smoke_ops_flow.py
- DoD declared symbols: (none new Python def is the contract; the ops smoke test functions are the
  test_ops_flow artifact)
  (V10.1 UPDATE flow scripted; V10.2 ROLLBACK to the prior versioned tag; V10.3 TEARDOWN DOCUMENTED
  ONLY - never run destroy, never delete .tfstate; V10.4 smoke with aws/docker mocked; V10.5 MANUAL:
  a version swap + rollback on the live service, run by Axel)
- prev = 9.

### Video 11 - production-scored-observed (adds the production probe runner + scorecard)
- id: m8-v11
- title: The Production MedAssist, Scored and Observed
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [run_probes_against, scoreboard_markdown, PROBES, alb_dns_name]  to
  app_artifact_out: [run_production_probes, production_scoreboard_markdown, resolve_prod_url,
  PROD_URL_ENV]
- DoD declared files: eval/probes.py (prod target) or deploy/prod_probe.py,
  tests/smoke/test_smoke_prod_probe.py
- DoD declared symbols: run_production_probes, production_scoreboard_markdown, resolve_prod_url,
  PROD_URL_ENV
  (V11.1 the probe runner targets a configurable production ALB URL + a markdown scoreboard; V11.2
  smoke with HTTP + cloud mocked; V11.3 MANUAL: probes pass against prod and show up live in Grafana)
- prev = 10. This is the LAST numbered video: its after/app is the FINISHED Module 8 production app.

### Epilogue - hipaa_ready_medassist (the AWS in-account HIPAA capstone)
- id: m8-epilogue
- title: The HIPAA-Ready MedAssist (E1/E2/E3)
- sub_folders: [app, notebooks, slides]
- app_artifact_in: [the production app + the v6/v7/v9 HCL + config/retrieval/classifier symbols]  to
  app_artifact_out: [bedrock_retrieve, classify_remote, bedrock_kb_id, classifier_endpoint,
  aws_region, terraform/kms.tf, terraform/cloudtrail.tf, terraform/HIPAA_CHECKLIST.md]
- DoD declared files: terraform/kms.tf, terraform/cloudtrail.tf, terraform/HIPAA_CHECKLIST.md
  (plus the config changes that point model/retrieval/classifier in-account)
- DoD declared symbols: bedrock_retrieve, classify_remote, bedrock_kb_id, classifier_endpoint,
  aws_region
  (E2 model+retrieval+specialists in-account via the swappable config; E3 KMS encryption at rest,
  HTTPS in transit, CloudTrail/Langfuse audit trail, the HIPAA checklist)
- prev = 11, audited with --last (after/app reconciles against the full reference app). The compliance
  tail; the deployed app moves fully in-account.

## The build loop (the heart)

For each video K, in the order above, do these steps. Never advance to K+1 until K both BUILDS and
AUDITS clean. A broken video corrupts every later carry, so a failure STOPS the loop at that video.

### Step 1: BUILD video K
Run `/build-video K` in BLANKET-GO mode (autonomous, no human 5-cell checkpoints, but validation and
the AI-tells scan still run at every batch boundary) inside `wf/module_8` on branch `module_8`.
Building means:
- Slice `before/app[K]` and `after/app[K]` from the BUILT reference app `reference_app/module8/` per
  the card diff (app_artifact_in -> app_artifact_out). Carry `before/app[K]` from `after/app[K-1]`
  byte-for-byte (CARVE, do not retype). When the predecessor is slides-only (v1 before v2, v8 before
  v9), there is no prior after/app to carry: before/app is carried from the last app-bearing video's
  after/app (the inherited app for v2, v7's after/app for v9) and the gate records the slides-only
  genesis-continuity soft note.
- Module 8 deltas are DEPLOY/INFRA artifacts (Dockerfile, .dockerignore, health.py, the push script,
  Terraform HCL, the runbook, the prod probe runner) added ALONGSIDE the inherited `medassist/`
  package. The inherited brain is NOT edited; slice it forward unchanged and add ONLY this video's
  declared deploy files.
- Build the concept notebook when the card declares `notebooks`: the BEFORE notebook ships every
  teaching cell as a bare `# None` with a runnable setup; the AFTER notebook fills every `# None`
  with the real, runnable implementation, cell-for-cell identical to the BEFORE.
- When the card's sub_folders includes `slides`, `/build-video` MUST delegate to `/build-slides 8 K`:
  an OFFLINE Dometrain Reveal deck (vendored reveal + embedded diagram PNGs, NO CDN, NO live
  mermaid). Slides are `before/slides/` only - there is NEVER an `after/slides/`.
- Build ONLY the card's sub_folders. Invent no sub-folder a video does not declare. v1 and v8 are
  SLIDES-ONLY (build only before/slides, no app, no notebook, no after/ side).
- Clean runtime junk (no __pycache__, no .pytest_cache, no .ipynb_checkpoints tracked).
- HOUSE RULE (Terraform): the videos document `init` -> `plan -out terraform_plans/{datetime}.tfplan`
  -> `apply` the SAVED plan; the build NEVER runs `terraform destroy`, NEVER deletes any `.tfstate`,
  and keeps `terraform/terraform_plans/` gitignored.

### Step 2: COMMIT video K
Commit on `module_8` with message `build(m8 K): <slug>` (for the epilogue, `build(m8 epilogue):
hipaa_ready_medassist`). The commit is the durable checkpoint; git is the source of truth, not any
agent return value.

### Step 3: AUDIT video K AGAINST ITS CARD
Two checks, deterministic first:
- DRIFT GATE (deterministic): run `slice_gate.py` with the DoD declared files/symbols for video K:
  `PY GATE wf/module_8 8 K prevK --course-dir wf/module_8 --venv PY --declared-files "<files>"
  --declared-symbols "<symbols>"` (the epilogue adds `--last`). PASS = exit 0 AND the printed
  `problems` array is empty. Soft notes (the slides-only genesis-continuity note for v2/v9, the
  no-per-video-snapshot checkpoint note, the no-declared-set note for the slides-only v1/v8) are NOT
  failures.
- TEACHING-LAYER CHECK (vs the card + DoD V-rows): only the card's declared sub_folders built; the
  notebook (if any) is bare `# None` in before and filled in after with cell-for-cell parity; slides
  present and offline when declared; the inherited brain is unchanged; the Terraform house rules hold
  (saved-plan apply, no destroy, no .tfstate deletion); AI-tells clean (no em/en dash, no Unicode
  multiply, no bare --- in prose). Reported as drift_pass + codex_pass.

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
- Slides-only videos (v1, v8) have no app and break no chain: v1 opens the module before any infra
  delta, and v8 runs the existing stack without adding app code. The app chain hops over them
  (before/app[2] carries the inherited app; before/app[9] carries v7's after/app).
- The build is SEQUENTIAL within the module: each before/app is carried forward, never re-sliced or
  guessed. This is exactly why the module cannot be a per-video parallel swarm.
- Parallelism is only BETWEEN modules (each module in its own `wf/module_<N>` worktree, disjoint
  files). Inside Module 8 it is strictly one video at a time.

## Resume rule

The last `build(m8 K)` commit on `module_8` is the resume point. Never rebuild a committed video;
pick up from the next video after the last good commit. Because git is the durable checkpoint, a
skipped agent return or a compaction mid-run does not lose work: re-read the commit log, find the
last `build(m8 K)`, and continue from K+1.
