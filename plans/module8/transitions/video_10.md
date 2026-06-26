# Transition - Module 8 Video 10: Update, Roll Back, and Tear Down

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v10
- slug: update-rollback-teardown
- title: Update, Roll Back, and Tear Down
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_10.md

## Continuity (app artifacts)
- app_artifact_in:  [aws_cloudwatch_log_group.app, aws_cloudwatch_metric_alarm.high_error_rate, aws_cloudwatch_metric_alarm.high_latency, aws_grafana_workspace.main, aws_iam_role.grafana, aws_iam_role_policy.grafana_cloudwatch]
  - This is video 9's OUT, byte-for-byte: the full Module 8 stack LIVE and MONITORED. terraform/monitoring.tf
    is present (the service CloudWatch log group, the two ALB-keyed metric alarms high_error_rate and
    high_latency, the Amazon Managed Grafana workspace, and its scoped read-only CloudWatch IAM role +
    policy), sitting on top of the deployed provider/backend/variables/vpc/ecs_cluster/ecs_service/alb/
    secrets/iam/outputs stack, plus the inherited UNCHANGED MedAssist brain (the agents, the LangGraph
    graph, the in-process trace helpers, and the Gradio respond()). terraform/RUNBOOK.md exists with the
    Prerequisites and Go live (v8) sections only. The smoke suite has the v2-v9 checks (Dockerfile build,
    push-script order vs mocked CLIs, terraform fmt/validate, IAM no-wildcard, health, prod probe runner)
    but NOT tests/smoke/test_ops_flow.py. The stack can be created but has no documented way to be changed,
    rolled back, or torn down.
- app_artifact_out: [runbook_ops_sections, test_ops_flow]
  - runbook_ops_sections: terraform/RUNBOOK.md gains three new sections that reuse the existing artifacts
    by exact name. "Update / ship a new version (video 10)": build and push a new versioned image with
    IMAGE_TAG=<new-sha> deploy/build_and_push.sh, then the house-rule loop
    terraform plan -out terraform_plans/{datetime}.tfplan -var "image_uri=...:<new-sha>" -> review ->
    terraform apply terraform_plans/<that-file>.tfplan (Terraform registers a new
    aws_ecs_task_definition.app revision; ECS rolls to it, the ALB serves the old tasks until the new ones
    are healthy). "Roll back (video 10)": the SAME loop with the prior versioned tag. "Tear down (video 10)
    - DOCUMENTED ONLY": terraform plan -destroy -out terraform_plans/destroy-{datetime}.tfplan -> review ->
    apply, marked human-run only, with the empty-the-ECR-repo / Secrets-Manager-recovery-window ordering
    note and the never-hand-delete-.tfstate house rule.
  - test_ops_flow: tests/smoke/test_ops_flow.py asserts, reading the committed runbook + push script as
    text (no aws/docker/terraform call): the go-live applies a SAVED plan file (no bare apply), the update
    and rollback are documented and ship a versioned image via IMAGE_TAG with the rollback pointing at the
    prior version, deploy/build_and_push.sh exposes a configurable IMAGE_TAG, and the teardown is
    documented-only / human-run with the .tfstate never deleted.
  - NOTE (plan-vs-code, read before building Beat 4 / Concept B): the research plan also describes adding a
    deployment_circuit_breaker { enable = true, rollback = true } block plus
    deployment_minimum_healthy_percent / deployment_maximum_percent on aws_ecs_service.app in
    terraform/ecs_service.tf. That block is NOT present in the built reference app
    (reference_app/module8/terraform/ecs_service.tf has no circuit-breaker block), so it is NOT in
    app_artifact_out and the after/app must match the reference app: do NOT add a circuit_breaker block to
    the HCL. Concept B is taught with the OFFLINE notebook simulation (deploy_guarded) and the slides only;
    the Beat 4 HCL cell stays a teaching reference, not an after/app HCL change. The bot brain and every
    .tf resource are otherwise UNCHANGED this video.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_10/before/
- module_8/video_10/after/
- plans/module8/video_10/diagrams/

## What to do
1. Read plans/module8/video_10.md fully (the cell-by-cell skeleton and the two diagram specs).
2. Run /build-video 10 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 9's after/app, byte-for-byte (the full live monitored stack: RUNBOOK.md with the
   Go-live-only sections, no ops sections, no tests/smoke/test_ops_flow.py). after/app realizes the delta:
   append the Update / Roll back / Tear down sections to terraform/RUNBOOK.md (runbook_ops_sections),
   reusing deploy/build_and_push.sh IMAGE_TAG, terraform/variables.tf image_uri,
   aws_ecs_task_definition.app, and terraform/terraform_plans/ by exact name; and add
   tests/smoke/test_ops_flow.py (test_ops_flow) with the four checks above against the committed runbook +
   push script, no live cloud call. Do NOT edit any .tf resource (no circuit-breaker block - see the NOTE).
   after/app stays a FULL runnable copy of the whole Module 8 app. Build the concept notebook (before =
   bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 9 after/app, byte-for-byte (the full live monitored stack; RUNBOOK.md has only
  Prerequisites + Go live; no Update/Roll back/Tear down sections; no test_ops_flow.py; ecs_service.tf
  unchanged with no circuit-breaker block).
- after/app runs: pytest tests/smoke -q passes including test_ops_flow.py; terraform fmt -check + validate
  still pass; python -c "import medassist" succeeds with no side effects; the inherited brain is UNCHANGED.
- Beat 4 references app_artifact_in / prior artifacts by EXACT name: the runbook Update section uses
  deploy/build_and_push.sh IMAGE_TAG and terraform/variables.tf image_uri and produces a new
  aws_ecs_task_definition.app revision; apply targets a saved terraform/terraform_plans/{datetime}.tfplan.
- The deployment_circuit_breaker is taught only (notebook simulation + slides); it is NOT added to
  terraform/ecs_service.tf in after/app (matches the reference app).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install, imports, key,
  the tiny ECR/TaskDef/Service model) and the felt-pain demos (cells 6, 13) and the teardown-doc cell (19)
  are runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- HOUSE RULES honored in the runbook: plan to a saved terraform_plans/{datetime}.tfplan and apply that
  saved file (never a bare apply); the build NEVER runs terraform destroy; teardown is DOCUMENTED ONLY;
  the .tfstate is never deleted.
- Datasets referenced from assets/medical_textbooks/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches, do NOT commit. The orchestrator commits; leave the
  worktree clean for it.
- Sequential tool calls only. Never delete or edit outside your owned files; create only.
