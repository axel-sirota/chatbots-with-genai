# Transition - Module 8 Video 7: Wire Secrets and Least Privilege IAM

You are a build agent building ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v7
- slug: secrets-and-iam
- title: Wire Secrets and Least Privilege IAM
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_7.md

## Continuity (app artifacts)
- app_artifact_in:  [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app, aws_lb_target_group.app, aws_lb_listener.http, alb_dns_name, ecs_cluster_name, ecs_service_name, task_definition_arn]
  - This is video 6's app_artifact_out, carried in byte-for-byte. The task definition
    (aws_ecs_task_definition.app, in terraform/ecs_service.tf) already names valueFrom =
    aws_secretsmanager_secret.openai.arn and aws_secretsmanager_secret.serper.arn in its secrets block,
    and already sets execution_role_arn = aws_iam_role.execution.arn and task_role_arn =
    aws_iam_role.task.arn. Those four targets DO NOT EXIST yet; this video adds them.
  - Also relied on (deeper inherited, already present in terraform/variables.tf, do NOT redefine): the
    sensitive variables var.openai_api_key and var.serper_api_key (empty defaults, supplied at apply
    time), plus var.project_name and var.aws_region. The inherited medassist/ brain is UNCHANGED.
- app_artifact_out: [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app, aws_lb_target_group.app, aws_lb_listener.http, alb_dns_name, ecs_cluster_name, ecs_service_name, task_definition_arn, aws_secretsmanager_secret.openai, aws_secretsmanager_secret.serper, aws_secretsmanager_secret_version.openai, aws_secretsmanager_secret_version.serper, aws_iam_role.execution, aws_iam_role.task, aws_iam_role_policy.execution_secrets, aws_iam_role_policy.task_runtime, aws_iam_role_policy_attachment.execution_managed]
  - The carried-in set stays present and unchanged. The DELTA this video adds (all verified present in
    reference_app/module8/terraform/):
    - terraform/secrets.tf: aws_secretsmanager_secret.openai ("${var.project_name}/openai_api_key"),
      aws_secretsmanager_secret.serper ("${var.project_name}/serper_api_key"), and their
      aws_secretsmanager_secret_version.openai / aws_secretsmanager_secret_version.serper whose
      secret_string is var.openai_api_key / var.serper_api_key (supplied at apply time, never committed).
    - terraform/iam.tf: aws_iam_role.execution (with aws_iam_role_policy_attachment.execution_managed
      attaching the AWS-managed AmazonECSTaskExecutionRolePolicy for ECR pull + CloudWatch logs, plus the
      scoped inline aws_iam_role_policy.execution_secrets granting secretsmanager:GetSecretValue on ONLY
      the two named secret ARNs and kms:Decrypt scoped by kms:ViaService =
      secretsmanager.${var.aws_region}.amazonaws.com) and aws_iam_role.task (with the inline
      aws_iam_role_policy.task_runtime scoped to bedrock:InvokeModel,
      bedrock:InvokeModelWithResponseStream, and bedrock:Retrieve on specific resource ARNs, never "*").
      Both roles share the data.aws_iam_policy_document.ecs_assume sts:AssumeRole trust for
      ecs-tasks.amazonaws.com.
  - Adding secrets.tf and iam.tf makes every cross-file reference in ecs_service.tf resolve. Neither file
    imports from or changes the inherited medassist/ brain. after/app stays a FULL runnable copy.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_7/before/
- module_8/video_7/after/
- plans/module8/video_7/diagrams/

## What to do
1. Read plans/module8/video_7.md fully (it is the ~22-cell notebook skeleton and the slides + diagram plan).
2. Run /build-video 7 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is byte-for-byte video 6's after/app. after/app is that copy PLUS terraform/secrets.tf and
   terraform/iam.tf exactly as in reference_app/module8/terraform/ (the ground truth). The inherited
   medassist/ brain and all prior terraform files stay unchanged. Build the concept notebook
   (before = bare # None teaching cells at cells 9, 11, 16, 18; after = filled + runnable) and the
   before/slides deck (two groups: the key cannot live in the image; least privilege, two roles, no
   wildcards) exactly per the plan. Fill the two diagrams secrets-injection.mmd and two-roles.mmd.

## Self-verify before reporting done
- before/app == video 6 after/app, byte-for-byte (task def + service + ALB + outputs + skeleton + deploy +
  inherited brain present; no secrets.tf, no iam.tf yet).
- after/app runs / terraform validate passes; secrets.tf and iam.tf added; ecs_service.tf cross-file
  references (aws_iam_role.execution, aws_iam_role.task, aws_secretsmanager_secret.openai/.serper) now
  resolve; no Action "*" in any policy actions block.
- Beat 4 of each concept references the prior app artifact by exact name: terraform/ecs_service.tf secrets
  valueFrom + execution_role_arn / task_role_arn, and terraform/variables.tf openai_api_key / serper_api_key.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None; setup cells (installs message, imports, fixtures) runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app.

## Rules
- Sequential tool calls only. Never delete outside your owned files; create only.
- Do NOT push, do NOT merge, do NOT switch branches, do NOT run /build-video yourself if you are the
  card-author. The orchestrator commits.
