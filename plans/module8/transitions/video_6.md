# Transition - Module 8 Video 6: Define the Service, Task, and Load Balancer

You are a build agent in your OWN git worktree. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v6
- slug: service-task-alb
- title: Define the Service, Task, and Load Balancer
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_6.md

## Continuity (app artifacts)
- app_artifact_in:  [aws_vpc.main, aws_subnet.private, aws_subnet.public, aws_security_group.task, aws_security_group.alb, aws_ecs_cluster.main, var.image_uri, var.container_port, var.task_cpu, var.task_memory, var.desired_count, medassist/health.py]
  (== Video 5 after/app: the VPC, the public and private subnets, the ALB and task security groups,
  the empty ECS cluster, the stack variables, and the /health route from Video 2. before/app of this
  video equals after/app of Video 5 byte-for-byte; app_artifact_in[6] == app_artifact_out[5].)
- app_artifact_out: [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app, aws_lb_target_group.app, aws_lb_listener.http, alb_dns_name, ecs_cluster_name, ecs_service_name, task_definition_arn]
  (the task definition + ECS service in terraform/ecs_service.tf, the ALB + target group + listener in
  terraform/alb.tf, and the four outputs in terraform/outputs.tf. Each verified present in
  reference_app/module8/terraform/.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.
  (This is an infra video: the concept notebook is a Terraform/HCL explainer run locally with the
  Terraform CLI, NOT a Colab Python LLM notebook. Setup cells configure the Terraform CLI rather than
  pip; the teaching cells are the HCL the instructor fills live as bare # None.)

## Files you own (touch ONLY these)
- module_8/video_6/before/
- module_8/video_6/after/
- plans/module8/video_6/diagrams/

## What to do
1. Read plans/module8/video_6.md fully.
2. Run /build-video 6 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is the Video 5 after/app the plan describes (terraform/ with provider.tf, backend.tf,
   variables.tf, vpc.tf, ecs_cluster.tf, plus the Dockerfile, deploy/build_and_push.sh, and the
   inherited medassist/ package). after/app adds the three HCL files: terraform/ecs_service.tf
   (aws_ecs_task_definition.app, aws_ecs_service.app), terraform/alb.tf (aws_lb.app,
   aws_lb_target_group.app, aws_lb_listener.http), terraform/outputs.tf (alb_dns_name,
   ecs_cluster_name, ecs_service_name, task_definition_arn). Build the concept notebook (before = bare
   # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == Video 5 after/app byte-for-byte (the carried-in terraform/, Dockerfile, deploy/, and
  medassist/ are unchanged; only after/app adds the three new HCL files).
- after/app runs: terraform fmt -check and terraform validate pass over terraform/ with the task,
  service, ALB, target group, and listener present (no live cloud call).
- Beat-4 app-build cells reference app_artifact_in by exact name: aws_subnet.private,
  aws_security_group.task, aws_security_group.alb, aws_subnet.public, aws_vpc.main,
  aws_ecs_cluster.main, var.image_uri, var.container_port, var.task_cpu, var.task_memory,
  var.desired_count, medassist/health.py (/health).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare --- in prose.
- before notebook teaching cells are bare # None; setup cells (Terraform CLI check, terraform init)
  runnable in both before and after.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/, never copied into the app or the image (.dockerignore excludes assets/).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches. Leave the worktree for the master to merge.
- Sequential tool calls only. Never delete outside your owned files; create and commit only.
- Commit on your wf branch: git add module_8/video_6 plans/module8/video_6 && git commit.
