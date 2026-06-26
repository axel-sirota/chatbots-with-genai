# Transition - Module 8 Video 5: Define the Network and the ECS Cluster

You are a build agent building ONE video. Touch ONLY the files you own. Build straight through.

## Identity
- id: m8-v5
- slug: network-and-cluster
- title: Define the Network and the ECS Cluster
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_5.md

## Continuity (app artifacts)
- app_artifact_in:  [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH, requirements.txt, build_medassist, build_researcher, research, build_agent, trace, respond, config, build_and_push.sh, provider.tf, backend.tf, variables.tf]
  (the full Video 4 after/app: the inherited container packaging and push script from videos 2-3 - the
  app-root `Dockerfile`, the `.dockerignore`, `medassist/health.py` (`health_status`, `mount_health`,
  `HEALTH_PATH`), the pinned `requirements.txt`, and `deploy/build_and_push.sh` - PLUS the Video 4
  Terraform project skeleton `terraform/provider.tf` (the `hashicorp/aws ~> 6.0` provider, region from
  `var.aws_region`), `terraform/backend.tf` (S3 remote state with `use_lockfile` native locking), and
  `terraform/variables.tf` (the stack inputs, the key ones this video reads being `var.vpc_cidr`,
  `var.az_count`, `var.container_port`, `var.project_name`), wrapping the frozen `medassist` brain
  (`build_medassist`, `build_researcher`, `research`, `build_agent`, `trace`, `app.py` `respond` + the
  Gradio launch, `config`).)
- app_artifact_out: [Dockerfile, .dockerignore, health_status, mount_health, HEALTH_PATH, requirements.txt, build_medassist, build_researcher, research, build_agent, trace, respond, config, build_and_push.sh, provider.tf, backend.tf, variables.tf, vpc.tf, ecs_cluster.tf]
  (everything carried in, UNCHANGED, PLUS the two new Terraform files this video adds:
  `terraform/vpc.tf` - the network boundary: `aws_vpc.main`, `aws_internet_gateway.main`,
  `aws_subnet.public` + `aws_subnet.private` carved from `var.vpc_cidr` with `cidrsubnet` across
  `var.az_count` AZs (the `aws_availability_zones` data source), public/private route tables,
  `aws_eip.nat` + a single `aws_nat_gateway.main` in `aws_subnet.public[0]`, and the two security groups
  `aws_security_group.alb` (inbound 80 from 0.0.0.0/0) and `aws_security_group.task` (inbound
  `var.container_port` ONLY from the ALB SG); and `terraform/ecs_cluster.tf` - the Fargate home:
  `aws_ecs_cluster.main` with Container Insights enabled plus `aws_ecs_cluster_capacity_providers.main`
  declaring FARGATE / FARGATE_SPOT with default FARGATE. This is the network boundary and the Fargate
  home the Video 6 service, task, and ALB plug into. Nothing else changes - the agent brain, the
  Dockerfile, the push script, and the Terraform skeleton are all untouched.)

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_5/before/
- module_8/video_5/after/
- plans/module8/video_5/diagrams/

## What to do
1. Read plans/module8/video_5.md fully.
2. Run /build-video 5 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is Video 4 after/app byte-for-byte (the inherited container packaging, push script, and
   the Terraform skeleton plus the frozen medassist brain). after/app adds ONLY `terraform/vpc.tf` and
   `terraform/ecs_cluster.tf` next to the existing HCL; the `Dockerfile`, `.dockerignore`, `medassist/`,
   `app.py`, `requirements.txt`, `deploy/build_and_push.sh`, and `terraform/provider.tf` /
   `terraform/backend.tf` / `terraform/variables.tf` are unchanged. Build the concept notebook (before =
   bare # None teaching cells, after = filled + runnable) and the before/slides deck exactly per the plan
   (3 diagrams: network_boundary, cidr_carve, cluster_is_a_home; the ~12-slide concept deck, before side
   only).

## Self-verify before reporting done
- before/app == Video 4 after/app BYTE-FOR-BYTE (the inherited packaging, push script, and Terraform
  skeleton are carried forward, not re-sliced or guessed); the only after/app delta is the two new files
  `terraform/vpc.tf` and `terraform/ecs_cluster.tf`.
- after/app runs: `python -c "import medassist"` succeeds with no side effects; the Terraform HCL is
  correct and formatted - `terraform validate` and `terraform fmt -check` pass with the VPC + cluster
  present (V5.3 smoke). No live AWS call, no `terraform apply` anywhere in the build or notebook.
- Beat 4 references the app_artifact_in by exact name: `terraform/vpc.tf` reads `var.vpc_cidr`,
  `var.az_count`, and `var.container_port` and tags off `var.project_name` (all from the inherited Video 4
  `variables.tf`); both new files rely on the inherited `provider.tf` (`hashicorp/aws ~> 6.0`,
  `var.aws_region`) and write into the inherited `backend.tf` remote state. No change to the inherited
  skeleton, the push script, the Dockerfile, medassist/, app.py, or requirements.txt.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in prose.
- before notebook teaching cells are bare # None (the empty HCL block the instructor fills live); setup
  cells (install the Terraform CLI, lay down the inherited skeleton, local-backend init) runnable in BOTH
  before and after.
- after notebook: every # None filled and runnable (the validate-passing HCL); before/after notebooks
  cell-for-cell parity.
- Datasets/corpora referenced from assets/, never copied into the app or the image (.dockerignore excludes
  assets/, carried in from Video 4 unchanged).

## Rules
- Do NOT push, do NOT merge, do NOT switch branches, do NOT git commit - the orchestrator commits.
- Sequential tool calls only. Never delete or edit outside your three owned paths; create only.
