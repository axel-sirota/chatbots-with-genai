# Module 8 - Production on AWS (Deploy) - Research INDEX

Module 8 ships the EXISTING MedAssist as a real product: containerize, push to ECR, define the whole
AWS stack as code with Terraform, go live behind an ALB, monitor with Grafana, and score the production
deployment. It does NOT change the bot's brain.

Source of truth for the slice: `reference_app/module8/plans/DEFINITION_OF_DONE_module8.md`.

## Video 4

- **Slug**: terraform-basics
- **Title**: Terraform Basics for This Stack
- **Status**: planned
- **Plan**: `plans/module8/video_4.md`
- **Adds**: `terraform/provider.tf`, `terraform/backend.tf`, `terraform/variables.tf`, gitignored `terraform/terraform_plans/`
- **app_artifact_in**: `Dockerfile`, `deploy/build_and_push.sh` (versioned ECR image URI), `medassist/app.py` respond() + Gradio launch, `medassist/health.py`
- **app_artifact_out**: the `terraform/` project skeleton (provider.tf pinned `~> 6.0` + region + default tags; backend.tf S3 remote state with `use_lockfile`; variables.tf incl. `image_uri` + sensitive keys; gitignored terraform_plans/)
- Manifest:
  - [x] Run /run-research-video 4
  - [ ] Run /verify-research 4
  - [ ] Run /build-video 4
