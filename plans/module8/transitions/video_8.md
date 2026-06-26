# Transition - Module 8 Video 8: terraform apply and Go Live

You are a build agent building ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v8
- slug: apply-and-go-live
- title: terraform apply and Go Live
- research plan (read it first, it is the slides + diagram skeleton): plans/module8/video_8.md

## Continuity (app artifacts)
- app_artifact_in:  [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app, aws_lb_target_group.app, aws_lb_listener.http, alb_dns_name, ecs_cluster_name, ecs_service_name, task_definition_arn, aws_secretsmanager_secret.openai, aws_secretsmanager_secret.serper, aws_secretsmanager_secret_version.openai, aws_secretsmanager_secret_version.serper, aws_iam_role.execution, aws_iam_role.task, aws_iam_role_policy.execution_secrets, aws_iam_role_policy.task_runtime, aws_iam_role_policy_attachment.execution_managed]
  - This is video 7's app_artifact_out, carried in byte-for-byte: the finished Module 8 deploy state.
    It is the complete terraform/ project (provider, backend, variables, vpc, ecs_cluster, ecs_service
    with aws_ecs_task_definition.app and aws_ecs_service.app, alb with aws_lb.app / aws_lb_target_group.app
    / aws_lb_listener.http, outputs alb_dns_name / ecs_cluster_name / ecs_service_name /
    task_definition_arn, secrets.tf with the two aws_secretsmanager_secret + _version pairs, iam.tf with
    aws_iam_role.execution / aws_iam_role.task and their scoped policies) on top of the deploy artifacts
    videos 2 to 3 added (the Dockerfile, .dockerignore, medassist/health.py HEALTH_PATH / health_status /
    mount_health, deploy/build_and_push.sh) and the inherited bot brain (medassist/agent/medassist.py
    build_medassist, medassist/agents/medassist.py build_chatbot, medassist/agents/researcher.py
    build_researcher / research, medassist/agent/graph.py build_agent, medassist/observability/trace.py
    trace, the optional medassist/observability/langfuse_audit.py, RAG, specialists, memory, guardrails,
    config, and app.py respond). All of it verified present in reference_app/module8/.
- app_artifact_out: [aws_ecs_task_definition.app, aws_ecs_service.app, aws_lb.app, aws_lb_target_group.app, aws_lb_listener.http, alb_dns_name, ecs_cluster_name, ecs_service_name, task_definition_arn, aws_secretsmanager_secret.openai, aws_secretsmanager_secret.serper, aws_secretsmanager_secret_version.openai, aws_secretsmanager_secret_version.serper, aws_iam_role.execution, aws_iam_role.task, aws_iam_role_policy.execution_secrets, aws_iam_role_policy.task_runtime, aws_iam_role_policy_attachment.execution_managed]
  - IDENTICAL to app_artifact_in. This video adds NO code and edits no file. It RUNS the existing HCL:
    terraform init (wire the remote S3 backend) -> terraform plan -out terraform_plans/{datetime}.tfplan
    (review the diff) -> terraform apply terraform_plans/{datetime}.tfplan (apply the SAVED plan, never a
    bare apply). The artifact it PRODUCES is not source code; it is a live cloud stack reachable at
    alb_dns_name, a steady healthy ECS service, and a gitignored saved terraform_plans/{datetime}.tfplan.
    after/app equals before/app equals video 7's after/app, byte-for-byte. This is the no-app-delta
    go-live case; matches DoD Video 8 ("No new HCL files; this video RUNS the stack").

## Sub-folders to build
- sub_folders: [slides]
- Build before/slides ONLY. No before/app, no after/app, no before/notebooks, no after/notebooks, no
  after/slides. There is no app delta and no concept notebook; the apply is run live in a terminal and
  browser, not filled in a notebook.

## Files you own (touch ONLY these)
- module_8/video_8/before/
- module_8/video_8/after/
- plans/module8/video_8/diagrams/

## What to do
1. Read plans/module8/video_8.md fully (it is the ~13-slide concept-plus-demo deck plan and the
   two-diagram index).
2. Run /build-video 8 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. Build the before/slides deck exactly per the plan: the ~13 slides (the felt gap that terraform
   validate is green yet nothing is live, naming the plan-to-a-saved-file then apply-the-saved-file
   discipline, init wiring the remote backend, the exact RUNBOOK commands, reading the plan diff as the
   safety gate, opening alb_dns_name in the browser, the honest live-means-billing note, the bridge to
   Video 9). Fill the two diagrams plan_apply_go_live_flow.mmd and apply_to_steady_state.mmd from the
   Diagram index. There is no app to slice and no notebook to fill: before/app, after/app, and notebooks
   are correctly omitted.

## Self-verify before reporting done
- No app change: this video owns no app delta. before/app and after/app are NOT built; the carried app
  is video 7's after/app unchanged (app_artifact_in == app_artifact_out, byte-for-byte). If any app or
  notebook folder was created under module_8/video_8/, that is wrong for a [slides] video.
- sub_folders built == [slides]: before/slides present; no after/slides; no notebooks; no app folders.
- Both diagrams built under plans/module8/video_8/diagrams/: plan_apply_go_live_flow.mmd (init -> plan
  -out terraform_plans/{datetime}.tfplan -> REVIEW THE DIFF gate -> apply the SAVED file -> stack live
  with outputs; the "never a bare apply" and "destroy is never automated" notes) and
  apply_to_steady_state.mmd (the convergence strip to a steady healthy service plus the live request
  topology browser -> ALB -> target group -> task -> OpenAI via LiteLLM + RAG -> back). The two
  <!-- DIAGRAM: --> placeholders (Slides 7 and 8) match the two indexed diagrams.
- Continuity named by exact symbol: the slides reference app_artifact_in by exact name where the live
  stack is described (aws_lb.app, aws_ecs_service.app, aws_iam_role.execution / aws_iam_role.task,
  aws_secretsmanager_secret.openai / .serper, the outputs alb_dns_name / ecs_cluster_name /
  ecs_service_name / task_definition_arn, and the inherited app.py respond / build_medassist that the
  live container serves). The bot brain is UNCHANGED; Module 8 deploys it, it does not edit it.
- House rules visible in the deck: every apply targets a SAVED plan (never a bare apply); terraform
  destroy is NEVER run by automation (v10 documents it, a human runs it); no .tfstate is deleted.
- Beat 4 app-continuity, the bare # None rule, and the 4-beat notebook arc apply VACUOUSLY: there is no
  notebooks sub-folder for this video, so there are no teaching cells to check.
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators in
  authored prose.

## Rules
- Sequential tool calls only. Never delete outside your owned files; create only.
- Do NOT push, do NOT merge, do NOT switch branches, do NOT run /build-video yourself if you are the
  card-author. The orchestrator commits.
