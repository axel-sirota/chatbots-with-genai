# Transition - Module 8 Video 9: Monitoring with Grafana and the Stack

You are a build agent. Build ONLY this video. Touch ONLY the files you own.

## Identity
- id: m8-v9
- slug: grafana-monitoring
- title: Monitoring with Grafana and the Stack
- research plan (read it first, it is the cell-by-cell skeleton): plans/module8/video_9.md

## Continuity (app artifacts)
- app_artifact_in:  [aws_lb.app, aws_lb_target_group.app, aws_lb_listener.http, aws_ecs_cluster.main, aws_ecs_service.app, aws_ecs_task_definition.app, var.project_name, var.log_retention_days, alb_dns_name, build_medassist, build_researcher, research, build_agent, request_trace, trace, get_trace_tree, respond]
  - This is video 8's OUT, byte-for-byte: the full deployed Terraform stack (provider, backend,
    variables, vpc, ecs_cluster with Container Insights enabled in v5, ecs_service with its CloudWatch
    log config, alb with aws_lb.app + aws_lb_target_group.app + the listener, secrets, iam, outputs)
    WITHOUT terraform/monitoring.tf, plus the inherited UNCHANGED MedAssist brain (the agents, the
    LangGraph graph, the in-process trace helpers, and the Gradio respond()). No Grafana workspace, no
    dashboards, no metric alarms exist yet.
- app_artifact_out: [aws_cloudwatch_log_group.app, aws_cloudwatch_metric_alarm.high_error_rate, aws_cloudwatch_metric_alarm.high_latency, aws_grafana_workspace.main, aws_iam_role.grafana, aws_iam_role_policy.grafana_cloudwatch]
  - The single new file terraform/monitoring.tf: the service CloudWatch log group, the two ALB-keyed
    metric alarms (high 5XX Sum, high p95 latency), the Amazon Managed Grafana workspace, and its
    scoped READ-ONLY CloudWatch IAM role + policy (plus the two supporting
    aws_iam_policy_document data sources grafana_assume / grafana_cloudwatch). No other .tf file is
    edited; the bot brain is untouched.

## Sub-folders to build
- sub_folders: [app, notebooks, slides]
- Build before/app, after/app, before/notebooks, after/notebooks, and before/slides. No after/slides.

## Files you own (touch ONLY these)
- module_8/video_9/before/
- module_8/video_9/after/
- plans/module8/video_9/diagrams/

## What to do
1. Read plans/module8/video_9.md fully (the cell-by-cell skeleton and the two diagram specs).
2. Run /build-video 9 in BLANKET-GO mode (autonomous: build straight through, no human 5-cell
   checkpoints), still running validation + the AI-tells scan at every batch boundary.
3. before/app is video 8's after/app, byte-for-byte (the full deployed stack WITHOUT monitoring.tf).
   after/app realizes the delta: add terraform/monitoring.tf with the six app_artifact_out resources
   above, keyed off aws_lb.app and aws_lb_target_group.app and using var.project_name +
   var.log_retention_days by exact name; no other .tf file changes. Add the monitoring smoke
   (terraform validate passes with monitoring.tf present; exactly two aws_cloudwatch_metric_alarm
   resources; the Grafana CloudWatch IAM policy is READ-ONLY, no Put/write/delete; the log group sets
   retention via var.log_retention_days). after/app stays a FULL runnable copy of the whole module-8
   app. Build the concept notebook (before = bare # None teaching cells, after = filled + runnable)
   and the before/slides deck exactly per the plan.

## Self-verify before reporting done
- before/app == video 8 after/app, byte-for-byte (the full deployed stack; Container Insights already
  enabled in v5; the service already streams logs; NO monitoring.tf, no Grafana, no alarms yet).
- after/app runs: terraform validate passes with monitoring.tf present; python -c "import medassist"
  succeeds with no side effects; the inherited brain is UNCHANGED.
- Beat 4 references app_artifact_in by EXACT name: the alarms key off aws_lb.app and
  aws_lb_target_group.app; the log group uses var.project_name and var.log_retention_days; the
  cost/saturation panel reads aws_ecs_cluster.main (Container Insights from v5, no change).
- AI-tells clean: plain ASCII, no em/en dashes, no Unicode multiplication sign, no bare separators
  in prose.
- before notebook teaching cells are bare # None (cells 9, 11, 16, 18); setup cells (install,
  imports, the fake CloudWatch + fake ALB) and the felt-pain demos (cells 6, 13) are runnable.
- after notebook: every # None filled and runnable; before/after notebooks cell-for-cell parity.
- Datasets referenced from assets/medical_textbooks/, never copied into the app.

## Rules
- Do NOT push, do NOT merge, do NOT switch branches, do NOT commit. The orchestrator commits; leave
  the worktree clean for it.
- Sequential tool calls only. Never delete or edit outside your owned files; create only.
