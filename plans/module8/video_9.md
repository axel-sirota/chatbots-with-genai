# Module 8 Video 9: Monitoring with Grafana and the Stack - Build Plan

sub_folders: [app, notebooks, slides]
slug: grafana-monitoring

## Context

By the start of this video MedAssist is LIVE in the cloud. Video 8 ran the go-live flow
(`terraform init` -> `terraform plan -out terraform_plans/{datetime}.tfplan` ->
`terraform apply terraform_plans/{datetime}.tfplan`) and the `alb_dns_name` output from
`terraform/outputs.tf` now serves the production Gradio MedAssist behind the ALB. The whole stack is
already defined as code: `terraform/provider.tf` + `backend.tf` + `variables.tf` (v4),
`terraform/vpc.tf` + `ecs_cluster.tf` (v5, and crucially the cluster already has
`setting { name = "containerInsights", value = "enabled" }`), `terraform/ecs_service.tf` + `alb.tf`
+ `outputs.tf` (v6), and `terraform/secrets.tf` + `iam.tf` (v7). The inherited agent brain is
UNCHANGED: `agents/medassist.py` `build_medassist()`, `agents/researcher.py`
`build_researcher()`/`research()`, `agent/graph.py` `build_agent()`, the in-process
`observability/trace.py` `request_trace()` / `trace()` / `get_trace_tree()`, and `app.py` `respond()`
driving the same Gradio window that has been the front end since Module 1.

The felt problem: the app is RUNNING but BLIND. Right now the only way to know MedAssist is healthy
in production is to open the ALB URL and ask it a question yourself. There is no panel that says how
many requests came in, how many came back as 5XX errors, how slow the p95 answer was, how much CPU
and memory the Fargate task is burning, or what the thing is costing per hour. The
`observability/trace.py` request traces we built in Module 4 are real, but they live INSIDE the
process memory of one task; once that task is behind a load balancer in a private subnet, nobody is
looking at them. And there is no pager: if every request starts 5XX-ing at 2am, nothing tells anyone.
A regulated medical product that you can only check by manually poking it is not operable. The learner
should FEEL that "it is up" is not the same as "we know it is healthy".

The key insight the learner leaves with: operability is not an afterthought you bolt on, it is two
flows you wire as code. FIRST, get the signals OUT of the box: the ALB and ECS already emit metrics to
CloudWatch for free (the ALB publishes request counts, 5XX counts, and target latency; Container
Insights, already enabled on the cluster in v5, publishes CPU/memory/task counts), and the task
streams its logs to a CloudWatch log group. SECOND, put a human face and an alarm on those signals:
point a managed Grafana workspace at CloudWatch as a read-only data source to draw the latency, error
rate, and cost dashboards, and define a couple of CloudWatch alarms on the failure modes that
actually page someone (high target 5XX rate, high p95 latency). This is the four golden signals
(latency, traffic, errors, saturation) applied to a real deployment, and the whole thing is one new
file, `terraform/monitoring.tf`, applied through the same plan -> saved tfplan -> apply flow.

**Coordination with Video 8**: `before/app/` of this video is byte-for-byte equal to video 8's
`after/app/` (the full deployed stack: Docker image, ECR push script, and the complete Terraform stack
WITHOUT `monitoring.tf`; the cluster already has Container Insights enabled from v5 and the service
already streams logs, but no Grafana workspace, no dashboards, and no alarms exist yet). So
`app_artifact_in` of video 9 equals `app_artifact_out` of video 8. This video does NOT touch the
bot's brain and does NOT touch any other `.tf` file; it ADDS `terraform/monitoring.tf` alongside them.

**Coordination with Video 10**: this video hands forward a MONITORED stack. Video 10
(update-rollback-teardown) then practices everyday operations against it: ship a new versioned image
through `deploy/build_and_push.sh`, register a new task definition revision, roll the service to it,
roll back, and DOCUMENT the teardown flow in the `terraform/RUNBOOK.md`. The Grafana dashboards from
THIS video are what an operator watches DURING a rollout in video 10 to confirm the new version is
healthy before walking away, and the alarms are what catch a bad deploy. This video adds NO operations
flow; it only adds the monitoring resources the operations video relies on.

**Key decisions:**
- **Environment**: local + Google Colab for the concept notebook; the real monitoring stack is AWS
  (CloudWatch + Amazon Managed Grafana), defined in `terraform/monitoring.tf`. No live cloud call in
  the notebook or the smoke layer (CloudWatch / Grafana are explained with a tiny in-memory stand-in
  and a `terraform validate` smoke; the live dashboard import is the on-camera V9.5 step).
- **LLM**: not exercised this video. Monitoring observes the deployed app; it does not call the model.
  The inherited agent (OpenAI gpt-4o-mini via LiteLLM) is unchanged and only OBSERVED.
- **Library / resource choices** (web-validated 2026-06-25):
  - `aws_cloudwatch_log_group` (service logs; `retention_in_days = var.log_retention_days`).
  - `aws_cloudwatch_metric_alarm` x2: one on `HTTPCode_Target_5XX_Count` (namespace
    `AWS/ApplicationELB`, `statistic = "Sum"`), one on `TargetResponseTime` (same namespace,
    `extended_statistic = "p95"`), both `treat_missing_data = "notBreaching"`.
  - `aws_grafana_workspace` (Amazon Managed Grafana; `account_access_type = "CURRENT_ACCOUNT"`,
    `authentication_providers = ["AWS_SSO"]`, `permission_type = "SERVICE_MANAGED"`,
    `data_sources = ["CLOUDWATCH"]`) plus a scoped, READ-ONLY `aws_iam_role` for Grafana to read
    CloudWatch metrics/logs.
  - ECS Container Insights is ALREADY enabled on the cluster (v5); no change needed there, it just
    flows CPU/memory/task metrics to CloudWatch for the dashboards.
- **Dataset / source choices**: none. Monitoring acts on telemetry, not the corpus. The MedQA corpus
  stays referenced from repo-root `assets/medical_textbooks/`, never copied.
- **App artifact**: carried IN = the full video 8 deployed stack (`terraform/provider.tf`,
  `backend.tf`, `variables.tf`, `vpc.tf`, `ecs_cluster.tf` with Container Insights enabled,
  `ecs_service.tf` with its log config, `alb.tf` with `aws_lb.app` and `aws_lb_target_group.app`,
  `secrets.tf`, `iam.tf`, `outputs.tf`); produced OUT = `terraform/monitoring.tf` (the
  `aws_cloudwatch_log_group.app`, the two `aws_cloudwatch_metric_alarm` resources keyed off
  `aws_lb.app.arn_suffix` / `aws_lb_target_group.app.arn_suffix`, the `aws_grafana_workspace.main`,
  and the read-only Grafana CloudWatch IAM role), plus the monitoring smoke under
  `tests/smoke/`.
- **Diagram index**:
  - Concept A (signals out of the box: ALB + Container Insights + logs land in CloudWatch for free):
    `signals-to-cloudwatch.mmd`
    - Diagram slug: `signals-to-cloudwatch.mmd`
    - Diagram path: `plans/module8/video_9/diagrams/signals-to-cloudwatch.mmd`
    - Description: a left-to-right flow. On the left, the live request path from video 8: browser ->
      `aws_lb.app` (ALB) -> `aws_lb_target_group.app` -> the ECS Fargate task (the container running
      the Gradio MedAssist on port 7860). Three telemetry arrows leave that path and converge on a
      central `CloudWatch` box: (1) from the ALB, a metrics arrow labelled "RequestCount,
      HTTPCode_Target_5XX_Count, TargetResponseTime (namespace AWS/ApplicationELB)"; (2) from the ECS
      cluster, a metrics arrow labelled "Container Insights: CPUUtilization, MemoryUtilization, task
      count (already enabled in v5)"; (3) from the task, a logs arrow labelled "stdout/stderr ->
      aws_cloudwatch_log_group.app (/ecs/medassist)". A note bracket over the three arrows reads "all
      emitted for free, nothing in the app changes". Teaching point: the data already exists; v9 is
      about reading it, not producing it.
  - Concept B (a face and a pager: Grafana dashboards read CloudWatch, alarms watch the golden
    signals): `grafana-dashboards-and-alarms.mmd`
    - Diagram slug: `grafana-dashboards-and-alarms.mmd`
    - Diagram path: `plans/module8/video_9/diagrams/grafana-dashboards-and-alarms.mmd`
    - Description: the central `CloudWatch` box from Concept A feeds TWO consumers. UP: an
      `aws_grafana_workspace.main` box (labelled "read-only IAM role -> CloudWatch data source") that
      renders three dashboard panels - "Latency (p95 TargetResponseTime)", "Error rate
      (HTTPCode_Target_5XX_Count)", and "Cost / saturation (CPU, memory, task count)" - watched by a
      human operator icon. DOWN: two `aws_cloudwatch_metric_alarm` boxes - "high 5XX (Sum > 5 over 2
      periods)" and "high latency (p95 > 5s over 3 periods)" - both feeding a pager/notification icon,
      with a small note "treat_missing_data = notBreaching, so a quiet service is not a false alarm".
      A side panel "the four golden signals" maps latency = TargetResponseTime, traffic = RequestCount,
      errors = 5XX count, saturation = CPU/memory, with a caution "alert only on what pages a human,
      or you train people to ignore the pager". Teaching point: dashboards are for looking, alarms are
      for being told; you need both, and you alarm sparingly.

## App Delta

What `before/app/` already contains (== video 8 `after/app/`, byte-for-byte):
- The full deployed Terraform stack under `terraform/`: `provider.tf` (aws provider + region from
  `var.aws_region`), `backend.tf` (S3 remote state, S3-native `use_lockfile`), `variables.tf`
  (including `var.project_name = "medassist"`, `var.log_retention_days = 30`), `vpc.tf`,
  `ecs_cluster.tf` (the `aws_ecs_cluster.main` with `setting { name = "containerInsights", value =
  "enabled" }` and the Fargate capacity providers), `ecs_service.tf` (the task definition with its
  CloudWatch log config and the `aws_ecs_service.app`), `alb.tf` (the `aws_lb.app` in public subnets,
  `aws_lb_target_group.app` with IP targets and a health check, and the listener), `secrets.tf`,
  `iam.tf` (the execution + task roles), and `outputs.tf` (`alb_dns_name`, cluster/service/task-def).
- The inherited, UNCHANGED `medassist/` package: `agents/medassist.py` `build_medassist()`,
  `agents/researcher.py`, `agent/graph.py` `build_agent()`, `observability/trace.py`
  `request_trace()` / `trace()` / `get_trace_tree()`, `app.py` `respond()` + the Gradio launch,
  `health.py`, and `config`.
- NO `terraform/monitoring.tf` yet; no Grafana workspace, no dashboards, no metric alarms. The log
  group the service writes to is, at the start of this video, the only monitoring-adjacent resource
  and it is referenced by the service - this video is where the log group, alarms, and Grafana come
  together as one monitoring file.
- No `tests/smoke/test_smoke_monitoring*` yet.

What `after/app/` must add this video (the delta over `before/app/`):
- Add `terraform/monitoring.tf` containing, by exact name:
  - `resource "aws_cloudwatch_log_group" "app"` with `name = "/ecs/${var.project_name}"` and
    `retention_in_days = var.log_retention_days` (the service log group, referenced by
    `ecs_service.tf` from v6).
  - `resource "aws_cloudwatch_metric_alarm" "high_error_rate"`: `metric_name =
    "HTTPCode_Target_5XX_Count"`, `namespace = "AWS/ApplicationELB"`, `statistic = "Sum"`, `period =
    60`, `evaluation_periods = 2`, `comparison_operator = "GreaterThanThreshold"`, `threshold = 5`,
    `treat_missing_data = "notBreaching"`, `dimensions = { LoadBalancer = aws_lb.app.arn_suffix,
    TargetGroup = aws_lb_target_group.app.arn_suffix }`.
  - `resource "aws_cloudwatch_metric_alarm" "high_latency"`: `metric_name = "TargetResponseTime"`,
    `namespace = "AWS/ApplicationELB"`, `extended_statistic = "p95"`, `period = 60`,
    `evaluation_periods = 3`, `comparison_operator = "GreaterThanThreshold"`, `threshold = 5`
    (seconds), `treat_missing_data = "notBreaching"`, same `dimensions`.
  - `resource "aws_grafana_workspace" "main"`: `account_access_type = "CURRENT_ACCOUNT"`,
    `authentication_providers = ["AWS_SSO"]`, `permission_type = "SERVICE_MANAGED"`, `data_sources =
    ["CLOUDWATCH"]`, `role_arn = aws_iam_role.grafana.arn`.
  - `data "aws_iam_policy_document" "grafana_assume"` (principal `grafana.amazonaws.com`, action
    `sts:AssumeRole`), `resource "aws_iam_role" "grafana"`, `data "aws_iam_policy_document"
    "grafana_cloudwatch"` (READ-ONLY CloudWatch + logs describe/get/list actions only), and
    `resource "aws_iam_role_policy" "grafana_cloudwatch"` attaching it.
- These resources REFERENCE the carried-in stack by exact name: the alarms key off `aws_lb.app` and
  `aws_lb_target_group.app` (from `alb.tf`, v6); the log group name uses `var.project_name` and
  `var.log_retention_days` (from `variables.tf`, v4) and is the group `ecs_service.tf` already writes
  to; the Container Insights metrics the cost/saturation panel reads come from `aws_ecs_cluster.main`
  (from `ecs_cluster.tf`, v5, no change). No other `.tf` file is edited.
- Add `tests/smoke/test_smoke_monitoring.py`: `terraform validate` passes with `monitoring.tf` present
  (terraform CLI behaviour asserted; no live cloud); a check that exactly two `aws_cloudwatch_metric_alarm`
  resources exist; a check that the Grafana CloudWatch IAM policy is READ-ONLY (no write/put/delete
  actions, no `cloudwatch:Put*`); a check that the log group uses `var.log_retention_days` (retention
  is set, not unbounded). `after/app/` remains a FULL runnable copy of the whole module-8 app.

This delta exactly realizes Beat 4 of both concepts: Concept A's Beat 4 adds the
`aws_cloudwatch_log_group.app` and confirms the ALB/Container-Insights metrics are already flowing
(the "signals out of the box" half of `monitoring.tf`); Concept B's Beat 4 adds the two
`aws_cloudwatch_metric_alarm` resources and the `aws_grafana_workspace.main` + its read-only role (the
"face and pager" half of `monitoring.tf`). Both reference `aws_lb.app`, `aws_lb_target_group.app`,
`var.project_name`, and `var.log_retention_days` by exact name. It is one new file; the two concepts
are the two halves of it, which is why the app delta is one added `monitoring.tf`.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Signals out of the box (the app is up but blind):
- Slide 1: "MedAssist is live. How do we know it is healthy?" - the hook. The ALB URL serves the app,
  but the only way to check it right now is to open it and ask a question yourself.
- Slide 2: The problem felt - production with no eyes. No request count, no error rate, no latency, no
  CPU/memory, no cost panel, and no pager if it falls over at 2am. The Module 4 `request_trace` spans
  are real but trapped inside one task in a private subnet where nobody sees them. "It is up" is not
  "we know it is healthy".
- Slide 3: The concept + diagram - the good news is the data already exists. The ALB emits request,
  5XX, and latency metrics for free; Container Insights (enabled back in v5) emits CPU/memory; the
  task streams logs to CloudWatch. v9 is about READING signals, not producing them. Presents
  `signals-to-cloudwatch.mmd`.
- Slide 4: Bridge into the build - we add `terraform/monitoring.tf`, starting with the
  `aws_cloudwatch_log_group` the service already writes to, and confirm the ALB + Container Insights
  metrics are landing in CloudWatch.

Group 2 - A face and a pager (dashboards plus alarms, the golden signals):
- Slide 5: "Data in CloudWatch is not the same as someone looking" - the hook. Raw metrics nobody
  watches help no one; you need a dashboard a human reads and an alarm that pages a human.
- Slide 6: The problem felt - if you only build dashboards, nobody is watching at 2am; if you only
  build alarms, you cannot debug what the alarm is shouting about. And if you alarm on everything, you
  train the team to ignore the pager (alert fatigue). You need both, calibrated.
- Slide 7: The concept + diagram - point Amazon Managed Grafana at CloudWatch (a read-only data
  source role) for latency, error-rate, and cost dashboards, and define two CloudWatch alarms on the
  failure modes that page someone: high target 5XX rate and high p95 latency. This is the four golden
  signals (latency, traffic, errors, saturation) on a real deployment. Presents
  `grafana-dashboards-and-alarms.mmd`.
- Slide 8: Bridge into the build - we add the two `aws_cloudwatch_metric_alarm` resources keyed off
  `aws_lb.app` and the `aws_grafana_workspace` with its scoped read-only role. Then we name the
  limits: alarm on symptoms users feel (errors, latency), use `treat_missing_data = notBreaching` so a
  quiet service is not a false page, and resist the urge to alarm on every metric.

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_9/before/notebooks/grafana_monitoring.ipynb`
- **After notebook (solved)**:    `module_8/video_9/after/notebooks/grafana_monitoring.ipynb`
- **Before app (full copy)**:     `module_8/video_9/before/app/`  (== video 8 after/app)
- **After app (full copy)**:      `module_8/video_9/after/app/`
- **Before slides (HTML deck)**:  `module_8/video_9/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (install, imports, a tiny in-memory CloudWatch + ALB metric stand-in) | 4 min | Code (runnable) |
| Section 1: Concept A - Signals out of the box (problem + diagram + 2 live-fill cells) | 11 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - A face and a pager: dashboards + alarms (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (after/app delta: terraform/monitoring.tf) + wrap-up | 7 min | Live HCL + bridge |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `grafana_monitoring.ipynb`. This is an infra/operability video, so the notebook
teaches the MONITORING MODEL with a tiny in-memory stand-in (a fake CloudWatch that holds metric
data points, a fake ALB that emits them, a dashboard-summary function, and an alarm evaluator) so the
learner can FEEL "query a metric", "draw a dashboard", and "fire an alarm" without any AWS call. The
Beat 4 app-build cells are the real `terraform/monitoring.tf` HCL delta (written as `# None`
teaching cells, filled live). Setup cells (0 to 4) are fully runnable in BOTH the before and after
copies. Teaching code cells are a bare `# None` in `before/notebooks/`; the after copy fills each
`# None` with the runnable code shown under "AFTER fill". Each `# None` cell is preceded by a short
markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Monitoring with Grafana and the Stack 📊

MedAssist is live in the cloud. Video 8 ran `terraform apply` against a saved plan and the
`alb_dns_name` output now serves the production Gradio chat behind the load balancer. There is just
one problem: it is BLIND. The only way to know it is healthy right now is to open the URL and ask it a
question yourself. There is no request count, no error rate, no latency panel, no CPU or cost view,
and nothing that pages anyone if it falls over at 2am. The `request_trace` spans we built in Module 4
are real, but they are trapped inside one task in a private subnet where nobody is looking. "It is up"
is not the same as "we know it is healthy".

What we cover:
1. Signals out of the box: the ALB, the ECS cluster (Container Insights, enabled back in v5), and the
   task already emit metrics and logs to CloudWatch for free. We do not produce the data; we read it.
2. A face and a pager: point a managed Grafana workspace at CloudWatch for latency, error-rate, and
   cost dashboards, and define two CloudWatch alarms on the failure modes that page a human (high 5XX
   rate, high p95 latency). This is the four golden signals on a real deployment.

Learning objective: make the deployed MedAssist OBSERVABLE by adding `terraform/monitoring.tf` - a
CloudWatch log group, two metric alarms keyed off the ALB, and an Amazon Managed Grafana workspace
with a read-only CloudWatch role - through the same plan -> saved tfplan -> apply flow.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0 - Setup

Monitoring is an infrastructure change, so there is almost nothing to pip install. To teach the model
WITHOUT touching AWS, we build a tiny in-memory stand-in: a `FakeCloudWatch` that stores metric data
points under a (namespace, metric_name) key, a `FakeALB` that pushes request/5XX/latency points into
it, a `dashboard_summary` that reads points back the way Grafana would, and an `evaluate_alarm` that
fires the way a CloudWatch metric alarm would. The real thing this maps to is HCL we add at the end
(`terraform/monitoring.tf`). No AWS credentials are needed for this notebook.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
# Monitoring is an infra change; the notebook uses an in-memory stand-in, so nothing AWS is needed.
# We keep a pip line for consistency with the rest of the course (statistics is stdlib; no install).
!pip install -q rich
```

## Cell 3 - Code: Imports + a fake CloudWatch (RUNNABLE in before and after)

```python
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

# A stand-in for CloudWatch: it just stores metric data points keyed by (namespace, metric_name).
# In real AWS these arrive for free from the ALB and from ECS Container Insights; here we push them in
# by hand so we can reason about querying and alarming without any cloud call.
class FakeCloudWatch:
    def __init__(self):
        self.points = defaultdict(list)  # (namespace, metric_name) -> list of float values

    def put(self, namespace, metric_name, value):
        self.points[(namespace, metric_name)].append(value)

    def query(self, namespace, metric_name):
        return list(self.points[(namespace, metric_name)])

cw = FakeCloudWatch()
print("Fake CloudWatch ready. namespaces start empty:", dict(cw.points))
```

## Cell 4 - Code: A fake ALB that emits the same metrics AWS does (RUNNABLE in before and after)

```markdown
This stand-in ALB emits the EXACT metric names AWS publishes for an Application Load Balancer:
`RequestCount`, `HTTPCode_Target_5XX_Count`, and `TargetResponseTime`, all under the
`AWS/ApplicationELB` namespace. We run a little simulated traffic so the metrics have data. In
production we change NOTHING in the app to get these; the ALB emits them on its own.
```

```python
import random

NS_ALB = "AWS/ApplicationELB"

def simulate_traffic(cw, n_requests, error_rate=0.0, base_latency=0.4, spike=False):
    # Each request: count it, mark it 5XX or not, and record a target response time (seconds).
    for _ in range(n_requests):
        cw.put(NS_ALB, "RequestCount", 1.0)
        is_error = random.random() < error_rate
        cw.put(NS_ALB, "HTTPCode_Target_5XX_Count", 1.0 if is_error else 0.0)
        latency = base_latency + (random.uniform(4.0, 7.0) if spike else random.uniform(0.0, 0.3))
        cw.put(NS_ALB, "TargetResponseTime", latency)

simulate_traffic(cw, 50, error_rate=0.02, base_latency=0.4)  # a healthy minute
print("RequestCount points:", len(cw.query(NS_ALB, "RequestCount")))
print("first few latencies:", [round(x, 2) for x in cw.query(NS_ALB, "TargetResponseTime")[:5]])
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (the app is up but blind)

```markdown
## Section 1 - Signals out of the box

MedAssist is serving real traffic behind the ALB, and yet if you ask "how is it doing right now?" the
honest answer is: I would have to open the URL and try it. Let us make that concrete. Below is the
ONLY visibility we have at the start of this video, a manual poke: hit the app, see if it answers.
There is no aggregate, no trend, no error rate, no latency number. That is production with the lights
off.

<!-- on camera: this is the felt pain. Stress that one manual check tells you nothing about the other 50 requests that minute, nothing about latency, nothing about cost, and pages nobody. "It is up" is not "we know it is healthy". -->
```

## Cell 6 - Code: Concept A Beat 1 - the manual-poke "monitoring" (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (not a teaching `# None`). It
shows that the only signal we have today is a single manual request, which says nothing about the
fleet of real requests the metrics already captured.

```python
def manual_poke(answered_ok=True):
    # The entire "monitoring story" before this video: a human opens the URL and asks one question.
    return "MedAssist replied. Looks fine?" if answered_ok else "No reply. Something is wrong?"

print(manual_poke())
print("\nMeanwhile CloudWatch already holds", len(cw.query(NS_ALB, "RequestCount")),
      "real request points this minute that nobody is looking at:")
print("  5XX points recorded:", int(sum(cw.query(NS_ALB, "HTTPCode_Target_5XX_Count"))))
print("One manual poke ignores all of them. We are blind to the actual fleet.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (signals to CloudWatch)

```markdown
The good news: we do not have to add instrumentation to the app to fix this. The signals already
exist. The ALB emits `RequestCount`, `HTTPCode_Target_5XX_Count`, and `TargetResponseTime` to
CloudWatch on its own. The ECS cluster has Container Insights enabled (we turned it on back in v5), so
CPU, memory, and task counts flow to CloudWatch too. And the task already streams its logs to a
CloudWatch log group. v9 is about READING these signals, not producing them.

<!-- DIAGRAM: the live request path (browser -> ALB -> target group -> ECS task) with three telemetry arrows (ALB metrics, Container Insights metrics, task logs) all converging on a central CloudWatch box, noted as emitted for free with no app change. -->

[View diagram](video_9/diagrams/signals-to-cloudwatch.mmd)
```

- Diagram slug: `signals-to-cloudwatch.mmd`
- Diagram path: `plans/module8/video_9/diagrams/signals-to-cloudwatch.mmd`
- Description: a left-to-right flow. Left: browser -> `aws_lb.app` (ALB) -> `aws_lb_target_group.app`
  -> ECS Fargate task (the Gradio MedAssist container, port 7860). Three telemetry arrows leave that
  path and converge on a central `CloudWatch` box: (1) ALB metrics arrow "RequestCount,
  HTTPCode_Target_5XX_Count, TargetResponseTime (AWS/ApplicationELB)"; (2) ECS cluster arrow
  "Container Insights: CPUUtilization, MemoryUtilization, task count (enabled in v5)"; (3) task logs
  arrow "stdout/stderr -> aws_cloudwatch_log_group.app (/ecs/medassist)". A bracket over the arrows
  reads "all emitted for free, nothing in the app changes".

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us prove the signals are usable by reading them the way a dashboard would. We write a tiny
`dashboard_summary(cw)` that queries the three ALB metrics from our fake CloudWatch and computes what
a Grafana panel shows: total requests, the error rate (5XX sum over request count), and the p95 target
latency. This is the entire idea of a dashboard - it just reads metric points and aggregates them.

<!-- on camera: fill this live. The point is that a dashboard is not magic; it is query + aggregate. Compute total requests, error rate, and p95 latency from the points already in CloudWatch. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def dashboard_summary(cw):
    requests = cw.query(NS_ALB, "RequestCount")
    errors = cw.query(NS_ALB, "HTTPCode_Target_5XX_Count")
    latencies = sorted(cw.query(NS_ALB, "TargetResponseTime"))
    total = sum(requests)
    error_rate = (sum(errors) / total) if total else 0.0
    p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
    return {"requests": int(total), "error_rate": round(error_rate, 3), "p95_latency_s": round(p95, 2)}

print("Grafana-style panel from CloudWatch points:", dashboard_summary(cw))
print("That is a dashboard: read the metric points the ALB already emitted, then aggregate.")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (the log group in monitoring.tf)

```markdown
Now we start the real `terraform/monitoring.tf`. The first piece is the half of "signals out of the
box" that we DO have to declare: the CloudWatch log group the task streams its logs into. The ALB and
Container Insights metrics need no resource (they exist automatically), but the log group is a named
resource the service writes to, so we define `aws_cloudwatch_log_group.app` with the name
`/ecs/${var.project_name}` and `retention_in_days = var.log_retention_days` (so logs do not pile up
forever and bill us). This uses `var.project_name` and `var.log_retention_days` from `variables.tf`
(v4) by name.

<!-- on camera: this is the first block of after/app terraform/monitoring.tf. Stress that the metrics are free but a log group is a real resource, and that retention_in_days is a cost control, not optional. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the first block of after/app `terraform/monitoring.tf`):

```hcl
# The service log group the ECS task definition writes to (referenced by ecs_service.tf, video 6).
resource "aws_cloudwatch_log_group" "app" {
  name              = "/ecs/${var.project_name}"
  retention_in_days = var.log_retention_days

  tags = { Name = "${var.project_name}-logs" }
}
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (data nobody watches helps no one)

```markdown
## Section 2 - A face and a pager

We now have signals in CloudWatch. But a metric sitting in CloudWatch that nobody is looking at is no
better than no metric. Two failures: if you only build dashboards, nobody is watching them at 2am when
the service starts erroring; if you only build alarms, an alarm fires and you have nothing to look at
to understand it. Watch a healthy minute turn into a bad one and notice that NOTHING happens on its
own. The data changes; no human is told.

<!-- on camera: this is the felt pain for Concept B. Inject a bad minute (high error rate, latency spike). Show the dashboard summary moves, but stress that a number changing in a store nobody watches pages nobody. We need a dashboard a human reads AND an alarm that tells a human. -->
```

## Cell 13 - Code: Concept B Beat 1 - a bad minute that pages nobody (RUNNABLE, not # None)

This is the felt-pain demo for the alarm side, fully runnable in BOTH before and after (not a teaching
`# None`). A spike in errors and latency moves the dashboard numbers, but with no alarm nobody is told.

```python
bad_cw = FakeCloudWatch()
simulate_traffic(bad_cw, 50, error_rate=0.30, base_latency=0.4, spike=True)  # a bad minute

print("Dashboard during the bad minute:", dashboard_summary(bad_cw))
print("Error rate and p95 latency are both clearly bad.")
print("But there is no alarm wired, so this fires no page. If no human is on the dashboard, nobody knows.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (dashboards plus alarms, the golden signals)

```markdown
So we add both consumers of CloudWatch. UP, a managed Grafana workspace reads CloudWatch through a
read-only role and draws the panels a human watches: latency (p95 TargetResponseTime), error rate
(HTTPCode_Target_5XX_Count), and cost/saturation (CPU, memory, task count from Container Insights).
DOWN, two CloudWatch alarms watch the failure modes that page a human: high 5XX rate and high p95
latency. This is the four golden signals - latency, traffic, errors, saturation - on a real
deployment. Dashboards are for looking; alarms are for being told. You alarm sparingly, on symptoms
users actually feel, or you train people to ignore the pager.

<!-- DIAGRAM: the CloudWatch box feeding two consumers: up to an aws_grafana_workspace with three dashboard panels watched by an operator, and down to two metric alarms feeding a pager, with a four-golden-signals side panel and an alert-fatigue caution. -->

[View diagram](video_9/diagrams/grafana-dashboards-and-alarms.mmd)
```

- Diagram slug: `grafana-dashboards-and-alarms.mmd`
- Diagram path: `plans/module8/video_9/diagrams/grafana-dashboards-and-alarms.mmd`
- Description: the central `CloudWatch` box feeds two consumers. UP: `aws_grafana_workspace.main`
  (labelled "read-only IAM role -> CloudWatch data source") rendering three panels "Latency (p95
  TargetResponseTime)", "Error rate (HTTPCode_Target_5XX_Count)", "Cost / saturation (CPU, memory,
  task count)", watched by an operator icon. DOWN: two `aws_cloudwatch_metric_alarm` boxes "high 5XX
  (Sum > 5 over 2 periods)" and "high latency (p95 > 5s over 3 periods)" feeding a pager icon, noted
  "treat_missing_data = notBreaching: a quiet service is not a false alarm". Side panel "the four
  golden signals": latency = TargetResponseTime, traffic = RequestCount, errors = 5XX count,
  saturation = CPU/memory, with a caution "alert only on what pages a human, or the pager gets ignored".

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us isolate the alarm logic, since that is the part with real semantics. A CloudWatch metric alarm
fires when a statistic of a metric breaches a threshold for a number of consecutive evaluation
periods. We write `evaluate_alarm(values, threshold, comparison, statistic)` that computes the
statistic (sum for the 5XX count, p95 for latency) and returns whether it breaches. This is exactly
what an `aws_cloudwatch_metric_alarm` does, in miniature.

<!-- on camera: fill this live. Compute the statistic (sum or p95) over the values, compare to the threshold, return breaching/ok. Then run it on the healthy minute and the bad minute so the difference is obvious. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def evaluate_alarm(values, threshold, comparison="gt", statistic="sum"):
    if statistic == "sum":
        stat = sum(values)
    elif statistic == "p95":
        s = sorted(values)
        stat = s[int(0.95 * (len(s) - 1))] if s else 0.0
    else:
        raise ValueError(statistic)
    breaching = stat > threshold if comparison == "gt" else stat < threshold
    return {"statistic": round(stat, 2), "threshold": threshold, "breaching": breaching}

healthy_5xx = cw.query(NS_ALB, "HTTPCode_Target_5XX_Count")
bad_5xx = bad_cw.query(NS_ALB, "HTTPCode_Target_5XX_Count")
print("healthy minute 5XX alarm:", evaluate_alarm(healthy_5xx, threshold=5, statistic="sum"))
print("bad minute 5XX alarm:    ", evaluate_alarm(bad_5xx, threshold=5, statistic="sum"))
print("bad minute latency alarm:", evaluate_alarm(bad_cw.query(NS_ALB, "TargetResponseTime"),
                                                  threshold=5, statistic="p95"))
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (the alarms + Grafana in monitoring.tf)

```markdown
Now we finish `terraform/monitoring.tf` with the real resources. Two `aws_cloudwatch_metric_alarm`
blocks: `high_error_rate` on `HTTPCode_Target_5XX_Count` (Sum, threshold 5, 2 periods) and
`high_latency` on `TargetResponseTime` (p95, threshold 5 seconds, 3 periods), both keyed to our ALB
via `dimensions = { LoadBalancer = aws_lb.app.arn_suffix, TargetGroup =
aws_lb_target_group.app.arn_suffix }` (the `aws_lb.app` and `aws_lb_target_group.app` from `alb.tf`,
v6), both with `treat_missing_data = "notBreaching"` so a quiet service is not a false page. Then the
`aws_grafana_workspace.main` (CURRENT_ACCOUNT, AWS_SSO, SERVICE_MANAGED, CLOUDWATCH data source) and a
scoped, READ-ONLY IAM role it assumes to read CloudWatch metrics and logs.

<!-- on camera: this is the rest of after/app terraform/monitoring.tf. Name aws_lb.app and aws_lb_target_group.app explicitly. Stress treat_missing_data=notBreaching and that the Grafana role is read-only describe/get/list only, no Put/write. Dashboard JSON import is the on-camera AWS step, not HCL. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; the rest of after/app `terraform/monitoring.tf`):

```hcl
# Alarm 1: high HTTP 5XX rate at the ALB target (the app is erroring).
resource "aws_cloudwatch_metric_alarm" "high_error_rate" {
  alarm_name          = "${var.project_name}-high-5xx"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "HTTPCode_Target_5XX_Count"
  namespace           = "AWS/ApplicationELB"
  period              = 60
  statistic           = "Sum"
  threshold           = 5
  treat_missing_data  = "notBreaching"
  dimensions = {
    LoadBalancer = aws_lb.app.arn_suffix
    TargetGroup  = aws_lb_target_group.app.arn_suffix
  }
}

# Alarm 2: high p95 target response time (the app is slow).
resource "aws_cloudwatch_metric_alarm" "high_latency" {
  alarm_name          = "${var.project_name}-high-latency"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 3
  metric_name         = "TargetResponseTime"
  namespace           = "AWS/ApplicationELB"
  period              = 60
  extended_statistic  = "p95"
  threshold           = 5 # seconds
  treat_missing_data  = "notBreaching"
  dimensions = {
    LoadBalancer = aws_lb.app.arn_suffix
    TargetGroup  = aws_lb_target_group.app.arn_suffix
  }
}

# A managed Grafana workspace that reads CloudWatch (latency, error rate, cost dashboards).
resource "aws_grafana_workspace" "main" {
  name                     = "${var.project_name}-grafana"
  account_access_type      = "CURRENT_ACCOUNT"
  authentication_providers = ["AWS_SSO"]
  permission_type          = "SERVICE_MANAGED"
  data_sources             = ["CLOUDWATCH"]
  role_arn                 = aws_iam_role.grafana.arn
}

data "aws_iam_policy_document" "grafana_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["grafana.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "grafana" {
  name               = "${var.project_name}-grafana-role"
  assume_role_policy = data.aws_iam_policy_document.grafana_assume.json
}

data "aws_iam_policy_document" "grafana_cloudwatch" {
  statement {
    sid = "ReadCloudWatch"
    actions = [
      "cloudwatch:DescribeAlarmsForMetric", "cloudwatch:DescribeAlarmHistory",
      "cloudwatch:DescribeAlarms", "cloudwatch:ListMetrics",
      "cloudwatch:GetMetricData", "cloudwatch:GetMetricStatistics",
      "logs:DescribeLogGroups", "logs:GetLogGroupFields", "logs:StartQuery",
      "logs:StopQuery", "logs:GetQueryResults", "logs:GetLogEvents",
    ]
    resources = ["*"] # CloudWatch read APIs are not resource-scoped; read-only actions only
  }
}

resource "aws_iam_role_policy" "grafana_cloudwatch" {
  name   = "${var.project_name}-grafana-cloudwatch"
  role   = aws_iam_role.grafana.id
  policy = data.aws_iam_policy_document.grafana_cloudwatch.json
}
```

## Cell 19 - Markdown: Wrap-up and bridge to Video 10

```markdown
## Wrap-up

The deployed MedAssist is now OBSERVABLE. We added one file, `terraform/monitoring.tf`, applied
through the same plan -> saved tfplan -> apply flow as the rest of the stack, and it gave us: the
`aws_cloudwatch_log_group.app` the task already writes to (with a retention so logs do not bill
forever); two `aws_cloudwatch_metric_alarm` resources keyed off `aws_lb.app` and
`aws_lb_target_group.app` for high 5XX rate and high p95 latency; and an `aws_grafana_workspace.main`
with a read-only role that reads CloudWatch for the latency, error-rate, and cost dashboards. The
metrics themselves cost us no app change: the ALB emits them, and Container Insights (on since v5)
emits CPU/memory.

A few things worth keeping in mind:
- The four golden signals are a good default of WHAT to watch: latency (TargetResponseTime), traffic
  (RequestCount), errors (5XX count), and saturation (CPU/memory). Build dashboards for all four;
  alarm on the ones a human must act on.
- Alarm on symptoms users feel, sparingly. The most common production failure is too many alarms, not
  too few: if everything pages, people learn to ignore the pager (alert fatigue). High error rate and
  high latency are felt by users; a brief CPU blip usually is not.
- Use `treat_missing_data = notBreaching`. A medical assistant that gets little overnight traffic has
  minutes with no data points; treating "no data" as a breach would page someone every quiet night.
- Dashboards and alarms are different jobs. Dashboards are for a human looking (debugging, trends);
  alarms are for telling a human who is not looking. You need both, and they are not interchangeable.
- Grafana reads CloudWatch through a read-only role. The workspace never needs write access to your
  metrics; scope it to describe/get/list so a compromised dashboard cannot change your monitoring.

Next up is Video 10, update-rollback-teardown: we ship a new versioned image through
`deploy/build_and_push.sh`, register a new task definition revision, roll the service to it, practice
a rollback to the prior version, and document the teardown flow in `terraform/RUNBOOK.md`. The Grafana
dashboards and alarms from THIS video are exactly what an operator watches during that rollout to
confirm the new version is healthy before walking away.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (make the deployed MedAssist observable by adding `terraform/monitoring.tf`: a CloudWatch log group, two ALB-keyed metric alarms, and an Amazon Managed Grafana workspace with a read-only CloudWatch role)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`aws_cloudwatch_log_group.app`, `aws_cloudwatch_metric_alarm.high_error_rate`, `aws_cloudwatch_metric_alarm.high_latency`, `aws_grafana_workspace.main`, `aws_iam_role.grafana` + policy; keyed off `aws_lb.app`, `aws_lb_target_group.app`, `var.project_name`, `var.log_retention_days`; new `tests/smoke/test_smoke_monitoring.py`)
- [ ] Colab setup: install + imports + a fake CloudWatch + a fake ALB emitting AWS metric names, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`signals-to-cloudwatch.mmd`, `grafana-dashboards-and-alarms.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain demos (cells 6, 13) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (cell 9 dashboard_summary over the fake CloudWatch, no AWS; cell 16 evaluate_alarm in isolation); Beat 4 advances the app (cell 11 adds the log group block, cell 18 adds the alarms + Grafana workspace + role to `terraform/monitoring.tf`)
- [ ] Beat 4 references the prior app artifact by exact name (`aws_lb.app`, `aws_lb_target_group.app`, `var.project_name`, `var.log_retention_days`, and the v5 cluster Container Insights)
- [ ] app_artifact_in / app_artifact_out stated (in = the full video 8 deployed Terraform stack without monitoring.tf; out = `terraform/monitoring.tf` + the monitoring smoke)
- [ ] Slides outline present (two groups: signals out of the box, a face and a pager)
- [ ] Dataset: none needed this video; the corpus stays referenced from `assets/medical_textbooks/`, never copied
- [ ] All resource APIs web-verified current (aws_grafana_workspace with AWS_SSO/SERVICE_MANAGED/CLOUDWATCH; aws_cloudwatch_metric_alarm with extended_statistic p95 and treat_missing_data notBreaching; ALB metric names HTTPCode_Target_5XX_Count / TargetResponseTime in namespace AWS/ApplicationELB)
- [ ] Recording timing reasonable for one video (~35 min, within 20-40)
- [ ] Bridges to next video in wrap-up (Video 10 update-rollback-teardown watches these dashboards/alarms during a rollout)
- [ ] before/app == video 8 after/app, byte-for-byte (the full deployed stack; Container Insights already enabled in v5; service already streams logs; NO monitoring.tf, no Grafana, no alarms)
- [ ] after/app is a FULL runnable copy adding `terraform/monitoring.tf` + `tests/smoke/test_smoke_monitoring.py`
- [ ] NO bot-brain change this video (Module 8 deploys the existing app; only operability is added)
- [ ] Stack alignment: this is the AWS deploy module; CloudWatch + Amazon Managed Grafana via Terraform is correct here (not main-track Colab work); the inherited agent (OpenAI gpt-4o-mini via LiteLLM) is unchanged and only observed
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/grafana_workspace - The `aws_grafana_workspace` resource provisions an Amazon Managed Grafana workspace; required/used arguments include `account_access_type` (e.g. CURRENT_ACCOUNT), `authentication_providers` (e.g. AWS_SSO), `permission_type` (SERVICE_MANAGED), `data_sources` (e.g. CLOUDWATCH), and a `role_arn` for the workspace to assume. Confirms the exact `aws_grafana_workspace.main` block and that Grafana reads CloudWatch via an assumed role.
2. https://grafana.com/docs/grafana/latest/datasources/aws-cloudwatch/ - Grafana uses Amazon CloudWatch as a data source and reads metrics/logs through an IAM role; the documented permissions are read-only describe/get/list actions (cloudwatch:DescribeAlarms, ListMetrics, GetMetricData, GetMetricStatistics and logs:DescribeLogGroups, StartQuery, GetQueryResults, GetLogEvents). Grounds the scoped read-only `grafana_cloudwatch` IAM policy (no write/Put actions).
3. https://stackoverflow.com/questions/which-metrics-alarm-alb - `HTTPCode_Target_5XX_Count` measures 5XX responses generated by the TARGETS (the app itself), distinct from `HTTPCode_ELB_5XX_Count` (errors generated by the load balancer); alarming on Target_5XX catches the app erroring. Justifies using HTTPCode_Target_5XX_Count for the error-rate alarm rather than the ELB metric.
4. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/cloudwatch-container-insights.html - ECS Container Insights collects CPU, memory, network, and task-count metrics into CloudWatch when enabled on the cluster; these power CPU/memory/saturation dashboards. Confirms the v5 `containerInsights = enabled` cluster setting is what feeds the cost/saturation Grafana panel, so v9 needs no cluster change.
5. https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/AlarmThatSendsEmail.html#alarms-and-missing-data - CloudWatch alarms can be configured to treat missing data as notBreaching, missing, breaching, or ignore; treating missing data as notBreaching prevents a low-traffic service from triggering false alarms during quiet periods. Grounds `treat_missing_data = "notBreaching"` on both alarms for a medical bot with quiet overnight traffic.
6. https://sre.google/sre-book/monitoring-distributed-systems/ - The four golden signals of monitoring are latency, traffic, errors, and saturation; alerting should be on symptoms users experience, and excessive alerting causes alert fatigue where on-call engineers learn to ignore pages. Grounds the dashboard-the-four-signals / alarm-sparingly-on-felt-symptoms take-homes.
7. https://aws-observability.github.io/observability-best-practices/recipes/recipes/amg-automation-tf/ - Amazon Managed Grafana can be fully automated with Terraform, including provisioning the workspace and adding CloudWatch data sources consistently across accounts; dashboards can be managed as code/JSON imported into the workspace. Confirms the workspace + data source are the code-managed pieces and that dashboard JSON import is the separate on-camera step (V9.5).
8. https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/cloudwatch_metric_alarm - `aws_cloudwatch_metric_alarm` supports `statistic` (e.g. Sum) or `extended_statistic` (e.g. p95) but not both, plus `metric_name`, `namespace`, `period`, `evaluation_periods`, `comparison_operator`, `threshold`, `dimensions`, and `treat_missing_data`. Confirms the exact alarm argument shapes used for high_error_rate (Sum) and high_latency (extended_statistic p95).


