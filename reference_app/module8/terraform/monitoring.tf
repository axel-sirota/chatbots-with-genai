# monitoring.tf - logs, metrics, and Grafana wiring for MedAssist (Module 8, video 9).
#
# Operability for a regulated product: the service streams logs to a CloudWatch log group, ECS
# Container Insights (enabled on the cluster, video 5) publishes CPU/memory/task metrics, and a managed
# Grafana workspace reads CloudWatch as a data source to show latency, error rate, and cost. Two
# CloudWatch alarms cover the failure modes that matter (high 5XX error rate, high target latency).
#
# Dashboards-as-JSON and alert-contact wiring are applied to the Grafana workspace out of band (the
# workspace + CloudWatch data source are the code-managed pieces here; the dashboard import is the
# on-camera step, V9.5). Validated against the Grafana AWS CloudWatch data source + ECS dashboard
# guidance, 2026-06-25.

# The service log group the task definition writes to (referenced by ecs_service.tf, video 6).
resource "aws_cloudwatch_log_group" "app" {
  name              = "/ecs/${var.project_name}"
  retention_in_days = var.log_retention_days

  tags = { Name = "${var.project_name}-logs" }
}

# Alarm 1: high HTTP 5XX rate at the ALB (the app is erroring).
resource "aws_cloudwatch_metric_alarm" "high_error_rate" {
  alarm_name          = "${var.project_name}-high-5xx"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "HTTPCode_Target_5XX_Count"
  namespace           = "AWS/ApplicationELB"
  period              = 60
  statistic           = "Sum"
  threshold           = 5
  alarm_description   = "MedAssist target 5XX responses exceeded the threshold."
  treat_missing_data  = "notBreaching"

  dimensions = {
    LoadBalancer = aws_lb.app.arn_suffix
    TargetGroup  = aws_lb_target_group.app.arn_suffix
  }

  tags = { Name = "${var.project_name}-high-5xx" }
}

# Alarm 2: high target response latency (the app is slow).
resource "aws_cloudwatch_metric_alarm" "high_latency" {
  alarm_name          = "${var.project_name}-high-latency"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 3
  metric_name         = "TargetResponseTime"
  namespace           = "AWS/ApplicationELB"
  period              = 60
  extended_statistic  = "p95"
  threshold           = 5 # seconds
  alarm_description   = "MedAssist p95 target latency exceeded the threshold."
  treat_missing_data  = "notBreaching"

  dimensions = {
    LoadBalancer = aws_lb.app.arn_suffix
    TargetGroup  = aws_lb_target_group.app.arn_suffix
  }

  tags = { Name = "${var.project_name}-high-latency" }
}

# A managed Grafana workspace that reads CloudWatch (latency, error rate, cost dashboards).
resource "aws_grafana_workspace" "main" {
  name                     = "${var.project_name}-grafana"
  account_access_type      = "CURRENT_ACCOUNT"
  authentication_providers = ["AWS_SSO"]
  permission_type          = "SERVICE_MANAGED"
  data_sources             = ["CLOUDWATCH"]
  role_arn                 = aws_iam_role.grafana.arn

  tags = { Name = "${var.project_name}-grafana" }
}

# The role Grafana assumes to read CloudWatch metrics/logs (read-only, scoped to CloudWatch).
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
  tags               = { Name = "${var.project_name}-grafana-role" }
}

data "aws_iam_policy_document" "grafana_cloudwatch" {
  statement {
    sid = "ReadCloudWatch"
    actions = [
      "cloudwatch:DescribeAlarmsForMetric",
      "cloudwatch:DescribeAlarmHistory",
      "cloudwatch:DescribeAlarms",
      "cloudwatch:ListMetrics",
      "cloudwatch:GetMetricData",
      "cloudwatch:GetMetricStatistics",
      "logs:DescribeLogGroups",
      "logs:GetLogGroupFields",
      "logs:StartQuery",
      "logs:StopQuery",
      "logs:GetQueryResults",
      "logs:GetLogEvents",
    ]
    resources = ["*"] # CloudWatch read APIs are not resource-scoped; read-only actions only
  }
}

resource "aws_iam_role_policy" "grafana_cloudwatch" {
  name   = "${var.project_name}-grafana-cloudwatch"
  role   = aws_iam_role.grafana.id
  policy = data.aws_iam_policy_document.grafana_cloudwatch.json
}
