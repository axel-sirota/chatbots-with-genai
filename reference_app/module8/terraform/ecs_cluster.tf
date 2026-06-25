# ecs_cluster.tf - the ECS cluster that runs MedAssist on Fargate (Module 8, video 5).
#
# A cluster is the logical grouping the service and its tasks run in. On Fargate there are no EC2
# instances to manage; the cluster just needs to exist and (here) enable Container Insights so metrics
# flow to CloudWatch for the Grafana dashboards (video 9).

resource "aws_ecs_cluster" "main" {
  name = "${var.project_name}-cluster"

  setting {
    name  = "containerInsights"
    value = "enabled"
  }

  tags = { Name = "${var.project_name}-cluster" }
}

# Declare Fargate as the cluster's capacity provider (and the default for new services).
resource "aws_ecs_cluster_capacity_providers" "main" {
  cluster_name       = aws_ecs_cluster.main.name
  capacity_providers = ["FARGATE", "FARGATE_SPOT"]

  default_capacity_provider_strategy {
    capacity_provider = "FARGATE"
    weight            = 1
  }
}
