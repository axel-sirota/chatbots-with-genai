# ecs_service.tf - the task definition + the ECS service (Module 8, video 6).
#
# The task definition is the blueprint for one running copy of MedAssist: which image, how much
# CPU/memory, the awsvpc network mode (required for Fargate), the container port, the CloudWatch log
# config, the health check, and (video 7) the secrets pulled from Secrets Manager. The service keeps
# `desired_count` tasks running, registers them with the ALB target group, and replaces any that die.
#
# Cross-file references (defined in their own videos, by exact name):
#   - aws_iam_role.execution / aws_iam_role.task         -> iam.tf      (video 7)
#   - the secrets block valueFrom ARNs                    -> secrets.tf  (video 7)
#   - aws_cloudwatch_log_group.app                        -> monitoring.tf (video 9)
#   - aws_lb_target_group.app / aws_lb_listener.http      -> alb.tf      (video 6)
#   - the task / subnets / security group                 -> vpc.tf      (video 5)
#
# Validated against the AWS ECS task definition + service parameters and the ECS Secrets Manager
# `secrets` valueFrom pattern (2026-06-25).

resource "aws_ecs_task_definition" "app" {
  family                   = "${var.project_name}-task"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  container_definitions = jsonencode([
    {
      name      = "${var.project_name}-app"
      image     = var.image_uri
      essential = true

      portMappings = [
        {
          containerPort = var.container_port
          protocol      = "tcp"
        }
      ]

      # Keys are injected from Secrets Manager by the EXECUTION role at start; no plaintext in the
      # task definition or image (video 7).
      secrets = [
        {
          name      = "OPENAI_API_KEY"
          valueFrom = aws_secretsmanager_secret.openai.arn
        },
        {
          name      = "SERPER_API_KEY"
          valueFrom = aws_secretsmanager_secret.serper.arn
        }
      ]

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.app.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "app"
        }
      }

      # Container-level health check (the ALB also health-checks via the target group, video 6). This
      # one lets ECS itself notice a wedged process. It curls the in-container health route.
      healthCheck = {
        command     = ["CMD-SHELL", "python -c \"import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:${var.container_port}/health').status==200 else 1)\" || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 60
      }
    }
  ])

  tags = { Name = "${var.project_name}-task" }
}

resource "aws_ecs_service" "app" {
  name            = "${var.project_name}-service"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.app.arn
  desired_count   = var.desired_count
  launch_type     = "FARGATE"

  # Let a task start and pass the ALB health check before the service judges it unhealthy.
  health_check_grace_period_seconds = 90

  network_configuration {
    subnets          = aws_subnet.private[*].id
    security_groups  = [aws_security_group.task.id]
    assign_public_ip = false # tasks are private; the ALB is the only ingress
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.app.arn
    container_name   = "${var.project_name}-app"
    container_port   = var.container_port
  }

  # Do not race the listener: the service registers with the target group only once the ALB path is up.
  depends_on = [aws_lb_listener.http]

  tags = { Name = "${var.project_name}-service" }
}
