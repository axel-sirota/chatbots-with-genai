# alb.tf - the Application Load Balancer that fronts MedAssist (Module 8, video 6).
#
# The ALB is the public entry point: it lives in the public subnets, accepts HTTP on the listener, and
# forwards to a target group of the Fargate tasks. Because Fargate uses awsvpc networking, the target
# group uses IP targets (the tasks' ENIs), not instance targets. The health check probes the
# medassist/health.py path (HEALTH_PATH = "/health") so the ALB only routes to healthy tasks.
#
# Validated against the AWS ALB + ECS target-group (IP targets, awsvpc) guidance, 2026-06-25.

resource "aws_lb" "app" {
  name               = "${var.project_name}-alb"
  internal           = false
  load_balancer_type = "application"
  security_groups    = [aws_security_group.alb.id]
  subnets            = aws_subnet.public[*].id

  tags = { Name = "${var.project_name}-alb" }
}

resource "aws_lb_target_group" "app" {
  name        = "${var.project_name}-tg"
  port        = var.container_port
  protocol    = "HTTP"
  vpc_id      = aws_vpc.main.id
  target_type = "ip" # required for Fargate awsvpc tasks

  health_check {
    enabled             = true
    path                = "/health" # matches medassist.health.HEALTH_PATH
    port                = "traffic-port"
    protocol            = "HTTP"
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 5
    interval            = 30
    matcher             = "200"
  }

  tags = { Name = "${var.project_name}-tg" }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.app.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.app.arn
  }
}
