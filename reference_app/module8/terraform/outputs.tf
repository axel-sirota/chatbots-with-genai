# outputs.tf - the stack outputs (Module 8, videos 6 and 8).
#
# After `terraform apply`, the ALB DNS name is the live URL where production MedAssist answers (V6.3 /
# V8.2). The other outputs help the operations video (push a new image to the same ECR repo, find the
# cluster/service to update or roll back).

output "alb_dns_name" {
  description = "The public URL where production MedAssist is reachable (the ALB DNS name)."
  value       = aws_lb.app.dns_name
}

output "ecs_cluster_name" {
  description = "The ECS cluster name (for service update / rollback, video 10)."
  value       = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  description = "The ECS service name (for service update / rollback, video 10)."
  value       = aws_ecs_service.app.name
}

output "task_definition_arn" {
  description = "The current task definition ARN (rollback points at a prior revision, video 10)."
  value       = aws_ecs_task_definition.app.arn
}
