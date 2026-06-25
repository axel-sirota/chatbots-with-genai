# secrets.tf - the API keys in AWS Secrets Manager (Module 8, video 7).
#
# The app's API keys live in Secrets Manager, never in the image or the task definition. The task
# definition references each secret by ARN via its `secrets` block (`valueFrom`, see ecs_service.tf),
# so the key is injected as an environment variable at task start by the EXECUTION role - plaintext
# never enters the image or the rendered task definition.
#
# The secret VALUES come from sensitive variables (passed at apply time), never committed. If a value
# is left empty, the secret version is still created so the wiring exists; the real value is set out of
# band or on the next apply with the variable supplied.
#
# Validated against the AWS ECS "specifying sensitive data using Secrets Manager" pattern, 2026-06-25.

resource "aws_secretsmanager_secret" "openai" {
  name        = "${var.project_name}/openai_api_key"
  description = "OpenAI API key for MedAssist (injected into the ECS task via valueFrom)."

  tags = { Name = "${var.project_name}-openai-secret" }
}

resource "aws_secretsmanager_secret_version" "openai" {
  secret_id     = aws_secretsmanager_secret.openai.id
  secret_string = var.openai_api_key
}

resource "aws_secretsmanager_secret" "serper" {
  name        = "${var.project_name}/serper_api_key"
  description = "serper.dev API key for MedAssist web search (injected into the ECS task via valueFrom)."

  tags = { Name = "${var.project_name}-serper-secret" }
}

resource "aws_secretsmanager_secret_version" "serper" {
  secret_id     = aws_secretsmanager_secret.serper.id
  secret_string = var.serper_api_key
}
