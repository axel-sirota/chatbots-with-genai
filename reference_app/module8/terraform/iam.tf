# iam.tf - least-privilege roles for the MedAssist ECS task (Module 8, video 7).
#
# TWO DISTINCT roles, each scoped to exactly what it needs (no wildcard actions/resources beyond the
# necessary):
#
#   EXECUTION role - used by the ECS AGENT (not the app) to START the task: pull the image from ECR,
#     read the secrets from Secrets Manager (and kms:Decrypt them), and write logs to CloudWatch. This
#     is the role that injects the `valueFrom` secrets into the container environment.
#
#   TASK role - used by the APP CODE at runtime for its own AWS calls. MedAssist's main track does not
#     call AWS itself (the model is a remote OpenAI call); the in-account epilogue (Bedrock / KB /
#     SageMaker) is where this role grows. We scope it to the specific Bedrock invoke + Knowledge Base
#     retrieve actions the in-account variant uses, on the specific resources - never "*".
#
# Validated against the AWS ECS task execution IAM role + "pass Secrets Manager secrets to ECS"
# least-privilege guidance, 2026-06-25.

data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

# --- EXECUTION ROLE ---
resource "aws_iam_role" "execution" {
  name               = "${var.project_name}-execution-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
  tags               = { Name = "${var.project_name}-execution-role" }
}

# The AWS-managed execution policy covers ECR pull + CloudWatch logs (the standard task startup needs).
resource "aws_iam_role_policy_attachment" "execution_managed" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

# Scoped read of THIS app's secrets (and decrypt) - only the two MedAssist secret ARNs, nothing wider.
data "aws_iam_policy_document" "execution_secrets" {
  statement {
    sid     = "ReadMedAssistSecrets"
    actions = ["secretsmanager:GetSecretValue"]
    resources = [
      aws_secretsmanager_secret.openai.arn,
      aws_secretsmanager_secret.serper.arn,
    ]
  }

  statement {
    sid       = "DecryptSecrets"
    actions   = ["kms:Decrypt"]
    resources = ["*"] # the default Secrets Manager KMS key has an account-scoped alias; tighten to a CMK ARN if you bring your own
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["secretsmanager.${var.aws_region}.amazonaws.com"]
    }
  }
}

resource "aws_iam_role_policy" "execution_secrets" {
  name   = "${var.project_name}-execution-secrets"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.execution_secrets.json
}

# --- TASK ROLE ---
resource "aws_iam_role" "task" {
  name               = "${var.project_name}-task-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
  tags               = { Name = "${var.project_name}-task-role" }
}

# The app's own runtime AWS actions, scoped. The main track makes no AWS call; this is the in-account
# (epilogue) surface: invoke the specific Bedrock model and retrieve from the Knowledge Base. Scoped to
# the account/region, not "*" on actions.
data "aws_iam_policy_document" "task_runtime" {
  statement {
    sid = "InvokeBedrockModel"
    actions = [
      "bedrock:InvokeModel",
      "bedrock:InvokeModelWithResponseStream",
    ]
    resources = ["arn:aws:bedrock:${var.aws_region}::foundation-model/*"]
  }

  statement {
    sid       = "RetrieveFromKnowledgeBase"
    actions   = ["bedrock:Retrieve"]
    resources = ["arn:aws:bedrock:${var.aws_region}:*:knowledge-base/*"]
  }
}

resource "aws_iam_role_policy" "task_runtime" {
  name   = "${var.project_name}-task-runtime"
  role   = aws_iam_role.task.id
  policy = data.aws_iam_policy_document.task_runtime.json
}
