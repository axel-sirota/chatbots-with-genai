# variables.tf - the inputs to the MedAssist production stack (Module 8, video 4).
#
# Every value that changes between environments (region, the image to run, sizing, the secret values)
# is a variable, so the same HCL stands up dev or prod without edits. Secret VALUES are never defaulted
# here; they are passed at apply time or sourced from Secrets Manager (video 7).

variable "aws_region" {
  description = "AWS region the whole stack is created in."
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Name prefix for all resources (cluster, service, ALB, log group, etc.)."
  type        = string
  default     = "medassist"
}

variable "image_uri" {
  description = "The full ECR image URI (with a versioned tag) the ECS task runs, e.g. <acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>. Produced by deploy/build_and_push.sh (video 3)."
  type        = string
}

variable "container_port" {
  description = "The port the Gradio app listens on inside the container (matches the Dockerfile EXPOSE)."
  type        = number
  default     = 7860
}

variable "task_cpu" {
  description = "Fargate task CPU units (256 = 0.25 vCPU). MedAssist is CPU-bound only briefly; the LLM is a remote call."
  type        = number
  default     = 512
}

variable "task_memory" {
  description = "Fargate task memory (MiB). Must be a valid CPU/memory combination for Fargate."
  type        = number
  default     = 1024
}

variable "desired_count" {
  description = "How many copies of the service task to keep running behind the ALB."
  type        = number
  default     = 1
}

variable "vpc_cidr" {
  description = "CIDR block for the stack VPC."
  type        = string
  default     = "10.20.0.0/16"
}

variable "az_count" {
  description = "How many Availability Zones to spread the public/private subnets across (>= 2 for ALB)."
  type        = number
  default     = 2
}

variable "openai_api_key" {
  description = "The OpenAI API key value, stored into Secrets Manager (video 7). Passed at apply time; never committed or defaulted."
  type        = string
  default     = ""
  sensitive   = true
}

variable "serper_api_key" {
  description = "The serper.dev API key value, stored into Secrets Manager (video 7). Passed at apply time; never committed or defaulted."
  type        = string
  default     = ""
  sensitive   = true
}

variable "log_retention_days" {
  description = "CloudWatch log retention for the service log group (video 9)."
  type        = number
  default     = 30
}
