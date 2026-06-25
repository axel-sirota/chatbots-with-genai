# provider.tf - the AWS provider for the MedAssist production stack (Module 8, video 4).
#
# Declares the required Terraform + AWS provider versions and configures the provider for the chosen
# region. Pinning the provider major version keeps `terraform plan` reproducible: an unpinned provider
# could pull a new major with breaking resource schemas. The region and a couple of default tags come
# from variables so the same stack can be stood up in any region/account.

terraform {
  required_version = ">= 1.11"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.aws_region

  # Tag every resource so the whole MedAssist stack is identifiable and cost-attributable in the
  # console and in Grafana cost panels (video 9).
  default_tags {
    tags = {
      Project   = "medassist"
      Module    = "module8"
      ManagedBy = "terraform"
    }
  }
}
