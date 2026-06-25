# backend.tf - remote Terraform state on S3 with native state locking (Module 8, video 4).
#
# State is REMOTE (an S3 bucket), not a local terraform.tfstate, so the stack can be operated from
# any machine and the state is durable and versioned. Locking prevents two people running `apply` at
# once and corrupting state.
#
# STATE LOCKING (web-validated 2026-06-25): as of Terraform 1.11 the S3 backend supports NATIVE state
# locking via `use_lockfile = true` - Terraform writes a small `.tflock` object beside the state file
# in the same bucket. This REPLACES the old `dynamodb_table` lock (DynamoDB locking is deprecated and
# will be removed). Native locking needs one fewer resource and fewer IAM permissions. (House rule:
# the .tfstate is never deleted; S3 bucket versioning keeps history.)
#
# The bucket name / key / region are intentionally placeholders here: the state bucket is created once,
# out of band, before `terraform init` (a chicken-and-egg: state cannot store the bucket that stores
# state). On `terraform init` you pass the real values, e.g.
#   terraform init \
#     -backend-config="bucket=<your-tf-state-bucket>" \
#     -backend-config="key=medassist/module8/terraform.tfstate" \
#     -backend-config="region=us-east-1"
# Source: HashiCorp s3 backend docs (use_lockfile).

terraform {
  backend "s3" {
    # bucket / key / region are supplied at init time via -backend-config (see above).
    encrypt      = true
    use_lockfile = true # S3-native state locking (replaces the deprecated DynamoDB lock table)
  }
}
