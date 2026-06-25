# MedAssist production runbook (Module 8, videos 8 and 10)

Operating the MedAssist ECS Fargate stack: go live (v8), ship a new version, roll back, and tear down
(v10). These are the commands run on camera against a real AWS account; the reference build does NOT
run them (no live cloud). HOUSE RULES are baked in: plan to a saved file, apply the saved file, never
run `terraform destroy` from automation, never delete `.tfstate`.

## Prerequisites

- An image pushed to ECR with a versioned tag: `deploy/build_and_push.sh` (video 3).
- The Terraform state bucket created once, out of band, then:
  `terraform init -backend-config="bucket=<tf-state-bucket>" -backend-config="key=medassist/module8/terraform.tfstate" -backend-config="region=us-east-1"`

## Go live (video 8)

The HOUSE-RULE plan/apply flow (plan to a saved file, apply that exact file - never a bare apply):

```
terraform init    # if not already initialized
terraform plan -out terraform_plans/$(date +%Y%m%d-%H%M%S).tfplan \
  -var "image_uri=<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>"
# review the diff, then apply the SAVED plan:
terraform apply terraform_plans/<the-file-you-just-wrote>.tfplan
```

After apply:
- `terraform output alb_dns_name` is the live URL.
- the ECS service reaches a steady healthy `desired_count` (the ALB health check on `/health` passes).
- open the ALB URL: production MedAssist answers, the same app, now in the cloud (V8.4, on camera).

## Update / ship a new version (video 10)

1. Build and push a new VERSIONED image:
   `IMAGE_TAG=<new-sha> deploy/build_and_push.sh`
2. Re-apply with the new image (Terraform registers a new task definition revision and the service
   rolls to it):
   ```
   terraform plan -out terraform_plans/$(date +%Y%m%d-%H%M%S).tfplan -var "image_uri=<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<new-sha>"
   terraform apply terraform_plans/<that-file>.tfplan
   ```
   ECS performs a rolling update; the ALB keeps serving the old tasks until the new ones are healthy.

## Roll back (video 10)

Point the service back at the PRIOR versioned image (this is why v3 versions the tag, never only
`latest`):

```
terraform plan -out terraform_plans/$(date +%Y%m%d-%H%M%S).tfplan -var "image_uri=<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<previous-sha>"
terraform apply terraform_plans/<that-file>.tfplan
```

The service rolls back to the prior revision the same way it rolled forward.

## Tear down (video 10) - DOCUMENTED ONLY

To avoid an experiment billing forever, the stack can be destroyed. The build and this runbook only
DOCUMENT the command; the model never runs it. Axel runs any real destroy by hand:

```
# Run by a human only. Review the plan first.
terraform plan -destroy -out terraform_plans/destroy-$(date +%Y%m%d-%H%M%S).tfplan
terraform apply terraform_plans/<that-destroy-file>.tfplan
```

Order note: empty the ECR repository and remove the Secrets Manager secrets' scheduled-deletion window
as needed. NEVER delete the `.tfstate` or the state bucket by hand; let Terraform manage state.
