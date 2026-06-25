# Module 8 Video 7: Wire Secrets and Least Privilege IAM - Build Plan

sub_folders: [app, notebooks, slides]
slug: secrets-and-iam

## Context

By the start of this video MedAssist is already a full agent app being SHIPPED, not changed. The bot's
brain is inherited and untouched: `agents/medassist.py` `build_medassist()`, `agents/researcher.py`
`build_researcher()`/`research()`, `agent/graph.py` `build_agent()`, `observability/trace.py` `trace`,
`app.py` `respond()` plus the Gradio launch, and `config`. Module 8 wraps that app in deployment. The
deploy work so far: video 2 added the `Dockerfile`, `.dockerignore`, and `medassist/health.py`; video 3
added `deploy/build_and_push.sh` (image into ECR); video 4 added the Terraform skeleton
(`terraform/provider.tf`, `terraform/backend.tf`, `terraform/variables.tf`); video 5 added
`terraform/vpc.tf` and `terraform/ecs_cluster.tf`; video 6 added `terraform/ecs_service.tf` (the task
definition + service), `terraform/alb.tf`, and `terraform/outputs.tf`. So MedAssist has a network, a
cluster, a task definition, a service, and a load balancer defined as code, but two loose ends remain:
the task definition in `ecs_service.tf` already REFERENCES `aws_iam_role.execution`, `aws_iam_role.task`,
and `aws_secretsmanager_secret.openai.arn`/`aws_secretsmanager_secret.serper.arn` via its `secrets`
block, yet those resources DO NOT EXIST YET. Until this video defines them the stack cannot stand up,
and the keys would have to be baked into the image to run, which is exactly the thing we refuse to do.

This video closes both loose ends. The key insight the learner leaves with: a secret must never live in
the image or in the rendered task definition, and a role must grant only the exact actions its holder
needs. The fix has two halves that go together. First, the API keys (the OpenAI key and the serper.dev
key) move into AWS Secrets Manager and the task definition references them BY ARN through `valueFrom`,
so at task start the ECS agent fetches and injects them as environment variables and plaintext never
enters the image or the task definition. Second, permissions split into two DISTINCT roles: an
EXECUTION role used by the ECS agent to START the task (pull the image from ECR, read the two named
secrets, `kms:Decrypt` them, write CloudWatch logs) and a TASK role used by the APP at runtime for its
own AWS calls, scoped to the specific Bedrock InvokeModel and Knowledge Base Retrieve actions the
in-account variant uses and never a wildcard `*`. Secrets leave the image; permissions stay tight.

**Coordination with Video 6**: `before/app/` of this video is byte-for-byte equal to video 6's
`after/app/`. That state already contains the task definition + service (`terraform/ecs_service.tf`,
whose `secrets` block names `aws_secretsmanager_secret.openai.arn` and the two roles by reference), the
ALB (`terraform/alb.tf`), `terraform/outputs.tf`, the VPC and cluster (`terraform/vpc.tf`,
`terraform/ecs_cluster.tf`), the Terraform skeleton (`provider.tf`, `backend.tf`, `variables.tf` -
which already declares the `sensitive` `openai_api_key` and `serper_api_key` variables), the deploy
script, and the inherited `medassist/` package with `health.py`. This video ADDS the resources those
references point at; it changes none of the inherited brain. `app_artifact_in` of this video equals
`app_artifact_out` of video 6.

**Coordination with Video 8**: this video hands forward a stack whose every cross-file reference now
resolves: `aws_iam_role.execution`, `aws_iam_role.task`, `aws_secretsmanager_secret.openai`, and
`aws_secretsmanager_secret.serper` all exist. Video 8 (apply-and-go-live) runs the go-live flow
(`terraform init` -> `terraform plan -out terraform_plans/{datetime}.tfplan` -> `terraform apply` the
saved plan) and reaches the ALB URL. It defines no new HCL; it relies on the secrets and roles this
video adds so the task can start with injected keys and least-privilege permissions.

**Key decisions:**
- **Environment**: local + Google Colab for the concept notebook; the real apply is on-camera AWS work
  in later videos (Module 8 is the deploy module). The notebook itself makes NO AWS call.
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM (inherited; not exercised in this video, which is about
  where the KEY lives and what the role may do, not generation).
- **Library choices**: this video adds NO Python library to the app. The concept notebook uses only the
  standard library (`json`) to parse and scan IAM policy documents; there is no boto3, no live AWS, no
  terraform binary needed to run the notebook. The app delta is pure HCL (`terraform/secrets.tf`,
  `terraform/iam.tf`), validated against the AWS ECS Secrets Manager + IAM least-privilege patterns and
  the Terraform `aws` provider resources.
- **Dataset / source choices**: none. No corpus is touched (shared corpora stay in `assets/`, excluded
  from the image by `.dockerignore`).
- **App artifact**: carried IN = `terraform/ecs_service.tf` (the task definition with its `secrets`
  `valueFrom` block and `execution_role_arn`/`task_role_arn` references), `terraform/variables.tf`
  (the `sensitive` `openai_api_key`/`serper_api_key` vars), the inherited `medassist/` brain.
  Produced OUT = `terraform/secrets.tf` (`aws_secretsmanager_secret.openai`/`.serper` +
  `aws_secretsmanager_secret_version.*`) and `terraform/iam.tf` (`aws_iam_role.execution` with the
  managed `AmazonECSTaskExecutionRolePolicy` + a scoped inline secrets/decrypt policy, and
  `aws_iam_role.task` scoped to specific Bedrock actions).
- **Diagram index**:
  - Concept A (a key in the image leaks; Secrets Manager + valueFrom keeps it out):
    - Diagram slug: `secrets-injection.mmd`
    - Diagram path: `plans/module8/video_7/diagrams/secrets-injection.mmd`
    - Description: A two-lane before/after of where the OpenAI/serper key lives. TOP lane (the wrong
      way): the key is baked into the Docker image / hardcoded into the task definition environment, so
      it is readable in image layers and via `docker inspect`/the rendered task definition - a leak. A
      red callout marks the exposure. BOTTOM lane (the fix): the key value lives in AWS Secrets Manager;
      the task definition holds only the secret ARN under its `secrets` block (`valueFrom = ARN`); at
      TASK START the ECS agent (using the EXECUTION role) calls `secretsmanager:GetSecretValue`,
      `kms:Decrypt`s the value, and injects it into the container as the `OPENAI_API_KEY` environment
      variable. The image and the task definition never contain plaintext. Two secrets shown (OpenAI,
      serper), both by ARN.
  - Concept B (two distinct least-privilege roles: execution vs task):
    - Diagram slug: `two-roles.mmd`
    - Diagram path: `plans/module8/video_7/diagrams/two-roles.mmd`
    - Description: A split diagram of the two roles around one running task. LEFT, the EXECUTION role
      (held by the ECS agent, used only at start-up): arrows to ECR (pull image), Secrets Manager
      (`GetSecretValue` on the two named secret ARNs only), KMS (`kms:Decrypt`, scoped by a
      `kms:ViaService = secretsmanager.<region>.amazonaws.com` condition), and CloudWatch Logs (write).
      RIGHT, the TASK role (held by the APP code at runtime): arrows ONLY to the specific Bedrock
      InvokeModel/InvokeModelWithResponseStream and the Knowledge Base Retrieve actions the in-account
      variant uses, each on a scoped resource ARN, never `*`. CENTER, the task with two role badges. A
      callout: a wildcard `"*"` on either role widens the blast radius - if that role is ever assumed,
      everything it can touch is exposed; the two roles are kept separate so neither holds more than its
      one job needs.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- `terraform/ecs_service.tf`: the task definition (`aws_ecs_task_definition.app`) whose `secrets` block
  already names `valueFrom = aws_secretsmanager_secret.openai.arn` and `...serper.arn`, and whose
  `execution_role_arn`/`task_role_arn` already reference `aws_iam_role.execution.arn`/`...task.arn`;
  the ECS service (`aws_ecs_service.app`).
- `terraform/variables.tf`: the `sensitive` variables `openai_api_key` and `serper_api_key` (empty
  defaults, supplied at apply time), plus `project_name`, `aws_region`, sizing vars.
- `terraform/alb.tf`, `terraform/outputs.tf` (ALB + `alb_dns_name`), `terraform/vpc.tf`,
  `terraform/ecs_cluster.tf`, `terraform/provider.tf`, `terraform/backend.tf`.
- `Dockerfile`, `.dockerignore`, `deploy/build_and_push.sh`, the inherited `medassist/` package
  (`agents/`, `agent/graph.py`, `observability/trace.py`, `app.py`, `config`, `health.py`) UNCHANGED.

What `after/app/` must add this video (the delta over `before/app/`):
- A new file `terraform/secrets.tf` defining:
  - `aws_secretsmanager_secret.openai` named `${var.project_name}/openai_api_key` and
    `aws_secretsmanager_secret.serper` named `${var.project_name}/serper_api_key`.
  - `aws_secretsmanager_secret_version.openai`/`.serper` whose `secret_string` is the matching
    `sensitive` variable (`var.openai_api_key`/`var.serper_api_key`), so the value is supplied at apply
    time and never committed; the wiring exists even if the value is left empty.
- A new file `terraform/iam.tf` defining:
  - `data.aws_iam_policy_document.ecs_assume`: the `sts:AssumeRole` trust for
    `ecs-tasks.amazonaws.com`, shared by both roles.
  - `aws_iam_role.execution` with `aws_iam_role_policy_attachment.execution_managed` attaching the
    AWS-managed `AmazonECSTaskExecutionRolePolicy` (ECR pull + CloudWatch logs), plus an inline
    `aws_iam_role_policy.execution_secrets` from `data.aws_iam_policy_document.execution_secrets` that
    grants `secretsmanager:GetSecretValue` on ONLY the two named secret ARNs and `kms:Decrypt` scoped by
    a `kms:ViaService = secretsmanager.${var.aws_region}.amazonaws.com` condition.
  - `aws_iam_role.task` with an inline `aws_iam_role_policy.task_runtime` from
    `data.aws_iam_policy_document.task_runtime` scoped to `bedrock:InvokeModel`,
    `bedrock:InvokeModelWithResponseStream`, and `bedrock:Retrieve` on specific resource ARNs - no
    wildcard action.
- These two new files make every cross-file reference in `ecs_service.tf` resolve. `secrets.tf` and
  `iam.tf` import nothing from the inherited brain and change nothing in it. `after/app/` stays a FULL
  runnable copy.

These map to the DoD V-rows for video 7:
- V7.1: `terraform/secrets.tf` defines the Secrets Manager entries; the task definition references them
  via `valueFrom` = the secret ARN, so no plaintext key is in the task definition or image.
- V7.2: `terraform/iam.tf` defines the EXECUTION role with `secretsmanager:GetSecretValue`,
  `kms:Decrypt`, ECR pull, and CloudWatch logs ONLY, and a separate TASK role scoped to the specific
  Bedrock / Knowledge Base actions - nothing broader.
- V7.3: the two roles are DISTINCT; no wildcard `*` on actions or resources beyond what is needed.
- V7.4: smoke - `terraform validate` passes; the no-wildcard scan in
  `tests/smoke/test_terraform_stack.py` confirms no `"Action": "*"` in the policy `actions = [...]`
  blocks, the execution role reads only the named secret ARNs, and the task role is scoped to specific
  Bedrock actions.
- V7.5: MANUAL CHECK (on camera): `terraform plan` shows the secrets and the two scoped roles as the
  expected additions.

before/app == video 6 after/app byte-for-byte; `app_artifact_in` (this video) == `app_artifact_out`
(video 6). The new `secrets.tf`/`iam.tf` build strictly on top of the references already present in
`ecs_service.tf` and the variables already declared in `variables.tf`.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - The key cannot live in the image (Secrets Manager + valueFrom):
- Slide 1: "Our stack is one apply away from live, so where does the API key go?" - the hook. The task
  definition already says `valueFrom` a secret ARN, but no secret exists yet.
- Slide 2: The problem felt - the easy path is to bake the OpenAI key into the image or hardcode it in
  the task definition environment. But image layers are cached and shippable, and `docker inspect` /
  the rendered task definition print the value. A key in the image is a key already leaked.
- Slide 3: The concept + diagram - put the value in AWS Secrets Manager, keep only the ARN in the task
  definition under `secrets` (`valueFrom`), and let the ECS agent fetch, decrypt, and inject it as an
  environment variable at task start. Presents `secrets-injection.mmd`.
- Slide 4: Bridge into the build - we add `terraform/secrets.tf` (the two secrets) and the value comes
  from the `sensitive` variables already declared in `variables.tf`, supplied at apply time.

Group 2 - Least privilege: two roles, no wildcards:
- Slide 5: "One role to start the task, one role for the app - and neither gets a blank check" - the
  hook.
- Slide 6: The problem felt - a single role with `Action: "*"` is convenient and dangerous: if it is
  ever assumed, everything it can touch is exposed (the blast radius). The job that starts the task and
  the job the app does at runtime are different jobs.
- Slide 7: The concept + diagram - split into an EXECUTION role (ECR pull, read the two named secrets,
  `kms:Decrypt`, write logs) and a TASK role (only the specific Bedrock invoke / Knowledge Base retrieve
  actions), each scoped, never `*`. Presents `two-roles.mmd`.
- Slide 8: Bridge into the build - we add `terraform/iam.tf` with the two roles, attach the AWS-managed
  execution policy for ECR + logs, add a scoped inline policy for the named secrets + KMS-via-service,
  and scope the task role to specific Bedrock actions; then `ecs_service.tf` finally resolves.

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_7/before/notebooks/secrets-and-iam.ipynb`
- **After notebook (solved)**:    `module_8/video_7/after/notebooks/secrets-and-iam.ipynb`
- **Before app (full copy)**:     `module_8/video_7/before/app/`  (== video 6 after/app)
- **After app (full copy)**:      `module_8/video_7/after/app/`
- **Before slides (HTML deck)**:  `module_8/video_7/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Setup (imports, fake key + policy fixtures) | 3 min | Code (runnable) |
| Section 1: Concept A - the key must leave the image (problem + diagram + 2 live-fill cells) | 14 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - two least-privilege roles (problem + diagram + 2 live-fill cells) | 14 min | Problem + Diagram + 2 `# None` |
| Section 3: Wrap-up, take-homes, bridge to apply | 4 min | Bridge |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

The notebook is `secrets-and-iam.ipynb`. It teaches WHERE a secret lives and WHAT a role may do, using
only the standard library (`json`) so it runs anywhere with no AWS account, no boto3, and no terraform
binary. Setup cells (0 to 4) are fully runnable in BOTH the before and after copies. Teaching code cells
are a bare `# None` in `before/notebooks/`; the after copy fills each `# None` with the runnable code
shown under "AFTER fill" for that cell. Each `# None` cell is preceded by a short markdown lead-in and
an HTML-comment narration cue. The notebook works on plain Python dicts that mirror the real ECS task
definition `secrets` block and the real IAM policy documents, so the lesson is the SHAPE of the config,
not a live cloud call. Beat 4 of each concept shows the actual `after/app/` HCL (`secrets.tf`,
`iam.tf`) as the on-camera reference.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Wire Secrets and Least Privilege IAM 🔐

Our Terraform stack is almost ready to go live. The task definition already says "pull these keys from a
secret" and "run with these two roles", but the secret and the roles do not exist yet. In this video we
add them the right way: the API keys move into AWS Secrets Manager (never the image), and permissions
split into two tight roles instead of one broad one.

What we cover:
1. Why a key baked into a container image is a key already leaked, and how a task definition references a
   secret BY ARN (`valueFrom`) so the value is injected at start and never sits in the image.
2. Why one role with `Action: "*"` is a blast radius, and how to split into an EXECUTION role (start the
   task) and a TASK role (run the app), each scoped to exactly what it needs. Then we add
   `terraform/secrets.tf` and `terraform/iam.tf` to MedAssist.
```

## Cell 1 - Markdown: Section 0 - Setup

```markdown
## Section 0 - Setup

This notebook is about the SHAPE of deployment config, not about calling AWS, so we work on plain Python
dicts that mirror the real artifacts: an ECS task definition fragment and IAM policy documents. We need
only the standard library `json` to read and inspect them. Nothing here reaches a cloud or needs a key.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
# Nothing to install for this notebook: we inspect deployment config as plain Python/JSON using only
# the standard library. The real stack uses Terraform's aws provider and AWS Secrets Manager + IAM;
# none of that runs here.
print("No extra installs needed for the secrets-and-IAM notebook.")
```

## Cell 3 - Code: Imports (RUNNABLE in before and after)

```python
import json

# We reason about WHERE a secret lives and WHAT a role may do by reading the config as data.
# json lets us pretty-print task-definition fragments and IAM policy documents.
print("Ready. Inspecting deployment config as JSON.")
```

## Cell 4 - Code: Fixtures - a fake key and two policy shapes (RUNNABLE in before and after)

```python
# A pretend API key value (never a real one) and the two ways a key can reach a container.
FAKE_KEY = "sk-DEMO-not-a-real-key-0000"

# The WRONG way: the key hardcoded straight into the task definition environment (plaintext).
bad_task_def_env = {
    "name": "medassist-app",
    "environment": [{"name": "OPENAI_API_KEY", "value": FAKE_KEY}],
}

# The RIGHT way: the task definition holds only the secret ARN; the value lives in Secrets Manager.
SECRET_ARN = "arn:aws:secretsmanager:us-east-1:123456789012:secret:medassist/openai_api_key-AbCdEf"
good_task_def_secrets = {
    "name": "medassist-app",
    "secrets": [{"name": "OPENAI_API_KEY", "valueFrom": SECRET_ARN}],
}
print("Fixtures ready: a bad (plaintext) task def and a good (valueFrom ARN) task def.")
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (a key in the image is a leaked key)

```markdown
## Section 1 - The key cannot live in the image

The quickest way to get the container running is to put the OpenAI key straight into the image or hardcode
it into the task definition environment. It works, and it is a security hole. Container image layers are
cached and shippable, so anyone who pulls the image can read the key out of a layer; and `docker inspect`
or the rendered task definition prints the environment in plaintext. A key in the image is a key already
leaked. Watch how exposed the plaintext task definition is.

<!-- on camera: print the bad task def and point out the OPENAI_API_KEY value sitting right there in plaintext; say that this ships inside the image and shows up in docker inspect. -->
```

## Cell 6 - Code: Concept A Beat 1 - the plaintext key is right there (RUNNABLE, not # None)

```python
print("BAD task definition (key hardcoded in the environment):")
print(json.dumps(bad_task_def_env, indent=2))
leaked = bad_task_def_env["environment"][0]["value"]
print(f"\nThe key '{leaked}' is in plaintext - readable in image layers and via docker inspect. Leaked.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (Secrets Manager + valueFrom injection)

```markdown
The fix is to keep the value OUT of the image and let it be fetched at the last moment. The value lives
in AWS Secrets Manager; the task definition stores only the secret's ARN under its `secrets` block
(`valueFrom`). At task start the ECS agent (using the EXECUTION role) calls `GetSecretValue`, decrypts it
with KMS, and injects it into the container as an environment variable. The image and the task definition
never hold the plaintext.

<!-- DIAGRAM: see secrets-injection.mmd. Walk the top (key baked in -> leak) then the bottom (value in Secrets Manager, ARN in the task def, agent fetches+decrypts+injects at start). -->

[View diagram](video_7/diagrams/secrets-injection.mmd)
```

- Diagram slug: `secrets-injection.mmd`
- Diagram path: `plans/module8/video_7/diagrams/secrets-injection.mmd`
- Description: A two-lane before/after of where the OpenAI/serper key lives. TOP lane (wrong): the key
  baked into the Docker image / hardcoded into the task definition environment, readable in image layers
  and via `docker inspect`, with a red leak callout. BOTTOM lane (fix): the value in AWS Secrets Manager;
  the task definition holds only the secret ARN under `secrets` (`valueFrom = ARN`); at task start the
  ECS agent (EXECUTION role) calls `secretsmanager:GetSecretValue`, `kms:Decrypt`s, and injects it as the
  `OPENAI_API_KEY` env var. Plaintext never in the image or task definition. Two secrets (OpenAI,
  serper), both by ARN.

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in (prove the secret task def carries no value)

```markdown
Let us prove the difference in isolation. Given the two task-definition fragments, we check that the BAD
one carries a plaintext value while the GOOD one carries only an ARN reference - no key value anywhere in
it. This is the mechanic of `valueFrom`, on plain dicts, no AWS.

<!-- on camera: fill this live. Scan the good task def for any literal that looks like the FAKE_KEY and assert there is none; show it holds only valueFrom = ARN. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def has_plaintext_secret(task_def, secret_value):
    # True if the literal secret value appears anywhere in the task definition JSON.
    return secret_value in json.dumps(task_def)

print("BAD  has plaintext key? ", has_plaintext_secret(bad_task_def_env, FAKE_KEY))
print("GOOD has plaintext key? ", has_plaintext_secret(good_task_def_secrets, FAKE_KEY))
assert not has_plaintext_secret(good_task_def_secrets, FAKE_KEY), "valueFrom def must hold no plaintext"
print("valueFrom:", good_task_def_secrets["secrets"][0]["valueFrom"])
print("The good task definition holds only the secret ARN. The value is fetched at start, not stored.")
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (terraform/secrets.tf)

```markdown
Now the real thing in MedAssist. We add `terraform/secrets.tf`. It creates one Secrets Manager entry per
key (the OpenAI key and the serper.dev key) and a secret VERSION whose value comes from the `sensitive`
variables already declared in `terraform/variables.tf` (`var.openai_api_key`, `var.serper_api_key`),
supplied at apply time and never committed. The task definition in `terraform/ecs_service.tf` already
references these by ARN through its `secrets` block, so adding this file makes that reference resolve.

<!-- on camera: this is the after/app terraform/secrets.tf. Point out the secret + the secret_version, that the value is a sensitive var passed at apply time, and that ecs_service.tf already points valueFrom at aws_secretsmanager_secret.openai.arn. -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app terraform/secrets.tf):

```python
# terraform/secrets.tf - the API keys in AWS Secrets Manager (not the image, not the task definition).
secrets_tf = '''
resource "aws_secretsmanager_secret" "openai" {
  name        = "${var.project_name}/openai_api_key"
  description = "OpenAI API key for MedAssist (injected into the ECS task via valueFrom)."
  tags        = { Name = "${var.project_name}-openai-secret" }
}

resource "aws_secretsmanager_secret_version" "openai" {
  secret_id     = aws_secretsmanager_secret.openai.id
  secret_string = var.openai_api_key   # sensitive var, supplied at apply time, never committed
}

resource "aws_secretsmanager_secret" "serper" {
  name        = "${var.project_name}/serper_api_key"
  description = "serper.dev API key for MedAssist web search (injected via valueFrom)."
  tags        = { Name = "${var.project_name}-serper-secret" }
}

resource "aws_secretsmanager_secret_version" "serper" {
  secret_id     = aws_secretsmanager_secret.serper.id
  secret_string = var.serper_api_key
}
'''
print(secrets_tf)
print("ecs_service.tf already has: valueFrom = aws_secretsmanager_secret.openai.arn  -> now it resolves.")
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (one broad role is a blast radius)

```markdown
## Section 2 - Least privilege: two roles, no wildcards

With the secret in place, who is allowed to read it? The lazy answer is one role with `Action: "*"` on
`Resource: "*"` so nothing ever fails on a missing permission. That is also the most dangerous answer: if
such a role is ever assumed by the wrong process, it can touch everything in the account. That reach is
the blast radius. And the job that STARTS the task (pull the image, read the secret) is a different job
from what the APP does at runtime (call its model). One role should not cover both. Watch how much a
wildcard policy actually grants.

<!-- on camera: print the wildcard policy and say out loud "this allows every action on every resource"; contrast with the one job each role actually has. -->
```

## Cell 13 - Code: Concept B Beat 1 - the wildcard policy grants everything (RUNNABLE, not # None)

```python
# The lazy, dangerous policy: every action on every resource.
wildcard_policy = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}],
}
print(json.dumps(wildcard_policy, indent=2))
stmt = wildcard_policy["Statement"][0]
print(f"\nAction = {stmt['Action']!r}, Resource = {stmt['Resource']!r}: this grants EVERYTHING.")
print("If this role is ever assumed, the whole account is the blast radius.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (execution role vs task role)

```markdown
The fix is two roles, each scoped to its one job. The EXECUTION role is held by the ECS agent and used
only at start-up: pull the image from ECR, read the two named secrets, `kms:Decrypt` them, write logs.
The TASK role is held by the app at runtime and scoped to only the specific Bedrock invoke and Knowledge
Base retrieve actions the in-account variant uses. Neither uses a wildcard.

<!-- DIAGRAM: see two-roles.mmd. Left lane = execution role (ECR, secrets by ARN, KMS via-service, logs). Right lane = task role (specific Bedrock actions only). Callout: a wildcard widens the blast radius. -->

[View diagram](video_7/diagrams/two-roles.mmd)
```

- Diagram slug: `two-roles.mmd`
- Diagram path: `plans/module8/video_7/diagrams/two-roles.mmd`
- Description: A split diagram of two roles around one running task. LEFT, the EXECUTION role (ECS agent,
  start-up only): arrows to ECR (pull image), Secrets Manager (`GetSecretValue` on the two named secret
  ARNs only), KMS (`kms:Decrypt`, scoped by `kms:ViaService = secretsmanager.<region>.amazonaws.com`),
  CloudWatch Logs (write). RIGHT, the TASK role (app at runtime): arrows ONLY to specific Bedrock
  InvokeModel/InvokeModelWithResponseStream and Knowledge Base Retrieve actions, each on a scoped ARN,
  never `*`. CENTER, the task with two role badges. Callout: a wildcard `"*"` widens the blast radius;
  the roles are kept separate so neither holds more than its one job needs.

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in (scan a policy for wildcards)

```markdown
Least privilege is checkable. Let us write, in isolation, the exact check the smoke test uses: scan a
policy document's `Action` list for a bare `"*"`. A scoped policy passes; the wildcard policy fails. This
is the mechanic of "no wildcards", on a plain dict, no AWS.

<!-- on camera: fill this live. Walk each statement, normalize Action to a list, and flag any "*"; run it on the scoped policy (clean) and the wildcard policy (flagged). -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
# A scoped execution-style policy: read only the named secret, decrypt only via Secrets Manager.
scoped_policy = {
    "Version": "2012-10-17",
    "Statement": [
        {"Effect": "Allow", "Action": ["secretsmanager:GetSecretValue"], "Resource": [SECRET_ARN]},
        {"Effect": "Allow", "Action": ["kms:Decrypt"], "Resource": "*",
         "Condition": {"StringEquals": {"kms:ViaService": "secretsmanager.us-east-1.amazonaws.com"}}},
    ],
}

def wildcard_actions(policy):
    bad = []
    for s in policy["Statement"]:
        actions = s["Action"] if isinstance(s["Action"], list) else [s["Action"]]
        if "*" in actions:
            bad.append(s)
    return bad

print("wildcard_policy flagged statements:", len(wildcard_actions(wildcard_policy)))
print("scoped_policy   flagged statements:", len(wildcard_actions(scoped_policy)))
assert wildcard_actions(scoped_policy) == [], "scoped policy must have no wildcard ACTION"
print("Scoped policy passes: GetSecretValue on the named ARN, Decrypt only via Secrets Manager.")
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (terraform/iam.tf)

```markdown
Now the real roles in MedAssist. We add `terraform/iam.tf` with two roles sharing the
`ecs-tasks.amazonaws.com` assume-role trust. The EXECUTION role attaches the AWS-managed
`AmazonECSTaskExecutionRolePolicy` (ECR pull + CloudWatch logs) and adds a scoped inline policy:
`secretsmanager:GetSecretValue` on ONLY the two named secret ARNs and `kms:Decrypt` scoped by a
`kms:ViaService` condition. The TASK role gets only the specific Bedrock invoke / Knowledge Base retrieve
actions. The task definition in `ecs_service.tf` already points `execution_role_arn`/`task_role_arn` at
these, so this file makes the whole stack resolve.

<!-- on camera: this is the after/app terraform/iam.tf. Point out two roles, the managed policy for ECR+logs, the scoped secrets/KMS inline policy, the specific Bedrock actions, and that there is no Action "*" anywhere. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference, this is the after/app terraform/iam.tf core):

```python
# terraform/iam.tf - two distinct least-privilege roles for the ECS task.
iam_tf = '''
data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions    = ["sts:AssumeRole"]
    principals { type = "Service", identifiers = ["ecs-tasks.amazonaws.com"] }
  }
}

# EXECUTION role - the ECS agent uses it to START the task.
resource "aws_iam_role" "execution" {
  name               = "${var.project_name}-execution-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}
resource "aws_iam_role_policy_attachment" "execution_managed" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"  # ECR pull + logs
}
data "aws_iam_policy_document" "execution_secrets" {
  statement {
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [aws_secretsmanager_secret.openai.arn, aws_secretsmanager_secret.serper.arn]
  }
  statement {
    actions   = ["kms:Decrypt"]
    resources = ["*"]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["secretsmanager.${var.aws_region}.amazonaws.com"]
    }
  }
}
resource "aws_iam_role_policy" "execution_secrets" {
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.execution_secrets.json
}

# TASK role - the APP uses it at runtime; scoped to specific Bedrock actions, never "*".
resource "aws_iam_role" "task" {
  name               = "${var.project_name}-task-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}
data "aws_iam_policy_document" "task_runtime" {
  statement {
    actions   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    resources = ["arn:aws:bedrock:${var.aws_region}::foundation-model/*"]
  }
  statement {
    actions   = ["bedrock:Retrieve"]
    resources = ["arn:aws:bedrock:${var.aws_region}:*:knowledge-base/*"]
  }
}
resource "aws_iam_role_policy" "task_runtime" {
  role   = aws_iam_role.task.id
  policy = data.aws_iam_policy_document.task_runtime.json
}
'''
print(iam_tf)
print("Two roles, both scoped, no Action \\"*\\". ecs_service.tf execution_role_arn/task_role_arn resolve.")
```

## Cell 19 - Markdown: See the whole stack resolve (lead-in)

```markdown
With `secrets.tf` and `iam.tf` added, every reference the task definition made in video 6 now points at a
real resource: the two secret ARNs and the two role ARNs. We can simulate the smoke check the build runs:
no policy in the stack uses a wildcard action, and the execution role reads only the named secrets.
```

## Cell 20 - Code: Run the no-wildcard scan over both app policies (RUNNABLE, not # None)

```python
# Mirror the smoke test: scan the execution and task policy documents for any wildcard ACTION.
app_policies = {
    "execution_secrets": scoped_policy,
    "task_runtime": {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow",
             "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
             "Resource": ["arn:aws:bedrock:us-east-1::foundation-model/*"]},
            {"Effect": "Allow", "Action": ["bedrock:Retrieve"],
             "Resource": ["arn:aws:bedrock:us-east-1:*:knowledge-base/*"]},
        ],
    },
}
for name, pol in app_policies.items():
    flagged = wildcard_actions(pol)
    print(f"{name:20} wildcard actions: {len(flagged)}")
    assert flagged == [], f"{name} must not use Action '*'"
print("\nNo wildcard actions in either role. Execution reads only named secrets; task is Bedrock-scoped.")
```

## Cell 21 - Markdown: Wrap-up and bridge to Video 8

```markdown
## Wrap-up

MedAssist's stack is now secure and complete. We added `terraform/secrets.tf` (the OpenAI and serper keys
in AWS Secrets Manager, value supplied at apply time as a `sensitive` variable) and `terraform/iam.tf`
(two distinct least-privilege roles). The task definition from video 6 references the secrets by ARN
through `valueFrom`, so plaintext never enters the image or the task definition; and it runs under an
EXECUTION role scoped to ECR pull, the two named secrets, KMS-via-service decrypt, and logs, plus a TASK
role scoped to only the specific Bedrock actions - no `Action: "*"` anywhere.

A few things worth keeping in mind:
- A secret in an image layer is a leaked secret. Image layers are cached and shippable and `docker
  inspect` prints the environment, so once a key is baked in you must assume it is exposed and rotate it.
  Secrets Manager keeps the value out of the image and lets you rotate it without rebuilding.
- The blast radius is the real cost of a wildcard. `Action: "*"` is convenient until the role is assumed
  by something it should not be; then it can reach everything. Score permissions by blast radius times
  exposure and grant only the one job each role has.
- Two roles, not one. The execution role (start the task) and the task role (run the app) are different
  jobs; keeping them separate means a problem with one does not hand over the other's powers.
- `kms:Decrypt` on `Resource: "*"` is acceptable ONLY when scoped by a `kms:ViaService` condition that
  limits it to Secrets Manager in this region; never grant bare `kms:*`.

Next video: we run the whole thing. `terraform plan` to review, save the plan to
`terraform_plans/{datetime}.tfplan`, `terraform apply` the saved plan (house rule: apply a saved plan,
never a bare apply), and open the ALB URL to see the production MedAssist respond, now starting up with
its keys injected from Secrets Manager and its two scoped roles.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (move keys into Secrets Manager via valueFrom; split into two least-privilege roles with no wildcards)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`terraform/secrets.tf` with `aws_secretsmanager_secret.openai`/`.serper` + versions; `terraform/iam.tf` with `aws_iam_role.execution`/`task`, the managed policy, scoped inline policies; references `ecs_service.tf`, `variables.tf`)
- [ ] Setup cells runnable: imports + key/policy fixtures (cells 2, 3, 4); notebook needs no AWS, no boto3, no terraform binary
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`secrets-injection.mmd`, `two-roles.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain and proof demos (cells 6, 13, 20) are runnable, not `# None`
- [ ] Beat 3 is an isolated demo (plain-dict task def / policy scan, no MedAssist stack); Beat 4 advances MedAssist (the actual terraform/secrets.tf and terraform/iam.tf)
- [ ] Beat 4 references the prior app artifact by exact name (`terraform/ecs_service.tf` `secrets` `valueFrom`, `execution_role_arn`/`task_role_arn`; `terraform/variables.tf` `openai_api_key`/`serper_api_key`)
- [ ] app_artifact_in / app_artifact_out stated (in = ecs_service.tf task def + variables.tf sensitive vars + inherited brain; out = secrets.tf + iam.tf)
- [ ] Slides outline present (two groups: key cannot live in the image; least privilege two roles)
- [ ] No new library; uses stdlib json; notebook mocks task def + policy docs so it needs no live AWS
- [ ] HCL validated against current AWS ECS Secrets Manager + IAM least-privilege patterns (2026); execution role uses AmazonECSTaskExecutionRolePolicy + scoped inline; kms:Decrypt scoped by kms:ViaService
- [ ] Recording timing reasonable for one video (~35 min, within 20-40)
- [ ] Bridges to next video in wrap-up (apply-and-go-live)
- [ ] before/app == video 6 after/app, byte-for-byte (task def + service + ALB + outputs + skeleton + deploy + inherited brain present)
- [ ] after/app is a FULL runnable copy with terraform/secrets.tf + terraform/iam.tf added and the inherited brain unchanged

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/specifying-sensitive-data-secrets.html - sensitive data in ECS is supplied by referencing a Secrets Manager secret in the container definition `secrets` block with `valueFrom` = the secret ARN; the value is injected at task start, never stored in the task definition or image. Basis for Concept A and `terraform/secrets.tf` (valueFrom by ARN).
2. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/security-iam-roles.html - ECS uses two distinct roles: the task EXECUTION role (the ECS agent pulls images and writes logs on your behalf, and reads secrets to inject them) and the task ROLE (the container's own AWS API calls). Best practice is to keep them separate. Basis for Concept B and the two-role split in `terraform/iam.tf`.
3. https://www.doppler.com - environment variables and image layers store secrets in plaintext and are easier to leak than people assume (docker inspect, cached layers); 2026 guidance still flags hardcoded secrets as a top incident source. Basis for the felt-pain framing (a key in the image is a leaked key).
4. https://www.sufle.io - on AWS ECS with Terraform, the task EXECUTION role needs `secretsmanager:GetSecretValue` and, for a CMK-encrypted secret, `kms:Decrypt`; create the secret with `aws_secretsmanager_secret` + `aws_secretsmanager_secret_version`. Basis for the execution role inline policy and the secrets.tf resources.
5. https://docs.aws.amazon.com/kms/latest/developerguide/conditions-kms.html - scope KMS permissions with condition keys (e.g. `kms:ViaService`) and resource ARNs rather than granting `kms:*`; broad `kms:Decrypt` without restriction is a security finding. Basis for `kms:Decrypt` scoped by `kms:ViaService = secretsmanager.<region>.amazonaws.com`.
6. https://docs.aws.amazon.com/aws-managed-policy/latest/reference/AmazonECSTaskExecutionRolePolicy.html - the AWS-managed `AmazonECSTaskExecutionRolePolicy` grants ECR image pull + CloudWatch Logs write, the standard task-startup permissions. Basis for attaching the managed policy to the execution role and adding only the secrets/KMS inline policy on top.
7. https://aquasecurity.github.io/tfsec - the no-policy-wildcards rule: least-privilege IAM should not use `Action: "*"`/`Resource: "*"`; a wildcard widens the blast radius. Basis for the task role being scoped to specific Bedrock actions and the no-wildcard smoke scan.
