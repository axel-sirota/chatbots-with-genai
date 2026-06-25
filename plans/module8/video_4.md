# Module 8 Video 4: Terraform Basics for This Stack - Build Plan

sub_folders: [app, notebooks, slides]
slug: terraform-basics

## Context

Module 8 is the DEPLOY module: it does not change MedAssist's brain, it ships the EXISTING app. Video 2
packaged the inherited Gradio app as a Docker image (`Dockerfile`, `.dockerignore`,
`medassist/health.py`). Video 3 pushed that versioned image to Amazon ECR with
`deploy/build_and_push.sh`. So at the start of THIS video the learner has an image sitting in a
registry, ready for something to pull and run it - but nothing in AWS exists yet to pull it: no
network, no cluster, no service, no load balancer. The felt pain video 3 left on the table is that the
"something that runs the container" is a whole pile of AWS resources, and clicking them together by
hand in the console is unrepeatable, undocumented, and impossible to review or roll back. A regulated
medical product cannot ship as "I clicked these forty things once and I think I remember the order."

This video does NOT define any cloud resource yet. It lays the Terraform PROJECT that every later
resource file (v5 VPC + cluster, v6 service + ALB, v7 secrets + IAM, v9 monitoring) will live inside,
and it teaches the discipline that makes infrastructure-as-code safe. Concretely it adds three files
to a new `terraform/` directory: `provider.tf` (the AWS provider, pinned, region from a variable, with
default tags), `backend.tf` (REMOTE state on S3 with native state locking), and `variables.tf` (every
value that differs between environments, with secret values typed `sensitive` and never defaulted).
It also creates the gitignored `terraform_plans/` directory and writes the plan/apply discipline into
the workflow: `terraform init` -> `terraform plan -out terraform_plans/{datetime}.tfplan` -> `terraform
apply terraform_plans/{datetime}.tfplan` (plan to a saved file, apply that exact file).

The key insight the learner leaves with: Terraform is DECLARATIVE. You describe the desired end state;
Terraform reads its STATE file (its record of what it already created), diffs that against your config
and the real cloud, and figures out the steps. The state is the heart of the tool, so it has to live
somewhere durable and shared (S3) and be locked so two people cannot apply at once (the native
`use_lockfile`, which replaces the old DynamoDB lock table). And because a saved plan can contain
resolved secret values, plans are gitignored and you apply the EXACT plan you reviewed, so what you
saw in review is what runs. The provider, the backend, and the variables are the skeleton; no resource
is created until v5, but the discipline is set now.

**Coordination with Video 3**: Video 3 hands forward `deploy/build_and_push.sh`, which builds, tags
(with a VERSIONED tag, e.g. a git sha, not only `latest`), and pushes the image to
`<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>`. So `before/app` of this video equals Video 3
`after/app` byte-for-byte: the `medassist/` package is the inherited brain (UNCHANGED), plus the
`Dockerfile`, `.dockerignore`, `medassist/health.py` (v2), and `deploy/build_and_push.sh` (v3).
`app_artifact_in` of this video equals `app_artifact_out` of Video 3: the deploy artifacts
`Dockerfile`, `deploy/build_and_push.sh` (which produces the versioned ECR image URI), the inherited
`medassist/app.py` `respond()` + Gradio launch, and `medassist/health.py`. This video's
`variables.tf` declares `image_uri` precisely so the URI that `build_and_push.sh` produces becomes the
input the later ECS task definition runs.

**Coordination with Video 5**: This video hands forward the Terraform project skeleton -
`terraform/provider.tf`, `terraform/backend.tf`, `terraform/variables.tf`, and the gitignored
`terraform/terraform_plans/` - that every later resource file plugs into. Video 5 (network-and-cluster)
adds `terraform/vpc.tf` (VPC, public/private subnets, security groups) and `terraform/ecs_cluster.tf`
(the Fargate cluster) into THIS project, consuming `var.aws_region`, `var.vpc_cidr`, `var.az_count`,
and `var.project_name` from the `variables.tf` written here. The provider and backend written now are
not re-declared; v5 just adds resource files beside them and runs the same plan/apply discipline.

**Key decisions:**
- **Environment**: this is an INFRA video, not a Colab notebook video. The "concept notebook" is a
  Terraform-explainer notebook run on the LEARNER'S LAPTOP (or any shell with the Terraform CLI), NOT
  Google Colab and NOT OpenAI. There is no `getpass` OpenAI key and no LiteLLM call here: Terraform is
  a separate CLI tool. The notebook teaches Terraform by writing tiny HCL files and running
  `terraform init/fmt/validate/plan` against them with NO cloud calls (init `-backend=false`, plan on a
  null/local config), exactly as the v4 smoke test does. (Bedrock/AWS itself appears only when the real
  `apply` runs on camera in v8, which needs AWS credentials.)
- **LLM**: none in this video. Module 8 deploys the EXISTING agent (which already uses OpenAI
  gpt-4o-mini via LiteLLM); this video adds no model call. The image that v3 built already contains the
  LiteLLM-based brain; Terraform only stands up where it will run.
- **Library / tool choices** (web-verified June 2026): Terraform CLI 1.11+ (the version that introduced
  native S3 state locking via `use_lockfile`; latest stable line is 1.x, e.g. 1.16). The AWS provider
  `hashicorp/aws` pinned `~> 6.0` (current major is 6.x; provider 6.52.0 released 2026-06-24). HCL only;
  no Python package is added (the smoke layer uses pytest + subprocess against the `terraform` binary,
  skipping loudly if it is not on PATH). `requirements.txt` is unchanged.
- **Dataset / source choices**: none. The medical corpus stays referenced from repo-root `assets/`; the
  `.dockerignore` from v2 already excludes `assets/` from the image. Terraform never touches the corpus.
- **App artifact**: carried IN = `Dockerfile`, `deploy/build_and_push.sh` (versioned ECR image URI),
  `medassist/app.py` `respond()` + Gradio launch, `medassist/health.py`. Produced OUT = the new
  `terraform/` project skeleton: `terraform/provider.tf`, `terraform/backend.tf`,
  `terraform/variables.tf`, and the gitignored `terraform/terraform_plans/` directory.
- **Diagram index**:
  - Diagram slug: `iac-vs-clickops.mmd`
  - Diagram path: `plans/module8/video_4/diagrams/iac-vs-clickops.mmd`
  - Description: the felt pain, side by side. LEFT column "ClickOps (by hand)": a stick-figure operator
    at the AWS console clicking a chain of boxes in sequence (VPC -> subnets -> security groups -> ECS
    cluster -> task def -> service -> ALB -> target group -> listener -> Secrets -> IAM roles), each box
    a different shape, with red annotations alongside: "what order? did I tag it? can a teammate
    reproduce this? how do I roll back? no review, no diff." A trash/question-mark cloud over the whole
    column labeled "unrepeatable, undocumented." RIGHT column "Infrastructure as Code (Terraform)": one
    `terraform/` folder icon containing the same resources as TEXT files, an arrow `terraform apply` to
    an identical cloud stack, with green annotations: "one source of truth, reviewable diff,
    reproducible in any account/region, version-controlled, roll forward / roll back." Caption at the
    bottom: "Module 8 defines the WHOLE stack as code instead of clicking it - this video lays the
    project the later files live in."
  - Diagram slug: `terraform-state-loop.mmd`
  - Diagram path: `plans/module8/video_4/diagrams/terraform-state-loop.mmd`
  - Description: how Terraform actually works (the declarative state loop), the primary teaching device.
    CENTER: three artifacts as labeled boxes - "1. CONFIG (.tf files = desired state)", "2. STATE (S3,
    Terraform's record of what it created)", "3. REAL CLOUD (the actual AWS resources)". The
    `terraform plan` arrow reads CONFIG, reads STATE, refreshes against REAL CLOUD, and emits a DIFF box
    in the middle ("+ create, ~ change, - destroy"); the `terraform apply` arrow takes a SAVED plan file
    and makes REAL CLOUD match CONFIG, then updates STATE. Around the STATE box draw the backend detail:
    STATE lives in an S3 bucket (encrypt = true) with a small `.tflock` lock object beside it
    (`use_lockfile = true`), and a note "native S3 locking replaces the deprecated DynamoDB lock table
    (Terraform 1.11+)." A side strip shows the saved-plan discipline: `plan -out
    terraform_plans/{datetime}.tfplan` (gitignored, can hold resolved secrets) -> review the diff ->
    `apply` that EXACT file. Bottom caption: "you describe WHAT you want; Terraform diffs desired vs
    state vs real and does the HOW - which is why state must be durable, shared, and locked."

## App Delta

What `before/app/` already contains (== Video 3 `after/app/`, byte-for-byte):
- `medassist/` -> the INHERITED, UNCHANGED agent app (the prior-module brain): `agents/medassist.py`
  `build_medassist()`, `agents/researcher.py` `build_researcher()`/`research()`, `agent/graph.py`
  `build_agent()`, `observability/trace.py` `trace`, `app.py` `respond()` + the Gradio launch, `config`,
  and `health.py` (the v2 health endpoint the later ALB target group probes).
- `Dockerfile`, `.dockerignore` (v2): the image build that packages the Gradio app on a slim Python
  base, `EXPOSE 7860`, `ENV GRADIO_SERVER_NAME=0.0.0.0`, `CMD ["python", "app.py"]`.
- `deploy/build_and_push.sh` (v3): create the ECR repo, login, build, tag a VERSIONED image, push to
  `<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>`.
- `requirements.txt` (pinned, copied into the image), `pyproject.toml`, `README.md`.
- NO `terraform/` directory yet. No infrastructure is defined.

What `after/app/` must add this video (a NEW `terraform/` directory, three HCL files + a gitignored
plans dir - NO cloud resource yet):
- `terraform/provider.tf`:
  - a `terraform {}` block with `required_version = ">= 1.11"` (the version that supports native S3
    locking) and `required_providers { aws = { source = "hashicorp/aws", version = "~> 6.0" } }` (pin
    the major so `terraform plan` stays reproducible).
  - a `provider "aws" {}` block with `region = var.aws_region` and a `default_tags` block tagging every
    resource (`Project = "medassist"`, `Module = "module8"`, `ManagedBy = "terraform"`) so the whole
    stack is identifiable and cost-attributable later (the v9 Grafana cost panels).
- `terraform/backend.tf`:
  - a `terraform { backend "s3" {} }` block with `encrypt = true` and `use_lockfile = true` (S3-NATIVE
    state locking - the `.tflock` object beside the state file; this REPLACES the deprecated
    `dynamodb_table` lock and needs one fewer resource and fewer IAM permissions).
  - the bucket / key / region are intentionally NOT hardcoded: they are supplied at `terraform init`
    time via `-backend-config=...` (the chicken-and-egg: state cannot store the bucket that stores
    state, so that bucket is created once, out of band, before init). The file documents the exact init
    command in a comment.
- `terraform/variables.tf`:
  - `aws_region` (string, default `"us-east-1"`), `project_name` (string, default `"medassist"`),
    `image_uri` (string, NO default - the versioned ECR URI from v3's `build_and_push.sh`, consumed by
    the later ECS task), `container_port` (number, default `7860`, matches the Dockerfile EXPOSE),
    `task_cpu` (default `512`), `task_memory` (default `1024`), `desired_count` (default `1`),
    `vpc_cidr` (default `"10.20.0.0/16"`), `az_count` (default `2`), `log_retention_days` (default `30`).
  - `openai_api_key` and `serper_api_key` typed `sensitive = true` with an EMPTY default (`""`) and the
    note "passed at apply time or sourced from Secrets Manager (v7); never committed or defaulted" - so
    secret VALUES never live in the HCL and are redacted from plan/output.
- `terraform/terraform_plans/.gitignore` (and `terraform/.gitignore`): the saved-plan directory is
  created and GITIGNORED (`*` + `!.gitignore`), because a saved plan can contain resolved sensitive
  values, and `.tfstate` / `.terraform/` / `*.tfplan` are ignored too. The HOUSE-RULE workflow is
  documented: `terraform init` -> `terraform plan -out terraform_plans/{datetime}.tfplan` -> `terraform
  apply terraform_plans/{datetime}.tfplan` (plan to a saved file, apply the saved file; never a bare
  apply; never run `terraform destroy` from automation; never delete `.tfstate`).

Beat 4 builds on the Video 3 artifacts by exact name: `variables.tf` declares `image_uri` to carry the
ECR URI that `deploy/build_and_push.sh` produces; `container_port` defaults to `7860` to match the
`Dockerfile` EXPOSE; and the provider's `default_tags` tag the resources the later files create. No
`medassist/` code changes; the inherited brain and the Gradio UI are untouched. This video adds the
infrastructure PROJECT only; no AWS resource is created until v5.

app_artifact_in: `Dockerfile`, `deploy/build_and_push.sh` (versioned ECR image URI
`<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>`), `medassist/app.py` `respond()` + Gradio
launch, `medassist/health.py`
app_artifact_out: the new `terraform/` project skeleton - `terraform/provider.tf` (aws provider, pinned
`~> 6.0`, `region = var.aws_region`, default tags), `terraform/backend.tf` (S3 remote state, `encrypt =
true`, `use_lockfile = true`), `terraform/variables.tf` (region, image_uri, names, cpu/memory,
desired_count, vpc_cidr, az_count, sensitive api keys), and the gitignored
`terraform/terraform_plans/` directory

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(lay the Terraform project + the state/plan/apply discipline before any resource):
- Slide 1: Title hook - "Terraform Basics for This Stack." Subtitle: stop clicking, start declaring -
  lay the project the whole stack will live in.
- Slide 2: The problem felt - v3 left an image in ECR but nothing in AWS to run it. Standing up a VPC,
  cluster, service, ALB, secrets, and IAM by hand in the console is unrepeatable, unreviewable, and
  impossible to roll back. Present `iac-vs-clickops.mmd` (ClickOps vs Infrastructure as Code).
- Slide 3: The concept - Terraform is DECLARATIVE: you describe the desired end state, Terraform diffs
  CONFIG vs STATE vs the real cloud and does the steps. State is the heart of the tool. Present
  `terraform-state-loop.mmd` (the config/state/cloud loop, plan -> diff -> apply).
- Slide 4: The skeleton - three files: `provider.tf` (pinned aws provider, region + default tags),
  `backend.tf` (REMOTE state on S3 with native `use_lockfile` locking, which replaces the deprecated
  DynamoDB lock), `variables.tf` (everything that differs between environments; secret values
  `sensitive` and never defaulted). No resource yet.
- Slide 5: The discipline and the bridge - HOUSE RULE: plan to a saved `terraform_plans/{datetime}.tfplan`,
  apply that EXACT file (saved plans are gitignored, they can hold resolved secrets); never a bare
  apply; never `destroy` from automation; never delete `.tfstate`. Next video adds the first real
  resources (VPC, subnets, security groups, the ECS cluster) into this same project.

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_4/before/notebooks/terraform_basics.ipynb`
- **After notebook (solved)**:    `module_8/video_4/after/notebooks/terraform_basics.ipynb`
- **Before app (full copy)**:     `module_8/video_4/before/app/`  (== Video 3 after/app, byte-for-byte)
- **After app (full copy)**:      `module_8/video_4/after/app/`   (adds terraform/provider.tf, backend.tf, variables.tf, terraform_plans/.gitignore)
- **Before slides (HTML deck)**:  `module_8/video_4/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Setup - the Terraform CLI on the laptop (no cloud) | 3 min | Code (runnable) |
| Section 1: The problem - an image in ECR, nothing to run it; ClickOps does not scale | 5 min | Problem markdown + naive "by hand" recap (runnable check) |
| Section 2: How Terraform works - the declarative state loop (diagrams) | 7 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - a 3-line config: init, fmt, validate, plan with no cloud | 8 min | Beat 3, live-fill # None |
| Section 4: App build - the real terraform/ skeleton (provider, backend, variables, plans dir) | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes, bridge to Video 5 | 3 min | Markdown |
| **Total** | **~35 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (lay the Terraform project and the declarative state/plan/apply discipline
before any resource), taught with the full 4-beat arc. This is an INFRA notebook: it runs the
`terraform` CLI on the LEARNER'S LAPTOP, not Colab, with NO cloud calls (init `-backend=false`, plan on
a tiny local config). There is no OpenAI key and no LiteLLM here - Terraform is a separate tool. Setup
cells are fully runnable in both before and after; teaching code cells are a bare `# None` in before,
filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Terraform Basics for This Stack 🏗️

In the last two videos we packaged MedAssist as a Docker image and pushed a versioned copy to Amazon
ECR. So there is now an image sitting in a registry, ready to run - but nothing in AWS exists to run
it. To serve MedAssist we need a network, a cluster, a service, a load balancer, secrets, and tight
permissions. We could click all of that together in the AWS console, but a regulated medical product
cannot ship as "I clicked forty things once and I hope I remember the order." It is unrepeatable,
unreviewable, and impossible to roll back cleanly.

So for the rest of Module 8 we define the WHOLE stack as code with Terraform. This video does not
create a single cloud resource yet. It lays the Terraform PROJECT every later resource file will live
in, and it teaches the discipline that makes infrastructure-as-code safe.

In this video you will:
- Feel the pain: an image in ECR with nothing to run it, and why clicking the stack by hand does not
  scale.
- Learn how Terraform actually works: it is DECLARATIVE. You describe the desired end state; Terraform
  reads its STATE (its record of what it created), diffs that against your config and the real cloud,
  and figures out the steps.
- Write the three skeleton files: `provider.tf` (the pinned AWS provider + region + default tags),
  `backend.tf` (REMOTE state on S3 with native state locking), and `variables.tf` (everything that
  differs between environments, with secret values typed `sensitive` and never defaulted).
- Lock in the house-rule workflow: plan to a SAVED file, apply that exact file, keep the plans
  gitignored, never run `destroy` from automation, never delete the state.

The big idea: Terraform's state is the heart of the tool, so it must be durable, shared, and locked.
And you apply the EXACT plan you reviewed, so what you saw is what runs.
```

## Cell 1 - Markdown: Section 0 - Setup (the Terraform CLI on the laptop)

```markdown
## Section 0: Setup - the Terraform CLI

Unlike the earlier notebooks, this one is NOT about Colab or the OpenAI key. Terraform is a separate
command-line tool you run on your laptop (or any shell). The cells below just confirm the `terraform`
binary is available and make a scratch directory to experiment in - with NO cloud calls. We will write
tiny `.tf` files, run `terraform init` / `fmt` / `validate` / `plan` against them locally, and only
later (video 8, on camera, with AWS credentials) run a real `apply`. These setup cells are fully
runnable; you fill in only the teaching cells.
```

## Cell 2 - Code: Confirm the Terraform CLI (runnable setup)

```python
import subprocess, tempfile, os, textwrap

# Confirm the terraform binary is on PATH and show its version. (Install once from
# developer.hashicorp.com/terraform/install if this fails; we need >= 1.11 for native S3 locking.)
print(subprocess.run(["terraform", "version"], capture_output=True, text=True).stdout)

# A throwaway working directory for the isolated demo (no real cloud, no real state).
WORK = tempfile.mkdtemp(prefix="tf_demo_")
print("scratch dir:", WORK)
```

## Cell 3 - Code: A tiny helper to run terraform with no cloud (runnable setup)

```python
def tf(*args, cwd=WORK):
    """Run a terraform subcommand in cwd and print stdout/stderr. No cloud: we use
    init -backend=false and a local/null config so nothing is created anywhere."""
    r = subprocess.run(["terraform", *args], cwd=cwd, capture_output=True, text=True)
    print((r.stdout or "") + (r.stderr or ""))
    return r.returncode

print("helper ready: tf('init','-backend=false'), tf('fmt'), tf('validate'), tf('plan')")
```

## Cell 4 - Markdown: Beat 1 - the problem (an image, but nothing to run it)

```markdown
## Section 1: The problem - an image in ECR, nothing to run it

Video 3 pushed `medassist:<sha>` to ECR with `deploy/build_and_push.sh`. That is real progress - but a
registry only STORES an image; it does not run it. To actually serve MedAssist we still need a VPC,
public and private subnets, security groups, an ECS Fargate cluster, a task definition, a service, an
Application Load Balancer with a target group and a health check, Secrets Manager entries, and two IAM
roles. Building that chain by hand in the console is the trap: there is no record of what you did, no
diff to review before you change it, no way for a teammate to reproduce it, and no clean roll back.

<!-- on camera: stress that v3's output is an image URI sitting in ECR. The whole rest of Module 8 is
"stand up the thing that pulls and runs that URI." Doing it by clicking is unrepeatable and
unreviewable, which is exactly what infrastructure-as-code fixes. We are going to declare it, not click
it. -->
```

## Cell 5 - Code: Beat 1 - recap the v3 output that needs somewhere to run (runnable)

```python
# The artifact we carry in from video 3: a versioned image URI. There is nothing in AWS to run it yet.
account, region, tag = "123456789012", "us-east-1", "abc1234"
image_uri = f"{account}.dkr.ecr.{region}.amazonaws.com/medassist:{tag}"
print("image waiting in ECR:", image_uri)
print("to run it we need: VPC + subnets + SGs + ECS cluster + task + service + ALB + secrets + IAM")
print("by hand in the console: unrepeatable, unreviewable, no clean rollback")
# This image_uri is exactly what variables.tf will declare as var.image_uri later in this video.
```

## Cell 6 - Markdown: Beat 2 - ClickOps vs Infrastructure as Code (diagram first)

```markdown
## Section 2: How Terraform works (diagram first)

Before any HCL: the first diagram contrasts doing this by hand against doing it as code. Clicking the
console is a one-off sequence no one can reproduce or review; a `terraform/` folder of text files is one
source of truth you can diff, version-control, reproduce in any account, and roll back.

<!-- DIAGRAM: iac-vs-clickops -->

The diagram shows the same stack built two ways: a person clicking a chain of console boxes (with red
notes - what order? can a teammate reproduce it? how do I roll back?) versus a `terraform/` folder that
`terraform apply` turns into the identical cloud stack (with green notes - reviewable, reproducible,
version-controlled).
```

## Cell 7 - Markdown: Beat 2 - the declarative state loop (the core diagram)

```markdown
The second diagram is the one that matters most: how Terraform actually works. Terraform is DECLARATIVE.
You write CONFIG (the `.tf` files = the desired end state). Terraform keeps STATE (its own record of
what it has already created). `terraform plan` reads the config, reads the state, refreshes against the
REAL CLOUD, and shows you a DIFF (what it will create, change, or destroy). `terraform apply` takes a
saved plan and makes the real cloud match the config, then updates the state.

<!-- DIAGRAM: terraform-state-loop -->

The diagram also shows WHY the backend matters: the state lives in an S3 bucket (encrypted) with a small
`.tflock` lock object beside it (`use_lockfile = true`, the native lock that replaces the deprecated
DynamoDB table), so the state is durable, shared, and safe from two people applying at once. And it
shows the saved-plan discipline: plan to a gitignored `terraform_plans/{datetime}.tfplan`, review the
diff, then apply that exact file.
```

## Cell 8 - Markdown: Beat 3 - isolated demo lead-in (a 3-line config, no cloud)

```markdown
## Section 3: Isolated demo - the smallest possible Terraform project

Let's see the workflow on a TINY config with no AWS at all. We write one tiny `.tf` file in the scratch
directory that uses Terraform's built-in `null_resource` (or a `terraform_data` block) - no provider,
no cloud, no credentials - then run `terraform init -backend=false`, `terraform fmt`, `terraform
validate`, and `terraform plan`. You will SEE the plan print "1 to add" without touching any account.
This is exactly the loop the real stack uses, shrunk to nothing.

<!-- on camera: the point is the CYCLE, not the resource. init downloads what the config needs, fmt
canonicalizes the formatting, validate checks the config is internally consistent, and plan shows the
diff. We do it with -backend=false and a null resource so there is zero cloud and zero state risk. -->
```

## Cell 9 - Code: Beat 3 - write a tiny no-cloud config (bare # None)

```python
# Write the smallest possible Terraform config into WORK: one null_resource, no provider, no cloud.
# 1. tiny = textwrap.dedent('''
#        terraform {
#          required_version = ">= 1.11"
#        }
#        resource "null_resource" "hello" {}   # built-in, creates nothing real
#    ''')
# 2. with open(os.path.join(WORK, "main.tf"), "w") as f:
#        f.write(tiny)
# 3. print(open(os.path.join(WORK, "main.tf")).read())
# None
```

## Cell 10 - Markdown: Beat 3 - run the cycle (init, fmt, validate)

```markdown
Now run the first three steps of the cycle against that tiny config: `init -backend=false` (no remote
state, just prepare the working dir), `fmt` (canonical formatting - this is the v4.4 smoke check), and
`validate` (the config is well-formed and internally consistent). None of these calls AWS.

<!-- on camera: read each command out loud and what it does. init -backend=false is the key flag that
keeps this entirely local. fmt and validate are exactly what the smoke test runs in CI before any
plan. -->
```

## Cell 11 - Code: Beat 3 - init, fmt, validate (bare # None)

```python
# Run the no-cloud cycle on the tiny config using the tf() helper.
# 1. tf("init", "-backend=false")     # prepare working dir, no remote state, no cloud
# 2. tf("fmt", "-recursive")          # canonicalize formatting (v4.4 smoke uses fmt -check)
# 3. tf("validate")                   # config is well-formed and internally consistent
# None
```

## Cell 12 - Markdown: Beat 3 - plan with no cloud (see the diff)

```markdown
Finally, `terraform plan`. Against this null config it refreshes nothing real and prints a diff that
adds one in-memory resource ("1 to add, 0 to change, 0 to destroy"). That is the declarative loop in
miniature: config vs state vs cloud, summarized as a diff you review before anything happens.

<!-- on camera: point at the "+ create" line and the "1 to add" summary. Emphasize that plan NEVER
changes anything - it only shows the diff. apply is the step that acts, and we never run a bare apply on
the real stack; we save the plan and apply that exact file. -->
```

## Cell 13 - Code: Beat 3 - terraform plan (bare # None)

```python
# Show the diff with no cloud. Save it to a file to mirror the house-rule "plan to a saved file".
# 1. tf("plan", "-out", os.path.join(WORK, "demo.tfplan"))   # prints "1 to add"; writes a saved plan
# 2. # the saved plan is a binary file you would later apply EXACTLY: terraform apply demo.tfplan
#    print("saved plan exists:", os.path.exists(os.path.join(WORK, "demo.tfplan")))
# None
```

## Cell 14 - Markdown: Beat 4 - app build lead-in (the real terraform/ skeleton)

```markdown
## Section 4: Lay MedAssist's real Terraform project

Now we build the real thing in `reference_app/module8/terraform/`. We add three files - and still NO
cloud resource. `provider.tf` declares the AWS provider (pinned `~> 6.0` so plans stay reproducible),
sets the region from `var.aws_region`, and tags every resource with `default_tags` so the whole stack
is identifiable and cost-attributable (the v9 Grafana cost panels). `backend.tf` puts the state on S3
with `encrypt = true` and `use_lockfile = true` (native S3 locking - the `.tflock` object beside the
state, which replaces the deprecated DynamoDB lock); the bucket/key/region come in at `init` time via
`-backend-config` because of the chicken-and-egg (state cannot store the bucket that stores state).
`variables.tf` declares every value that differs between environments, including `image_uri` (the v3
ECR URI) and the API keys typed `sensitive` with empty defaults.

<!-- on camera: emphasize we are still defining ZERO resources - this is the project skeleton the v5-v9
files plug into. Point out var.image_uri is exactly the URI deploy/build_and_push.sh produced, and
var.container_port defaults to 7860 to match the Dockerfile EXPOSE. The sensitive keys never carry a
real default; values come at apply time or from Secrets Manager in v7. -->
```

## Cell 15 - Code: Beat 4 - provider.tf (bare # None)

```python
# reference_app/module8/terraform/provider.tf - the pinned AWS provider, region from a variable, default tags.
# provider_tf = '''
# terraform {
#   required_version = ">= 1.11"
#   required_providers {
#     aws = {
#       source  = "hashicorp/aws"
#       version = "~> 6.0"        # pin the major so terraform plan stays reproducible
#     }
#   }
# }
#
# provider "aws" {
#   region = var.aws_region
#   default_tags {
#     tags = {
#       Project   = "medassist"
#       Module    = "module8"
#       ManagedBy = "terraform"
#     }
#   }
# }
# '''
# None
```

## Cell 16 - Code: Beat 4 - backend.tf (bare # None)

```python
# reference_app/module8/terraform/backend.tf - REMOTE state on S3 with NATIVE state locking.
# backend_tf = '''
# terraform {
#   backend "s3" {
#     # bucket / key / region are supplied at init time via -backend-config (chicken-and-egg:
#     # state cannot store the bucket that stores state, so that bucket is created out of band first).
#     encrypt      = true
#     use_lockfile = true   # S3-native locking (.tflock beside the state); replaces deprecated DynamoDB lock
#   }
# }
# '''
# # init it later with, e.g.:
# #   terraform init -backend-config="bucket=<tf-state-bucket>" \
# #     -backend-config="key=medassist/module8/terraform.tfstate" -backend-config="region=us-east-1"
# None
```

## Cell 17 - Code: Beat 4 - variables.tf (bare # None)

```python
# reference_app/module8/terraform/variables.tf - every value that differs between environments.
# variables_tf = '''
# variable "aws_region"     { type = string, default = "us-east-1" }
# variable "project_name"   { type = string, default = "medassist" }
# variable "image_uri"      { type = string }   # the versioned ECR URI from deploy/build_and_push.sh (v3); no default
# variable "container_port" { type = number, default = 7860 }   # matches the Dockerfile EXPOSE
# variable "task_cpu"       { type = number, default = 512 }
# variable "task_memory"    { type = number, default = 1024 }
# variable "desired_count"  { type = number, default = 1 }
# variable "vpc_cidr"       { type = string, default = "10.20.0.0/16" }
# variable "az_count"       { type = number, default = 2 }
# variable "log_retention_days" { type = number, default = 30 }
# # secret VALUES are sensitive and never defaulted (passed at apply time or from Secrets Manager, v7):
# variable "openai_api_key" { type = string, default = "", sensitive = true }
# variable "serper_api_key" { type = string, default = "", sensitive = true }
# '''
# None
```

## Cell 18 - Markdown: Beat 4 - the gitignored plans dir and the house-rule workflow

```markdown
The last piece is the discipline. Create `terraform/terraform_plans/` and gitignore it (a saved plan can
contain RESOLVED secret values, so it must never be committed), and gitignore `.tfstate`, `.terraform/`,
and `*.tfplan` too. Then the workflow is always: `terraform init` -> `terraform plan -out
terraform_plans/{datetime}.tfplan` -> review the diff -> `terraform apply
terraform_plans/{datetime}.tfplan`. You apply the EXACT plan you reviewed, so what you saw is what runs.

<!-- on camera: state the house rules out loud - plan to a saved file, apply the saved file, never a
bare apply; never run terraform destroy from automation (the teardown video DOCUMENTS the command, Axel
runs any real destroy by hand); never delete .tfstate. These are not style preferences; a bare apply
can act on drift you never reviewed, and a committed plan can leak secrets. -->
```

## Cell 19 - Code: Beat 4 - create the gitignored plans dir + confirm the skeleton (bare # None)

```python
# Create the gitignored saved-plan dir and confirm the three skeleton files + the discipline.
# 1. tf_dir = "reference_app/module8/terraform"
#    os.makedirs(os.path.join(tf_dir, "terraform_plans"), exist_ok=True)
# 2. with open(os.path.join(tf_dir, "terraform_plans", ".gitignore"), "w") as f:
#        f.write("*\n!.gitignore\n")   # saved plans can hold resolved secrets: never commit them
# 3. with open(os.path.join(tf_dir, ".gitignore"), "w") as f:
#        f.write(".terraform/\n.terraform.lock.hcl\n*.tfstate\n*.tfstate.*\n*.tfplan\n")
# 4. for name in ("provider.tf", "backend.tf", "variables.tf"):
#        print(name, "->", os.path.exists(os.path.join(tf_dir, name)))
# None
```

## Cell 20 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the project is laid, no resource yet

You laid the Terraform project the rest of Module 8 lives in - WITHOUT creating a single cloud resource.
Terraform is declarative: you describe the desired end state and it diffs config vs state vs the real
cloud and does the steps. Because state is the heart of the tool, it goes on S3 (durable, shared,
encrypted) with native `use_lockfile` locking so two applies cannot collide. `provider.tf` pins the
provider so plans are reproducible and tags every resource; `variables.tf` keeps everything
environment-specific out of the resource files and keeps secret values out of the HCL entirely. And the
house-rule workflow - plan to a saved file, apply that exact file - means what you reviewed is what
runs.

Production take-homes:
- PIN the provider major version (`~> 6.0`) and set `required_version`. An unpinned provider can pull a
  new major with breaking resource schemas and turn a clean plan into a surprise. Run `terraform fmt`
  and `terraform validate` before every commit (this is exactly the CI smoke check).
- Put state on a REMOTE backend (S3) from day one, with `encrypt = true` and native `use_lockfile`
  locking. DynamoDB-based locking still works but is deprecated and will be removed; `use_lockfile`
  writes a `.tflock` object beside the state and needs one fewer resource and fewer IAM permissions.
  Enable S3 bucket versioning so state history is recoverable - and never delete a `.tfstate` by hand.
- The state backend is a chicken-and-egg: the bucket that stores state cannot be in that state. Create
  it once, out of band, then pass the bucket/key/region at `terraform init` via `-backend-config`, so
  the same HCL can target dev or prod state without edits.
- Treat secret VALUES as never-in-HCL: type them `sensitive`, give them no real default, and supply
  them at apply time or (better) reference Secrets Manager (video 7). Terraform redacts sensitive values
  from plan and output, but a value defaulted in `variables.tf` is still in your repo.
- Always plan to a SAVED file and apply that exact file. A bare `terraform apply` re-plans at apply time
  and can act on drift you never reviewed. Saved plans can contain resolved sensitive values, so they
  are gitignored, never committed. And never run `terraform destroy` from automation - destroy is a
  human, reviewed-plan action.

Next video: with the project and the discipline in place, we add the first real resources - the VPC,
public and private subnets, security groups, and the ECS Fargate cluster - into this same `terraform/`
project, consuming the variables we declared here.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (lay the Terraform project + the state/plan/apply discipline before any resource)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 3 after/app recorded (byte-for-byte); app_artifact_in == Video 3 app_artifact_out
- [ ] Setup: confirm the terraform CLI (>= 1.11) + a no-cloud helper, fully runnable (NOT Colab/OpenAI - infra video)
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Two diagram placeholders present (iac-vs-clickops, terraform-state-loop), both indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (a tiny null_resource config, init -backend=false / fmt / validate / plan, no cloud), no MedAssist app
- [ ] Beat 4 advances MedAssist: adds terraform/provider.tf, backend.tf, variables.tf, and the gitignored terraform_plans/
- [ ] Beat 4 references the prior app artifact by exact name (image_uri = the v3 deploy/build_and_push.sh ECR URI; container_port 7860 = Dockerfile EXPOSE)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] No new Python library (HCL only); tool is Terraform CLI 1.11+ and aws provider ~> 6.0, web-verified
- [ ] Native S3 locking taught (use_lockfile replaces the deprecated DynamoDB lock; Terraform 1.11+)
- [ ] House rules encoded: plan to a saved file, apply that exact file, gitignore plans/state, never destroy from automation, never delete .tfstate
- [ ] Recording timing reasonable for one video (~35 min)
- [ ] Bridges to Video 5 (VPC + subnets + security groups + ECS cluster) in the wrap-up
- [ ] No branding (no Datatrainers / Pluralsight)
- [ ] AI-tells clean (no em/en dash, no Unicode multiplication, no bare --- in prose)

# RESEARCH VALIDATED (June 2026)

1. https://developer.hashicorp.com/terraform/language/backend/s3 - the S3 backend supports state
   locking via `use_lockfile = true` (Terraform writes a `.tflock` object beside the state file);
   DynamoDB-based locking is DEPRECATED and will be removed in a future minor version. Confirms
   backend.tf's `use_lockfile = true` + `encrypt = true` and the "native locking replaces DynamoDB"
   teaching delta, and the `.tflock`/recommended bucket-versioning detail for the state-loop diagram.
2. https://www.hashicorp.com/blog/terraform-aws-provider-6-0-now-generally-available and
   https://github.com/hashicorp/terraform-provider-aws/releases - the AWS provider major is 6.x
   (6.52.0 released 2026-06-24); pin `~> 6.0`. Justifies provider.tf's `version = "~> 6.0"` and the
   "pin the major for reproducible plans" take-home.
3. https://github.com/hashicorp/terraform/releases and
   https://www.anantacloud.com (Native S3 Locking in Terraform 1.11+) - native S3 state locking was
   introduced in the Terraform 1.10/1.11 line; the dynamodb_table argument is deprecated from 1.11.x.
   Pins `required_version = ">= 1.11"` in provider.tf and the CLI version the setup cell checks.
4. https://developer.hashicorp.com/terraform/language/style - run `terraform fmt` and `terraform
   validate` before committing; validate checks the config is internally consistent. Justifies the
   isolated-demo cycle (fmt + validate) and the v4.4 smoke alignment.
5. https://developer.hashicorp.com/terraform/cli/commands/plan and the Terraform .gitignore guidance
   (github.com/github/gitignore Terraform.gitignore) - `terraform plan -out=<file>` saves an execution
   plan you can apply EXACTLY; saved plan files contain a state snapshot with sensitive data and must
   not be committed (gitignore `*tfplan*`). Justifies the saved-plan discipline, terraform_plans/.gitignore,
   and the "apply the exact reviewed plan" house rule.
6. https://discuss.hashicorp.com (chicken-and-egg: the remote state S3 bucket cannot store its own
   state) - the state bucket is created once, out of band, before init; bucket/key/region are passed at
   init via -backend-config. Justifies backend.tf leaving bucket/key/region as init-time config and the
   chicken-and-egg take-home.
7. https://www.hashicorp.com/blog/terraform-sensitive-variables and towardsaws.com (storing sensitive
   values in Terraform) - marking a variable `sensitive = true` redacts it from plan/output; secret
   values should not be defaulted in the repo. Justifies variables.tf's `sensitive = true` empty-default
   openai_api_key / serper_api_key and the "secret values never in HCL" take-home.
8. https://terramate.io / cloudhandbook.substack.com (Infrastructure as Code: declarative desired
   state) - IaC describes the desired END STATE and the tool diffs it against current state to make the
   necessary changes, vs an imperative click-by-click sequence. Justifies the declarative framing, the
   iac-vs-clickops diagram, and the state-loop diagram.
