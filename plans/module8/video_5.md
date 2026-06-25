# Module 8 Video 5: Define the Network and the ECS Cluster - Build Plan

> Title (recording): "Define the Network and the ECS Cluster"
> Slug: network-and-cluster
> sub_folders: [app, notebooks, slides]   (an app-delta video with a concept notebook and a slide deck)

## Context

By the end of Video 4, MedAssist has a Terraform PROJECT skeleton but no infrastructure yet. As code,
the inherited `before/app` (== Video 4 `after/app`) exposes the deploy artifacts built in videos 2-4
alongside the UNCHANGED agent package: `Dockerfile` + `.dockerignore` + `medassist/health.py` (v2, the
container and its health endpoint), `deploy/build_and_push.sh` (v3, the ECR build/tag/push script), and
the Terraform skeleton `terraform/provider.tf` (the `aws` provider pinned `~> 6.0`, region from
`var.aws_region`), `terraform/backend.tf` (remote S3 state with `use_lockfile = true` native locking),
and `terraform/variables.tf` (the stack inputs: `var.project_name`, `var.aws_region`, `var.image_uri`,
`var.container_port` default 7860, `var.task_cpu`, `var.task_memory`, `var.desired_count`,
`var.vpc_cidr` default 10.20.0.0/16, `var.az_count` default 2, `var.openai_api_key`, `var.serper_api_key`,
`var.log_retention_days`). The agent brain (`agents/medassist.py` `build_medassist()`,
`agents/researcher.py` `build_researcher()` / `research()`, `agent/graph.py` `build_agent()`,
`observability/trace.py` `trace`, `app.py` `respond()` + the Gradio launch, `config`) is INHERITED and
UNCHANGED - Module 8 only packages and serves it.

Module 8 ships MedAssist the way a regulated product ships. Video 4 set up the Terraform project but
defined no resources. Video 5 is the first resource video: it writes the NETWORK and the COMPUTE HOME
the running service will need. In Terraform we define the VPC (public subnets for the load balancer,
private subnets for the tasks, across at least two Availability Zones), the security groups that draw
the boundary (the internet may reach the ALB; only the ALB may reach the tasks), and the ECS cluster
that will run the service on Fargate. Each resource is explained as it is added so the network is
UNDERSTOOD, not copied.

The key insight the learner leaves with: a production network is a deliberate boundary, not a flat box.
The ALB is public because it must be reachable; the tasks are private because they must NOT be; the
NAT gateway lets the private tasks call out (the LLM API, the ECR pull) without being callable in; the
security groups make the boundary enforceable. The ECS CLUSTER is just the logical home Fargate runs
the service in, with Container Insights turned on so metrics flow to CloudWatch for the Grafana
dashboards in Video 9. After this video the stack has a place to run and a network to run in, but
nothing is running yet (the task, service, and ALB are Video 6).

The learner should FEEL the problem first. The container runs locally (v2) and lives in ECR (v3), and
Terraform is initialized (v4), so the instinct is "just run the container in the cloud." But there is
nowhere to run it: no network, no subnets, no place that says "tasks live here, the load balancer lives
there, and this is who may talk to whom." Skip the network and the later service either cannot start,
cannot pull its image, or is wide open to the internet. Video 5 makes that gap concrete by building the
boundary the service will plug into.

**Coordination with Video 4 (terraform-basics)**: Video 4 added the Terraform project skeleton
(`provider.tf`, `backend.tf`, `variables.tf`) and the plan/apply discipline; it defined no resources.
Module 8's app dir began as a byte-for-byte copy of the finished prior-module app, and videos 2-4 added
the Docker + ECR + Terraform-skeleton deploy files. So `before/app` of THIS video equals Video 4's
`after/app`. The continuity gate is satisfied: `app_artifact_in` of Video 5 equals `app_artifact_out`
of Video 4 (the Terraform skeleton + the variables it declares). Matches DoD Video 4 rows V4.1-V4.4.

**Coordination with Video 6 (service-task-alb)**: This video hands forward the network and cluster the
service plugs into. Video 6 adds `terraform/ecs_service.tf` (the task definition + the ECS Fargate
service), `terraform/alb.tf` (the ALB, target group, listener, health check), and
`terraform/outputs.tf` (`alb_dns_name`). Those resources REFERENCE this video's outputs by exact name:
the service runs in `aws_subnet.private`, the ALB sits in `aws_subnet.public`, the task SG is
`aws_security_group.task`, the ALB SG is `aws_security_group.alb`, and the service runs on
`aws_ecs_cluster.main`. So `app_artifact_out` of Video 5 (the VPC, subnets, SGs, NAT, cluster) is part
of `app_artifact_in` of Video 6.

**Key decisions:**
- **Environment**: local laptop + Google Colab. The concept notebook teaches Terraform HCL: the setup
  cells install the Terraform CLI in Colab and lay down the inherited skeleton (`provider.tf`,
  `variables.tf`) so `terraform init` + `terraform validate` actually run; every teaching cell writes a
  HCL resource block (the bare `# None` is the empty HCL block the instructor fills live). NO AWS
  credentials and NO `apply` in the notebook - validation is offline (DoD V5.3); the real
  `terraform plan` against the cloud is the on-camera step (DoD V5.4, MANUAL).
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (inherited, UNCHANGED). The model is not called this video;
  Module 8 is infra. It is named only as "what the private tasks call out to through the NAT gateway."
- **Library / tool choices**: NO new Python library. The tool this video adds is Terraform HCL with the
  `hashicorp/aws` provider, pinned `~> 6.0` (web-validated current major v6.49.0, published June 2026),
  inherited from Video 4's `provider.tf`. Notebook installs the Terraform CLI (web-validated current
  stable 1.13.x, June 2026) so init/validate run in Colab.
- **Dataset / source choices**: none loaded this video. The MedQA corpus (HF mirror `MedRAG/textbooks`,
  referenced from repo-root `assets/`) is named only as what the served app uses; `.dockerignore`
  already excludes `assets/` so no corpus enters the image.
- **App artifact**: carried IN = the Video 4 Terraform skeleton + variables [`provider.tf` (`aws ~> 6.0`,
  `var.aws_region`), `variables.tf` (`var.project_name`, `var.vpc_cidr`, `var.az_count`,
  `var.container_port`), `backend.tf` (`use_lockfile`)] plus the inherited unchanged agent package;
  produced OUT = NEW `terraform/vpc.tf` (VPC, public + private subnets across `var.az_count` AZs, IGW,
  NAT gateway, route tables, the `aws_security_group.alb` and `aws_security_group.task` boundary) and
  NEW `terraform/ecs_cluster.tf` (`aws_ecs_cluster.main` with Container Insights +
  `aws_ecs_cluster_capacity_providers.main` for FARGATE / FARGATE_SPOT).
- **Diagram index** (two concepts, three diagrams):
  - Diagram slug: `network_boundary.mmd`
  - Diagram path: `plans/module8/video_5/diagrams/network_boundary.mmd`
  - Description: The primary teaching device. A VPC drawn as a large rounded box labeled
    "VPC (var.vpc_cidr = 10.20.0.0/16)" split top and bottom across TWO Availability Zones (two vertical
    columns "AZ a" and "AZ b"). TOP band labeled "PUBLIC subnets (aws_subnet.public)" holds an
    Internet Gateway icon and a NAT gateway icon and a faded "ALB lands here (Video 6)" box. BOTTOM band
    labeled "PRIVATE subnets (aws_subnet.private)" holds a faded "ECS tasks land here (Video 6)" box.
    An arrow from the public internet enters at the top labeled "inbound: only to the ALB SG on port 80"
    and a dashed arrow from the private band goes UP through the NAT gateway out to the internet labeled
    "outbound only: tasks call the LLM API + pull from ECR". Two security-group badges: "alb-sg: inbound
    80 from 0.0.0.0/0" on the public band and "task-sg: inbound container_port ONLY from alb-sg" on the
    private band. A caption reads "public = reachable; private = not; NAT = call out without being
    called in". This is where the boundary is taught visually.
  - Diagram slug: `cidr_carve.mmd`
  - Diagram path: `plans/module8/video_5/diagrams/cidr_carve.mmd`
  - Description: The second teaching device, showing how the subnets are carved from one VPC CIDR with
    `cidrsubnet`. A left box "VPC CIDR 10.20.0.0/16" with a right-pointing arrow into a small stack of
    derived blocks: "public[0] = cidrsubnet(cidr, 8, 0) -> 10.20.0.0/24 (AZ a)",
    "public[1] = cidrsubnet(cidr, 8, 1) -> 10.20.1.0/24 (AZ b)",
    "private[0] = cidrsubnet(cidr, 8, 100) -> 10.20.100.0/24 (AZ a)",
    "private[1] = cidrsubnet(cidr, 8, 101) -> 10.20.101.0/24 (AZ b)". A caption under the function reads
    "newbits = 8 turns a /16 into /24s; the +100 offset keeps private subnets from overlapping public".
    A side note points at the AZ labels: "AZs come from the aws_availability_zones data source, sliced
    to var.az_count". This teaches the for-expression + cidrsubnet math the resource blocks use.
  - Diagram slug: `cluster_is_a_home.mmd`
  - Diagram path: `plans/module8/video_5/diagrams/cluster_is_a_home.mmd`
  - Description: The app-build framing for the cluster. A box "aws_ecs_cluster.main
    (${var.project_name}-cluster)" with a badge "containerInsights = enabled -> CloudWatch metrics
    (feeds Grafana, Video 9)" and an attached box "aws_ecs_cluster_capacity_providers.main: FARGATE +
    FARGATE_SPOT, default FARGATE". Inside the cluster, a faded dashed placeholder "the ECS service +
    tasks land here in Video 6" sitting inside the private subnets from the first diagram. A caption
    reads "On Fargate there are no servers to manage; the cluster is just the logical home the service
    runs in". This shows the cluster is empty-but-ready and what plugs into it next.

## App Delta

This video DOES change `app`. It adds TWO new Terraform files under `terraform/` and changes nothing
else: the agent package, the Dockerfile, the push script, and the Terraform skeleton from videos 2-4 are
all untouched. This matches DoD Video 5 rows V5.1 (`vpc.tf`: VPC, public subnets for the ALB, private
subnets for the tasks across >= 2 AZs, ALB SG inbound on the listener port, task SG inbound only from
the ALB SG on the container port) and V5.2 (`ecs_cluster.tf`: the Fargate cluster). V5.3 is the offline
`terraform validate` smoke; V5.4 is the on-camera `terraform plan` (MANUAL).

What `before/app/` already contains (== Video 4 `after/app/`, byte-for-byte):
- `terraform/provider.tf`: `terraform { required_version >= 1.11; required_providers { aws = source
  "hashicorp/aws", version "~> 6.0" } }` and `provider "aws" { region = var.aws_region; default_tags
  { Project, Module, ManagedBy } }`.
- `terraform/backend.tf`: `backend "s3" { encrypt = true; use_lockfile = true }` (native S3 state
  locking; bucket/key/region supplied at init via -backend-config).
- `terraform/variables.tf`: `var.project_name` (default "medassist"), `var.aws_region`, `var.image_uri`,
  `var.container_port` (default 7860), `var.task_cpu`, `var.task_memory`, `var.desired_count`,
  `var.vpc_cidr` (default "10.20.0.0/16"), `var.az_count` (default 2), `var.openai_api_key`,
  `var.serper_api_key`, `var.log_retention_days`.
- `terraform/.gitignore` + `terraform/terraform_plans/` (gitignored saved-plan dir, v4).
- `Dockerfile`, `.dockerignore`, `medassist/health.py` (v2); `deploy/build_and_push.sh` (v3); the whole
  inherited `medassist/` agent package (UNCHANGED).

What `after/app/` must add this video (the concrete delta, taken from the built reference app):
- NEW file `terraform/vpc.tf`:
  - `data "aws_availability_zones" "available" { state = "available" }` - the AZs to spread across.
  - `locals` computing `azs = slice(data.aws_availability_zones.available.names, 0, var.az_count)`,
    `public_subnets = [for i in range(var.az_count) : cidrsubnet(var.vpc_cidr, 8, i)]`, and
    `private_subnets = [for i in range(var.az_count) : cidrsubnet(var.vpc_cidr, 8, i + 100)]` (the +100
    offset keeps private CIDRs from overlapping the public ones).
  - `aws_vpc.main` (cidr = var.vpc_cidr, dns support + hostnames on), `aws_internet_gateway.main`.
  - `aws_subnet.public` (count = var.az_count, `map_public_ip_on_launch = true`) and
    `aws_subnet.private` (count = var.az_count), each in `local.azs[count.index]` with its
    `local.public_subnets[count.index]` / `local.private_subnets[count.index]` CIDR.
  - `aws_route_table.public` (default route to the IGW) + `aws_route_table_association.public`;
    `aws_eip.nat` + one `aws_nat_gateway.main` in `aws_subnet.public[0]`; `aws_route_table.private`
    (default route to the NAT) + `aws_route_table_association.private`.
  - `aws_security_group.alb`: ingress port 80 from `0.0.0.0/0` (HTTP to the ALB listener), egress all.
  - `aws_security_group.task`: ingress `var.container_port` with `security_groups =
    [aws_security_group.alb.id]` (ONLY the ALB SG can reach the tasks), egress all.
  - Every resource tagged `Name = "${var.project_name}-..."` so the whole stack is identifiable.
- NEW file `terraform/ecs_cluster.tf`:
  - `aws_ecs_cluster.main` (name = "${var.project_name}-cluster") with `setting { name =
    "containerInsights"; value = "enabled" }` so metrics flow to CloudWatch for Grafana (Video 9).
  - `aws_ecs_cluster_capacity_providers.main` declaring `["FARGATE", "FARGATE_SPOT"]` with a default
    strategy of FARGATE weight 1.
- Smoke (no cloud): `terraform fmt -check` + `terraform validate` pass on the HCL with the VPC + cluster
  present (DoD V5.3); no apply, no live AWS call.

Beat 4 references the prior artifact by EXACT name: `vpc.tf` reads `var.vpc_cidr`, `var.az_count`, and
`var.container_port` from the inherited Video 4 `variables.tf`, and tags off `var.project_name`; both
files rely on the inherited `provider.tf` (`hashicorp/aws ~> 6.0`, `var.aws_region`) and write into the
inherited `backend.tf` remote state. The VPC + cluster exist so Video 6 can place
`aws_ecs_service`/`aws_ecs_task_definition` in `aws_subnet.private` on `aws_ecs_cluster.main` behind an
ALB in `aws_subnet.public`, guarded by `aws_security_group.task` / `aws_security_group.alb`.

- **app_artifact_in** = the Video 4 Terraform skeleton + variables (the key ones Beat 4 names are
  `var.vpc_cidr`, `var.az_count`, `var.container_port`, `var.project_name`, the `hashicorp/aws ~> 6.0`
  provider, and the `backend "s3"` remote state) plus the inherited unchanged agent package.
- **app_artifact_out** = NEW `terraform/vpc.tf` (VPC, public + private subnets across AZs, IGW, NAT,
  route tables, `aws_security_group.alb` + `aws_security_group.task`) and NEW `terraform/ecs_cluster.tf`
  (`aws_ecs_cluster.main` + `aws_ecs_cluster_capacity_providers.main`): the network boundary and the
  Fargate home the service plugs into in Video 6.

before/app == prior after/app continuity (recorded for the gate): `before/app` of Video 5 is
byte-for-byte equal to `after/app` of Video 4 (the Docker + ECR + Terraform-skeleton deploy files plus
the inherited unchanged agent package). `app_artifact_in` of Video 5 equals `app_artifact_out` of
Video 4.

## Slides Outline

BEFORE-side concept deck (`module_8/video_5/before/slides/`), presented on camera, not filled in. There
is no after/slides. The deck frames the felt pain (a container with nowhere to run and no boundary),
delivers the three diagrams, and bridges into the build (write the VPC + cluster in Terraform). Two
concepts: (A) the network boundary (public ALB, private tasks, NAT for outbound, security groups), and
(B) the ECS cluster as the Fargate home. Target ~12 slides.

- Slide 1: Title and hook - "Define the Network and the ECS Cluster". The image is in ECR and Terraform
  is initialized, so why can we not just run it? Because there is nowhere to run it and no boundary.
  Visual: an ECR image box with a question mark "run it... where?".
- Slide 2: Where we are on the journey - videos 2-4 gave us the container, the registry, and the
  Terraform skeleton; videos 5-8 build the stack resource by resource and go live. Visual: the Module 8
  pipeline with v5 highlighted.
- Slide 3: The problem, felt - drop a Fargate task into a flat VPC and it either cannot pull its image,
  cannot call the LLM, or is wide open to the internet. Visual: a lone task in an empty box with three
  red X marks (no pull, no egress, no boundary).
- Slide 4: The problem, named - a production network is a deliberate boundary: public for what must be
  reachable, private for what must not, NAT for outbound-only, security groups to enforce it. Visual: a
  definition card "public = reachable, private = not, NAT = call out, SG = enforce".
- Slide 5: Diagram - the network boundary (the primary teaching device).
  `<!-- DIAGRAM: network_boundary -->` Visual: the VPC split into public/private bands across two AZs
  with the IGW, NAT, and the two SG badges.
- Slide 6: The subnet math - we carve subnets from one VPC CIDR with `cidrsubnet`, spread across the AZs
  from the `aws_availability_zones` data source. Visual: a /16 splitting into /24s.
- Slide 7: Diagram - carving subnets with cidrsubnet (the second teaching device).
  `<!-- DIAGRAM: cidr_carve -->` Visual: 10.20.0.0/16 -> the four /24 public/private blocks with the
  +100 offset called out.
- Slide 8: The security groups - the ALB SG lets the internet in on port 80; the task SG lets in ONLY
  the ALB SG on the container port. Nothing else can reach the tasks. Visual: two SG cards with arrows
  showing who may talk to whom.
- Slide 9: The ECS cluster - on Fargate there are no servers to manage; the cluster is just the logical
  home the service runs in, with Container Insights on for metrics. Visual: an empty cluster box labeled
  "ready, nothing running yet".
- Slide 10: Diagram - the cluster is a home (the app view).
  `<!-- DIAGRAM: cluster_is_a_home -->` Visual: the cluster with Container Insights + capacity providers
  and a faded "service lands here in Video 6".
- Slide 11: Cost and HA note - one NAT gateway is ~$32/month base plus per-GB; one NAT keeps cost down,
  a NAT per AZ buys higher availability. We use one NAT and call out the tradeoff. Visual: a balance
  scale "one NAT (cheaper) vs NAT per AZ (HA)".
- Slide 12: Where we go next - Video 6 places the task, service, and ALB into this network and cluster,
  so the container finally serves traffic. Visual: the faded service/ALB boxes from the diagrams lighting
  up, "you are here" marker.

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_5/before/notebooks/network_and_cluster.ipynb`
  (concept notebook, teaching cells bare `# None`)
- **After notebook (solved)**:    `module_8/video_5/after/notebooks/network_and_cluster.ipynb`
  (same notebook, every `# None` filled and runnable)
- **Before app (full copy)**:     `module_8/video_5/before/app/`  (== Video 4 after/app)
- **After app (full copy)**:      `module_8/video_5/after/app/`   (adds `terraform/vpc.tf` and
  `terraform/ecs_cluster.tf`)
- **Before slides (HTML deck)**:  `module_8/video_5/before/slides/`  (the ~12-slide deck above)
- **Diagram 1**: `plans/module8/video_5/diagrams/network_boundary.mmd`
- **Diagram 2**: `plans/module8/video_5/diagrams/cidr_carve.mmd`
- **Diagram 3**: `plans/module8/video_5/diagrams/cluster_is_a_home.mmd`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 4: hook, the nowhere-to-run pain, the boundary naming | 5 min | Slides (presented) |
| Slides 5 to 11: the three diagrams + subnet math + SGs + cost note | 7 min | Slides + diagrams |
| Section 0: Colab setup (install Terraform CLI + lay down the inherited skeleton) | 3 min | Code (runnable) |
| Concept A: the network boundary - problem + diagram + isolated `# None` + app-build `# None` (vpc.tf) | 14 min | Problem + Diagram + 2 live-fill cells |
| Concept B: the ECS cluster - diagram + isolated `# None` + app-build `# None` (ecs_cluster.tf) | 8 min | Diagram + 2 live-fill cells |
| Validate (terraform validate, no cloud) + wrap-up + bridge to Video 6 | 3 min | Code + Markdown |
| **Total** | **~40 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

Notebook slug: `network_and_cluster`. This is an INFRA video, so the "concept notebook" teaches
Terraform HCL, not Python: the setup cells install the Terraform CLI in Colab and lay down the inherited
Video 4 skeleton (`provider.tf`, `variables.tf`) so `terraform init` and `terraform validate` actually
run; each teaching CODE cell writes a HCL resource block to a `.tf` file. The bare `# None` teaching
placeholder is the EMPTY HCL block the instructor fills live on camera (the after notebook holds the
filled, validate-passing HCL). Setup cells (0-3) are fully runnable in both before and after. The video
teaches two concepts with the 4-beat arc each: Concept A is the network boundary (isolated minimal VPC,
then the app `vpc.tf`); Concept B is the ECS cluster (isolated minimal cluster, then the app
`ecs_cluster.tf`). The after-fill reference for each `# None` is given in an HTML comment so the builder
fills it correctly. NO AWS credentials and NO `apply` anywhere in this notebook; only `init` (with a
local backend override) and `validate` run.

## Cell 0 - Markdown: Title and Overview

```markdown
# 🩺 MedAssist Module 8, Video 5: Define the Network and the ECS Cluster

The MedAssist image is in ECR (Video 3) and our Terraform project is initialized (Video 4). The instinct
is "just run the container in the cloud now." But there is nowhere to run it: no network, no subnets, no
boundary that says where the load balancer lives, where the tasks live, and who may talk to whom. In
this video we write the NETWORK and the COMPUTE HOME in Terraform: a VPC with public subnets (for the
load balancer) and private subnets (for the tasks) across two Availability Zones, a NAT gateway so the
private tasks can call out, the security groups that draw the boundary, and the ECS cluster the service
will run on with Fargate.

**Learning objectives**
- Understand why a production network is a deliberate boundary: public for what must be reachable,
  private for what must not, NAT for outbound-only, security groups to enforce it.
- Carve subnets from one VPC CIDR with `cidrsubnet` and spread them across AZs from the
  `aws_availability_zones` data source.
- Write `terraform/vpc.tf` and `terraform/ecs_cluster.tf` against the inherited Video 4 variables, and
  confirm the stack with `terraform validate` (no cloud, no apply).

Nothing the bot does CHANGES this video. Module 8 is infrastructure: the agent brain is inherited and
unchanged. The win is the network boundary and the Fargate home the service plugs into in Video 6.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This notebook teaches Terraform, so we install the Terraform CLI in Colab and lay down the inherited
Video 4 skeleton (`provider.tf` and `variables.tf`) into a working directory. We override the backend to
LOCAL for this notebook (the real stack uses the inherited S3 remote backend; here we just want
`terraform init` and `terraform validate` to run offline with no AWS account). We never run
`terraform apply` and we never use AWS credentials in this notebook. The real `terraform plan` against
the cloud is the on-camera step.
```

## Cell 2 - Code: Installs (Terraform CLI)

```python
# Setup cell - fully runnable in before and after. Install the Terraform CLI in Colab.
# web-validated current stable Terraform 1.13.x, June 2026; the inherited provider is hashicorp/aws ~> 6.0.
!wget -qO /tmp/tf.zip https://releases.hashicorp.com/terraform/1.13.0/terraform_1.13.0_linux_amd64.zip
!cd /tmp && unzip -oq tf.zip && cp /tmp/terraform /usr/local/bin/terraform
!terraform version
```

## Cell 3 - Code: Lay down the inherited Video 4 skeleton (provider + variables + local backend)

```python
# Setup cell - fully runnable in before and after. Recreate the inherited Video 4 Terraform skeleton in
# a working dir so init/validate run. This is what before/app/terraform already contains; we write a
# LOCAL backend here only so the notebook needs no S3/AWS account.
import os, textwrap, subprocess
WORK = "/content/medassist_tf"
os.makedirs(WORK, exist_ok=True)

with open(f"{WORK}/provider.tf", "w") as f:
    f.write(textwrap.dedent('''
        terraform {
          required_version = ">= 1.11"
          required_providers {
            aws = { source = "hashicorp/aws", version = "~> 6.0" }
          }
        }
        provider "aws" {
          region = var.aws_region
          default_tags { tags = { Project = "medassist", Module = "module8", ManagedBy = "terraform" } }
        }
    '''))

with open(f"{WORK}/variables.tf", "w") as f:
    f.write(textwrap.dedent('''
        variable "aws_region"     { type = string  default = "us-east-1" }
        variable "project_name"   { type = string  default = "medassist" }
        variable "container_port" { type = number  default = 7860 }
        variable "vpc_cidr"       { type = string  default = "10.20.0.0/16" }
        variable "az_count"       { type = number  default = 2 }
    '''))

# local backend ONLY for this teaching notebook (the real stack uses the inherited S3 backend).
with open(f"{WORK}/backend_local.tf", "w") as f:
    f.write('terraform { backend "local" {} }\n')

print(subprocess.run(["terraform", f"-chdir={WORK}", "init", "-input=false", "-backend=true"],
                     capture_output=True, text=True).stdout[-400:])
print("skeleton ready in", WORK)
```

## Cell 4 - Markdown: Concept A, Beat 1 (Problem) - a container with nowhere to run

```markdown
## Concept A: the network boundary (public ALB, private tasks)

The image is in ECR. The instinct is to run it. But drop a Fargate task into a flat, unplanned VPC and
one of three things breaks: it cannot pull its image (no route out), it cannot call the LLM (no egress),
or it is wide open to the internet (no boundary). A production network is not a flat box. It is a
deliberate split: PUBLIC subnets for what must be reachable (the load balancer), PRIVATE subnets for
what must not (the tasks), a NAT gateway so the private tasks can call OUT without being callable IN, and
security groups that enforce who may talk to whom.

<!-- on camera: ask the room - the image is in ECR, so let us just run it. Where? There is no network.
Watch what a flat VPC costs us: no pull, no egress, or no boundary. We have to build the boundary first. -->

Below is the smallest possible "flat" network so the gap is concrete: a VPC and one subnet, with nothing
that says public vs private and no way out. We will see it validates but gives a task nowhere safe to run.
```

## Cell 5 - Code: Concept A, Beat 1 (Problem) - a flat VPC that is not enough (fully runnable, NOT # None)

```python
# Runnable naive example (NOT a teaching cell): the smallest "flat" network - one VPC, one subnet, no
# IGW, no NAT, no public/private split, no security boundary. It validates, but it is NOT a place a real
# service can run safely.
import subprocess, os
FLAT = "/content/flat_demo"
os.makedirs(FLAT, exist_ok=True)
open(f"{FLAT}/main.tf", "w").write('''
terraform { required_providers { aws = { source = "hashicorp/aws", version = "~> 6.0" } } }
provider "aws" { region = "us-east-1" }
resource "aws_vpc" "flat" { cidr_block = "10.0.0.0/16" }
resource "aws_subnet" "only" { vpc_id = aws_vpc.flat.id  cidr_block = "10.0.0.0/24" }
''')
subprocess.run(["terraform", f"-chdir={FLAT}", "init", "-input=false"], capture_output=True, text=True)
r = subprocess.run(["terraform", f"-chdir={FLAT}", "validate"], capture_output=True, text=True)
print(r.stdout or r.stderr)
# It is valid HCL - but no public/private split, no internet gateway, no NAT, no security groups.
# A task here cannot be fronted by a public ALB, cannot pull from ECR, and has no boundary. Not enough.
```

## Cell 6 - Markdown: Concept A, Beat 2 (Diagram) - the network boundary

```markdown
<!-- DIAGRAM: a VPC box split into PUBLIC subnets (top, holding the internet gateway + NAT gateway, ALB
lands here in v6) and PRIVATE subnets (bottom, ECS tasks land here in v6) across two AZs; inbound arrow
"internet -> only the ALB SG on port 80"; dashed outbound arrow "private tasks -> NAT -> internet (LLM
API, ECR pull)"; two SG badges: alb-sg inbound 80 from 0.0.0.0/0, task-sg inbound container_port ONLY
from alb-sg -->

The picture below is the boundary we are about to build. The internet may reach only the ALB (public
subnets). The tasks live in the private subnets and are reachable only from the ALB security group. The
NAT gateway lets those private tasks call out (the LLM API, the ECR pull) without being reachable from
outside. Two AZs so the whole thing is redundant.

[View diagram](video_5/diagrams/network_boundary.mmd)
```

## Cell 7 - Markdown: Concept A, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: a minimal public/private VPC, away from the app

Before we write the real `vpc.tf`, let us build the boundary in isolation with hardcoded values so the
SHAPE is clear: one VPC, one public subnet with an internet gateway, one private subnet, and the two
security groups. No variables, no MedAssist code, just the boundary pieces. This is exactly the shape the
app file will use, only parameterized.

<!-- on camera: I fill the minimal boundary live. Note the four moves: the VPC, the IGW for the public
side, the public + private subnets, and the two security groups where the task SG only allows the ALB SG.
Same shape as the real file, just hardcoded here. -->
```

## Cell 8 - Code: Concept A, Beat 3 (Isolated demo) - bare # None teaching cell (minimal VPC HCL)

```python
# Isolated demo (NOT the app). Write a minimal public/private VPC + two security groups to /content/iso_vpc,
# then terraform validate it. Hardcoded values so the boundary shape is obvious.
import subprocess, os
ISO = "/content/iso_vpc"; os.makedirs(ISO, exist_ok=True)
open(f"{ISO}/provider.tf", "w").write(
    'terraform { required_providers { aws = { source = "hashicorp/aws", version = "~> 6.0" } } }\n'
    'provider "aws" { region = "us-east-1" }\n')

hcl = r'''
# None
'''
# <!-- after-fill reference (the HCL string that replaces the bare # None):
# hcl = r'''
# resource "aws_vpc" "demo" { cidr_block = "10.0.0.0/16" }
# resource "aws_internet_gateway" "demo" { vpc_id = aws_vpc.demo.id }
# resource "aws_subnet" "public"  { vpc_id = aws_vpc.demo.id  cidr_block = "10.0.0.0/24"  map_public_ip_on_launch = true }
# resource "aws_subnet" "private" { vpc_id = aws_vpc.demo.id  cidr_block = "10.0.100.0/24" }
# resource "aws_security_group" "alb" {
#   vpc_id = aws_vpc.demo.id
#   ingress { from_port = 80 to_port = 80 protocol = "tcp" cidr_blocks = ["0.0.0.0/0"] }
#   egress  { from_port = 0  to_port = 0  protocol = "-1"  cidr_blocks = ["0.0.0.0/0"] }
# }
# resource "aws_security_group" "task" {
#   vpc_id = aws_vpc.demo.id
#   ingress { from_port = 7860 to_port = 7860 protocol = "tcp" security_groups = [aws_security_group.alb.id] }
#   egress  { from_port = 0    to_port = 0    protocol = "-1"  cidr_blocks = ["0.0.0.0/0"] }
# }
# '''
# -->
open(f"{ISO}/vpc.tf", "w").write(hcl)
subprocess.run(["terraform", f"-chdir={ISO}", "init", "-input=false"], capture_output=True, text=True)
r = subprocess.run(["terraform", f"-chdir={ISO}", "validate"], capture_output=True, text=True)
print(r.stdout or r.stderr)   # expect: Success! after the # None is filled
```

## Cell 9 - Markdown: Concept A, Beat 4 (App build) lead-in - the real vpc.tf

```markdown
### App build: write the real terraform/vpc.tf for MedAssist

Now we write it for real, against the inherited Video 4 variables. The difference from the demo: instead
of hardcoded CIDRs and one subnet each, we carve the subnets from `var.vpc_cidr` with `cidrsubnet`, spread
them across `var.az_count` AZs (from the `aws_availability_zones` data source), add the NAT gateway and
route tables so the private tasks have outbound, and let the task SG open `var.container_port` to the ALB
SG by exact name. This is the file the Video 6 service and ALB plug into.

<!-- on camera: I write vpc.tf into the real working dir. Key references to call out by name:
var.vpc_cidr and var.az_count (from Video 4 variables.tf), the cidrsubnet math with the +100 private
offset, the single NAT gateway in public[0], and the task SG that allows ONLY aws_security_group.alb.id
on var.container_port. Everything tagged var.project_name. This is app_artifact_out. -->
```

## Cell 10 - Code: Concept A, Beat 4 (App build) - bare # None teaching cell (terraform/vpc.tf)

```python
# App build: write terraform/vpc.tf into the inherited skeleton dir (WORK from Cell 3) and validate it.
# Teaching content is the bare # None below; the after notebook fills it with the real vpc.tf HCL.
import subprocess

vpc_tf = r'''
# None
'''
# <!-- after-fill reference (the real terraform/vpc.tf, taken from the built reference app):
# vpc_tf = r'''
# data "aws_availability_zones" "available" { state = "available" }
#
# locals {
#   azs             = slice(data.aws_availability_zones.available.names, 0, var.az_count)
#   public_subnets  = [for i in range(var.az_count) : cidrsubnet(var.vpc_cidr, 8, i)]
#   private_subnets = [for i in range(var.az_count) : cidrsubnet(var.vpc_cidr, 8, i + 100)]
# }
#
# resource "aws_vpc" "main" {
#   cidr_block = var.vpc_cidr
#   enable_dns_support = true
#   enable_dns_hostnames = true
#   tags = { Name = "${var.project_name}-vpc" }
# }
# resource "aws_internet_gateway" "main" { vpc_id = aws_vpc.main.id  tags = { Name = "${var.project_name}-igw" } }
#
# resource "aws_subnet" "public" {
#   count = var.az_count  vpc_id = aws_vpc.main.id
#   cidr_block = local.public_subnets[count.index]  availability_zone = local.azs[count.index]
#   map_public_ip_on_launch = true
#   tags = { Name = "${var.project_name}-public-${local.azs[count.index]}" }
# }
# resource "aws_subnet" "private" {
#   count = var.az_count  vpc_id = aws_vpc.main.id
#   cidr_block = local.private_subnets[count.index]  availability_zone = local.azs[count.index]
#   tags = { Name = "${var.project_name}-private-${local.azs[count.index]}" }
# }
#
# resource "aws_route_table" "public" {
#   vpc_id = aws_vpc.main.id
#   route { cidr_block = "0.0.0.0/0"  gateway_id = aws_internet_gateway.main.id }
#   tags = { Name = "${var.project_name}-public-rt" }
# }
# resource "aws_route_table_association" "public" {
#   count = var.az_count  subnet_id = aws_subnet.public[count.index].id  route_table_id = aws_route_table.public.id
# }
#
# resource "aws_eip" "nat" { domain = "vpc"  tags = { Name = "${var.project_name}-nat-eip" } }
# resource "aws_nat_gateway" "main" {
#   allocation_id = aws_eip.nat.id  subnet_id = aws_subnet.public[0].id
#   tags = { Name = "${var.project_name}-nat" }  depends_on = [aws_internet_gateway.main]
# }
# resource "aws_route_table" "private" {
#   vpc_id = aws_vpc.main.id
#   route { cidr_block = "0.0.0.0/0"  nat_gateway_id = aws_nat_gateway.main.id }
#   tags = { Name = "${var.project_name}-private-rt" }
# }
# resource "aws_route_table_association" "private" {
#   count = var.az_count  subnet_id = aws_subnet.private[count.index].id  route_table_id = aws_route_table.private.id
# }
#
# resource "aws_security_group" "alb" {
#   name = "${var.project_name}-alb-sg"  vpc_id = aws_vpc.main.id
#   ingress { from_port = 80 to_port = 80 protocol = "tcp" cidr_blocks = ["0.0.0.0/0"] }
#   egress  { from_port = 0  to_port = 0  protocol = "-1"  cidr_blocks = ["0.0.0.0/0"] }
#   tags = { Name = "${var.project_name}-alb-sg" }
# }
# resource "aws_security_group" "task" {
#   name = "${var.project_name}-task-sg"  vpc_id = aws_vpc.main.id
#   ingress { from_port = var.container_port to_port = var.container_port protocol = "tcp" security_groups = [aws_security_group.alb.id] }
#   egress  { from_port = 0 to_port = 0 protocol = "-1" cidr_blocks = ["0.0.0.0/0"] }
#   tags = { Name = "${var.project_name}-task-sg" }
# }
# '''
# -->
open(f"{WORK}/vpc.tf", "w").write(vpc_tf)
subprocess.run(["terraform", f"-chdir={WORK}", "init", "-input=false"], capture_output=True, text=True)
r = subprocess.run(["terraform", f"-chdir={WORK}", "validate"], capture_output=True, text=True)
print(r.stdout or r.stderr)   # expect: Success! once vpc.tf is filled
```

## Cell 11 - Markdown: Concept B, Beat 1 (Problem) - a network with no compute home

```markdown
## Concept B: the ECS cluster (the Fargate home)

We have a network now, but still nowhere named for the service to run. A task does not float in a VPC; it
runs inside an ECS CLUSTER. On Fargate there are no EC2 servers to manage, so the cluster is light: it is
just the logical home the service and its tasks live in. We turn on Container Insights so the cluster
emits metrics to CloudWatch, which feeds the Grafana dashboards in Video 9, and we declare Fargate as the
capacity provider so new services default to it.

<!-- on camera: the network is done, but where does the task actually run? Inside a cluster. On Fargate
the cluster is almost nothing - a name, Container Insights on for metrics, and Fargate declared as the
capacity provider. It is the home; Video 6 puts the service in it. -->

Below is the smallest cluster in isolation, so the shape is clear before we parameterize it.
```

## Cell 12 - Markdown: Concept B, Beat 2 (Diagram) - the cluster is a home

```markdown
<!-- DIAGRAM: aws_ecs_cluster.main (${var.project_name}-cluster) with a containerInsights=enabled badge
feeding CloudWatch metrics (-> Grafana, Video 9) and an attached aws_ecs_cluster_capacity_providers.main
(FARGATE + FARGATE_SPOT, default FARGATE); inside the cluster a faded dashed "service + tasks land here
in Video 6" sitting in the private subnets -->

The picture below shows the cluster: an almost-empty box that is ready but running nothing yet. Container
Insights is on so metrics flow to CloudWatch (and then Grafana in Video 9), and Fargate is the declared
capacity provider. Video 6 places the service and tasks inside it.

[View diagram](video_5/diagrams/cluster_is_a_home.mmd)
```

## Cell 13 - Markdown: Concept B, Beat 3 (Isolated demo) lead-in

```markdown
### Isolated demo: the smallest ECS cluster, away from the app

Let us write a minimal cluster in isolation: just the cluster resource with Container Insights on. No
variables, no MedAssist. This is the core of the real file, which only adds the project-name prefix and
the capacity-provider association.

<!-- on camera: I fill the minimal cluster live. One resource, the containerInsights setting on. That is
the whole idea - the cluster is light on Fargate. -->
```

## Cell 14 - Code: Concept B, Beat 3 (Isolated demo) - bare # None teaching cell (minimal cluster HCL)

```python
# Isolated demo (NOT the app). Write a minimal ECS cluster to /content/iso_cluster and validate it.
import subprocess, os
ISC = "/content/iso_cluster"; os.makedirs(ISC, exist_ok=True)
open(f"{ISC}/provider.tf", "w").write(
    'terraform { required_providers { aws = { source = "hashicorp/aws", version = "~> 6.0" } } }\n'
    'provider "aws" { region = "us-east-1" }\n')

cluster_hcl = r'''
# None
'''
# <!-- after-fill reference:
# cluster_hcl = r'''
# resource "aws_ecs_cluster" "demo" {
#   name = "demo-cluster"
#   setting { name = "containerInsights"  value = "enabled" }
# }
# '''
# -->
open(f"{ISC}/cluster.tf", "w").write(cluster_hcl)
subprocess.run(["terraform", f"-chdir={ISC}", "init", "-input=false"], capture_output=True, text=True)
r = subprocess.run(["terraform", f"-chdir={ISC}", "validate"], capture_output=True, text=True)
print(r.stdout or r.stderr)   # expect: Success! once filled
```

## Cell 15 - Markdown: Concept B, Beat 4 (App build) lead-in - the real ecs_cluster.tf

```markdown
### App build: write the real terraform/ecs_cluster.tf for MedAssist

Now the real file, against the inherited variables. It names the cluster off `var.project_name`, turns on
Container Insights, and adds `aws_ecs_cluster_capacity_providers` so Fargate (and Fargate Spot) are the
declared providers with Fargate as the default. This sits in the same working dir as `vpc.tf` so the
whole stack validates together.

<!-- on camera: I write ecs_cluster.tf. The cluster named ${var.project_name}-cluster, Container Insights
on for the Grafana metrics in Video 9, and the capacity providers FARGATE + FARGATE_SPOT default FARGATE.
This is the second half of app_artifact_out. -->
```

## Cell 16 - Code: Concept B, Beat 4 (App build) - bare # None teaching cell (terraform/ecs_cluster.tf)

```python
# App build: write terraform/ecs_cluster.tf into the inherited skeleton dir (WORK) and validate the whole
# stack (vpc.tf + ecs_cluster.tf) together. Teaching content is the bare # None; after notebook fills it.
import subprocess

cluster_tf = r'''
# None
'''
# <!-- after-fill reference (the real terraform/ecs_cluster.tf, from the built reference app):
# cluster_tf = r'''
# resource "aws_ecs_cluster" "main" {
#   name = "${var.project_name}-cluster"
#   setting { name = "containerInsights"  value = "enabled" }
#   tags = { Name = "${var.project_name}-cluster" }
# }
#
# resource "aws_ecs_cluster_capacity_providers" "main" {
#   cluster_name       = aws_ecs_cluster.main.name
#   capacity_providers = ["FARGATE", "FARGATE_SPOT"]
#   default_capacity_provider_strategy {
#     capacity_provider = "FARGATE"
#     weight            = 1
#   }
# }
# '''
# -->
open(f"{WORK}/ecs_cluster.tf", "w").write(cluster_tf)
subprocess.run(["terraform", f"-chdir={WORK}", "init", "-input=false"], capture_output=True, text=True)
r = subprocess.run(["terraform", f"-chdir={WORK}", "validate"], capture_output=True, text=True)
print(r.stdout or r.stderr)   # expect: Success! with vpc.tf + ecs_cluster.tf present
```

## Cell 17 - Markdown: Validate the whole stack (lead-in)

```markdown
### Validate the stack (no cloud, no apply)

The real proof is `terraform plan` against AWS on camera, showing the VPC, subnets, security groups, and
cluster as the expected additions. Here we confirm offline that the HCL is correct and formatted: this is
the V5.3 smoke (`terraform fmt -check` + `terraform validate` pass with the VPC + cluster present). No
credentials, no apply.
```

## Cell 18 - Code: Validate the stack - bare # None teaching cell

```python
# Confirm the network + cluster HCL is correct and formatted (V5.3 smoke). No cloud, no apply.
import subprocess

# None
# <!-- after-fill reference:
# fmt = subprocess.run(["terraform", f"-chdir={WORK}", "fmt", "-check", "-recursive"],
#                      capture_output=True, text=True)
# print("fmt -check rc:", fmt.returncode, fmt.stdout or "(formatted)")
#
# val = subprocess.run(["terraform", f"-chdir={WORK}", "validate"], capture_output=True, text=True)
# print(val.stdout or val.stderr)
# assert "Success" in (val.stdout + val.stderr), "terraform validate must pass with vpc + cluster present"
# print("network + cluster validate ok")
# -->
```

## Cell 19 - Markdown: Wrap-up and bridge to Video 6

```markdown
## Wrap-up: the network and the home are defined

We wrote `terraform/vpc.tf` (a VPC with public subnets for the load balancer and private subnets for the
tasks across `var.az_count` AZs, a NAT gateway for outbound, and the `aws_security_group.alb` /
`aws_security_group.task` boundary) and `terraform/ecs_cluster.tf` (`aws_ecs_cluster.main` with Container
Insights and Fargate capacity providers), both against the inherited Video 4 variables, and confirmed
them with `terraform validate`. Nothing the agent does changed; Module 8 is infrastructure. What we
gained is the network boundary and the Fargate home the service plugs into next.

**App capability added this video**: the network and compute home as code (`terraform/vpc.tf` +
`terraform/ecs_cluster.tf`): public/private subnets across AZs, the NAT + security-group boundary, and
the `aws_ecs_cluster.main` Fargate cluster.

**Next (Video 6, Define the Service, Task, and Load Balancer)**: we place the ECS task definition and
service into `aws_subnet.private` on `aws_ecs_cluster.main`, guarded by `aws_security_group.task`, and put
an ALB in `aws_subnet.public` (guarded by `aws_security_group.alb`) with a health check on the
`medassist/health.py` path, so the container finally serves traffic.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (network + ECS cluster as Terraform code)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
      (`terraform/vpc.tf`, `terraform/ecs_cluster.tf` over `var.vpc_cidr` / `var.az_count` /
      `var.container_port` / `var.project_name` from the Video 4 skeleton)
- [ ] Colab setup: Terraform CLI install + the inherited skeleton + a local-backend init, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (network_boundary, cidr_carve, cluster_is_a_home)
- [ ] Every teaching code cell is a bare `# None` (the empty HCL block; no leaked solution in the cell)
- [ ] Beat 3 is an isolated demo (hardcoded minimal VPC / cluster); Beat 4 writes the real
      `terraform/vpc.tf` / `terraform/ecs_cluster.tf` against the inherited variables
- [ ] Beat 4 references the prior app artifact by exact name (`var.vpc_cidr`, `var.az_count`,
      `var.container_port`, `var.project_name`, the `hashicorp/aws ~> 6.0` provider, the S3 backend)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] before/app == prior after/app continuity recorded in the plan
- [ ] Slides outline present (~12 slides, two concepts)
- [ ] No live AWS / no `terraform apply` in the notebook; only init (local backend) + validate run
- [ ] All tool versions pinned to web-verified current stable (Terraform 1.13.x, hashicorp/aws ~> 6.0
      current v6.49.0)
- [ ] Recording timing reasonable for one video (~40 min)
- [ ] Bridges to Video 6 in wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://registry.terraform.io/modules/terraform-aws-modules/ecs/aws/latest and
   https://aws.plainenglish.io (Streamlining AWS ECS Infrastructure with Terraform) - for an ALB-fronted
   ECS Fargate service, public and private subnets are provisioned across at least two AZs; the ALB spans
   the public subnets while the Fargate tasks run in the private subnets. Confirms the public/private +
   multi-AZ split in `vpc.tf` (`aws_subnet.public` for the ALB, `aws_subnet.private` for the tasks,
   `var.az_count` defaulting to 2).
2. https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/ecs_cluster - the
   `aws_ecs_cluster` resource enables CloudWatch Container Insights via the `setting { name =
   "containerInsights" value = "enabled" }` block; current provider hashicorp/aws v6.49.0 published
   June 4, 2026. Confirms `ecs_cluster.tf` Container Insights and the `~> 6.0` pin in `provider.tf`.
3. https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/ecs_cluster_capacity_providers
   - `aws_ecs_cluster_capacity_providers` associates capacity providers with a cluster; valid values
   include FARGATE and FARGATE_SPOT. Confirms the `capacity_providers = ["FARGATE", "FARGATE_SPOT"]` +
   default-FARGATE strategy in `ecs_cluster.tf`.
4. https://repost.aws (ECS Fargate task in a private subnet cannot pull from private ECR) and
   https://medium.com (VPC + ECS Fargate on AWS) - tasks in private subnets need a NAT gateway for
   outbound internet to pull the image from ECR and call external services; a misconfigured security
   group (protocol "-1" with port 0 means all ports only when the protocol is -1) is a common break.
   Confirms the single `aws_nat_gateway.main` + private route table and the `protocol = "-1"` egress /
   ALB-only task ingress design.
5. https://developer.hashicorp.com/terraform/language/functions/cidrsubnet and
   https://stackoverflow.com (netnum in cidrsubnet) - `cidrsubnet(prefix, newbits, netnum)` carves a
   subnet inside a prefix; newbits is added to the prefix length (8 turns a /16 into /24s) and netnum is
   the index. Confirms `cidrsubnet(var.vpc_cidr, 8, i)` and the `i + 100` offset that keeps the private
   subnets from overlapping the public ones.
6. https://docs.aws.amazon.com/vpc/latest/userguide (NAT gateway pricing) and
   https://costgoat.com (AWS NAT Gateway Pricing Guide, Jun 2026) - a NAT gateway is billed per hour it
   exists plus per GB processed (~$32/month base for a single NAT; a NAT per AZ multiplies that).
   Supports the take-home cost/HA tradeoff: the reference app uses one NAT gateway (cost-conscious) and
   names the per-AZ-NAT option as the higher-availability alternative.
