# Module 8 Video 6: Define the Service, Task, and Load Balancer - Build Plan

## Context

By the end of Video 5 the MedAssist production stack has a network and a place to run, all as
Terraform. `terraform/vpc.tf` defines `aws_vpc.main`, two `aws_subnet.public` and two
`aws_subnet.private` (across `var.az_count` AZs), the route tables, a NAT gateway, and the two
security groups `aws_security_group.alb` (inbound HTTP from the internet) and
`aws_security_group.task` (inbound only from the ALB SG on `var.container_port`).
`terraform/ecs_cluster.tf` defines `aws_ecs_cluster.main` (Container Insights on) plus the Fargate
capacity providers. The variables in `terraform/variables.tf` (`var.project_name`, `var.image_uri`,
`var.container_port`, `var.task_cpu`, `var.task_memory`, `var.desired_count`, `var.aws_region`) and
the provider/backend from Video 4 are all in place. The container image itself was built in Video 2
(`Dockerfile`, port 7860) and pushed to ECR in Video 3 (`deploy/build_and_push.sh`), so
`var.image_uri` points at a real, versioned image. There is still nothing that actually RUNS the
image or routes traffic to it: the cluster is an empty box and the network is wired but unused.

The key insight the learner leaves with: three Terraform resources turn a built image plus an empty
cluster into a public web service. A TASK DEFINITION is the blueprint for one running copy of the
container (which image, how much CPU and memory, the awsvpc network mode, the port, the log config,
a container health check). A SERVICE keeps `desired_count` copies of that task alive in the private
subnets and replaces any that die. An ALB (load balancer + target group + listener) is the only
public door: it lives in the public subnets, health-checks the tasks on `/health`, and forwards
traffic only to healthy ones. Because Fargate uses awsvpc networking, the target group must use IP
targets, not instance targets. This is the core of serving the container to the internet, and it is
the slice that makes the ALB DNS name (the production URL) exist.

**Coordination with Video 5**: `before/app` of Video 6 equals `after/app` of Video 5 byte-for-byte.
Carried in: `terraform/vpc.tf` (`aws_vpc.main`, `aws_subnet.public`, `aws_subnet.private`,
`aws_security_group.alb`, `aws_security_group.task`), `terraform/ecs_cluster.tf`
(`aws_ecs_cluster.main`), `terraform/variables.tf` (all stack variables), `terraform/provider.tf`,
`terraform/backend.tf`, the `Dockerfile` + `medassist/health.py` (the `/health` route from Video 2),
`deploy/build_and_push.sh` (produces `var.image_uri`), and the whole inherited `medassist/` package
(unchanged). `app_artifact_in` of Video 6 equals `app_artifact_out` of Video 5.

**Coordination with Video 7**: this video hands forward `aws_ecs_task_definition.app`,
`aws_ecs_service.app`, `aws_lb.app`, `aws_lb_target_group.app`, `aws_lb_listener.http`, and the
`output.alb_dns_name`. Video 7 adds `terraform/secrets.tf` and `terraform/iam.tf`: the task
definition's `execution_role_arn` / `task_role_arn` and its `secrets` block (the `valueFrom` ARNs)
reference the roles and Secrets Manager entries Video 7 creates, by exact name
(`aws_iam_role.execution`, `aws_iam_role.task`, `aws_secretsmanager_secret.openai`,
`aws_secretsmanager_secret.serper`). The task definition written here already names those symbols so
Video 7 only has to define them.

**Key decisions:**
- **Environment**: local laptop + Terraform CLI (this is an INFRA video; there is no Colab notebook
  and no model call - the concept notebook is a Terraform/HCL explainer run locally with the
  Terraform CLI, not a Python LLM notebook). Bedrock only in the epilogue.
- **LLM**: not exercised this video. The inherited MedAssist brain (OpenAI `gpt-4o-mini` via LiteLLM
  per the manifest) is unchanged; Module 8 only packages and serves it.
- **Library / tool choices**: Terraform (hashicorp/aws provider, the version pinned in Video 4's
  `provider.tf`), the AWS ECS + ELBv2 resource set: `aws_ecs_task_definition`, `aws_ecs_service`,
  `aws_lb`, `aws_lb_target_group`, `aws_lb_listener`. No new Python library. The smoke layer uses
  `terraform validate` and `terraform fmt -check` (no live cloud call).
- **Dataset / source choices**: none new. The MedQA corpus stays referenced from repo-root
  `assets/` and is excluded from the image by `.dockerignore`; nothing is copied into `terraform/`.
- **App artifact**: carried IN = `aws_vpc.main`, `aws_subnet.private`, `aws_subnet.public`,
  `aws_security_group.task`, `aws_security_group.alb`, `aws_ecs_cluster.main`, `var.image_uri`,
  `var.container_port`, `var.task_cpu`, `var.task_memory`, `var.desired_count`,
  `medassist/health.py` (`/health`); produced OUT = `terraform/ecs_service.tf`
  (`aws_ecs_task_definition.app`, `aws_ecs_service.app`), `terraform/alb.tf` (`aws_lb.app`,
  `aws_lb_target_group.app`, `aws_lb_listener.http`), `terraform/outputs.tf` (`alb_dns_name`,
  `ecs_cluster_name`, `ecs_service_name`, `task_definition_arn`).
- **Diagram index**:
  - Diagram slug: `service_task_alb_request_path.mmd`
    Diagram path: `plans/module8/video_6/diagrams/service_task_alb_request_path.mmd`
    Description: the end-to-end production request path as a left-to-right flow. Start at "learner
    browser", arrow to "ALB (public subnets, HTTP listener on port 80)", arrow to "listener forward
    rule", arrow to "target group (target_type = ip, health check on /health)", arrow to "ECS
    service (Fargate, desired_count) in PRIVATE subnets", arrow to "task = container, the ECR image,
    port 7860". A side branch off the target group shows the health check arrow looping back to the
    task on `/health` returning 200. Labels make clear: the ALB is the only public door, the tasks
    are private, and the target group uses IP targets because Fargate uses awsvpc. This is the
    primary teaching diagram for the whole video.
  - Diagram slug: `task_definition_vs_service.mmd`
    Diagram path: `plans/module8/video_6/diagrams/task_definition_vs_service.mmd`
    Description: a two-box contrast diagram. Left box "TASK DEFINITION (the blueprint)" lists image,
    cpu/memory, awsvpc network mode, container port, log config, container health check - a static
    spec, versioned as revisions. Right box "ECS SERVICE (the manager)" lists desired_count, the
    private subnets, the task security group, the target group registration, replace-dead-tasks, the
    health-check grace period. An arrow from service to task definition labeled "runs N copies of".
    The point: the task definition describes ONE container; the service keeps N of them alive and
    plugs them into the load balancer.
  - Diagram slug: `terraform_listener_dependency.mmd`
    Diagram path: `plans/module8/video_6/diagrams/terraform_listener_dependency.mmd`
    Description: a small dependency graph showing why `aws_ecs_service.app` declares
    `depends_on = [aws_lb_listener.http]`. Nodes: `aws_lb.app` -> `aws_lb_target_group.app`,
    `aws_lb_target_group.app` -> `aws_lb_listener.http` (attaches the TG to the ALB),
    `aws_lb_listener.http` -> `aws_ecs_service.app` (the explicit depends_on edge). A red X annotates
    the bad path "service created before the listener attaches the TG" with the error "target group
    is not yet attached to a load balancer". The point: ordering the service after the listener
    avoids the classic ECS-on-Terraform race.

## App Delta

What `before/app/` already contains (== Video 5 `after/app/`, byte-for-byte):
- `terraform/vpc.tf` -> `aws_vpc.main`, `aws_subnet.public[*]`, `aws_subnet.private[*]`,
  `aws_security_group.alb`, `aws_security_group.task`, route tables, NAT gateway
- `terraform/ecs_cluster.tf` -> `aws_ecs_cluster.main`, `aws_ecs_cluster_capacity_providers.main`
- `terraform/variables.tf` -> `var.project_name`, `var.image_uri`, `var.container_port`,
  `var.task_cpu`, `var.task_memory`, `var.desired_count`, `var.aws_region`, `var.log_retention_days`
- `terraform/provider.tf`, `terraform/backend.tf` (provider + remote state)
- `Dockerfile`, `.dockerignore`, `medassist/health.py` (the `/health` route, port 7860)
- `deploy/build_and_push.sh` (produces the versioned `var.image_uri`)
- the inherited `medassist/` package (the agent brain, UNCHANGED)

What `after/app/` must add this video (the concrete HCL delta, every cross-reference by exact name):
- NEW `terraform/ecs_service.tf`:
  - `aws_ecs_task_definition.app`: `family = "${var.project_name}-task"`,
    `requires_compatibilities = ["FARGATE"]`, `network_mode = "awsvpc"`, `cpu = var.task_cpu`,
    `memory = var.task_memory`, `execution_role_arn = aws_iam_role.execution.arn`,
    `task_role_arn = aws_iam_role.task.arn` (the two roles are FORWARD references to Video 7's
    `iam.tf`). `container_definitions = jsonencode([...])` with one container named
    `"${var.project_name}-app"`, `image = var.image_uri`, `essential = true`, a `portMappings`
    entry on `var.container_port` (tcp), a `secrets` block with `OPENAI_API_KEY` and
    `SERPER_API_KEY` whose `valueFrom` are `aws_secretsmanager_secret.openai.arn` /
    `aws_secretsmanager_secret.serper.arn` (FORWARD references to Video 7's `secrets.tf`), a
    `logConfiguration` using the `awslogs` driver pointed at `aws_cloudwatch_log_group.app.name`
    (FORWARD reference to Video 9's `monitoring.tf`), and a container-level `healthCheck` that
    curls `http://localhost:${var.container_port}/health` with `interval 30`, `timeout 5`,
    `retries 3`, `startPeriod 60`.
  - `aws_ecs_service.app`: `name = "${var.project_name}-service"`, `cluster = aws_ecs_cluster.main.id`,
    `task_definition = aws_ecs_task_definition.app.arn`, `desired_count = var.desired_count`,
    `launch_type = "FARGATE"`, `health_check_grace_period_seconds = 90`, a `network_configuration`
    with `subnets = aws_subnet.private[*].id`, `security_groups = [aws_security_group.task.id]`,
    `assign_public_ip = false`, a `load_balancer` block binding `aws_lb_target_group.app.arn` to the
    container name + `var.container_port`, and `depends_on = [aws_lb_listener.http]`.
- NEW `terraform/alb.tf`:
  - `aws_lb.app`: `internal = false`, `load_balancer_type = "application"`,
    `security_groups = [aws_security_group.alb.id]`, `subnets = aws_subnet.public[*].id`.
  - `aws_lb_target_group.app`: `port = var.container_port`, `protocol = "HTTP"`,
    `vpc_id = aws_vpc.main.id`, `target_type = "ip"` (required for Fargate awsvpc tasks), and a
    `health_check` block with `path = "/health"` (matches `medassist/health.py`),
    `port = "traffic-port"`, `healthy_threshold 2`, `unhealthy_threshold 3`, `timeout 5`,
    `interval 30`, `matcher = "200"`.
  - `aws_lb_listener.http`: `load_balancer_arn = aws_lb.app.arn`, `port = 80`, `protocol = "HTTP"`,
    a `default_action` of type `forward` to `aws_lb_target_group.app.arn`.
- NEW `terraform/outputs.tf`:
  - `output "alb_dns_name"` = `aws_lb.app.dns_name` (the live production URL, also used in Video 8),
    plus `ecs_cluster_name`, `ecs_service_name`, `task_definition_arn` (used by the Video 10
    update/rollback flow).
- This realizes V6.1 (task definition + service), V6.2 (ALB + target group + listener + health check
  + grace period), V6.3 (the `alb_dns_name` output), and V6.4 (the smoke `terraform validate` over
  the new resources) in the Module 8 DoD. Each new resource references the Video 5 network and
  cluster by exact name (`aws_subnet.private`, `aws_security_group.task`, `aws_security_group.alb`,
  `aws_subnet.public`, `aws_vpc.main`, `aws_ecs_cluster.main`) and the image variable
  `var.image_uri`. The IAM, secrets, and log-group symbols are deliberately named here as forward
  references so Videos 7 and 9 fill them in without touching this file.

(The inherited `medassist/` brain is untouched this video: Module 8 deploys the existing app. The
only new artifacts are three HCL files in `terraform/`.)

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Three slide groups, one per
concept (the request path, task-vs-service, the listener dependency gotcha).

Group 1 - The only public door (the request path):
- Slide 1: Title - "From an image in ECR to a URL on the internet"
- Slide 2: The problem felt - Video 5 left us a cluster and a network, but nothing serves the image;
  there is no URL to give anyone, and the private tasks are unreachable by design
- Slide 3: The concept - the ALB is the single public entry point: browser -> ALB -> listener ->
  target group -> service -> task. Show `service_task_alb_request_path.mmd`
- Slide 4: The awsvpc twist - because Fargate uses awsvpc networking, the target group must use IP
  targets (the task ENIs), not instance targets
- Slide 5: Bridge into the build - three resources make this real: the task definition, the service,
  and the ALB trio (lb + target group + listener)

Group 2 - Blueprint versus manager (task definition versus service):
- Slide 6: Title - "One describes a container, the other keeps N of them alive"
- Slide 7: The problem felt - a task definition alone never runs; a service without a task definition
  has nothing to run; you need both, and you need the service plugged into the load balancer
- Slide 8: The concept - task definition = the static blueprint (image, cpu/memory, awsvpc, port,
  logs, container health check); service = desired_count, private subnets, task SG, target-group
  registration, replace-dead-tasks, grace period. Show `task_definition_vs_service.mmd`
- Slide 9: Bridge - the service names the inherited `aws_subnet.private`, `aws_security_group.task`,
  and `aws_ecs_cluster.main`; the task names `var.image_uri` and the forward IAM/secrets/log symbols

Group 3 - Order matters (the listener dependency):
- Slide 10: Title - "Why the service waits for the listener"
- Slide 11: The problem felt - create the service too early and Terraform errors with "target group
  is not yet attached to a load balancer", a classic ECS-on-Terraform race
- Slide 12: The concept - `aws_ecs_service.app` declares `depends_on = [aws_lb_listener.http]` so
  the listener attaches the target group to the ALB first. Show `terraform_listener_dependency.mmd`
- Slide 13: Bridge - `terraform/outputs.tf` exposes `alb_dns_name`; Video 7 wires secrets and the
  two scoped roles into the task definition this video named

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_6/before/notebooks/service_task_alb.ipynb`
- **After notebook (solved)**:    `module_8/video_6/after/notebooks/service_task_alb.ipynb`
- **Before app (full copy)**:     `module_8/video_6/before/app/`  (== Video 5 after/app)
- **After app (full copy)**:      `module_8/video_6/after/app/`
- **Before slides (HTML deck)**:  `module_8/video_6/before/slides/`

sub_folders this video uses: [app, notebooks, slides].

(The concept notebook for this infra video is a Terraform/HCL EXPLAINER run locally with the
Terraform CLI - it writes the HCL into `terraform/`, then runs `terraform fmt`/`validate`/`plan`. It
is NOT a Colab Python LLM notebook; setup cells install/configure the Terraform CLI rather than pip,
and the teaching cells are the HCL the instructor fills live as bare `# None`.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Setup (Terraform CLI, the Video 5 stack on disk) | 3 min | Code (runnable) |
| Section 1: The request path (problem + diagram + isolated demo) | 8 min | Problem + Diagram + 1 live-fill cell |
| Section 2: Task definition + service (the app build) | 12 min | Diagram + isolated + live HCL |
| Section 3: ALB, target group, listener + the dependency gotcha | 10 min | Problem + Diagram + live HCL |
| Section 4: Outputs + terraform validate + wrap-up | 5 min | Code (runnable) |
| **Total** | **~38 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~22 cells)

## Cell 0 - Markdown: Title and Overview

```markdown
# Module 8 Video 6: Define the Service, Task, and Load Balancer

In Video 5 we built the network and an empty ECS cluster. We still have no way to RUN the MedAssist
image or reach it from a browser. In this video we add the three Terraform resources that turn a
built image plus an empty cluster into a public web service: the TASK DEFINITION (the blueprint for
one container), the ECS SERVICE (keeps copies alive and plugs them into the load balancer), and the
ALB (the only public door, health-checking the tasks on /health).

Learning objectives:
- Explain the task definition versus service versus ALB relationship for a Fargate service.
- Write the task definition (awsvpc, port 7860, log config, a container health check).
- Write the ECS service in the private subnets, registered with the ALB target group.
- Write the ALB, an IP-target target group with a /health check, and the listener.
- Understand why the service must wait for the listener (the target-group attachment race).
- Output the ALB DNS name: the production URL where MedAssist will answer.

This is an infrastructure video. The notebook runs the Terraform CLI locally; it does NOT call the
LLM. The inherited MedAssist brain is unchanged - we are only serving it.
```

## Cell 1 - Markdown: Section 0 - Setup (the Video 5 stack and the Terraform CLI)

```markdown
## Section 0: Setup

We continue the Terraform project from Video 5 (`terraform/` with the VPC and the ECS cluster). We
need the Terraform CLI available and the existing stack on disk. We will NOT apply anything in this
notebook - we only write HCL and run `terraform fmt` / `validate` / `plan` to check our work. No AWS
resources are created here; that is Video 8.
```

## Cell 2 - Code: Setup (verify the Terraform CLI and the existing stack)

```python
# Fully runnable setup (NOT a teaching cell). Confirms the Terraform CLI and the Video 5 stack.
import subprocess, os

TF_DIR = "terraform"  # the Video 5 project dir, carried into before/app
print(subprocess.run(["terraform", "-version"], capture_output=True, text=True).stdout.splitlines()[0])
print("existing HCL:", sorted(f for f in os.listdir(TF_DIR) if f.endswith(".tf")))
# expect provider.tf, backend.tf, variables.tf, vpc.tf, ecs_cluster.tf already present
subprocess.run(["terraform", "init", "-input=false"], cwd=TF_DIR)
```

## Cell 3 - Code: Confirm the carried-in symbols this video builds on

```python
# Fully runnable. Reads the Video 5 HCL and confirms the exact names Video 6 references, so the
# learner sees what is already there before extending it. (Plain grep over the files, no cloud.)
import re, pathlib

names = {}
for f in ["vpc.tf", "ecs_cluster.tf", "variables.tf"]:
    text = pathlib.Path("terraform", f).read_text()
    names[f] = re.findall(r'resource\s+"(\w+)"\s+"(\w+)"|variable\s+"(\w+)"', text)
for f, found in names.items():
    print(f, "->", [t for grp in found for t in grp if t])
# expect aws_vpc.main, aws_subnet.public, aws_subnet.private, aws_security_group.alb/task,
# aws_ecs_cluster.main, and the stack variables image_uri / container_port / desired_count / ...
```

## Cell 4 - Markdown: Concept 1 - The request path (Beat 1, Problem)

```markdown
## Concept 1: The only public door (the request path)

<!-- on camera: open the Video 5 result - we have a VPC, public and private subnets, security
groups, and an empty ECS cluster. Ask the obvious question: where is the URL? There is none. The
image is in ECR, the cluster is empty, and the private tasks are unreachable by design. Nothing
serves the app. That is the pain we fix now: three resources stand between a built image and a URL
anyone can open. -->

Video 5 left us a network and an empty cluster. There is still no URL and nothing running. The
private subnets are unreachable from the internet on purpose - the only public entry point we will
allow is a load balancer. Let us trace the path a browser request must take to reach a MedAssist
container, then build it.
```

## Cell 5 - Markdown: Concept 1 (Beat 2, Diagram)

```markdown
<!-- DIAGRAM: service_task_alb_request_path.mmd -->

The diagram shows the end-to-end production path: learner browser -> ALB (public subnets, HTTP
listener) -> listener forward rule -> target group (IP targets, /health check) -> ECS service
(Fargate, in PRIVATE subnets) -> task (the container, the ECR image, port 7860), with the health
check looping back to the task on /health. The ALB is the only public door; the tasks stay private.
```

## Cell 6 - Markdown: Concept 1 (Beat 3, isolated demo lead-in)

```markdown
Isolated demo: before touching the real stack, let us sketch the SHAPE of a minimal task definition
container spec in isolation - just enough to see the fields that matter (image, port, network mode).
This is not the MedAssist stack yet; it is a tiny standalone illustration we can reason about.

<!-- on camera: fill in the smallest possible container definition as a Python dict so the structure
is concrete - one container, an image placeholder, a port mapping, awsvpc implied by Fargate. We are
just naming the parts; the real HCL comes in the next beat. -->
```

## Cell 7 - Code: Concept 1 (Beat 3, isolated demo - bare # None)

```python
# Isolated demo (NOT the app): sketch the minimal container spec for a Fargate task definition.
# Build a single-container definition with an image, a tcp port mapping on 7860, and print it as the
# JSON that ECS container_definitions expects. No AWS, no Terraform - just the shape.
# None
```

## Cell 8 - Markdown: Concept 1 (Beat 4, app build lead-in)

```markdown
Now we add the real task definition and service to MedAssist, in `terraform/ecs_service.tf`. The task
definition runs `var.image_uri` (the image Video 3 pushed) with `var.task_cpu` / `var.task_memory`,
`network_mode = "awsvpc"`, the container port `var.container_port`, a CloudWatch log config, and a
container health check on /health. The service keeps `var.desired_count` copies alive in
`aws_subnet.private` behind `aws_security_group.task`, inside `aws_ecs_cluster.main`, and registers
them with the target group we build in the next concept.

<!-- on camera: write terraform/ecs_service.tf live. Stress the forward references that Video 7 and
Video 9 will fill: execution_role_arn / task_role_arn (iam.tf), the secrets valueFrom ARNs
(secrets.tf), and the awslogs group (monitoring.tf). Name them now; define them later. -->
```

## Cell 9 - Code: Concept 1 (Beat 4, app build - bare # None)

```python
# App build: write terraform/ecs_service.tf. Define aws_ecs_task_definition.app (FARGATE, awsvpc,
# var.task_cpu/var.task_memory, execution_role_arn=aws_iam_role.execution.arn,
# task_role_arn=aws_iam_role.task.arn, container_definitions with image=var.image_uri, a portMappings
# entry on var.container_port, a secrets block referencing aws_secretsmanager_secret.openai/.serper
# ARNs, an awslogs logConfiguration pointed at aws_cloudwatch_log_group.app.name, and a container
# healthCheck curling localhost:var.container_port/health) and aws_ecs_service.app
# (cluster=aws_ecs_cluster.main.id, task_definition=aws_ecs_task_definition.app.arn,
# desired_count=var.desired_count, FARGATE, health_check_grace_period_seconds=90,
# network_configuration with aws_subnet.private[*].id and [aws_security_group.task.id],
# assign_public_ip=false). Write the file to disk.
# None
```

## Cell 10 - Markdown: Concept 2 - Blueprint versus manager (Beat 1, Problem)

```markdown
## Concept 2: The task definition does not run by itself

<!-- on camera: point out that a task definition is only a blueprint - registering it creates nothing
running. And a service with no task definition has nothing to run. Learners often conflate the two.
Show that we need BOTH, plus a way to plug the running tasks into the load balancer. -->

A task definition is a static spec; on its own it never starts a container. A service is what keeps
N copies of that spec alive, replaces dead ones, and registers them with the load balancer. Mixing
the two up is the most common ECS confusion, so let us draw the split clearly.
```

## Cell 11 - Markdown: Concept 2 (Beat 2, Diagram)

```markdown
<!-- DIAGRAM: task_definition_vs_service.mmd -->

The diagram contrasts two boxes. Left, TASK DEFINITION (the blueprint): image, cpu/memory, awsvpc,
container port, log config, container health check - versioned as revisions. Right, ECS SERVICE (the
manager): desired_count, private subnets, task SG, target-group registration, replace-dead-tasks,
health-check grace period. An arrow from service to task definition reads "runs N copies of".
```

## Cell 12 - Markdown: Concept 2 (Beat 3, isolated demo lead-in)

```markdown
Isolated demo: in isolation, let us show the difference between "register a blueprint" and "run N
copies" with a tiny in-memory model - a function that takes a blueprint dict and a desired count and
returns the list of running copies, replacing any marked dead. No AWS; just the idea of a service.

<!-- on camera: a small pure-Python sketch makes the blueprint-versus-manager split tangible before
the HCL says the same thing. -->
```

## Cell 13 - Code: Concept 2 (Beat 3, isolated demo - bare # None)

```python
# Isolated demo (NOT the app): model a "service" over a "task definition" in plain Python. Given a
# blueprint dict and a desired_count, return a list of that many running copies; add a helper that,
# given some copies marked dead, replaces them so the count is restored. Print the before/after.
# None
```

## Cell 14 - Markdown: Concept 2 (Beat 4, app build lead-in)

```markdown
We already wrote both the task definition and the service into `terraform/ecs_service.tf` in Concept
1. Here we VALIDATE the split is correct: confirm `aws_ecs_task_definition.app` carries the blueprint
fields and `aws_ecs_service.app` carries `desired_count`, the private subnets, the task SG, and the
load-balancer registration that points at the target group we are about to build.

<!-- on camera: re-open ecs_service.tf and read it as two halves - the blueprint half and the manager
half - then run terraform validate to confirm the HCL parses. The target_group_arn reference will be
unresolved until alb.tf exists, which is the next concept. -->
```

## Cell 15 - Code: Concept 2 (Beat 4, app build - bare # None)

```python
# App build: validate the blueprint-vs-manager split in terraform/ecs_service.tf. Read the file back,
# assert it contains aws_ecs_task_definition.app with network_mode awsvpc and image=var.image_uri,
# and aws_ecs_service.app with desired_count=var.desired_count, aws_subnet.private, and
# [aws_security_group.task.id]. Then run terraform fmt and print the result. (validate runs after
# alb.tf exists, in the next concept.)
# None
```

## Cell 16 - Markdown: Concept 3 - The ALB and the dependency gotcha (Beat 1, Problem)

```markdown
## Concept 3: The public door, and why order matters

<!-- on camera: the service references a target group that does not exist yet. Try, in words, to
create the service first and explain the error learners hit constantly: "target group is not yet
attached to a load balancer". That race is the felt pain - the ALB, target group, and listener must
come up in the right order before the service registers. -->

The service wants to register with a target group, but we have not built the ALB, the target group,
or the listener. And there is a trap: if Terraform creates the service before the listener has
attached the target group to the load balancer, the apply fails with "target group is not yet
attached to a load balancer". We need the ALB trio AND the right ordering.
```

## Cell 17 - Markdown: Concept 3 (Beat 2, Diagram)

```markdown
<!-- DIAGRAM: terraform_listener_dependency.mmd -->

The diagram is a small dependency graph: aws_lb.app -> aws_lb_target_group.app ->
aws_lb_listener.http (attaches the TG to the ALB) -> aws_ecs_service.app (the explicit depends_on
edge). A red X marks the bad path "service before the listener" with the "target group is not yet
attached to a load balancer" error. Ordering the service after the listener avoids the race.
```

## Cell 18 - Markdown: Concept 3 (Beat 3, isolated demo lead-in)

```markdown
Isolated demo: the awsvpc rule in isolation. Fargate tasks get their own ENIs, so the target group
must use IP targets, not instance targets. Let us write a tiny check that, given a network mode,
returns the only valid target type - so the rule is concrete before we put it in the HCL.

<!-- on camera: a one-line rule made into a function makes the awsvpc -> target_type ip constraint
stick. -->
```

## Cell 19 - Code: Concept 3 (Beat 3, isolated demo - bare # None)

```python
# Isolated demo (NOT the app): encode the Fargate target-type rule. Write a function that takes a
# network mode and returns the required ALB target_type ("ip" for awsvpc, "instance" otherwise), and
# assert it returns "ip" for "awsvpc". No AWS; just the rule.
# None
```

## Cell 20 - Markdown: Concept 3 (Beat 4, app build lead-in)

```markdown
Now we build the ALB trio in `terraform/alb.tf` and the outputs in `terraform/outputs.tf`. The ALB
lives in `aws_subnet.public` behind `aws_security_group.alb`. The target group uses
`target_type = "ip"` (the awsvpc rule), `var.container_port`, `aws_vpc.main.id`, and a /health check
matching `medassist/health.py`. The listener on port 80 forwards to the target group; the service's
`depends_on = [aws_lb_listener.http]` (already written) closes the ordering. `outputs.tf` exposes
`alb_dns_name`, the production URL.

<!-- on camera: write alb.tf and outputs.tf live, then run terraform validate over the whole stack -
now that the target group exists, the service reference resolves and validate passes. Read out the
alb_dns_name output description: this is the URL Video 8 will open. -->
```

## Cell 21 - Code: Concept 3 (Beat 4, app build - bare # None)

```python
# App build: write terraform/alb.tf (aws_lb.app in aws_subnet.public[*] with
# [aws_security_group.alb.id]; aws_lb_target_group.app with target_type="ip", port=var.container_port,
# vpc_id=aws_vpc.main.id, a /health health_check matcher 200; aws_lb_listener.http on port 80
# forwarding to aws_lb_target_group.app.arn) and terraform/outputs.tf (output alb_dns_name =
# aws_lb.app.dns_name, plus ecs_cluster_name, ecs_service_name, task_definition_arn). Then run
# `terraform fmt` and `terraform validate` over terraform/ and print PASS/FAIL.
# None
```

## Cell 22 - Markdown: Wrap-up and bridge to Video 7

```markdown
## What we built this video

MedAssist now has the three resources that serve the container to the internet:
- `terraform/ecs_service.tf`: `aws_ecs_task_definition.app` (the blueprint) and `aws_ecs_service.app`
  (keeps `var.desired_count` copies alive in the private subnets, registered with the ALB).
- `terraform/alb.tf`: `aws_lb.app`, an IP-target `aws_lb_target_group.app` with a /health check, and
  `aws_lb_listener.http` on port 80; the service waits on the listener via `depends_on`.
- `terraform/outputs.tf`: `alb_dns_name` - the production URL where MedAssist will answer.

`terraform validate` passes over the whole stack. We did NOT apply anything - no AWS resources exist
yet; that is Video 8.

Take-homes (production, beyond the demo):
- For real traffic, raise `var.desired_count` above 1 and spread tasks across AZs; as of Sept 2025
  ECS auto-rebalances eligible services across Availability Zones.
- Tune the rolling-update min/max healthy percent so a deploy never drops below capacity.
- Add a deployment circuit breaker so a bad revision rolls back automatically.
- The container health check (ECS) and the target-group health check (ALB) are two different probes;
  both point at /health here, and the grace period stops the service from killing a still-booting
  task.

Next: Video 7 wires SECRETS and LEAST-PRIVILEGE IAM. The task definition already names
`aws_iam_role.execution`, `aws_iam_role.task`, and the `aws_secretsmanager_secret.openai/.serper`
ARNs as forward references; Video 7 defines them in `terraform/iam.tf` and `terraform/secrets.tf` so
the keys leave the image and the permissions stay tight.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] Setup: Terraform CLI check + the Video 5 stack on disk + terraform init, all runnable
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Every concept has a diagram placeholder (3 concepts, 3 diagrams indexed)
- [ ] Every teaching code cell is a bare `# None` (no leaked solution)
- [ ] Beat 3 is an isolated demo (plain Python, no stack); Beat 4 advances the terraform/ stack
- [ ] Beat 4 references the prior app artifacts by exact name (aws_subnet.private,
      aws_security_group.task/alb, aws_vpc.main, aws_ecs_cluster.main, var.image_uri)
- [ ] app_artifact_in / app_artifact_out stated; before/app == Video 5 after/app recorded
- [ ] Slides outline present (3 groups)
- [ ] No dataset loaded (infra video); assets stay referenced from repo-root assets/, excluded from image
- [ ] All resource arguments match the built reference_app/module8/terraform/ files
- [ ] Recording timing reasonable for one video (~38 min)
- [ ] Bridges to Video 7 (secrets + IAM) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/elasticloadbalancing/userguide/... (AWS ECS network load balancer /
   target group docs, via wsk serper) - for services whose tasks use the awsvpc network mode, the
   target group MUST use `ip` as the target type, not `instance`. This validates `alb.tf`
   `target_type = "ip"` for the Fargate service.
2. https://stackoverflow.com (ECS target type ip vs bridge network mode, via wsk serper) - confirms
   awsvpc (required for Fargate launch type) forces IP target type; instance targets are incompatible.
3. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/healthcheck.html (Determine ECS task
   health using container health checks, via wsk serper) - the container healthCheck `startPeriod` is
   a grace period letting the container bootstrap before failed checks count, separate from the ALB
   target-group check. Validates the `healthCheck` block (startPeriod 60) plus the service-level
   `health_check_grace_period_seconds = 90`.
4. https://stackoverflow.com (Failing to associate load balancer with target group, via wsk serper) -
   creating the ECS service before the listener attaches the target group to the ALB raises "target
   group is not yet attached to a load balancer". Validates `aws_ecs_service.app`
   `depends_on = [aws_lb_listener.http]` and the listener-dependency diagram.
5. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/... (Balancing an ECS service across
   Availability Zones, via wsk serper) - starting September 5, 2025 ECS enables Availability Zone
   rebalancing for eligible services. Validates the take-home about raising desired_count and
   spreading across AZs in production (the demo uses desired_count 1 for cost).
6. https://www.oneuptime.com/blog/post/... (How to Create ECS Services with Load Balancer in
   Terraform, via wsk serper) - confirms the canonical Terraform shape: build the ALB, target group,
   listener, then the ECS service registered with the target group; matches alb.tf + ecs_service.tf.
