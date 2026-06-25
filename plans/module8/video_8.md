# Module 8 Video 8: terraform apply and Go Live - Build Plan

> Title (recording): "terraform apply and Go Live"
> Slug: apply-and-go-live
> sub_folders: [slides]   (slides + a live terminal/browser demo; NO app delta, NO concept notebook, no after/ side)

## Context

By the end of Video 7, the ENTIRE MedAssist production stack exists as Terraform code but NOTHING is
running in the cloud yet. The inherited finished prior-module app is the bot's brain, untouched: the
two-agent chatbot plus researcher (`agents/medassist.py` `build_medassist()`, `agents/researcher.py`
`build_researcher()` / `research()`), the integrated agent graph (`agent/graph.py` `build_agent()`),
RAG, specialists, memory, guardrails, the `observability/trace.py` `trace` hook (and the optional
`observability/langfuse_audit.py` `audit_handler()` if Module 6.5 is included), and the Gradio front
door `app.py` (which imports `medassist.app.respond` by exact name and serves the SAME chat window the
course has shown since Module 1). Module 8 has wrapped that app in deploy artifacts: a `Dockerfile`
and `.dockerignore` (v2) plus `medassist/health.py` `HEALTH_PATH` / `health_status()` / `mount_health()`
(v2), the `deploy/build_and_push.sh` ECR push script (v3), and the full `terraform/` project: the
provider, backend, and variables (v4), the VPC and ECS cluster (v5), the task definition, service, and
ALB (v6), and Secrets Manager plus the two least-privilege IAM roles (v7).

The felt pain at the start of this video: we have written ALL of the code, but the code is not the
product. A folder of `.tf` files is a promise, not a running system. A patient still cannot type a
question into a production URL. There is no proof the pieces fit together until we actually create
them. Worse, the parts that break only break at apply time: the execution role might be missing one
permission, the private subnets might have no route to pull the image, the ALB target group might
never see a healthy task. The plan looks fine on paper; reality is the test.

This video is where the whole environment comes up FROM CODE. It writes no new HCL. Its single job is
to RUN the stack with the house-rule discipline: `terraform init` (wiring the remote S3 backend),
`terraform plan -out terraform_plans/{datetime}.tfplan` (review the diff, the safety gate), then
`terraform apply terraform_plans/{datetime}.tfplan` (apply the SAVED plan, never a bare apply). After
apply, the `alb_dns_name` output is the live URL, the ECS service rolls to a steady healthy
`desired_count`, the ALB health check on `/health` passes, and opening the URL serves the production
Gradio MedAssist. The same app, now in the cloud.

The key insight the learner leaves with: infrastructure as code is only real once you apply it, and a
disciplined plan-review-then-apply-a-saved-plan flow is what makes "go live" boring and safe instead
of a click-and-pray. The plan diff is the thing you actually read; the saved plan is the thing you
actually apply; the steady, healthy service behind a reachable URL is the thing that proves the whole
stack (network, cluster, task, ALB, secrets, roles) fits together. This matches DoD rows V8.1 (the
init / plan-to-saved-file / apply-the-saved-file flow), V8.2 (after apply, `alb_dns_name` is live and
the service is steady and healthy), V8.3 (the offline smoke asserting the apply targets a saved
`terraform_plans/*.tfplan`), and V8.4 (the manual on-camera check that the ALB URL serves the app).

The learner should FEEL the gap first: at the end of Video 7 we proudly have a complete `terraform/`
directory, `terraform validate` is green, and yet nothing answers a question in the cloud. Ask "is it
live?" and the honest answer is "no, we have only described it." This video gives the other answer:
we apply, we watch it converge, and we hit the URL.

**Coordination with Video 7 (continuity)**: Video 8 adds NO code. Module 8's app dir is the finished
prior-module app plus the deploy artifacts that videos 2 to 7 added; `before/app` of this video equals
the finished Video 7 `after/app`, byte-for-byte, and because this video changes no files, `after/app`
equals `before/app`. The continuity gate is satisfied: `app_artifact_in` equals the finished Video 7
deploy state (the Dockerfile, the push script, and the complete `terraform/` HCL: `provider.tf`,
`backend.tf`, `variables.tf`, `vpc.tf`, `ecs_cluster.tf`, `ecs_service.tf`, `alb.tf`, `secrets.tf`,
`iam.tf`, `outputs.tf`) plus the inherited brain, and `app_artifact_out` is identical (no delta). This
matches DoD Video 8: "No new HCL files; this video RUNS the stack."

**Coordination with Video 9 (grafana-monitoring)**: This video hands forward a LIVE stack: a running
ECS service behind a reachable ALB URL, emitting CloudWatch logs and metrics. Video 9 adds
`terraform/monitoring.tf` (the CloudWatch log group plus metrics and the Grafana wiring) on top of the
live service this video stands up, so the dashboards in Video 9 have real traffic to show. Nothing
here is a code dependency Video 9 imports; what carries forward is the running stack and its outputs
(`alb_dns_name`, `ecs_cluster_name`, `ecs_service_name`, `task_definition_arn`) that Video 9's
monitoring observes and Video 10's operations act on.

**Key decisions:**
- **Environment**: this video runs in a TERMINAL against a real AWS account plus a browser, NOT Colab.
  The course default (local laptop plus Google Colab) does not apply to a deploy/apply video. The
  tools are the Terraform CLI, the AWS CLI, and a web browser. AWS credentials and a pre-created
  Terraform state bucket are the prerequisites (the bucket is created out of band, the chicken-and-egg
  of state storing the bucket that stores state). No Colab, no `!pip install`, no `getpass`.
- **LLM**: OpenAI gpt-4o-mini is the main-track model, routed through LiteLLM (inherited). Not changed
  or called by the deploy flow itself; it is what the CONTAINER calls once a task is live, reading
  `OPENAI_API_KEY` injected from Secrets Manager by the execution role (v7). Named only to explain
  what the live task does, not re-implemented here.
- **Library / tool choices**: NO new library is added this video. The tools are Terraform (validated:
  `terraform init` wires the remote backend, `terraform plan -out <file>` writes a saved plan,
  `terraform apply <file>` applies that saved plan), the AWS CLI (validated: `aws ecs
  describe-services` and `aws ecs wait services-stable` to confirm the rollout reaches a steady,
  healthy state), and the browser (open the `alb_dns_name`). The deck NAMES this so the learner hears
  that nothing new is installed, only RUN.
- **Dataset / source choices**: none loaded. The MedQA corpus (the HF mirror `MedRAG/textbooks`,
  referenced from repo-root `assets/medical_textbooks/`) is the same corpus the live task's RAG reaches
  in the container; it is excluded from the image by `.dockerignore` (v2) and is named only as what the
  running container retrieves over, not copied or loaded here.
- **App artifact**: carried IN = the finished Video 7 deploy state plus the inherited brain (see App
  Delta for the exact list); produced OUT = IDENTICAL (no app delta; this video runs the existing HCL).
  What this video PRODUCES is not code, it is a running cloud stack and the `alb_dns_name` URL.
- **Diagram index** (one concept, taught with two diagrams):
  - Diagram slug: `plan_apply_go_live_flow.mmd`
  - Diagram path: `plans/module8/video_8/diagrams/plan_apply_go_live_flow.mmd`
  - Description: The house-rule go-live flow as a left-to-right pipeline with the safety gate called
    out. Box 1 "terraform init" annotated "wires the remote S3 backend (use_lockfile, native state
    lock) via -backend-config bucket/key/region; idempotent." Arrow to Box 2 "terraform plan -out
    terraform_plans/{datetime}.tfplan" annotated "computes the diff against current (empty) state;
    WRITES the plan to a saved file." A prominent diamond gate between Box 2 and Box 3 labelled
    "REVIEW THE DIFF" with the summary line "N to add, 0 to change, 0 to destroy" and a caption "this
    is the thing you actually read; refuse to apply a surprising diff." Arrow to Box 3 "terraform apply
    terraform_plans/{datetime}.tfplan" annotated "applies the EXACT saved file, never a bare apply
    (HOUSE RULE)." Arrow to a final node "stack live" listing the outputs that appear: `alb_dns_name`,
    `ecs_cluster_name`, `ecs_service_name`, `task_definition_arn`. A red side-note box labelled "what
    this flow PREVENTS" lists "apply something you did not review" and "apply something different from
    what you planned." A small footnote: "terraform destroy is NEVER run by automation (v10 documents
    it; a human runs it)." This is the first teaching device of the video.
  - Diagram slug: `apply_to_steady_state.mmd`
  - Diagram path: `plans/module8/video_8/diagrams/apply_to_steady_state.mmd`
  - Description: What "go live" looks like AFTER apply, as a convergence timeline plus the request
    topology. TOP HALF, a left-to-right convergence strip: "apply creates resources" -> "ECS service
    desired_count = 1, task launches in a PRIVATE subnet" -> "execution role pulls the image from ECR
    and the secrets from Secrets Manager (valueFrom ARNs)" -> "container starts, Gradio binds
    0.0.0.0:7860, /health returns 200" -> "ALB target group marks the task HEALTHY (2 healthy checks)"
    -> "deployments.rolloutState = COMPLETED, service is STEADY" with a note "health_check_grace_period
    = 90s lets the task start before the service judges it; confirm with aws ecs wait services-stable."
    BOTTOM HALF, the live request path once steady: "learner browser" -> "ALB (public subnets, :80
    listener)" -> "target group (IP targets, awsvpc ENIs)" -> "ECS task (the container, port 7860, the
    inherited Gradio MedAssist)" -> "OpenAI via LiteLLM (key from Secrets Manager) and RAG over the
    corpus" -> "answer back to the browser." A caption ties them: "the SAME chat window since Module 1,
    now reachable at alb_dns_name." A small troubleshooting tag near the convergence strip: "task stuck
    PENDING / stopped at start? it is almost always the execution role (GetSecretValue / ECR pull) or
    private-subnet egress, which is exactly why v5 and v7 exist." This is the second teaching device of
    the video.

## App Delta

This video has NO `app` sub-folder change. It is the apply / go-live video for Module 8: it RUNS the
Terraform that videos 4 to 7 wrote and serves the container that videos 2 to 3 built and pushed. The
no-delta case is recorded here explicitly so the continuity gate has an answer rather than an omission.
This matches DoD Video 8: "No new HCL files; this video RUNS the stack."

What `before/app/` already contains (== finished Video 7 `after/app/`, byte-for-byte):
- The inherited bot brain, UNCHANGED: `medassist/agents/medassist.py` `build_medassist()`,
  `medassist/agents/researcher.py` `build_researcher()` / `research()`, `medassist/agent/graph.py`
  `build_agent()`, `medassist/observability/trace.py` `trace` (and `observability/langfuse_audit.py`
  `audit_handler()` if Module 6.5 is included), RAG, specialists, memory, guardrails, and `config`
  (which reads keys from the environment / Secrets Manager).
- The Gradio front door `app.py` (imports `medassist.app.respond` by exact name; serves the same chat
  window since Module 1; now the container's `CMD`).
- The deploy artifacts added in videos 2 to 7:
  - `Dockerfile` and `.dockerignore` (v2; the image, `EXPOSE 7860`, `ENV GRADIO_SERVER_NAME=0.0.0.0`).
  - `medassist/health.py` `HEALTH_PATH` (`/health`), `health_status()`, `mount_health()` (v2; the ALB
    target-group health-check path).
  - `deploy/build_and_push.sh` (v3; create the ECR repo, login, build, tag a VERSIONED image, push).
  - `terraform/provider.tf`, `terraform/backend.tf` (S3 remote state, `use_lockfile`),
    `terraform/variables.tf` (`image_uri`, `aws_region`, `project_name`, `container_port` = 7860,
    `desired_count`, sizing) (v4).
  - `terraform/vpc.tf` (VPC, public and private subnets across AZs, the ALB SG and the task SG),
    `terraform/ecs_cluster.tf` (`aws_ecs_cluster.main`) (v5).
  - `terraform/ecs_service.tf` (`aws_ecs_task_definition.app` running `var.image_uri` on port 7860 with
    the awslogs config and the container health check; `aws_ecs_service.app` with
    `desired_count = var.desired_count`, `health_check_grace_period_seconds = 90`, the private subnets,
    the task SG, and the target-group registration, `depends_on = [aws_lb_listener.http]`),
    `terraform/alb.tf` (`aws_lb.app` in the public subnets, `aws_lb_target_group.app` with
    `target_type = "ip"` and the `/health` check, `aws_lb_listener.http` on port 80),
    `terraform/outputs.tf` (`alb_dns_name`, `ecs_cluster_name`, `ecs_service_name`,
    `task_definition_arn`) (v6).
  - `terraform/secrets.tf` (`aws_secretsmanager_secret.openai`, `aws_secretsmanager_secret.serper`),
    `terraform/iam.tf` (the distinct `aws_iam_role.execution` and `aws_iam_role.task`, least privilege)
    (v7).
  - `terraform/RUNBOOK.md` (the go-live and ops runbook; the v8 go-live section is what this video
    walks through), `terraform/terraform_plans/` (gitignored; where the saved tfplan is written).

What `after/app/` must add this video:
- Nothing. `after/app/` equals `before/app/` equals the finished Video 7 app. This video does not edit
  any file; it RUNS the existing HCL. The artifact it produces is a live cloud stack and the
  `alb_dns_name` URL, not source code. (The only files that would change on a real run are the gitignored
  `terraform/terraform_plans/{datetime}.tfplan` saved plan and the REMOTE S3 state, neither of which is
  part of the committed app.)

- **app_artifact_in** = the finished Video 7 deploy state plus the inherited brain: [`build_medassist`,
  `build_researcher`, `research`, `build_agent`, `trace`, (`audit_handler`), `app.py` (`respond`),
  `config`, `Dockerfile`, `.dockerignore`, `medassist/health.py` (`HEALTH_PATH`, `health_status`,
  `mount_health`), `deploy/build_and_push.sh`, `terraform/provider.tf`, `terraform/backend.tf`,
  `terraform/variables.tf`, `terraform/vpc.tf`, `terraform/ecs_cluster.tf`, `terraform/ecs_service.tf`
  (`aws_ecs_task_definition.app`, `aws_ecs_service.app`), `terraform/alb.tf` (`aws_lb.app`,
  `aws_lb_target_group.app`, `aws_lb_listener.http`), `terraform/secrets.tf`, `terraform/iam.tf`
  (`aws_iam_role.execution`, `aws_iam_role.task`), `terraform/outputs.tf` (`alb_dns_name`,
  `ecs_cluster_name`, `ecs_service_name`, `task_definition_arn`), `terraform/RUNBOOK.md`].
- **app_artifact_out** = IDENTICAL to app_artifact_in (no delta; this video runs the existing HCL). The
  RUNTIME artifact produced is the live stack reachable at `alb_dns_name`, the steady healthy ECS
  service, and the saved `terraform_plans/{datetime}.tfplan` (gitignored). DoD V8.3 is the offline
  smoke that the documented apply targets a saved plan file; DoD V8.2 and V8.4 are the on-camera live
  checks (the URL serves the app, the service is steady and healthy).

(This is the apply/go-live case: a deploy video with no concept notebook and no app code change. Its
teaching is carried by the slides plus a live terminal-and-browser walkthrough. sub_folders = [slides].
Because there is no `notebooks` sub-folder, the 4-beat arc, the bare `# None` rule, and Beat 4
app-continuity apply vacuously; the concept arc is carried by the deck below.)

## Slides Outline

BEFORE-side concept deck (`module_8/video_8/before/slides/`), presented on camera, then followed by a
live terminal-and-browser demo of the actual go-live. There is no after/slides. One concept ("a
complete `terraform/` directory is a promise, not a product; going live is a disciplined
init -> plan-to-a-saved-file -> review-the-diff -> apply-the-saved-file flow, after which the service
converges to steady and healthy and the ALB URL serves the app"), taught with the two diagrams above.
The deck is short (~13 slides) because it is a concept-plus-demo video: it frames the felt problem,
delivers the two diagrams, walks the exact commands and what to look for, then hands off to the live
terminal. Full slide content, slide by slide, is below (this is the descriptive content `/build-video`
turns into the HTML deck; do not re-outline, build these slides).

### Slide 1 - Title and hook
- Title: "terraform apply and Go Live"
- Body: "We have written every line of the stack. The provider, the network, the cluster, the task,
  the service, the load balancer, the secrets, the roles, all of it in terraform validate is green.
  And yet nobody can use MedAssist in the cloud, because writing the code is not running the code. In
  this video we cross that line. We init the backend, we plan and read the diff, we apply the saved
  plan, and we watch the whole environment come up from code until the load balancer URL answers a
  medical question. The same chat window since Module 1, now live on AWS."
- Visual: the complete `terraform/` file tree on the left (provider, backend, variables, vpc, cluster,
  service, alb, secrets, iam, outputs) with a grey "described, not running" tag, and the empty cloud on
  the right with a faded "?" where the running app should be. No diagram (the diagrams are Slides 7 and
  8).

### Slide 2 - Where we are in Module 8
- Title: "Seven videos of code, now we run it"
- Body (three short lines):
  - "Videos 2 to 3: the container and the pushed image (Docker, ECR)."
  - "Videos 4 to 7: the whole stack as Terraform (network, cluster, service, ALB, secrets, IAM)."
  - "Video 8: apply it. The environment comes up from code and MedAssist goes live behind the ALB."
- Visual: a Module 8 progress strip (v2 to v7 boxes filled, v8 box highlighted and labelled "go
  live"). No new diagram (callback only).

### Slide 3 - The problem, felt: a folder of .tf files is not a product
- Title: "A complete stack that runs nowhere"
- Body: "Here is the uncomfortable truth at the end of Video 7. We have a beautiful terraform/
  directory. terraform validate passes. terraform fmt is clean. And a patient still cannot ask MedAssist
  a question in the cloud, because none of it exists yet. The code DESCRIBES a VPC, a cluster, a task, a
  load balancer. It has not CREATED any of them. Infrastructure as code is only real once you apply it."
- Visual: a split image, LEFT the green `terraform validate` output over the file tree, RIGHT a browser
  at a made-up URL showing a connection error, with a big "not live" stamp. No diagram yet.
- On-camera note: keep this felt. The learner has written all this HCL and should feel the gap between
  "it validates" and "it runs."

### Slide 4 - The problem, felt: the parts only prove they fit at apply time
- Title: "The diff between paper and reality"
- Body: "It is not just that nothing is running. Some problems only show up when you actually apply.
  The execution role might be missing one permission and the task cannot pull its secret. The private
  subnets might have no route out and the image never pulls. The target group might never see a healthy
  task. Each file looked fine alone. Whether the network, the cluster, the task, the ALB, the secrets,
  and the roles actually fit together is something only the apply, and the service reaching a steady,
  healthy state, can prove."
- Visual: three small red vignettes, "execution role short one permission", "private subnet no egress",
  "target group sees no healthy task", each tagged with the video that defined that piece (v7, v5, v6).
  No diagram yet.
- On-camera note: name this as why go-live is the real integration test of Module 8; it motivates
  watching the service converge, not just running apply and walking away.

### Slide 5 - Naming the discipline: plan, review, apply a saved plan
- Title: "Going live is a discipline, not a button"
- Body: "There is a right way to do this and it has a name in our house rules. You do not run a bare
  terraform apply and hope. You run terraform plan and you WRITE the plan to a saved file. You READ the
  diff, how many resources to add, change, and destroy. Then you apply that EXACT saved file. The plan
  you reviewed is the plan you apply, byte for byte. That one habit is the difference between a calm
  go-live and a click-and-pray that destroys something you did not mean to."
- Visual: a clean definition card, "go-live discipline: plan to a saved file -> review the diff ->
  apply the saved file (never a bare apply)." No diagram (the flow diagram is Slide 7).
- On-camera note: this is the hinge of the video. Say the house rule out loud: plan to a saved file,
  apply the saved file.

### Slide 6 - First, init: wiring the remote backend
- Title: "terraform init: wire the remote state"
- Body: "Before any apply we init. Our state lives remotely in an S3 bucket with native state locking,
  use_lockfile, so the stack can be operated from any machine and two people cannot apply at once. The
  bucket itself is created once, out of band, the chicken-and-egg of state storing the bucket that
  stores state, so init takes the real bucket, key, and region as -backend-config flags. Init is
  idempotent: safe to run again, it just confirms the backend and downloads the providers."
- Visual: the exact init command with the three -backend-config flags (bucket, key, region) over a
  small "remote state on S3, native lock" badge. No diagram (the flow diagram is Slide 7).
- On-camera note: explain partial backend config (the bucket/key/region are intentionally not committed
  in backend.tf; they are passed at init), so the learner is not confused that backend.tf looks empty.

### Slide 7 - The first diagram: the go-live flow
- Title: "init, plan to a file, review, apply the file"
- Body: "Here is the whole go-live in one picture. init wires the backend. plan computes the diff and
  writes it to a saved tfplan file with a timestamp. Then the gate: we READ the diff, expecting all
  additions and zero destroys on a first go-live. Only then do we apply that exact saved file. Out come
  the outputs, the ALB DNS name and the cluster and service names. This flow is built to prevent two
  things: applying something you did not review, and applying something different from what you
  planned."
- Visual: THE first diagram of this video.
  - `<!-- DIAGRAM: plan_apply_go_live_flow -->`
  - [View diagram](video_8/diagrams/plan_apply_go_live_flow.mmd)
  - This is the first primary teaching device. A left-to-right pipeline: init -> plan -out
    terraform_plans/{datetime}.tfplan -> a REVIEW THE DIFF gate ("N to add, 0 to change, 0 to destroy")
    -> apply terraform_plans/{datetime}.tfplan -> stack live with the outputs, plus a "what this
    prevents" side-note and the "destroy is never run by automation" footnote. Full description in the
    Diagram index above.
- On-camera note: point at the saved-file box and the apply box and stress they reference the SAME
  file; that is the house rule made visual.

### Slide 8 - The second diagram: apply to a steady, healthy service
- Title: "From apply to a URL that answers"
- Body: "Apply is not instant. Watch it converge. The service launches one task in a private subnet.
  The execution role pulls the image from ECR and the secrets from Secrets Manager. The container
  starts, Gradio binds, /health returns 200. The ALB target group marks the task healthy. The
  deployment reaches rolloutState COMPLETED and the service is steady. The grace period gives the task
  time to start before the service judges it. Now the request path is live: browser to ALB to target
  group to the task to OpenAI and the corpus and back. The same chat window since Module 1, at a real
  URL."
- Visual: THE second diagram of this video.
  - `<!-- DIAGRAM: apply_to_steady_state -->`
  - [View diagram](video_8/diagrams/apply_to_steady_state.mmd)
  - This is the second primary teaching device. Top: the convergence strip from apply to steady,
    healthy (task launch, execution-role pull, container start, /health 200, target group healthy,
    rolloutState COMPLETED) with the grace-period and wait services-stable notes; bottom: the live
    request topology (browser -> ALB -> target group -> task -> OpenAI via LiteLLM plus RAG -> back),
    with the "task stuck PENDING is almost always the execution role or private-subnet egress"
    troubleshooting tag. Full description in the Diagram index above.
- On-camera note: walk the top strip slowly; the point is that go-live is a CONVERGENCE you watch, not
  a single instant.

### Slide 9 - The commands, in order
- Title: "The exact go-live commands"
- Body: "Here is the runbook flow we are about to run live. init with the backend config. plan with the
  image URI variable, writing to a timestamped tfplan under terraform_plans. read the diff. apply that
  exact tfplan. Then terraform output alb_dns_name for the URL. We confirm convergence with aws ecs
  wait services-stable and aws ecs describe-services, checking the deployment rolloutState and the
  running count. These are the same commands written in terraform/RUNBOOK.md, the go-live section."
- Visual: a numbered command list (init -backend-config..., plan -out terraform_plans/$(date...).tfplan
  -var image_uri=..., review, apply terraform_plans/<that-file>.tfplan, output alb_dns_name, aws ecs
  wait services-stable), each line tagged to the RUNBOOK. No new diagram (a labelled list; the diagrams
  are Slides 7 and 8).
- On-camera note: point out the -var image_uri is the versioned image from v3, so go-live pins an exact
  image, never latest.

### Slide 10 - Reading the plan diff: the safety gate
- Title: "What to look for in the diff"
- Body: "Before we apply, we actually read what plan tells us. On a first go-live we expect a summary of
  N resources to ADD, zero to change, zero to destroy. We scan for the big ones, the VPC and subnets,
  the cluster, the task definition, the service, the ALB and its target group and listener, the two IAM
  roles, the secrets. If the diff says it will DESTROY something on a first apply, stop, that is a
  surprise and surprises do not get applied. The diff is the contract you sign before you go live."
- Visual: a mock plan summary panel, "Plan: 22 to add, 0 to change, 0 to destroy", with a green check
  and a callout list of the expected additions, and a small red "if you see destroy on a first apply,
  STOP" banner. No new diagram (a labelled panel).
- On-camera note: this is the v8.1 / house-rule moment, reading the diff is non-negotiable; the saved
  plan makes the read meaningful because you apply exactly what you read.

### Slide 11 - Go live, then prove it in the browser
- Title: "Open the URL: the same app, now in the cloud"
- Body: "Apply finishes, the service goes steady and healthy, and terraform output alb_dns_name gives us
  the URL. We open it in a browser and there it is, the production MedAssist, the same Gradio chat we
  have used the whole course. We ask a medical question and it answers, grounded on the corpus, the
  model called via the key that came from Secrets Manager, not from any file. This is the moment the
  promise of Video 7 becomes a product."
- Visual: a browser at the alb_dns_name URL showing the MedAssist chat answering a plain medical
  question, with a small "served from ECS Fargate behind the ALB" caption. No new diagram (a screenshot
  mock).
- On-camera note: this is V8.4, the manual check; emphasize that the answer is identical to the laptop
  app because the BRAIN is unchanged, only the deployment is new.

### Slide 12 - Honest note: it is live, so it is billing (and house rules hold)
- Title: "Live means running, and running costs money"
- Body: "Two honest notes. First, the moment apply succeeds the stack is real and it is billing, the
  ALB and the Fargate task and the NAT path cost money every hour they run, so a real go-live comes
  with a teardown plan, which is exactly the next operations video. Second, the house rules still hold
  even now that we are live: every apply targets a SAVED plan, never a bare apply, and we NEVER run
  terraform destroy from automation and NEVER delete the state. The teardown video documents destroy;
  a human runs it."
- Visual: a small two-row table, "go-live gives you -> a reachable, real production stack" and "go-live
  owes you -> a teardown plan and the house-rule discipline (saved-plan apply, no automated destroy, no
  state deletion)", with a "live = billing" tag. No new diagram.
- On-camera note: keep it honest; this sets up v9 (watch it) and v10 (update, roll back, tear down).

### Slide 13 - Where we go next
- Title: "Next: watch it with Grafana"
- Body: "MedAssist is live behind the load balancer. But live is not the same as observed. We cannot
  yet see how fast it answers, how often it errors, or what it costs. In the next video we add the
  monitoring stack, CloudWatch metrics and logs feeding Grafana dashboards for latency, error rate, and
  cost, with a couple of alerts, so that when we run the probe set against production we can watch it
  land in real time. First we made it live; next we make it observable."
- Visual: the apply_to_steady_state diagram with a "you are here: it is live" marker on the steady-state
  node and an arrow to a faded Grafana dashboard labelled "Video 9: monitoring". No new diagram
  (callback to the Slide 8 diagram).

## Deliverables

- **Before slides (HTML deck)**: `module_8/video_8/before/slides/` (the ~13-slide concept-plus-demo
  deck above; before side only, no after/slides)
- **Diagram 1**: `plans/module8/video_8/diagrams/plan_apply_go_live_flow.mmd` (built by
  `/build-diagrams` from the Diagram index, rendered to PNG for the deck)
- **Diagram 2**: `plans/module8/video_8/diagrams/apply_to_steady_state.mmd` (built by `/build-diagrams`
  from the Diagram index, rendered to PNG for the deck)

(Omitted, by design, because this video does not use them: before/app, after/app, before/notebooks,
after/notebooks. This is the slides-plus-live-demo go-live video; the app is unchanged from finished
Video 7, and the teaching code is run live in a terminal, not filled in a notebook.)

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Slides 1 to 2: hook, where we are in Module 8 | 3 min | Slides (presented) |
| Slides 3 to 5: the problem felt (validated is not live) and naming the discipline | 5 min | Slides (presented) |
| Slides 6 to 8: init, the two diagrams (go-live flow, apply to steady state) | 8 min | Slides + 2 diagrams |
| Slides 9 to 11: the exact commands, reading the diff, then go live | 6 min | Slides + live terminal/browser demo |
| Slides 12 to 13: honest cost/teardown note, bridge to Video 9 | 3 min | Slides (presented) |
| **Total** | **~25 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content

Not applicable. This is a slides-plus-live-demo go-live video: sub_folders = [slides]. There is no
concept notebook for Video 8 (no before/notebooks, no after/notebooks), so there are no cells, no
`# None` teaching cells, and no 4-beat concept arc in notebook form. The teaching is carried by the two
diagrams (the plan-apply-go-live flow, Slide 7; the apply-to-steady-state convergence and live request
topology, Slide 8), both indexed in the Context section, plus a live terminal-and-browser walkthrough of
the exact RUNBOOK commands. The 4-beat arc, the bare `# None` rule, and Beat 4 app-continuity all apply
only when `notebooks` is a declared sub-folder, which it is not here. This video adds NO code; it RUNS
the HCL that videos 4 to 7 wrote against the image videos 2 to 3 built. The next Module 8 video that
ships code is Video 9 (grafana-monitoring), which adds `terraform/monitoring.tf` on top of the live
stack this video stands up.

# VERIFICATION CHECKLIST

- [ ] Video title and learning objective clear: a complete terraform/ directory is a promise, not a
      product; go-live is a disciplined init -> plan-to-a-saved-file -> review-the-diff ->
      apply-the-saved-file flow, after which the service converges to steady and healthy and the ALB URL
      serves the app (slides-plus-live-demo video).
- [ ] sub_folders declared = [slides]; before/app, after/app, before/notebooks, after/notebooks
      correctly omitted (no app delta, no concept notebook; the apply is run live in a terminal).
- [ ] App Delta section present and states app_artifact_in == app_artifact_out (no delta), naming the
      finished Video 7 deploy state (the Dockerfile, the push script, the full terraform/ HCL by exact
      file/resource name) plus the inherited brain; matches DoD Video 8 ("No new HCL files; this video
      RUNS the stack").
- [ ] before/app == prior after/app continuity recorded: before/app of Video 8 equals the finished
      Video 7 after/app byte-for-byte; this video changes no files, so after/app == before/app.
- [ ] Slides Outline present with full slide-by-slide content (13 slides), not just an outline.
- [ ] Exactly two diagrams, each indexed in Context with all three fields (slug, path, description):
      plan_apply_go_live_flow.mmd and apply_to_steady_state.mmd, both under
      plans/module8/video_8/diagrams/.
- [ ] The two `<!-- DIAGRAM: -->` placeholders (Slides 7 and 8) match the two diagram-index entries
      (2 placeholders, 2 indexed diagrams).
- [ ] Diagram 1 shows the house-rule flow (init -> plan -out terraform_plans/{datetime}.tfplan ->
      REVIEW THE DIFF gate -> apply the SAVED file -> stack live with outputs) with the "never a bare
      apply" and "destroy is never automated" notes; Diagram 2 shows the convergence to a steady,
      healthy service AND the live request topology (browser -> ALB -> target group -> task -> OpenAI +
      RAG -> back).
- [ ] Problem-first framing present: terraform validate is green yet nothing is live (Slide 3), and the
      parts only prove they fit at apply time (Slide 4); the gap is felt before the apply discipline is
      introduced.
- [ ] The house-rule go-live discipline named explicitly (Slide 5) and the exact commands shown in
      order (Slide 9: init -backend-config..., plan -out terraform_plans/$(date...).tfplan -var
      image_uri=..., review, apply terraform_plans/<that-file>.tfplan, output alb_dns_name, aws ecs wait
      services-stable), matching terraform/RUNBOOK.md.
- [ ] Reading the plan diff is taught as the safety gate (Slide 10: expect N to add, 0 to change, 0 to
      destroy on a first go-live; stop on a surprise destroy) and the live browser check is shown
      (Slide 11: open alb_dns_name, the same MedAssist chat answers a medical question).
- [ ] DoD rows covered and named: V8.1 (init / plan-to-saved-file / apply-the-saved-file flow), V8.2
      (after apply alb_dns_name is the live URL and the service is steady/healthy), V8.3 (offline smoke
      asserts the apply targets a saved terraform_plans/*.tfplan), V8.4 (manual: the ALB URL serves the
      app and answers correctly).
- [ ] House rules stated and held: every apply targets a SAVED plan (never a bare apply); the build
      NEVER runs terraform destroy and NEVER deletes any .tfstate (the teardown is documented in v10, a
      human runs it).
- [ ] Honest cost caveat present: live means billing (ALB, Fargate task, NAT), which is why v10 covers
      teardown (Slide 12).
- [ ] Inherited symbols named by exact name where referenced (build_medassist, build_researcher /
      research, build_agent, trace, optional audit_handler, app.py respond, config) and the deploy
      artifacts by exact file/resource name (Dockerfile, deploy/build_and_push.sh, terraform/*.tf,
      aws_lb.app, aws_ecs_service.app, aws_iam_role.execution / .task, alb_dns_name); the bot's brain is
      UNCHANGED (Module 8 deploys, it does not edit the brain).
- [ ] Medical scope framed as informational, not diagnostic; the live browser check uses a plain
      medical question and notes the answer is identical to the laptop app because the brain is unchanged.
- [ ] Stack named matches the manifest and the DoD (no NEW library; the tools are Terraform, the AWS
      CLI, and the browser; OpenAI gpt-4o-mini via LiteLLM is what the live container calls, key from
      Secrets Manager); backend uses S3-native use_lockfile (the current best practice) not the
      deprecated DynamoDB lock; no SageMaker / get_execution_role here.
- [ ] No branding: no external training-company names appear anywhere in the slide content.
- [ ] Recording timing reasonable for one video (~25 min, within 20 to 40 for a concept-plus-demo
      go-live video).
- [ ] Wrap-up bridges to Video 9 (monitoring with Grafana: make the live stack observable).
- [ ] AI-tells clean: plain ASCII, no em or en dashes, no Unicode multiplication, no bare separators in
      authored prose.

# RESEARCH VALIDATED (June 2026)

1. https://developer.hashicorp.com/terraform/cli/commands/plan
   - terraform plan computes a diff between the desired configuration and the current state and can
   write the result to a saved plan file with -out; that saved file is the exact set of changes apply
   will make. Grounds the house-rule go-live flow (plan -out terraform_plans/{datetime}.tfplan, then
   apply that file) on Slides 5 to 7, 9, and 10 and DoD V8.1 / V8.3.
2. https://blog.stackademic.com/partial-backend-terraform-101-... (Partial Backend Terraform 101)
   - the S3 backend can be partially configured: the bucket, key, and region are supplied at
   terraform init time via -backend-config flags rather than committed in backend.tf, which is the
   pattern used when the state bucket is created out of band. Grounds Slide 6 (init wires the remote
   backend with -backend-config bucket/key/region) and the backend.tf "supplied at init" note.
3. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ (ECS service deployment / desiredCount)
   - an ECS service keeps desiredCount tasks running and a deployment is complete when its
   deployments.rolloutState reaches COMPLETED and the running count matches desired; a
   health_check_grace_period lets a task start before the service judges it unhealthy. Grounds the
   apply-to-steady-state convergence (Slide 8) and DoD V8.2 (the service reaches a steady, healthy
   desired count).
4. https://awscli.amazonaws.com/v2/documentation/api/latest/reference/ecs/wait/services-stable.html
   - aws ecs wait services-stable pauses until the specified service is stable (the running count
   matches desired and the deployment has settled), and aws ecs describe-services reports
   deployments.rolloutState; these confirm a go-live reached steady state. Grounds the on-camera
   verification commands on Slides 8 and 9.
5. https://controlmonkey.io/blog/terraform-plan/ (Terraform Plan Made Simple)
   - terraform plan is the guardrail between code and live infrastructure; you read the add/change/
   destroy summary before applying, and an unexpected destroy on what should be a create is a signal to
   stop. Grounds the "read the diff" safety gate on Slides 5, 7, and 10 (expect N to add, 0 to change,
   0 to destroy on a first go-live; stop on a surprise destroy).
6. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_execution_IAM_role.html
   - the ECS task EXECUTION role is what pulls the container image from ECR and injects secrets from
   Secrets Manager (GetSecretValue) at task start; a task stuck in PENDING or stopping at start is
   commonly a missing execution-role permission or a network path issue reaching ECR/Secrets Manager.
   Grounds the apply-to-steady-state troubleshooting tag (Slide 8) and the felt-pain "parts only prove
   they fit at apply time" framing (Slide 4) that the go-live actually tests v5 networking and v7 roles.
7. https://www.linkedin.com/... (Deploying Production-Grade AWS ECS with Terraform)
   - production practice is to always run terraform plan before any apply so you see exactly what
   Terraform will create; on ECS/Fargate the ALB target group only routes to tasks once the health
   check passes, so go-live is watching the service converge to healthy, not a single instant. Grounds
   the convergence-not-instant framing on Slide 8 and the "review before apply" discipline on Slide 10.
