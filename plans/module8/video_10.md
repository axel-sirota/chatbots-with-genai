# Module 8 Video 10: Update, Roll Back, and Tear Down - Build Plan

sub_folders: [app, notebooks, slides]
slug: update-rollback-teardown

## Context

By the start of this video MedAssist is LIVE in production. Across Module 8 the inherited agent app
(two agents, RAG, specialists, mem0 memory, guardrails, observability, optional Langfuse audit) was
packaged into a `Dockerfile` (v2), pushed to ECR by `deploy/build_and_push.sh` as a VERSIONED image
(v3), and stood up on AWS ECS Fargate behind an Application Load Balancer with the whole stack defined
in Terraform: `terraform/provider.tf` + `backend.tf` + `variables.tf` (v4), `vpc.tf` + `ecs_cluster.tf`
(v5), `ecs_service.tf` (the task definition `aws_ecs_task_definition.app` plus the service
`aws_ecs_service.app`) + `alb.tf` + `outputs.tf` (v6), `secrets.tf` + `iam.tf` (v7), brought live with
the house-rule plan/apply flow in `terraform/RUNBOOK.md` (v8), and watched in Grafana via
`monitoring.tf` (v9). The Gradio chat window from Module 1 is the live front end, now reachable at the
`alb_dns_name` output. The bot brain is UNCHANGED throughout Module 8; this module is deploy and
operations only.

The felt problem: a stack you can create but cannot safely CHANGE or REMOVE is not a production
service, it is a one-shot demo. Three everyday operations are still missing. First, shipping a fix:
how do you push a new image and roll the service to it WITHOUT downtime, and without hand-editing the
console (which would drift from the Terraform state)? Second, recovering from a bad deploy: when the
new version is broken, how do you get back to the last good version FAST? Third, stopping the bill: an
experiment left running keeps charging for Fargate tasks, the ALB, and NAT data, so you need a clean,
ordered way to tear the whole thing down. Without these three, the team is one bad deploy away from an
outage and one forgotten stack away from a surprise invoice.

The key insight the learner leaves with: in an infrastructure-as-code world, the three operations are
all the SAME plan/apply loop with a different input, plus a built-in safety net. Update = change the
`image_uri` variable to the new versioned tag and apply; Terraform registers a NEW task definition
revision and ECS performs a rolling replacement (old tasks keep serving until the new ones are
healthy). Roll back = apply with the PREVIOUS versioned tag (this is exactly why v3 versions the tag
and never ships only `latest`); the service rolls back the same way it rolled forward. Tear down =
`terraform plan -destroy` reviewed, then apply, in dependency order. The safety net is the ECS
DEPLOYMENT CIRCUIT BREAKER: when enabled it watches the new tasks reach a steady state and, if they
fail, AUTOMATICALLY rolls the service back to the last working revision, so a bad image cannot take
production down on its own. We DOCUMENT all of this in `terraform/RUNBOOK.md` and add a small ops smoke
test; HOUSE RULE: the build never runs `terraform destroy` and never deletes any `.tfstate` - Axel
runs any real destroy by hand.

**Coordination with Video 9**: `before/app/` of this video is byte-for-byte equal to video 9's
`after/app/`: the full Module 8 stack live and monitored (`monitoring.tf` present, Grafana wired,
two alerts defined). This video does not change the bot brain, the Dockerfile, or any resource HCL;
it adds the operations runbook sections, the deployment-safety wiring on the existing service, and an
ops smoke test. So `app_artifact_in` of video 10 equals `app_artifact_out` of video 9.

**Coordination with Video 11**: this video hands forward a stack that can be updated, rolled back, and
torn down on demand. Video 11 (production-scored-observed) runs the full probe set against the
PRODUCTION ALB URL (`eval/probes.py` targeting `alb_dns_name`) and watches it land live in Grafana, so
correctness and operability are shown together. The operations established here are what make that live
production run safe to perform on camera: a bad probe-driven deploy can be rolled back in one apply.

**Key decisions:**
- **Environment**: AWS (this is the deploy module). The operations run against the real account on
  camera; the reference build and the smoke layer mock the aws / docker / terraform CLIs, so no live
  cloud call happens in tests. Notebook setup is local/Colab-runnable (plain Python simulation of the
  ops loop; no boto3 call required to teach the mechanic).
- **LLM**: OpenAI `gpt-4o-mini` via LiteLLM inside the inherited agent (UNCHANGED). The bot brain is
  not touched this video; the image we ship and roll back is the existing app.
- **Library choices**: no new Python dependency for the app. The teaching notebook uses standard-library
  Python only (a small in-memory simulation of versioned images, task-definition revisions, and a
  rolling deployment) so the ops mechanic is deterministic and offline. The real operations use the
  existing `deploy/build_and_push.sh` (bash), `terraform` CLI, and `aws` CLI; `pytest` for the ops
  smoke.
- **Dataset / source choices**: none new. The corpus stays referenced from repo-root
  `assets/medical_textbooks/` (gitignored) and is excluded from the image by `.dockerignore`; this
  video adds no data.
- **App artifact**: carried IN = the live, monitored Module 8 stack: `deploy/build_and_push.sh`
  (versioned tag via `IMAGE_TAG`), `terraform/ecs_service.tf` (`aws_ecs_task_definition.app`,
  `aws_ecs_service.app`), `terraform/variables.tf` (`image_uri`), `terraform/RUNBOOK.md` (go-live
  flow), `terraform/terraform_plans/` (gitignored saved plans). Produced OUT = the same stack with
  the UPDATE, ROLL BACK, and TEARDOWN sections in `terraform/RUNBOOK.md`; the ECS deployment
  circuit breaker enabled on `aws_ecs_service.app` (deployment safety + auto-rollback); and
  `tests/smoke/test_ops_flow.py` asserting the documented saved-plan apply, the versioned update path,
  and the documented-only human-run teardown. The bot brain is unchanged.
- **Diagram index**:
  - Concept A (update + rollback are one plan/apply loop with a different image tag):
    `update-rollback-loop.mmd`
    - Diagram slug: `update-rollback-loop.mmd`
    - Diagram path: `plans/module8/video_10/diagrams/update-rollback-loop.mmd`
    - Description: a flow diagram of the deploy-and-rollback loop. TOP, "Update": `build_and_push.sh`
      with `IMAGE_TAG=v2-sha` produces a new versioned image in ECR; then `terraform plan -out
      terraform_plans/{datetime}.tfplan -var image_uri=...:v2-sha` -> review -> `terraform apply
      <saved>.tfplan`; Terraform registers a NEW `aws_ecs_task_definition.app` revision (rev 2) and the
      ECS service performs a ROLLING replacement: a row of boxes shows old rev-1 tasks still serving
      behind the ALB while new rev-2 tasks start and pass the `/health` check, then rev-1 drains.
      BOTTOM, "Roll back": the SAME loop with `image_uri=...:v1-sha` (the PRIOR versioned tag), which
      registers rev 3 pointing back at the v1 image and rolls the service back the same way. A side
      caption: "same plan/apply loop, different image tag; this is why v3 versions the tag and never
      ships only latest". Teaching point: update and rollback are not two mechanisms, they are one loop
      run with a different input.
  - Concept B (the deployment circuit breaker as the automatic safety net): `circuit-breaker-rollback.mmd`
    - Diagram slug: `circuit-breaker-rollback.mmd`
    - Diagram path: `plans/module8/video_10/diagrams/circuit-breaker-rollback.mmd`
    - Description: a decision/state diagram of one deployment guarded by the ECS deployment circuit
      breaker. A new deployment starts new tasks within the `minimumHealthyPercent` / `maximumPercent`
      window (old tasks keep serving). A decision node "do the new tasks reach a steady state (ALB
      health check passes within the grace period)?" branches: YES -> deployment COMPLETED, the new
      revision is now the running version, old tasks drained; NO (too many failed task starts) ->
      circuit breaker trips -> service state ROLLBACK_IN_PROGRESS -> automatically redeploy the LAST
      WORKING revision -> ROLLBACK_COMPLETED, production stays up. A side caption notes a CloudWatch
      alarm can also trip the rollback, and contrasts this AUTOMATIC rollback (config on the service)
      with the MANUAL rollback in Concept A (apply the prior tag). Teaching point: with the circuit
      breaker on, a broken image cannot silently take production down; ECS rolls back for you.

## App Delta

What `before/app/` already contains (== prior video `after/app/`, byte-for-byte):
- The inherited MedAssist agent package under `medassist/` (UNCHANGED): `agents/medassist.py`
  `build_medassist()`, `agents/researcher.py` `build_researcher()` / `research()`, `agent/graph.py`
  `build_agent()`, `observability/trace.py` `trace`, optional `observability/langfuse_audit.py`
  `audit_handler()`, `app.py` `respond()` + the Gradio launch, `config`, and `medassist/health.py`
  (the `/health` route for the ALB check, v2).
- `Dockerfile` + `.dockerignore` (v2); `deploy/build_and_push.sh` (v3) which already takes a
  configurable versioned tag `IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD ...)}"` and pushes
  the versioned tag plus `latest`.
- The full Terraform stack: `provider.tf`, `backend.tf` (S3 remote state, S3-native lock),
  `variables.tf` (including `image_uri`), `vpc.tf`, `ecs_cluster.tf`, `ecs_service.tf`
  (`aws_ecs_task_definition.app`, `aws_ecs_service.app` with a `health_check_grace_period_seconds`),
  `alb.tf`, `secrets.tf`, `iam.tf`, `monitoring.tf`, `outputs.tf` (`alb_dns_name`), and the gitignored
  `terraform/terraform_plans/`.
- `terraform/RUNBOOK.md` with the Prerequisites and Go-live (v8) sections only.
- The smoke suite under `tests/smoke/` (Dockerfile build, push-script order vs mocked CLIs, terraform
  fmt/validate, IAM no-wildcard, health, prod probe runner) - WITHOUT the ops-flow checks.

What `after/app/` must add this video (the delta over `before/app/`):
- Extend `terraform/RUNBOOK.md` with three operations sections that reuse the existing artifacts by
  exact name:
  - "Update / ship a new version (video 10)": build and push a new versioned image with
    `IMAGE_TAG=<new-sha> deploy/build_and_push.sh`, then re-run the house-rule loop
    `terraform plan -out terraform_plans/{datetime}.tfplan -var "image_uri=...:<new-sha>"` -> review ->
    `terraform apply terraform_plans/<that-file>.tfplan`; note that Terraform registers a NEW
    `aws_ecs_task_definition.app` revision and ECS performs a rolling update (the ALB keeps serving the
    old tasks until the new ones are healthy).
  - "Roll back (video 10)": run the SAME loop with `-var "image_uri=...:<previous-sha>"` (the prior
    versioned tag); the service rolls back the same way it rolled forward. State that this is why v3
    versions the tag and never ships only `latest`.
  - "Tear down (video 10) - DOCUMENTED ONLY": the `terraform plan -destroy -out
    terraform_plans/destroy-{datetime}.tfplan` -> review -> `terraform apply <that-destroy>.tfplan`
    flow, marked human-run only; plus the ordering note (empty the ECR repository, e.g.
    `force_delete`, and account for the Secrets Manager recovery window) and the house rule "NEVER
    delete the `.tfstate` or the state bucket by hand; let Terraform manage state".
- Enable the ECS DEPLOYMENT CIRCUIT BREAKER on the existing `aws_ecs_service.app` in
  `terraform/ecs_service.tf` so a failed deployment auto-rolls-back to the last working revision:
  add a `deployment_circuit_breaker { enable = true, rollback = true }` block (and the sensible
  `deployment_minimum_healthy_percent` / `deployment_maximum_percent` for a rolling replacement). This
  is the only HCL change this video makes; the task definition, image, secrets, IAM, ALB, and VPC are
  untouched.
- Add `tests/smoke/test_ops_flow.py` (aws / docker / terraform CLIs not invoked; the runbook and
  scripts are read as text):
  - `test_go_live_applies_a_saved_plan_file` (V8.1/V8.3 house rule): every `terraform apply` line in
    the runbook targets a saved `terraform_plans/*.tfplan` file (no bare apply).
  - `test_update_and_rollback_are_documented` (V10.1/V10.2): the runbook has an Update and a Roll back
    section, the update ships a new versioned image via `IMAGE_TAG=`, and the rollback points at the
    prior version.
  - `test_push_script_supports_versioned_tag_for_updates` (V10.4): `deploy/build_and_push.sh` exposes a
    configurable `IMAGE_TAG`, so update/rollback can pin a version.
  - `test_teardown_is_documented_only_never_executed` (V10.3 house rule): the runbook documents
    `terraform destroy` / `plan -destroy`, marks it human-only, and states the `.tfstate` is never
    deleted.
- `after/app/` stays a FULL runnable copy of the whole module app (inherited package plus all deploy
  artifacts).

This delta exactly realizes Beat 4 of both concepts. Concept A wires the UPDATE and ROLL BACK runbook
sections that re-run the v8 plan/apply loop against `terraform/variables.tf` `image_uri` and
`deploy/build_and_push.sh` `IMAGE_TAG`, producing a new `aws_ecs_task_definition.app` revision.
Concept B enables the `deployment_circuit_breaker` on `aws_ecs_service.app` for automatic rollback.
Both reference the prior video artifacts by exact name and add the ops smoke that proves the
documented flow.

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. Two slide groups, one per
concept, problem-first and diagram-first.

Group 1 - Update and roll back are one plan/apply loop:
- Slide 1: "A stack you can create but cannot change" - the hook. MedAssist is live behind the ALB,
  but the very next bug fix has no safe path to production, and a bad deploy has no fast way back.
- Slide 2: The problem felt - two failure modes. Hand-editing the ECS console to ship a fix drifts
  from the Terraform state, and when a new version is broken there is no rehearsed way to get back to
  the last good one. A demo of a "fix" that breaks the page makes the pain concrete.
- Slide 3: The concept + diagram - update and rollback are the SAME house-rule loop with a different
  input. Update: change `image_uri` to the new versioned tag and apply; Terraform registers a new task
  definition revision and ECS rolls to it (old tasks serve until the new ones are healthy). Roll back:
  apply the PRIOR versioned tag. This is why the image tag is versioned (a git sha), never only
  `latest`. Presents `update-rollback-loop.mmd`.
- Slide 4: Bridge into the build - we write the Update and Roll back sections into
  `terraform/RUNBOOK.md`, both reusing `deploy/build_and_push.sh` (`IMAGE_TAG`) and the saved-plan
  apply flow, and add an ops smoke test that proves the documented loop.

Group 2 - The deployment circuit breaker, the automatic safety net:
- Slide 5: "What if a bad image gets all the way to apply?" - the hook. Even with a clean rollback
  procedure, a human still has to NOTICE the deploy is broken and run the rollback. Can the platform
  catch it for us?
- Slide 6: The problem felt - a new revision whose tasks crash on start or fail the `/health` check.
  Without a safety net the service keeps trying to place broken tasks, the page is degraded, and
  someone has to wake up and roll back by hand.
- Slide 7: The concept + diagram - the ECS DEPLOYMENT CIRCUIT BREAKER watches the new deployment reach
  a steady state; if too many task starts fail it trips, sets the service to ROLLBACK_IN_PROGRESS, and
  redeploys the LAST WORKING revision automatically (a CloudWatch alarm can also trigger it). The
  `minimumHealthyPercent` / `maximumPercent` window keeps the old tasks serving throughout. Presents
  `circuit-breaker-rollback.mmd`.
- Slide 8: Bridge into the build - we enable `deployment_circuit_breaker { enable = true, rollback =
  true }` on `aws_ecs_service.app` in `terraform/ecs_service.tf`. Then we name the production limits:
  rolling updates roll back over minutes, blue/green rolls back instantly but costs double during the
  cut-over; immutable, versioned tags are what make ANY rollback work; and teardown ordering (empty
  ECR, the Secrets Manager recovery window) and the never-touch-`.tfstate` house rule keep destroy
  safe. This bridges to video 11, the scored production run watched live.

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_10/before/notebooks/update_rollback_teardown.ipynb`
- **After notebook (solved)**:    `module_8/video_10/after/notebooks/update_rollback_teardown.ipynb`
- **Before app (full copy)**:     `module_8/video_10/before/app/`  (== video 9 after/app)
- **After app (full copy)**:      `module_8/video_10/after/app/`
- **Before slides (HTML deck)**:  `module_8/video_10/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Setup (recap the live stack, versioned tag, the saved-plan loop) | 5 min | Code (runnable) |
| Section 1: Concept A - Update and roll back are one plan/apply loop (problem + diagram + 2 live-fill cells) | 13 min | Problem + Diagram + 2 `# None` |
| Section 2: Concept B - The deployment circuit breaker (problem + diagram + 2 live-fill cells) | 12 min | Problem + Diagram + 2 `# None` |
| Section 3: App build (RUNBOOK ops sections + circuit breaker + ops smoke) + teardown + wrap-up | 7 min | Live runbook/HCL + bridge |
| **Total** | **~37 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

The notebook is `update_rollback_teardown.ipynb`. The real update/rollback/teardown operations are
AWS-bound and happen on camera; teaching them as live cloud calls would be slow and non-deterministic.
So the notebook teaches the MECHANIC with a tiny, dependency-free Python SIMULATION of versioned
images, task-definition revisions, a rolling deployment, and the deployment circuit breaker. Beat 4 of
each concept is the REAL app delta (the `terraform/RUNBOOK.md` ops sections and the
`deployment_circuit_breaker` block), referenced by exact name. Setup cells (0 to 4) are fully runnable
in BOTH the before and after copies. Teaching code cells are a bare `# None` in `before/notebooks/`;
the after copy fills each `# None` with the runnable code shown under "AFTER fill" for that cell. Each
`# None` cell is preceded by a short markdown lead-in and an HTML-comment narration cue.

## Cell 0 - Markdown: Title and Overview

```markdown
# MedAssist - Update, Roll Back, and Tear Down 🚀

MedAssist is LIVE in production: the inherited agent app is containerized, pushed to ECR as a versioned
image, and served on AWS ECS Fargate behind an ALB, with the whole stack in Terraform and Grafana
watching it. But a stack you can only CREATE is a demo, not a service. In this notebook we learn the
three everyday operations that make it real: ship a new version safely, roll back fast when a deploy
goes wrong, and tear the whole thing down so an experiment does not keep billing.

The real operations run against AWS on camera; here we teach the MECHANIC with a small, offline Python
simulation so it is deterministic, then wire the real flow into `terraform/RUNBOOK.md` and the ECS
service.

What we cover:
1. Update and roll back are ONE plan/apply loop: change the image tag to the new version and apply
   (update), or to the prior version and apply (rollback). Terraform registers a new task definition
   revision and ECS rolls to it.
2. The deployment circuit breaker: the automatic safety net that rolls a FAILED deploy back to the
   last working revision for you, so a bad image cannot take production down on its own.

Learning objective: update, roll back, and tear down the MedAssist stack safely, reusing the versioned
image from `deploy/build_and_push.sh` and the house-rule saved-plan apply loop, and enable the ECS
deployment circuit breaker so failed deploys auto-roll-back.
```

## Cell 1 - Markdown: Section 0 - Setup (recap the live stack)

```markdown
## Section 0 - Setup

The operations here are pure infrastructure, so there is nothing heavy to install. We recap the two
ingredients every operation reuses: the VERSIONED image tag produced by `deploy/build_and_push.sh`
(a git short sha, never only `latest`), and the house-rule plan/apply loop (`terraform plan -out
terraform_plans/{datetime}.tfplan` then `terraform apply <that-file>.tfplan`). Then we build a tiny
in-memory model of an ECR registry, task-definition revisions, and a service, so we can feel the
update/rollback mechanic offline before running it for real on camera.
```

## Cell 2 - Code: Installs (RUNNABLE in before and after)

```python
!pip install -q litellm langgraph
```

## Cell 3 - Code: Imports + key (RUNNABLE in before and after)

```python
import os
from getpass import getpass
from dataclasses import dataclass, field

# The inherited MedAssist agent uses the OpenAI model on camera (via LiteLLM). The operations in this
# notebook are infrastructure mechanics and make no model call, so the key is only for the live app.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Paste your OpenAI API key (hidden): ")

MODEL = "gpt-4o-mini"
```

## Cell 4 - Code: A tiny model of the registry + service (RUNNABLE in before and after)

```markdown
This is a miniature of the real stack so the notebook stands alone. An `ECR` holds versioned images by
tag. A `TaskDef` is one revision pointing at an image tag (the real `aws_ecs_task_definition.app`). A
`Service` keeps a current revision and a history of revisions (the real `aws_ecs_service.app`). In the
app this is AWS; here we recreate just enough to feel the update/rollback loop.
```

```python
ACCT, REGION, REPO = "123456789012", "us-east-1", "medassist"

def image_uri(tag):
    return f"{ACCT}.dkr.ecr.{REGION}.amazonaws.com/{REPO}:{tag}"

class ECR:
    def __init__(self): self.images = {}
    def push(self, tag): self.images[tag] = image_uri(tag); return self.images[tag]

@dataclass
class TaskDef:
    revision: int
    image_uri: str

@dataclass
class Service:
    current: TaskDef = None
    history: list = field(default_factory=list)
    _next_rev: int = 1
    def register_and_roll(self, uri):
        td = TaskDef(self._next_rev, uri); self._next_rev += 1
        self.history.append(td); self.current = td
        return td

ecr = ECR()
print("registry ready:", image_uri("<tag>"))
```

## Cell 5 - Markdown: Concept A Beat 1 - The problem (no safe way to change or revert)

```markdown
## Section 1 - Update and roll back are one plan/apply loop

MedAssist is live. Now a bug fix lands. Two bad habits are tempting: edit the ECS service in the AWS
console to point at a new image (which DRIFTS from the Terraform state, so the next `apply` fights you),
or ship a new image and hope it works with no rehearsed way back. The second one bites hardest: when
the new version is broken in production, "how do we get back to the last good one?" is the worst time to
be improvising.

<!-- on camera: this is the felt pain. We can create the stack but we have no safe, repeatable way to CHANGE it or REVERT it. Console edits drift from state; a bad deploy has no fast undo. Both are how outages happen. -->
```

## Cell 6 - Code: Concept A Beat 1 - the no-rollback demo (RUNNABLE, not # None)

This is the felt-pain demo, fully runnable in BOTH before and after (NOT a teaching `# None`). It ships
a "broken" version and shows there is no recorded prior version to fall back to.

```python
svc = Service()
ecr.push("v1-aaaa")                       # the good version
svc.register_and_roll(image_uri("v1-aaaa"))
print("live now:", svc.current)

# A fix is shipped that turns out to be broken, overwriting the only thing we track.
ecr.push("v2-bbbb")
svc.register_and_roll(image_uri("v2-bbbb"))
print("after deploy:", svc.current)
print("\nThe page is broken. What was the last good image? If we only tracked 'current',")
print("we would be guessing. We need a versioned, repeatable loop, not improvisation.")
```

## Cell 7 - Markdown: Concept A Beat 2 - Diagram (the update/rollback loop)

```markdown
The fix is to make BOTH update and rollback the same house-rule loop with a different input. To ship a
new version: build and push a new VERSIONED image, then `terraform plan -out ... -var image_uri=...:NEW`
and `terraform apply` the saved plan. Terraform registers a NEW task definition revision and ECS does a
ROLLING replacement: the old tasks keep serving behind the ALB until the new tasks pass the `/health`
check, then the old ones drain. To roll back, run the EXACT SAME loop with the PRIOR versioned tag.
This is the whole reason v3 versions the tag (a git sha) and never ships only `latest`: a specific old
version is always still pullable.

<!-- DIAGRAM: top, the update path (push new tag -> plan/apply -> new revision -> rolling replace, old tasks serve until new are healthy); bottom, the rollback path (same loop, prior tag). -->

[View diagram](video_10/diagrams/update-rollback-loop.mmd)
```

- Diagram slug: `update-rollback-loop.mmd`
- Diagram path: `plans/module8/video_10/diagrams/update-rollback-loop.mmd`
- Description: a flow diagram of the deploy-and-rollback loop. TOP "Update": `build_and_push.sh`
  (`IMAGE_TAG=v2-sha`) -> new versioned image in ECR -> `terraform plan -out
  terraform_plans/{datetime}.tfplan -var image_uri=...:v2-sha` -> review -> `terraform apply
  <saved>.tfplan` -> Terraform registers a new `aws_ecs_task_definition.app` revision (rev 2) -> ECS
  rolling replacement: old rev-1 tasks keep serving behind the ALB while new rev-2 tasks start and pass
  `/health`, then rev-1 drains. BOTTOM "Roll back": same loop with `image_uri=...:v1-sha` (prior tag)
  -> rev 3 points back at the v1 image -> service rolls back the same way. Caption: "same plan/apply
  loop, different image tag; this is why v3 versions the tag and never ships only latest".

## Cell 8 - Markdown: Concept A Beat 3 - isolated demo lead-in

```markdown
Let us build the loop in isolation with our tiny model, no Terraform yet, just to see that update and
rollback are one function. We write `deploy(service, ecr, tag)` that pushes the tag, registers a new
revision pointing at that image, and rolls the service to it. Then we deploy v2 (update) and deploy v1
again (rollback) and watch the revision history grow while the running image changes. One function does
both.

<!-- on camera: fill this live. The insight: deploy(tag) IS the loop. Update is deploy(new_tag); rollback is deploy(old_tag). The revision history is what makes rollback possible. -->
```

## Cell 9 - Code: Concept A Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def deploy(service, ecr, tag):
    uri = ecr.push(tag)                       # versioned image available in the registry
    td = service.register_and_roll(uri)       # new task-def revision; service rolls to it
    print(f"deployed {tag} -> revision {td.revision} ({uri})")
    return td

svc = Service()
deploy(svc, ecr, "v1-aaaa")   # initial
deploy(svc, ecr, "v2-bbbb")   # UPDATE to the new version
deploy(svc, ecr, "v1-aaaa")   # ROLL BACK to the prior version (same function!)

print("\nrunning image:", svc.current.image_uri, "at revision", svc.current.revision)
print("revision history:", [(td.revision, td.image_uri.split(':')[-1]) for td in svc.history])
# update and rollback are the same loop with a different tag; history makes rollback possible
```

## Cell 10 - Markdown: Concept A Beat 4 - app build lead-in (RUNBOOK + build_and_push.sh + image_uri)

```markdown
Now we put the real loop into MedAssist. We do NOT run AWS here; we write the operations into
`terraform/RUNBOOK.md` so the on-camera commands are documented and the ops smoke can check them. The
Update section reuses `deploy/build_and_push.sh` with `IMAGE_TAG=<new-sha>`, then the house-rule loop
`terraform plan -out terraform_plans/{datetime}.tfplan -var "image_uri=...:<new-sha>"` and `terraform
apply <that-file>.tfplan`. The Roll back section is the SAME loop with the `<previous-sha>` tag. Both
target `terraform/variables.tf` `image_uri` and produce a new `aws_ecs_task_definition.app` revision.

<!-- on camera: this is the after/app RUNBOOK.md change. Update = build_and_push.sh with a new IMAGE_TAG, then plan -out/apply the saved file with the new image_uri. Roll back = same loop, prior tag. We APPLY A SAVED PLAN, never a bare apply (house rule). -->
```

## Cell 11 - Code: Concept A Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the Update + Roll back text added to terraform/RUNBOOK.md):

```python
# Appended to terraform/RUNBOOK.md (operations, video 10). Reuses deploy/build_and_push.sh (IMAGE_TAG)
# and the v8 house-rule saved-plan apply loop; targets variables.tf image_uri.
runbook_ops = """
## Update / ship a new version (video 10)

1. Build and push a new VERSIONED image:
   `IMAGE_TAG=<new-sha> deploy/build_and_push.sh`
2. Re-apply with the new image (Terraform registers a new task definition revision and the service
   rolls to it):
   terraform plan -out terraform_plans/$(date +%Y%m%d-%H%M%S).tfplan -var "image_uri=<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<new-sha>"
   terraform apply terraform_plans/<that-file>.tfplan
   ECS performs a rolling update; the ALB keeps serving the old tasks until the new ones are healthy.

## Roll back (video 10)

Point the service back at the PRIOR versioned image (this is why v3 versions the tag, never only
`latest`):
   terraform plan -out terraform_plans/$(date +%Y%m%d-%H%M%S).tfplan -var "image_uri=<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<previous-sha>"
   terraform apply terraform_plans/<that-file>.tfplan
"""
print(runbook_ops)
# In the real app this is committed into terraform/RUNBOOK.md, not printed.
```

## Cell 12 - Markdown: Concept B Beat 1 - The problem (a human still has to notice)

```markdown
## Section 2 - The deployment circuit breaker, the automatic safety net

The rollback procedure is great, but it has a hole: a HUMAN still has to NOTICE the deploy is broken
and run the rollback. If the new tasks crash on start or fail the `/health` check at 3am, the service
keeps trying to place broken tasks, the page is degraded, and someone has to wake up. Can the platform
catch a failed deploy and roll it back for us?

<!-- on camera: the gap. Manual rollback is only as fast as the human who notices. A bad image at a bad hour means a degraded page until someone is paged. We want the platform to roll back automatically. -->
```

## Cell 13 - Code: Concept B Beat 1 - the failed-deploy demo (RUNNABLE, not # None)

This is the felt-pain demo for the safety-net problem, fully runnable in BOTH before and after (not a
teaching `# None`). It deploys a "broken" image and shows that, with no safety net, the broken revision
just stays current.

```python
def health_ok(tag):
    return not tag.startswith("broken")     # a broken image fails the /health check

svc = Service()
deploy(svc, ecr, "v1-aaaa")                 # healthy
deploy(svc, ecr, "broken-cccc")             # ships broken; nothing checks health
print("current revision:", svc.current.revision, "image:", svc.current.image_uri.split(':')[-1])
print("health of current:", health_ok("broken-cccc"))
print("\nNo safety net: the broken revision is live and STAYS live until a human rolls it back.")
```

## Cell 14 - Markdown: Concept B Beat 2 - Diagram (the deployment circuit breaker)

```markdown
ECS has this built in: the DEPLOYMENT CIRCUIT BREAKER. When enabled with rollback, ECS watches the new
deployment reach a steady state. New tasks start within the `minimumHealthyPercent` / `maximumPercent`
window so the old tasks keep serving. If too many new task starts fail (they crash or fail the
`/health` check), the breaker TRIPS: the service goes to ROLLBACK_IN_PROGRESS and ECS automatically
redeploys the LAST WORKING revision, ending at ROLLBACK_COMPLETED with production still up. A CloudWatch
alarm can trip it too. This is AUTOMATIC rollback (a property of the service), distinct from the MANUAL
rollback in Concept A (you apply the prior tag).

<!-- DIAGRAM: a state/decision diagram: new deploy -> do new tasks reach steady state? YES -> COMPLETED; NO -> circuit breaker trips -> ROLLBACK_IN_PROGRESS -> redeploy last working revision -> ROLLBACK_COMPLETED. -->

[View diagram](video_10/diagrams/circuit-breaker-rollback.mmd)
```

- Diagram slug: `circuit-breaker-rollback.mmd`
- Diagram path: `plans/module8/video_10/diagrams/circuit-breaker-rollback.mmd`
- Description: a decision/state diagram of one deployment guarded by the ECS deployment circuit breaker.
  New deployment starts new tasks within the `minimumHealthyPercent` / `maximumPercent` window (old
  tasks keep serving). Decision node "do the new tasks reach a steady state (ALB `/health` passes
  within the grace period)?": YES -> deployment COMPLETED, new revision is the running version, old
  tasks drained; NO (too many failed starts) -> circuit breaker trips -> ROLLBACK_IN_PROGRESS ->
  automatically redeploy the LAST WORKING revision -> ROLLBACK_COMPLETED, production stays up. Side
  caption: a CloudWatch alarm can also trip the rollback; contrast AUTOMATIC rollback (service config)
  with the MANUAL rollback of Concept A (apply the prior tag).

## Cell 15 - Markdown: Concept B Beat 3 - isolated demo lead-in

```markdown
Let us simulate the circuit breaker in isolation. We write `deploy_guarded(service, ecr, tag)` that
records the prior revision, deploys the new tag, then checks health: if the new tasks are unhealthy it
TRIPS, automatically rolls back to the prior revision, and reports ROLLBACK_COMPLETED. We deploy a good
image, then a broken one, and watch the service end up back on the good revision with no human action.

<!-- on camera: fill this live. The mechanic: remember the last working revision; deploy; if unhealthy, redeploy the last working one automatically. That is the circuit breaker in three lines. -->
```

## Cell 16 - Code: Concept B Beat 3 - isolated demo (# None in before)

```python
# None
```

AFTER fill (the on-camera reference):

```python
def deploy_guarded(service, ecr, tag):
    last_good = service.current                      # remember the last working revision
    deploy(service, ecr, tag)                        # roll out the new revision
    if health_ok(tag):
        print(f"  steady state reached -> COMPLETED (revision {service.current.revision})")
        return service.current
    print("  new tasks unhealthy -> circuit breaker TRIPS -> ROLLBACK_IN_PROGRESS")
    if last_good is not None:
        service.register_and_roll(last_good.image_uri)   # auto-redeploy the last working revision
        print(f"  ROLLBACK_COMPLETED -> back on {last_good.image_uri.split(':')[-1]} "
              f"(revision {service.current.revision})")
    return service.current

svc = Service()
deploy_guarded(svc, ecr, "v1-aaaa")     # healthy -> COMPLETED
deploy_guarded(svc, ecr, "broken-cccc") # unhealthy -> auto rollback, no human needed
print("\nproduction is back on:", svc.current.image_uri.split(':')[-1])
```

## Cell 17 - Markdown: Concept B Beat 4 - app build lead-in (deployment_circuit_breaker on aws_ecs_service.app)

```markdown
Now we enable the real thing on MedAssist. In `terraform/ecs_service.tf`, on the existing
`aws_ecs_service.app`, we add a `deployment_circuit_breaker { enable = true, rollback = true }` block
and set a rolling-replacement window with `deployment_minimum_healthy_percent` and
`deployment_maximum_percent` so old tasks keep serving during a deploy. We touch nothing else: the task
definition, image, secrets, IAM, ALB, and VPC are unchanged. This is the only HCL change this video
makes, and it is what makes a failed `apply` roll itself back.

<!-- on camera: this is the after/app ecs_service.tf change. We add deployment_circuit_breaker with enable + rollback to the SAME aws_ecs_service.app from v6, plus the healthy/maximum percent window. The task definition and everything else stay as they are. -->
```

## Cell 18 - Code: Concept B Beat 4 - app build (# None in before)

```python
# None
```

AFTER fill (the on-camera reference; this is the block added to aws_ecs_service.app in ecs_service.tf):

```python
# Added inside resource "aws_ecs_service" "app" in terraform/ecs_service.tf (video 10).
# Everything else on the service (cluster, task_definition, desired_count, network, load_balancer,
# health_check_grace_period_seconds) is UNCHANGED from v6.
ecs_service_circuit_breaker = '''
  # A failed deployment auto-rolls-back to the last working task definition revision (video 10).
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  # Rolling-replacement window: keep old tasks serving while new ones come up.
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200
'''
print(ecs_service_circuit_breaker)
# In the real app this is committed into terraform/ecs_service.tf, not printed.
```

## Cell 19 - Code: Document the teardown (RUNNABLE in before and after)

```markdown
The last operation is teardown, so an experiment does not bill forever. HOUSE RULE: the runbook
DOCUMENTS the destroy command and the ordering; the build never runs it and never deletes any
`.tfstate`. Axel runs any real destroy by hand. The reviewable plan-then-apply discipline applies to
destroy too: `terraform plan -destroy -out terraform_plans/destroy-{datetime}.tfplan`, review, then
apply that saved destroy plan. Two ordering gotchas: the ECR repository must be emptied (or set
`force_delete`) before it can be destroyed, and Secrets Manager secrets honor a recovery window.
```

```python
teardown_doc = """
## Tear down (video 10) - DOCUMENTED ONLY

# Run by a human only. Review the plan first.
terraform plan -destroy -out terraform_plans/destroy-$(date +%Y%m%d-%H%M%S).tfplan
terraform apply terraform_plans/<that-destroy-file>.tfplan

Order note: empty the ECR repository (or set force_delete) and account for the Secrets Manager
recovery window. NEVER delete the .tfstate or the state bucket by hand; let Terraform manage state.
"""
print(teardown_doc)
# Committed into terraform/RUNBOOK.md. The model NEVER executes terraform destroy.
```

## Cell 20 - Markdown: Wrap-up and bridge to video 11

```markdown
## Wrap-up

MedAssist is now a stack you can OPERATE. Update and roll back are one house-rule loop with a different
input: `IMAGE_TAG=<sha> deploy/build_and_push.sh`, then `terraform plan -out
terraform_plans/{datetime}.tfplan -var image_uri=...:<sha>` and apply the saved plan, which registers a
new `aws_ecs_task_definition.app` revision that ECS rolls to (old tasks serve until the new ones are
healthy); rollback is the same loop with the prior tag. The ECS DEPLOYMENT CIRCUIT BREAKER on
`aws_ecs_service.app` rolls a failed deploy back automatically. Teardown is documented in
`terraform/RUNBOOK.md` and run by a human only. The `tests/smoke/test_ops_flow.py` checks all of this
against the committed runbook and script, with no live cloud call.

A few things worth keeping in mind:
- Immutable, versioned tags make rollback possible. A git sha pins one exact image; `latest` is a
  moving target you can never roll back to reliably. This is why v3 always versions the tag.
- Apply a SAVED plan, never a bare apply (house rule). Plan to `terraform_plans/{datetime}.tfplan`,
  review the diff, then apply that exact file, for updates, rollbacks, and destroy alike.
- Rolling vs blue/green. Rolling updates (what we use) replace tasks gradually and roll back over a few
  minutes; blue/green stands up a whole second copy for an instant cut-over and instant rollback, but
  costs roughly double during the switch. Rolling plus the circuit breaker is a solid default.
- Teardown has an order. Empty the ECR repository (or `force_delete`) and account for the Secrets
  Manager recovery window, or destroy errors out. Never hand-delete the `.tfstate`; let Terraform own
  state.
- Console edits drift. Changing the service in the AWS console behind Terraform's back makes the next
  `apply` fight you. Every change goes through the plan/apply loop.

Next up is video 11, the production MedAssist scored and observed. We run the full probe set against the
PRODUCTION ALB URL (`eval/probes.py` targeting `alb_dns_name`) and watch the requests land live on the
Grafana dashboards from video 9, so correctness and operability are shown together. The operations we
built here are what make that live production run safe: if a probe-driven change misbehaves, one apply
of the prior tag (or the circuit breaker) brings it back.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (update, roll back, and tear down the MedAssist stack safely, reusing the versioned image and the saved-plan apply loop, with the ECS deployment circuit breaker for auto-rollback)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name (`terraform/RUNBOOK.md` Update/Roll back/Tear down sections; `deployment_circuit_breaker` on `aws_ecs_service.app` in `terraform/ecs_service.tf`; `tests/smoke/test_ops_flow.py`; reuses `deploy/build_and_push.sh` `IMAGE_TAG`, `terraform/variables.tf` `image_uri`, `aws_ecs_task_definition.app`, `terraform/terraform_plans/`)
- [ ] Colab setup: install + imports + key + the tiny registry/service model, all runnable (cells 2, 3, 4)
- [ ] Every concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`): Concept A cells 5-11, Concept B cells 12-18
- [ ] Every concept has a diagram placeholder (`update-rollback-loop.mmd`, `circuit-breaker-rollback.mmd`)
- [ ] Every teaching code cell is a bare `# None` (cells 9, 11, 16, 18); felt-pain demos (cells 6, 13), the isolated `deploy()` already filled in AFTER only, and the teardown-doc cell (19) are runnable in their stated copies
- [ ] Beat 3 is an isolated demo (the in-memory registry/service model, no AWS, no app import); Beat 4 advances MedAssist (the real `terraform/RUNBOOK.md` ops sections and the `deployment_circuit_breaker` HCL)
- [ ] Beat 4 references the prior app artifact by exact name (`deploy/build_and_push.sh` `IMAGE_TAG`, `terraform/variables.tf` `image_uri`, `terraform/ecs_service.tf` `aws_ecs_service.app` / `aws_ecs_task_definition.app`, `terraform/RUNBOOK.md`, `terraform/terraform_plans/`)
- [ ] app_artifact_in / app_artifact_out stated (in = the live monitored Module 8 stack with the go-live runbook; out = the same stack plus the Update/Roll back/Tear down runbook sections, the circuit breaker on the service, and the ops smoke; bot brain unchanged)
- [ ] Slides outline present (two groups: update and rollback are one plan/apply loop; the deployment circuit breaker as the automatic safety net)
- [ ] Dataset: none new; corpus referenced from `assets/medical_textbooks/`, excluded from the image by `.dockerignore`, never copied
- [ ] All library versions: no new dependency; notebook is stdlib-only simulation; real ops use the existing bash + terraform + aws CLIs
- [ ] Recording timing reasonable for one video (~37 min, within 20-40)
- [ ] Bridges to next video in wrap-up (video 11 production-scored-observed: probe set against the ALB URL, watched live in Grafana)
- [ ] before/app == video 9 after/app, byte-for-byte (the live monitored stack with the go-live-only runbook, no ops sections, no circuit breaker block)
- [ ] after/app is a FULL runnable copy adding the RUNBOOK ops sections, the `deployment_circuit_breaker` block on `aws_ecs_service.app`, and `tests/smoke/test_ops_flow.py`
- [ ] DEPLOY/OPS VIDEO: primary check is MANUAL on camera (a version swap visible on the live service; a rollback restoring the prior version, V10.5, run by Axel); the offline rows V10.1-V10.4 are asserted by the ops smoke against the committed runbook + script with the aws/docker/terraform CLIs mocked (no live call)
- [ ] HOUSE RULES honored: plan to a saved `terraform_plans/{datetime}.tfplan` and apply that saved file (never a bare apply); the build NEVER runs `terraform destroy`; teardown is DOCUMENTED ONLY; `.tfstate` is never deleted
- [ ] Stack alignment: OpenAI gpt-4o-mini via LiteLLM in the inherited agent (unchanged); deploy stack is Docker + ECR + ECS Fargate + ALB + Terraform + Grafana; boto3/AWS only because this is the deploy module
- [ ] AI-tells clean (plain ASCII, no em/en dash, no Unicode multiplication, no bare separators)
- [ ] No branding (no Datatrainers/Pluralsight/etc.)

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/deployment-type-ecs.html - The rolling-update (ECS) deployment type replaces running tasks with new ones; `minimumHealthyPercent` is the lower bound on healthy tasks during a deployment (e.g. 50% of a desired count of 4 lets the scheduler stop 2 before starting 2) and `maximumPercent` is the upper bound (200% of 4 lets it start 4 new before stopping 4 old). Unhealthy tasks are replaced using the same service revision. This is the exact rolling replacement MedAssist's update flow triggers (old tasks serve until new ones are healthy), and the basis for the diagram's healthy/maximum-percent window.
2. https://docs.aws.amazon.com/AmazonECS/latest/developerguide/deployment-circuit-breaker.html - The ECS deployment circuit breaker is the rolling-update mechanism that determines if tasks reach a steady state; with rollback enabled, a failed deployment automatically rolls the service back to the last completed (working) deployment, and a CloudWatch alarm can also trigger the rollback. This validates Concept B's automatic safety net (`deployment_circuit_breaker { enable = true, rollback = true }`) distinct from the manual prior-tag rollback of Concept A.
3. https://oneuptime.com/blog/post/how-to-handle-ecs-task-definition-revisions-in-terraform/view - Terraform creates a new ECS task definition revision on each change to the task definition (e.g. a new image), and the service rolls to the latest revision; rollback is achieved by pointing the service back at a prior revision/image, which is why immutable versioned tags matter. Confirms the update flow registers a new `aws_ecs_task_definition.app` revision and that rollback is the same loop with the prior tag.
4. https://github.com/hashicorp/terraform-provider-aws/issues/ (force_new_deployment for aws_ecs_service) - The `force_new_deployment` argument redeploys tasks when a new task definition revision is created; changing the image variable and applying registers a new revision and rolls the service, the standard Terraform pattern for shipping a new image. Supports running update/rollback through `terraform plan/apply` with a changed `image_uri` rather than a console edit (which would drift from state).
5. https://github.com/hashicorp/terraform-provider-aws (aws_ecr_repository force_delete) - A non-empty ECR repository cannot be destroyed unless `force_delete = true` is set on the resource before destroy; otherwise `terraform destroy` errors out sparing the repo. This validates the teardown ordering note in the runbook (empty the ECR repository or set force_delete before destroy).
6. https://www.firefly.ai/blog/terraform-destroy - `terraform destroy` removes only Terraform-managed resources; it should be run via a reviewable plan (`terraform plan -destroy`) before applying, and state must be preserved (never hand-deleted). This backs the documented-only, plan-then-apply, never-touch-`.tfstate` teardown flow and the house rule that a human runs any real destroy.
7. https://blogs.businesscompassllc.com/ (ECS deployment best practices: blue/green vs immutable tags) - Production best practice is to cache images in ECR with IMMUTABLE tags (commit hashes), not only `latest`, so a specific version can be pinned and rolled back; blue/green offers instant rollback at the cost of running a second environment, while rolling updates are gradual. Justifies the take-home on versioned tags and the rolling-vs-blue/green note in the wrap-up and slides.
8. https://www.harness.io/blog/blue-green-canary-deployment-strategies - Rolling deployments release gradually and roll back over minutes; blue/green enables instant rollback by switching traffic between two environments but roughly doubles cost during the cut-over. This is the exact rolling-vs-blue/green trade-off named in the wrap-up so the learner can choose deliberately for MedAssist.
