# Module 8 Video 3: Push the Image to Amazon ECR - Build Plan

sub_folders: [app, notebooks, slides]
slug: push-to-ecr

## Context

Module 8 is the deployment module. It does NOT change the bot's brain: the two-agent MedAssist
(chatbot + researcher, RAG, specialists, memory, guardrails, observability, optional Langfuse audit)
is finished and frozen. Module 8 only ships it. Video 2 packaged that finished app as a container:
`before/app` already carries a `Dockerfile`, a `.dockerignore`, and `medassist/health.py` (with
`health_status()`, `mount_health(demo)`, and `HEALTH_PATH = "/health"`), so the inherited Gradio app
runs anywhere Docker runs and exposes a health endpoint for the later ALB check. The image runs on the
laptop. But a laptop image is not a deployable image: ECS Fargate cannot pull a tag that only exists
in the local Docker daemon. The capability built in video 2 (a runnable container) cannot yet be
reached by the cloud.

This video builds the bridge from the local container to the cloud: a `deploy/build_and_push.sh`
script that creates the Amazon ECR repository (idempotently), authenticates Docker to ECR, then
builds, tags, and pushes a VERSIONED image so AWS has an image ECS can pull and a specific version to
pin (and to roll back to in video 10). It is the first time MedAssist leaves the laptop.

The felt pain that opens the video: in video 2 we proved the container runs with
`docker run -p 7860:7860`. Now point ECS at that image and it cannot find it - the tag lives only in
the local daemon. A registry (ECR) is the missing piece: a place AWS can pull the image from. And once
we push, a second problem appears: if every push is tagged only `latest`, we can never pin a known-good
version or roll back, because `latest` is mutable and keeps moving. The fix is a VERSIONED tag (a git
short sha) that ECS pins, which is exactly why video 10's rollback works.

The key insight the learner leaves with: a container registry is the handoff point between "build" and
"run". The push flow is always the same five steps in the same order (create-repo, login, build, tag,
push), the login token is short-lived (about 12 hours) so it is fetched fresh each run, and the tag you
push must be a specific VERSION, not just `latest`, or you lose the ability to pin and roll back.

**Coordination with Video 2**: Video 2 hands forward the container packaging: the app-root `Dockerfile`
that builds `python:3.12-slim`, copies the `medassist` package and `app.py`, installs the pinned
`requirements.txt`, sets `ENV GRADIO_SERVER_NAME=0.0.0.0`, `EXPOSE 7860`, and runs `CMD ["python",
"app.py"]`; the `.dockerignore`; and `medassist/health.py` (`health_status()`, `mount_health(demo)`,
`HEALTH_PATH`). So `before/app` of this video equals Video 2 `after/app` byte-for-byte.
`app_artifact_in` of this video equals `app_artifact_out` of Video 2: the `Dockerfile`, `.dockerignore`,
`medassist/health.py`, plus the inherited frozen `medassist` package (`agents/medassist.py`
`build_medassist()`, `agents/researcher.py` `build_researcher()`/`research()`, `agent/graph.py`
`build_agent()`, `observability/trace.py` `trace`, `app.py` `respond()` + the Gradio launch, `config`).

**Coordination with Video 4**: This video hands forward `deploy/build_and_push.sh` and a versioned
image URI in ECR (`<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>`). Video 4 (terraform-basics)
does NOT push images; it starts the Terraform project (provider, remote state, variables) and declares
an `image_uri` variable that will be set to exactly the versioned URI this script produces. The push
script and the Terraform stack meet at that URI: this video makes the image exist; video 4 onward makes
the infra that pulls it.

**Key decisions:**
- **Environment**: local laptop + Google Colab (Bedrock only in epilogue/deploy work). The concept
  notebook runs in Colab and uses boto3 / the AWS CLI to TEACH the ECR push flow without needing a real
  push; the real `deploy/build_and_push.sh` is run on the laptop on camera (V3.4 manual check). Docker
  itself is not available in Colab, so the notebook teaches the flow and inspects each step rather than
  running a live `docker push`.
- **LLM**: OpenAI gpt-4o-mini via LiteLLM (inherited, unchanged). This is an infra video; no model call
  is needed to teach the registry push. The agent brain is frozen and only packaged/shipped.
- **Library choices**: NO new application libraries. The deploy tooling is the AWS CLI v2
  (`aws ecr get-login-password`, `aws ecr create-repository`, `aws sts get-caller-identity`) and Docker
  CLI in the shell script; the notebook uses `boto3` (the ECR client: `create_repository`,
  `get_authorization_token`) to illustrate the same flow in Python. Web-verified current (June 2026):
  AWS CLI v2 (2.35.x line), boto3 1.43.x. The push script is plain bash with `set -euo pipefail`.
- **Dataset / source choices**: none loaded this video. The corpus stays in repo-root
  `assets/medical_textbooks/` and is excluded from the image by `.dockerignore` (inherited from v2);
  the image carries code only.
- **App artifact**: carried IN = the v2 `Dockerfile`, `.dockerignore`, `medassist/health.py`, and the
  frozen `medassist` package. Produced OUT = `deploy/build_and_push.sh` (create-repo + login + build +
  tag + push of a versioned image) and a versioned image URI in ECR that ECS can pull.
- **Diagram index**:
  - Diagram slug: `local-image-cannot-deploy.mmd`
  - Diagram path: `plans/module8/video_3/diagrams/local-image-cannot-deploy.mmd`
  - Description: the felt-pain opener. LEFT: the laptop with the Docker daemon holding a single box
    "medassist:dev (local tag only)", and `docker run -p 7860:7860` working (a green check, the Gradio
    UI). RIGHT: an AWS cloud box with "ECS Fargate task" trying to start, an arrow "pull medassist:dev"
    crossing a dashed boundary labeled "local Docker daemon - NOT reachable from AWS", hitting a red X
    "image not found - no registry to pull from". Caption: a local image runs on your machine but ECS
    has nowhere to pull it from. The missing piece is a REGISTRY. Keep it plain and high-contrast.
  - Diagram slug: `ecr-push-flow.mmd`
  - Diagram path: `plans/module8/video_3/diagrams/ecr-push-flow.mmd`
    Description: the core teaching diagram, the five-step push flow as a numbered left-to-right pipeline.
    Step 1 "aws ecr create-repository (idempotent: already-exists is fine)" -> creates the ECR repo box
    in an AWS "Amazon ECR" cloud region on the right. Step 2 "aws ecr get-login-password | docker login
    --password-stdin" with a small note "token valid ~12h, fetched fresh each run". Step 3 "docker
    build -t medassist:<sha>" from the app-root Dockerfile (link back to v2). Step 4 "docker tag ->
    <acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>" showing the full registry URI shape. Step 5
    "docker push" with two arrows landing in the ECR repo: a solid arrow for the VERSIONED tag
    "medassist:<sha> (pinned by ECS)" and a thin arrow for "medassist:latest (convenience only)".
    Below, a return arrow from ECR labeled "ECS pulls medassist:<sha>" into a small "ECS task" box
    (forward reference to videos 4-8). Caption: the same five steps, same order, every time; the
    versioned tag is the one ECS pins and rolls back to.
  - Diagram slug: `versioned-vs-latest.mmd`
  - Diagram path: `plans/module8/video_3/diagrams/versioned-vs-latest.mmd`
    Description: why a versioned tag, the bridge to rollback. TOP row "only latest": three pushes over
    time all writing to the same mutable "latest" pointer; an arrow "roll back?" hitting a red X with
    "latest moved - the old image is unreachable by tag". BOTTOM row "versioned (git sha)": three
    pushes producing distinct immutable tags medassist:a1b2 -> medassist:c3d4 -> medassist:e5f6, with
    ECS pinned to e5f6; a green "roll back" arrow pointing ECS back to c3d4. Side note: "we tag BOTH a
    versioned sha (pinned) and latest (convenience); ECS always pins the sha". Caption: a specific
    version is what makes pin-and-rollback (video 10) possible; latest alone cannot roll back.

## App Delta

What `before/app/` already contains (== Video 2 `after/app/`, byte-for-byte):
- `Dockerfile` at the app root: `FROM python:3.12-slim`, `WORKDIR`, copies the `medassist` package +
  `app.py`, `RUN pip install --no-cache-dir -r requirements.txt` (pinned), `ENV
  GRADIO_SERVER_NAME=0.0.0.0`, `EXPOSE 7860`, `CMD ["python", "app.py"]`. Builds the SAME Gradio app.
- `.dockerignore` excluding `assets/`, caches, and local state so the image carries code only.
- `medassist/health.py` -> `health_status()`, `mount_health(demo)`, `HEALTH_PATH = "/health"` (the
  health probe the later ALB target group uses).
- `requirements.txt` (pinned; copied into the image) and the frozen `medassist` package + `app.py`.

What `after/app/` must add this video (new file `deploy/build_and_push.sh`, alongside the package, not
inside it):
- `deploy/build_and_push.sh`, a bash script with `set -euo pipefail`, that runs the push flow in this
  EXACT order (the smoke test asserts the order against mocked CLIs):
  1. `aws ecr create-repository --repository-name "${ECR_REPO}" --region "${AWS_REGION}"
     --image-scanning-configuration scanOnPush=true` (idempotent: a RepositoryAlreadyExistsException is
     swallowed with `|| echo "repository already exists (ok)"`).
  2. `aws ecr get-login-password --region "${AWS_REGION}" | docker login --username AWS
     --password-stdin "${REGISTRY}"` (token valid about 12h, fetched fresh each run).
  3. `docker build -t "${ECR_REPO}:${IMAGE_TAG}" "${APP_DIR}"` (builds from the v2 app-root Dockerfile;
     `APP_DIR` is resolved from the script's own location so it works from any cwd).
  4. `docker tag "${ECR_REPO}:${IMAGE_TAG}" "${IMAGE_URI}"` and a second
     `docker tag ... "${REGISTRY}/${ECR_REPO}:latest"` (versioned URI plus a convenience latest).
  5. `docker push "${IMAGE_URI}"` then `docker push "${REGISTRY}/${ECR_REPO}:latest"` (the versioned
     tag is the one ECS pins; latest is convenience only).
- Configuration is environment-overridable with sane defaults: `AWS_REGION` (default us-east-1),
  `ECR_REPO` (default medassist), `IMAGE_TAG` (default `git rev-parse --short HEAD`, else `dev`), and
  `AWS_ACCOUNT_ID` resolved from `aws sts get-caller-identity --query Account --output text` (no
  hardcoded account). `REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"` and
  `IMAGE_URI="${REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"`.
- No change to the `Dockerfile`, `medassist/`, `app.py`, `requirements.txt`, or `.dockerignore`. The
  bot's brain is untouched; this video only adds the push tooling alongside the image.

Beat 4 builds on the Video 2 artifact by exact name: `docker build` builds from the inherited app-root
`Dockerfile`, the tag namespace is `medassist` (the same app), and the pushed image is exactly the v2
container. The script is the realization of the App Delta above.

app_artifact_in: the v2 `Dockerfile`, `.dockerignore`, `medassist/health.py` (`health_status`,
`mount_health`, `HEALTH_PATH`), `requirements.txt`, the frozen `medassist` package + `app.py`
app_artifact_out: `deploy/build_and_push.sh` (idempotent create-repo + ECR login + build + versioned
tag + push) and the versioned image URI `<acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>` in ECR

## Slides Outline

BEFORE-side concept deck (`before/slides/`) - presented, not filled in. One slide group, one concept
(push the local image to a registry so AWS can pull it, with a versioned tag):
- Slide 1: Title hook - "Push the Image to Amazon ECR." Subtitle: the bridge from the laptop container
  to the cloud.
- Slide 2: The problem felt - in video 2 `docker run` proved the container works on the laptop, but the
  tag lives only in the local Docker daemon. Point ECS at it and the pull fails: there is no registry
  to pull from. Present `local-image-cannot-deploy.mmd`.
- Slide 3: The concept - a container REGISTRY (Amazon ECR) is the handoff point between build and run.
  The push flow is always the same five steps in the same order: create-repository, login, build, tag,
  push. Present `ecr-push-flow.mmd`.
- Slide 4: The login detail - ECR auth is not a stored credential; `aws ecr get-login-password` mints a
  token valid about 12 hours, piped into `docker login --password-stdin`, fetched fresh each run. No
  secret in the script; the AWS account id comes from the caller's credentials.
- Slide 5: Why a versioned tag - tagging only `latest` is mutable and cannot be rolled back; a git-sha
  tag is a specific version ECS pins and can roll back to (video 10). Present `versioned-vs-latest.mmd`.
  Bridge into the build: we automate all five steps in `deploy/build_and_push.sh`. Next video starts
  the Terraform stack whose `image_uri` points at exactly the versioned URI this script produces.

## Deliverables

- **Before notebook (unsolved)**: `module_8/video_3/before/notebooks/push_to_ecr.ipynb`
- **After notebook (solved)**:    `module_8/video_3/after/notebooks/push_to_ecr.ipynb`
- **Before app (full copy)**:     `module_8/video_3/before/app/`  (== Video 2 after/app, byte-for-byte)
- **After app (full copy)**:      `module_8/video_3/after/app/`   (adds deploy/build_and_push.sh)
- **Before slides (HTML deck)**:  `module_8/video_3/before/slides/`

## Session Timing (~20-40 min recording)

| Section | Duration | Type |
|---------|----------|------|
| Section 0: Colab Setup (boto3 + AWS creds via getpass) | 3 min | Code (runnable) |
| Section 1: The problem - a local image has nowhere to be pulled from | 5 min | Problem markdown + naive "ECS cannot pull a local tag" demo (runnable) |
| Section 2: The registry diagrams (local-only fails; the 5-step push flow; versioned vs latest) | 7 min | Diagram (primary teaching device) |
| Section 3: Isolated demo - create an ECR repo and mint a login token with boto3 | 8 min | Beat 3, live-fill # None |
| Section 4: App build - assemble deploy/build_and_push.sh (create-repo, login, build, tag, push) | 9 min | Beat 4, live-fill # None |
| Section 5: Wrap-up, take-homes (arch mismatch, lifecycle, scan-on-push), bridge to Video 4 | 4 min | Markdown |
| **Total** | **~36 min** | |

# CONCEPT NOTEBOOK - Cell-by-Cell Content (Target: ~20-25 cells)

One concept this video (push the local image to a registry so AWS can pull it, with a versioned tag),
taught with the full 4-beat arc. This is an INFRA video: Docker is not available in Colab, so the
notebook teaches and inspects the push flow with boto3 and shell-step illustration rather than running
a live `docker push`; the real `deploy/build_and_push.sh` is run on the laptop on camera (V3.4). Setup
cells are fully runnable in both before and after. Teaching code cells are a bare `# None` in before;
filled and runnable in after.

## Cell 0 - Markdown: Title and Overview

```markdown
# Push the Image to Amazon ECR 🚢

In the last video we packaged MedAssist as a container and ran it on the laptop with
`docker run -p 7860:7860`. The image works. But it lives only in our laptop's Docker daemon, and AWS
cannot reach into our laptop to pull it. Before ECS can run the container, the image has to live
somewhere AWS can pull from: a container REGISTRY. On AWS that is Amazon ECR (Elastic Container
Registry).

In this video you will:
- Feel why a local image cannot be deployed: ECS has nowhere to pull it from.
- Learn the registry push flow, the same five steps in the same order every time: create-repository,
  log Docker in to ECR, build, tag with the full registry URI, push.
- See why ECR auth is a short-lived TOKEN (about 12 hours) minted on demand, not a stored password.
- Learn why the pushed tag must be a specific VERSION (a git sha), not just `latest`, so we can pin a
  known-good image and roll back later.
- Build the real `deploy/build_and_push.sh` that automates all five steps for MedAssist.

The big idea: a registry is the handoff point between "build" and "run". This video makes the image
exist in the cloud; the Terraform stack we start next points its `image_uri` at exactly the versioned
URI we push here.
```

## Cell 1 - Markdown: Section 0 - Environment Setup (Colab)

```markdown
## Section 0: Environment setup

This is an infrastructure video, so the tooling is the AWS CLI and Docker, not the model stack. Docker
is not available inside Colab, so in this notebook we TEACH and inspect the ECR push flow using `boto3`
(the AWS SDK for Python) and plain shell illustration; the real `docker build`/`docker push` runs on
the laptop on camera. We install `boto3`, then set AWS credentials with `getpass` so the ECR client
can authenticate. These setup cells are fully runnable; you fill in only the teaching cells later.

No model key is needed here: the bot's brain is frozen and we are only shipping the image.
```

## Cell 2 - Code: Installs

```python
!pip install -q boto3==1.43.29
```

## Cell 3 - Code: Imports + AWS credentials via getpass (runnable setup)

```python
import os
import base64
import getpass

import boto3

# boto3 reads AWS creds + region from the environment. We set them with getpass so the ECR client can
# authenticate without writing secrets into the notebook. (On the laptop / on ECS these come from the
# AWS credential chain and Secrets Manager respectively; getpass is just the Colab-friendly way here.)
if not os.environ.get("AWS_ACCESS_KEY_ID"):
    os.environ["AWS_ACCESS_KEY_ID"] = getpass.getpass("AWS Access Key Id: ")
if not os.environ.get("AWS_SECRET_ACCESS_KEY"):
    os.environ["AWS_SECRET_ACCESS_KEY"] = getpass.getpass("AWS Secret Access Key: ")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

AWS_REGION = os.environ["AWS_DEFAULT_REGION"]
ECR_REPO = "medassist"
print("boto3 ready; region:", AWS_REGION, "| target repo:", ECR_REPO)
```

## Cell 4 - Code: Resolve the account id and the registry URI (runnable setup)

```python
# The registry host is <account>.dkr.ecr.<region>.amazonaws.com. We resolve the account id from the
# caller's own credentials (no hardcoded account), exactly as the deploy script does with
# `aws sts get-caller-identity`. This is fully runnable setup so the demos below have a real URI shape.
sts = boto3.client("sts", region_name=AWS_REGION)
ACCOUNT_ID = sts.get_caller_identity()["Account"]
REGISTRY = f"{ACCOUNT_ID}.dkr.ecr.{AWS_REGION}.amazonaws.com"
print("account:", ACCOUNT_ID)
print("registry:", REGISTRY)
print("example image URI:", f"{REGISTRY}/{ECR_REPO}:<git-sha>")
```

## Cell 5 - Markdown: Beat 1 - the problem (a local image has nowhere to be pulled from)

```markdown
## Section 1: The problem - a local image cannot be deployed

In video 2 we ran the container on the laptop. That image is tagged in the LOCAL Docker daemon, for
example `medassist:dev`. When ECS Fargate starts a task it does a `docker pull` of the image you point
it at - but it pulls from a registry, not from your laptop. There is no path from an AWS task back into
your local Docker daemon. So a local-only tag is, from the cloud's point of view, an image that does
not exist.

<!-- on camera: stress that "it runs on my machine" is exactly the gap a registry closes. The image is
real, but it is in the wrong place. ECS needs a URL it can pull from, and that URL is an ECR repo. -->
```

## Cell 6 - Code: Beat 1 naive demo (runnable, shows the pain)

```python
# Show the gap concretely: the ECR repo does not exist yet, so there is nothing for ECS to pull.
ecr = boto3.client("ecr", region_name=AWS_REGION)
try:
    resp = ecr.describe_repositories(repositoryNames=[ECR_REPO])
    print("repo exists:", resp["repositories"][0]["repositoryUri"])
except ecr.exceptions.RepositoryNotFoundException:
    print(f"no ECR repository named '{ECR_REPO}' yet")
    print("=> ECS would try to pull", f"{REGISTRY}/{ECR_REPO}:<sha>", "and get image-not-found")
# The local 'medassist:dev' image from video 2 is real, but it is not in any registry. That is the gap.
```

## Cell 7 - Markdown: Beat 2 - the local-only-fails diagram

```markdown
## Section 2: From laptop to cloud (diagram first)

Before any code, picture where the image lives. On the left, the laptop Docker daemon holds the image
and `docker run` works. On the right, an ECS task tries to pull that tag and cannot, because the local
daemon is not reachable from AWS.

<!-- DIAGRAM: local-image-cannot-deploy -->

The diagram shows the local image running fine on the laptop while ECS fails to pull it across the
boundary. The missing piece is a registry that AWS can read.
```

## Cell 8 - Markdown: Beat 2 - the five-step push flow diagram

```markdown
The fix is to push the image to Amazon ECR. The push flow is always the same five steps in the same
order: create the repository, log Docker in to ECR, build, tag with the full registry URI, push.

<!-- DIAGRAM: ecr-push-flow -->

The diagram shows the numbered pipeline (create-repository, login with a short-lived token, build, tag
to <acct>.dkr.ecr.<region>.amazonaws.com/medassist:<sha>, push) landing the versioned image in ECR,
with ECS pulling that exact versioned tag.
```

## Cell 9 - Markdown: Beat 2 - the versioned-vs-latest diagram

```markdown
One more decision before we build: which TAG do we push? Tagging everything `latest` is mutable, so
you can never point back at a specific older image. A git-sha tag is a specific version ECS can pin and
roll back to.

<!-- DIAGRAM: versioned-vs-latest -->

The diagram contrasts pushing only `latest` (cannot roll back) with pushing a versioned git-sha tag
(ECS pins it and can roll back to a prior sha). We tag both, but the versioned one is what ECS pins.
```

## Cell 10 - Markdown: Beat 3 - isolated demo lead-in (create repo + mint a token)

```markdown
## Section 3: Isolated demo - create a repo and mint a login token (boto3)

Let's do the first two steps of the flow in isolation with boto3, no Docker needed. We create the ECR
repository (idempotently, so re-running is safe) and then mint the ECR authorization token and decode
it to see it is a short-lived `AWS:<password>` credential, not a stored secret. This is exactly what
`aws ecr create-repository` and `aws ecr get-login-password` do under the hood; the script uses the
CLI, here we use the SDK to SEE each piece.

<!-- on camera: create the repo and show the returned repositoryUri; then call get_authorization_token,
base64-decode it to reveal "AWS:<token>", and point out expiresAt is about 12 hours out - that is why
the script fetches a fresh token every run instead of storing one. -->
```

## Cell 11 - Code: Beat 3 - create the ECR repository idempotently (bare # None)

```python
# Create the ECR repo with boto3, idempotently (re-running must not fail). scanOnPush enables a
# vulnerability scan on every push.
# 1. ecr = boto3.client("ecr", region_name=AWS_REGION)
# 2. try:
#        out = ecr.create_repository(repositoryName=ECR_REPO,
#                                    imageScanningConfiguration={"scanOnPush": True})
#        uri = out["repository"]["repositoryUri"]
#    except ecr.exceptions.RepositoryAlreadyExistsException:           # idempotent: already there is ok
#        uri = ecr.describe_repositories(repositoryNames=[ECR_REPO])["repositories"][0]["repositoryUri"]
# 3. print("repository ready:", uri)   # <acct>.dkr.ecr.<region>.amazonaws.com/medassist
# None
```

## Cell 12 - Code: Beat 3 - mint and decode the ECR login token (bare # None)

```python
# Mint the ECR auth token and decode it to see it is a short-lived AWS:<password> credential.
# 1. tok = ecr.get_authorization_token()["authorizationData"][0]
# 2. user, password = base64.b64decode(tok["authorizationToken"]).decode().split(":", 1)  # "AWS:<pwd>"
# 3. print("docker login user:", user)                 # always "AWS"
# 4. print("token expires at:", tok["expiresAt"])      # ~12h from now -> fetch fresh each run
# 5. print("this is what `aws ecr get-login-password | docker login --password-stdin` pipes in")
# None
```

## Cell 13 - Markdown: Beat 4 - app build lead-in

```markdown
## Section 4: Build the deploy/build_and_push.sh script

Now we automate the full five-step flow for MedAssist in `deploy/build_and_push.sh`, a new file next to
the `medassist` package (not inside it). It uses the AWS CLI and Docker CLI and runs the steps in this
exact order: create-repository (idempotent), `get-login-password | docker login`, `docker build` from
the video 2 Dockerfile, `docker tag` to the full ECR URI (versioned plus latest), and `docker push`.

<!-- on camera: emphasize we build from the inherited app-root Dockerfile by name; the account id and
region come from the environment / caller credentials (no hardcoded secret); IMAGE_TAG defaults to the
git short sha so every push is a specific version; we tag both the sha and latest but ECS pins the sha.
We assemble it in pieces below, then show the whole file. -->
```

## Cell 14 - Code: Beat 4 - config + resolved URIs (bare # None)

```python
# The script's configuration block: env-overridable defaults, account id from the caller, the URIs.
# Write these as the top of deploy/build_and_push.sh (shown here as the shell lines to fill in).
# 1. set -euo pipefail
# 2. AWS_REGION="${AWS_REGION:-us-east-1}"
# 3. ECR_REPO="${ECR_REPO:-medassist}"
# 4. IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD 2>/dev/null || echo dev)}"   # versioned
# 5. AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
# 6. REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
# 7. IMAGE_URI="${REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"
# None
```

## Cell 15 - Code: Beat 4 - steps 1 and 2, create-repo and login (bare # None)

```python
# Steps 1-2 of the flow as shell lines: create the repo (idempotent) and log Docker in to ECR.
# 1. aws ecr create-repository \
#        --repository-name "${ECR_REPO}" --region "${AWS_REGION}" \
#        --image-scanning-configuration scanOnPush=true \
#        >/dev/null 2>&1 || echo "    repository already exists (ok)"      # idempotent
# 2. aws ecr get-login-password --region "${AWS_REGION}" \
#        | docker login --username AWS --password-stdin "${REGISTRY}"      # token valid ~12h
# None
```

## Cell 16 - Code: Beat 4 - steps 3, 4, 5, build, tag, push (bare # None)

```python
# Steps 3-5 as shell lines: build from the video 2 Dockerfile, tag (versioned + latest), push both.
# 1. docker build -t "${ECR_REPO}:${IMAGE_TAG}" "${APP_DIR}"             # APP_DIR = app root (Dockerfile)
# 2. docker tag "${ECR_REPO}:${IMAGE_TAG}" "${IMAGE_URI}"               # versioned URI ECS pins
# 3. docker tag "${ECR_REPO}:${IMAGE_TAG}" "${REGISTRY}/${ECR_REPO}:latest"   # convenience only
# 4. docker push "${IMAGE_URI}"
# 5. docker push "${REGISTRY}/${ECR_REPO}:latest"
# 6. echo "Pinned image for ECS: ${IMAGE_URI}"
# None
```

## Cell 17 - Markdown: Beat 4 - confirm the flow order and the versioned URI

```markdown
Confirm the script does the right thing without a live push: assert the five steps appear in the right
order and that the pushed image URI is a specific version (not just latest). This mirrors exactly what
the smoke test for this video checks by running the script against mocked `aws` and `docker` CLIs.

<!-- on camera: read back the assembled deploy/build_and_push.sh, point at the five steps in order, and
confirm IMAGE_URI ends in the git sha, not latest. Then run it for real on the laptop (V3.4) and show
the image and its tag appear in the ECR console. -->
```

## Cell 18 - Code: Beat 4 - assert the step order on the assembled script (bare # None)

```python
# Inspect the assembled script text and assert the five steps appear in order (no live push).
# 1. script = open("deploy/build_and_push.sh").read()
# 2. steps = ["aws ecr create-repository", "docker login", "docker build", "docker tag", "docker push"]
# 3. positions = [script.index(s) for s in steps]            # raises if any step is missing
# 4. assert positions == sorted(positions), "steps must be in flow order"
# 5. image_uri_line = [l for l in script.splitlines() if "IMAGE_URI=" in l][0]
# 6. assert "latest" not in image_uri_line, "the pinned image URI must be a version, not latest"
# 7. print("flow order ok; pinned URI is versioned")
# None
```

## Cell 19 - Markdown: Wrap-up and take-homes

```markdown
## Wrap-up: the image now lives in the cloud

You built the bridge from a local container to a deployable one. A container registry (Amazon ECR) is
the handoff point between build and run: the push flow is the same five steps in the same order
(create-repository, login, build, tag, push), the login is a short-lived token minted on demand, and
the pushed tag is a specific git-sha VERSION (plus a convenience `latest`) so ECS can pin it and roll
back. `deploy/build_and_push.sh` automates all of it and prints the versioned image URI that the
Terraform stack will consume.

Production take-homes:
- Build for the target architecture. On an Apple Silicon Mac, `docker build` defaults to arm64, but
  ECS Fargate runs linux/amd64 by default, so an arm64 image fails at task start with "exec format
  error". Build with `docker buildx build --platform linux/amd64` (or set the task's runtime platform)
  so the image matches where it runs.
- Never deploy by `latest` alone. `latest` is a mutable pointer; pin an immutable, versioned tag (a git
  sha) so a deploy is reproducible and a rollback is a one-line tag change (video 10). Turning on TAG
  IMMUTABILITY on the ECR repo enforces this by rejecting overwrites.
- Scan on push and clean up. `scanOnPush=true` runs a vulnerability scan on every push, which matters
  for a regulated medical product; an ECR LIFECYCLE POLICY (keep the last N tagged images, expire
  untagged ones) keeps storage and the attack surface small.
- Keep secrets out of the image and out of the script. The account id comes from the caller's
  credentials, never hardcoded; runtime secrets (API keys) are injected on ECS from Secrets Manager
  (video 7), not baked into the image. Encryption at rest (KMS) on the repo is the HIPAA-epilogue
  hardening (E3).

Next video: the image exists in ECR, but nothing is standing up to run it yet. We start the Terraform
project (provider, remote state, variables), and its `image_uri` variable points at exactly the
versioned URI we just pushed - the seam where the build flow and the infra flow meet.
```

# VERIFICATION CHECKLIST

- [ ] Video title and learning objectives clear (push the local image to ECR with a versioned tag)
- [ ] App Delta states before/app contents and the after/app additions, by exact artifact name
- [ ] before/app == Video 2 after/app recorded (byte-for-byte); app_artifact_in == Video 2 app_artifact_out
- [ ] Colab setup: install (boto3 1.43.29) + imports + AWS creds via getpass + account/registry resolve, all runnable
- [ ] The one concept has all 4 beats (problem, diagram, isolated `# None`, app-build `# None`)
- [ ] Three diagram placeholders present (local-image-cannot-deploy, ecr-push-flow, versioned-vs-latest), all indexed in Context
- [ ] Every teaching code cell is a bare `# None` (no leaked solution, no tiers, no signature stubs)
- [ ] Beat 3 is an isolated demo (boto3 create_repository + get_authorization_token, no Docker, no app)
- [ ] Beat 4 advances MedAssist: assembles deploy/build_and_push.sh (create-repo, login, build, tag, push)
- [ ] Beat 4 references the prior app artifact by exact name (the v2 Dockerfile / APP_DIR; the medassist image)
- [ ] app_artifact_in / app_artifact_out stated
- [ ] Slides outline present (5-slide concept deck, before side only)
- [ ] No new application libraries (infra video); deploy tooling is AWS CLI v2 + Docker CLI; notebook uses boto3
- [ ] Versioned-tag (git sha) and idempotent create-repo taught; latest is convenience only
- [ ] Library versions pinned to web-verified current stable (boto3 1.43.x, AWS CLI v2 2.35.x)
- [ ] Recording timing reasonable for one video (~36 min)
- [ ] Bridges to Video 4 (start the Terraform project; image_uri points at this video's URI) in the wrap-up

# RESEARCH VALIDATED (June 2026)

1. https://docs.aws.amazon.com/AmazonECR/latest/userguide/docker-push-ecr-image.html - the push flow is
   authenticate (get-login-password), tag the image to the registry URI, then docker push; the
   repository must be created first with aws ecr create-repository. Confirms the five-step order the
   build_and_push.sh script and the diagram use.
2. https://docs.aws.amazon.com/cli/latest/reference/ecr/get-login-password.html - get-login-password
   (AWS CLI v2, 2.35.x) retrieves a token via GetAuthorizationToken to pipe into
   docker login --password-stdin; the username is always "AWS". Justifies the login step and the
   --password-stdin pattern (no stored password).
3. https://github.com/aws/aws-cli/issues/7977 - the ECR authorization token is valid for only 12 hours
   and must be refreshed; you re-run get-login-password rather than store it. Justifies "token fetched
   fresh each run" in the script, the diagram, and the slide.
4. https://repost.aws/knowledge-center/ecr-image-tag (ECR image tagging re:Post) - the best practice is
   IMMUTABLE tagging; you must explicitly tag latest, and immutable tags let you rely on a descriptive
   tag. Supports the versioned-vs-latest concept and the immutability take-home.
5. https://devops.stackexchange.com/questions/ (container image promotion in ECR/ECS) - it is common to
   tag images by version / git sha / branch; the same image can carry several tags. Confirms tagging a
   versioned sha plus latest, and pinning the sha for ECS, as in the script.
6. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/ecr.html - the boto3 ecr
   client exposes create_repository (with imageScanningConfiguration scanOnPush) and
   get_authorization_token; RepositoryAlreadyExistsException is raised when the repo exists. Confirms
   the isolated boto3 demo (Beat 3) and the idempotent create-repository pattern.
7. https://github.com/aws-cloudformation/aws-cloudformation-resource-providers-ecr/issues/245 -
   aws ecr create-repository --image-scanning-configuration scanOnPush=true enables automatic
   vulnerability scanning on push. Supports the scanOnPush argument in the script and the scan-on-push
   take-home for a regulated product.
8. https://docs.aws.amazon.com/AmazonECR/latest/userguide/lifecycle_policy_examples.html (ECR lifecycle
   policies) - lifecycle policies expire untagged/old images and keep the last N tagged, controlling
   cost and the attack surface. Supports the lifecycle-policy take-home.
9. https://docs.docker.com/build/building/multi-platform/ and the Apple Silicon "exec format error"
   reports - docker build on arm64 Macs produces arm64 images that fail on linux/amd64 hosts (Fargate
   default) with "exec format error"; build with buildx --platform linux/amd64 to match the target.
   Supports the architecture-mismatch felt-pain take-home.
10. https://docs.aws.amazon.com/AmazonECR/latest/userguide/encryption-at-rest.html - ECR encrypts images
    at rest and supports KMS-managed encryption at rest for the repository. Supports the KMS-at-rest
    hardening note bridged to the HIPAA epilogue (E3).
