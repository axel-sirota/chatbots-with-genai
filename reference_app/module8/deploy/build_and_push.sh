#!/usr/bin/env bash
# build_and_push.sh - build the MedAssist image and push it to Amazon ECR (Module 8, video 3).
#
# This is the bridge from the local container (video 2) to the cloud: it creates the ECR repository
# (idempotently), authenticates Docker to ECR, then builds, tags, and pushes a VERSIONED image so ECS
# has an image to pull and a specific version to pin (and to roll back to, video 10).
#
# It does the steps in this exact order (the smoke test asserts the order against mocked CLIs):
#   1. aws ecr create-repository   (idempotent: a "RepositoryAlreadyExistsException" is fine)
#   2. aws ecr get-login-password | docker login --password-stdin   (token valid ~12h)
#   3. docker build
#   4. docker tag   -> <acct>.dkr.ecr.<region>.amazonaws.com/<repo>:<version>
#   5. docker push
#
# The tag is VERSIONED (a git short sha by default, or $IMAGE_TAG if set), never only "latest", so a
# specific image can be pinned and rolled back. We also tag "latest" for convenience, but the
# versioned tag is the one ECS pins.
#
# Validated against the AWS ECR userguide push-an-image flow and the get-login-password CLI reference
# (2026-06-25). NO secret is hardcoded; the AWS account id and region come from the environment / the
# caller's AWS credentials. This script makes real cloud calls when run for real (the on-camera step,
# V3.4); in tests the aws and docker CLIs are mocked, so no live call happens.

set -euo pipefail

# --- configuration (all overridable by the environment) ---
AWS_REGION="${AWS_REGION:-us-east-1}"
ECR_REPO="${ECR_REPO:-medassist}"
# The image version: prefer an explicit IMAGE_TAG, else the current git short sha, else "dev".
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD 2>/dev/null || echo dev)}"

# The directory this script lives in, so it can find the Dockerfile at the app root regardless of cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Resolve the AWS account id from the caller's credentials (no hardcoded account).
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"

echo "==> Target image: ${IMAGE_URI}"

# 1. Create the ECR repository (idempotent - ignore the already-exists error).
echo "==> Ensuring ECR repository '${ECR_REPO}' exists"
aws ecr create-repository \
  --repository-name "${ECR_REPO}" \
  --region "${AWS_REGION}" \
  --image-scanning-configuration scanOnPush=true \
  >/dev/null 2>&1 || echo "    repository already exists (ok)"

# 2. Authenticate Docker to ECR (the login token is valid ~12h).
echo "==> Logging Docker in to ECR"
aws ecr get-login-password --region "${AWS_REGION}" \
  | docker login --username AWS --password-stdin "${REGISTRY}"

# 3. Build the image from the app-root Dockerfile.
echo "==> Building image"
docker build -t "${ECR_REPO}:${IMAGE_TAG}" "${APP_DIR}"

# 4. Tag the built image with the full ECR URI (versioned) and also "latest".
echo "==> Tagging ${ECR_REPO}:${IMAGE_TAG} -> ${IMAGE_URI}"
docker tag "${ECR_REPO}:${IMAGE_TAG}" "${IMAGE_URI}"
docker tag "${ECR_REPO}:${IMAGE_TAG}" "${REGISTRY}/${ECR_REPO}:latest"

# 5. Push both tags. The VERSIONED tag is the one ECS pins; "latest" is convenience only.
echo "==> Pushing ${IMAGE_URI}"
docker push "${IMAGE_URI}"
docker push "${REGISTRY}/${ECR_REPO}:latest"

echo "==> Done. Pinned image for ECS: ${IMAGE_URI}"
