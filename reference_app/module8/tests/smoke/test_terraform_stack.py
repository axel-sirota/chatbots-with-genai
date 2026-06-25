"""Smoke checks for the Terraform stack HCL (Module 8, videos 4-9). No cloud, no apply.

These run `terraform fmt -check` and `terraform validate` against the committed HCL after a
`terraform init -backend=false` (which validates the configuration WITHOUT configuring remote state or
making any AWS call). They are the V4.4 / V5.3 / V6.4 / V7.4 / V9.4 smoke rows: the HCL is well-formed
and internally consistent. The real `terraform plan`/`apply` against AWS is the on-camera manual step.

If the `terraform` binary is not on PATH (e.g. a minimal CI image), the binary-dependent checks skip
loudly rather than fail - the file-presence and house-rule checks still run.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

_APP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TF_DIR = os.path.join(_APP_ROOT, "terraform")
_HAVE_TF = shutil.which("terraform") is not None

# The full set of HCL files the module ships by the end (each added in its video).
_EXPECTED_TF_FILES = [
    "provider.tf",
    "backend.tf",
    "variables.tf",
    "vpc.tf",
    "ecs_cluster.tf",
    "ecs_service.tf",
    "alb.tf",
    "outputs.tf",
    "secrets.tf",
    "iam.tf",
    "monitoring.tf",
]


def _read(name: str) -> str:
    with open(os.path.join(_TF_DIR, name), encoding="utf-8") as fh:
        return fh.read()


def _tf(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["terraform", *args], cwd=_TF_DIR, capture_output=True, text=True, timeout=300
    )


def test_present_tf_files_are_real_hcl():
    """Every terraform/*.tf that exists is non-empty HCL (files are added video by video)."""
    present = [f for f in _EXPECTED_TF_FILES if os.path.exists(os.path.join(_TF_DIR, f))]
    assert "provider.tf" in present and "variables.tf" in present, "the skeleton files exist"
    for name in present:
        assert _read(name).strip(), f"{name} is non-empty"


def test_backend_uses_native_lockfile_not_dynamodb():
    """V4.2 (current best practice): S3 remote state with use_lockfile, not the deprecated DynamoDB lock."""
    backend = _read("backend.tf")
    assert 'backend "s3"' in backend, "remote state is on S3"
    assert "use_lockfile" in backend, "S3-native state locking is enabled"
    # Check the actual HCL directives, not prose: strip comment lines before asserting absence.
    hcl_lines = [ln for ln in backend.splitlines() if not ln.lstrip().startswith("#")]
    hcl = "\n".join(hcl_lines)
    assert "dynamodb_table" not in hcl, "the deprecated DynamoDB lock directive is not used"


def test_terraform_plans_dir_is_gitignored():
    """V4.3 house rule: terraform_plans/ exists and is gitignored (saved plans are never committed)."""
    gi = os.path.join(_TF_DIR, "terraform_plans", ".gitignore")
    assert os.path.exists(gi), "terraform_plans/.gitignore exists"
    text = open(gi, encoding="utf-8").read()
    assert "*" in text and "!.gitignore" in text, "everything but .gitignore is ignored"


def test_task_role_has_no_wildcard_actions():
    """V7.4: the IAM policies grant no wildcard ACTION. We check the actual `actions = [...]` lists in
    the HCL (not comments or resource lists): no statement may use "*" as an action. Resource "*" is
    allowed only where the API is not resource-scoped (KMS via-service condition, CloudWatch read), and
    the task role is scoped to specific Bedrock actions.
    """
    if not os.path.exists(os.path.join(_TF_DIR, "iam.tf")):
        pytest.skip("iam.tf not built yet")
    iam = _read("iam.tf")
    # collect every actions = [ ... ] block and assert none contains a bare "*"
    import re as _re

    action_blocks = _re.findall(r"actions\s*=\s*\[(.*?)\]", iam, _re.DOTALL)
    assert action_blocks, "the IAM policy documents declare action lists"
    for block in action_blocks:
        items = [a.strip().strip('"') for a in block.split(",") if a.strip()]
        assert "*" not in items, f"no wildcard action allowed, found in: {items}"
    # the execution role reads only the two named MedAssist secret ARNs
    assert "aws_secretsmanager_secret.openai.arn" in iam, "execution role reads only the named secrets"
    # the task role is scoped to specific Bedrock actions, not broad
    assert "InvokeBedrockModel" in iam and "task_runtime" in iam, "task role scoped to specific Bedrock actions"


def test_secrets_are_referenced_by_arn_not_plaintext():
    """V7.1: the task definition pulls secrets via valueFrom (ARN), no plaintext key in the task def."""
    if not os.path.exists(os.path.join(_TF_DIR, "ecs_service.tf")):
        pytest.skip("ecs_service.tf not built yet")
    svc = _read("ecs_service.tf")
    assert "valueFrom" in svc and "aws_secretsmanager_secret.openai.arn" in svc, "secrets via valueFrom ARN"
    # no obvious hardcoded key literal in the task definition
    import re as _re

    assert not _re.search(r"sk-[A-Za-z0-9]{20}", svc), "no hardcoded key literal in the task definition"


def test_alb_target_group_uses_ip_targets_and_health_path():
    """V6.2: the ALB target group uses IP targets (Fargate awsvpc) and health-checks the /health path."""
    if not os.path.exists(os.path.join(_TF_DIR, "alb.tf")):
        pytest.skip("alb.tf not built yet")
    alb = _read("alb.tf")
    assert 'target_type = "ip"' in alb, "Fargate awsvpc requires IP targets"
    assert 'path                = "/health"' in alb, "health check probes the medassist health path"


@pytest.mark.skipif(not _HAVE_TF, reason="terraform binary not on PATH")
def test_terraform_fmt_is_clean():
    """V4.4: terraform fmt -check passes (the HCL is canonically formatted)."""
    result = _tf("fmt", "-check", "-recursive", "-no-color")
    assert result.returncode == 0, f"terraform fmt found unformatted files:\n{result.stdout}"


@pytest.mark.skipif(not _HAVE_TF, reason="terraform binary not on PATH")
def test_terraform_validate_passes():
    """V4.4/V5.3/V6.4/V7.4/V9.4: terraform validate passes after a backend-less init (no AWS call)."""
    init = _tf("init", "-backend=false", "-input=false", "-no-color")
    assert init.returncode == 0, f"terraform init -backend=false failed:\n{init.stderr}"
    result = _tf("validate", "-no-color")
    assert result.returncode == 0, f"terraform validate failed:\n{result.stdout}\n{result.stderr}"
