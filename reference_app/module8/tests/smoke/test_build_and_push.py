"""Smoke check for deploy/build_and_push.sh (Module 8, video 3, V3.3). aws + docker CLIs MOCKED.

We run the real script with fake `aws`, `docker`, and `git` executables placed first on PATH. Each
fake logs its argv to a file and returns canned output, so NO live AWS or Docker call happens. The
test then asserts the script invoked the steps in the right order (create-repository, get-login-
password, login, build, tag, push) and built the correct versioned ECR image URI.
"""

from __future__ import annotations

import os
import stat
import subprocess

_APP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCRIPT = os.path.join(_APP_ROOT, "deploy", "build_and_push.sh")

_FAKE_ACCOUNT = "123456789012"
_REGION = "us-east-1"
_REPO = "medassist"
_TAG = "abc1234"

# A fake CLI that appends "<name> <args...>" to $CALLLOG and prints canned stdout for the subcommands
# the script reads (sts account id, ecr login password).
_FAKE_TEMPLATE = """#!/usr/bin/env bash
echo "{name} $*" >> "$CALLLOG"
case "{name} $*" in
  "aws sts get-caller-identity"*) echo "{account}" ;;
  "aws ecr get-login-password"*)  echo "fake-login-token" ;;
  "git rev-parse"*)               echo "{tag}" ;;
esac
exit 0
"""


def _write_fake(path: str, name: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_FAKE_TEMPLATE.format(name=name, account=_FAKE_ACCOUNT, tag=_TAG))
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


def test_build_and_push_invokes_cli_steps_in_order(tmp_path):
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    for name in ("aws", "docker", "git"):
        _write_fake(str(bindir / name), name)
    calllog = tmp_path / "calls.log"

    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "CALLLOG": str(calllog),
        "AWS_REGION": _REGION,
        "ECR_REPO": _REPO,
        "IMAGE_TAG": _TAG,
    }
    result = subprocess.run(
        ["bash", _SCRIPT], env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, f"script failed: {result.stderr}\n{result.stdout}"

    calls = calllog.read_text().strip().splitlines()
    joined = "\n".join(calls)
    registry = f"{_FAKE_ACCOUNT}.dkr.ecr.{_REGION}.amazonaws.com"
    image_uri = f"{registry}/{_REPO}:{_TAG}"

    # the required steps are all present
    assert any("aws ecr create-repository" in c for c in calls), "creates the ECR repo"
    assert any("aws ecr get-login-password" in c for c in calls), "fetches the ECR login token"
    assert any("docker login" in c and registry in c for c in calls), "logs Docker in to the registry"
    assert any(c.startswith("docker build") for c in calls), "builds the image"
    assert any(f"docker tag" in c and image_uri in c for c in calls), "tags the versioned ECR URI"
    assert any(c == f"docker push {image_uri}" for c in calls), "pushes the versioned image"

    # V3.2: the pushed tag is versioned, not only 'latest'
    assert _TAG != "latest" and image_uri in joined, "the image tag is a specific version, not latest"

    # ordering: create-repo -> login -> build -> tag -> push
    def _first(substr: str) -> int:
        return next(i for i, c in enumerate(calls) if substr in c)

    assert _first("aws ecr create-repository") < _first("docker login")
    assert _first("docker login") < _first("docker build")
    assert _first("docker build") < _first(f"docker tag")
    assert _first(f"docker tag") < _first(f"docker push {image_uri}")
