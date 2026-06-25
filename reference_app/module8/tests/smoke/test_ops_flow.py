"""Smoke checks for the go-live + operations flow (Module 8, videos 8 and 10). No cloud.

V8.3: the documented go-live applies a SAVED plan file (terraform_plans/*.tfplan), never a bare apply.
V10.1/V10.2: the update + rollback flows are documented and the push script supports a versioned tag.
V10.3: the teardown is DOCUMENTED ONLY - no automation runs `terraform destroy`, no `.tfstate` is
deleted. V10.4: the update path produces a new versioned tag (reusing the v3 mocked-CLI smoke shape).

These read the committed runbook + scripts as text; nothing runs against AWS.
"""

from __future__ import annotations

import os

_APP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_RUNBOOK = os.path.join(_APP_ROOT, "terraform", "RUNBOOK.md")
_PUSH = os.path.join(_APP_ROOT, "deploy", "build_and_push.sh")


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def test_runbook_exists():
    assert os.path.exists(_RUNBOOK), "the production runbook (go-live + ops) exists"


def test_go_live_applies_a_saved_plan_file():
    """V8.1/V8.3 house rule: plan -out terraform_plans/*.tfplan, then apply that SAVED file."""
    text = _read(_RUNBOOK)
    assert "terraform plan -out terraform_plans/" in text, "plan writes to a saved tfplan file"
    assert "terraform apply terraform_plans/" in text, "apply targets the saved tfplan file (not bare)"
    # there is no bare `terraform apply` followed by a newline (a bare apply would violate the rule)
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("terraform apply"):
            assert "terraform_plans/" in stripped, f"apply must target a saved plan, found: {stripped}"


def test_update_and_rollback_are_documented():
    """V10.1/V10.2: the update and rollback flows are written down and rely on the versioned tag."""
    text = _read(_RUNBOOK)
    assert "Update" in text and "Roll back" in text, "update + rollback sections exist"
    assert "IMAGE_TAG=" in text, "update ships a new versioned image via IMAGE_TAG"
    assert "previous-sha" in text or "prior" in text.lower(), "rollback points at the prior version"


def test_push_script_supports_versioned_tag_for_updates():
    """V10.4: the push script takes a versioned IMAGE_TAG (so update/rollback can pin a version)."""
    push = _read(_PUSH)
    assert 'IMAGE_TAG="${IMAGE_TAG:-' in push, "the image tag is a configurable version"


def test_teardown_is_documented_only_never_executed():
    """V10.3 house rule: the runbook documents destroy but marks it human-only; no automation destroys."""
    text = _read(_RUNBOOK)
    assert "terraform destroy" in text or "plan -destroy" in text, "teardown command is documented"
    lowered = text.lower()
    assert "documented only" in lowered or "run by a human only" in lowered, "destroy is human-only"
    assert "never delete" in lowered and ".tfstate" in text, "the .tfstate is never deleted (house rule)"
