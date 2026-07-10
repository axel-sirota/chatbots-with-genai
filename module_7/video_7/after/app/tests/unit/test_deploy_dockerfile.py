"""Module 7 video 7 (docker-space) unit checks: the Dockerfile + the Docker Space README variant.

V7.3 (no network, static lint): the Dockerfile builds from a Python base, installs the pinned
requirements.txt, and serves the app on port 7860 (the Space app_port). V7.2: the Docker-Space README
frontmatter uses sdk: docker and app_port: 7860 (instead of sdk: gradio).

No network. These read the committed Dockerfile and README-docker.md only.
"""

from __future__ import annotations

import os

import yaml

_MODULE7_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DOCKERFILE = os.path.join(_MODULE7_ROOT, "Dockerfile")
_README_DOCKER = os.path.join(_MODULE7_ROOT, "README-docker.md")


def _dockerfile_text() -> str:
    with open(_DOCKERFILE, "r", encoding="utf-8") as fh:
        return fh.read()


def test_dockerfile_builds_from_python_base_and_installs_pinned_requirements():
    """V7.3: the Dockerfile starts from a Python base and pip-installs requirements.txt."""
    text = _dockerfile_text()
    assert "FROM python:" in text, "the Dockerfile must build from a Python base image"
    assert "requirements.txt" in text, "the Dockerfile must install the pinned requirements.txt"
    assert "pip install" in text and "-r requirements.txt" in text, (
        "the Dockerfile must run pip install -r requirements.txt"
    )


def test_dockerfile_serves_on_port_7860():
    """V7.3/V7.1: the Dockerfile exposes/serves port 7860 (the Space app_port) and binds 0.0.0.0."""
    text = _dockerfile_text()
    assert "7860" in text, "the Dockerfile must use the Space app_port 7860"
    assert "EXPOSE 7860" in text, "the Dockerfile must EXPOSE 7860"
    assert "0.0.0.0" in text, "the container must bind Gradio to 0.0.0.0 so the platform can route to it"


def test_dockerfile_runs_as_non_root_user():
    """V7.1: the Dockerfile runs as the HF non-root uid-1000 user (recommended Docker Space practice)."""
    text = _dockerfile_text()
    assert "useradd" in text and "1000" in text, "the Dockerfile should create the uid-1000 user"
    assert "USER user" in text, "the Dockerfile should switch to the non-root user"


def test_docker_readme_variant_uses_sdk_docker_and_app_port():
    """V7.2: the Docker-Space README frontmatter uses sdk: docker and app_port: 7860, not sdk: gradio."""
    with open(_README_DOCKER, "r", encoding="utf-8") as fh:
        fm = yaml.safe_load(fh.read().split("---", 2)[1])
    assert fm.get("sdk") == "docker", "the Docker variant must declare sdk: docker"
    assert fm.get("app_port") == 7860, "the Docker variant must set app_port: 7860"
    assert "sdk_version" not in fm, "the Docker variant has no sdk_version (the Dockerfile defines the build)"
