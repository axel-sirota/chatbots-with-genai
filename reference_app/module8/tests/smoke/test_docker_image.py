"""Smoke checks for the Module 8 container image (video 2). No cloud, no docker daemon needed.

V2.3: the Dockerfile is a well-formed ECS image spec (slim Python base, installs the PINNED
requirements, EXPOSE 7860, binds 0.0.0.0, CMD runs app.py) and the inherited app still imports inside
that packaging. We read the committed Dockerfile / .dockerignore / requirements.txt as text (a static
lint) rather than running `docker build`, so the check is fast and needs no daemon; the real
`docker build` + `docker run` is the on-camera manual step (V2.4). The health endpoint (V2.2) gets its
own behavioral smoke in test_health.py.
"""

from __future__ import annotations

import os
import re

_APP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DOCKERFILE = os.path.join(_APP_ROOT, "Dockerfile")
_DOCKERIGNORE = os.path.join(_APP_ROOT, ".dockerignore")
_REQUIREMENTS = os.path.join(_APP_ROOT, "requirements.txt")


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def test_dockerfile_has_required_ecs_directives():
    """V2.1: slim Python base, installs requirements, EXPOSE 7860, binds 0.0.0.0, CMD runs app.py."""
    text = _read(_DOCKERFILE)
    assert re.search(r"^FROM python:3\.\d+-slim", text, re.MULTILINE), "slim Python base image"
    assert "pip install --no-cache-dir -r requirements.txt" in text, "installs pinned requirements"
    assert "EXPOSE 7860" in text, "exposes the container port 7860"
    assert "GRADIO_SERVER_NAME=0.0.0.0" in text, "binds Gradio to 0.0.0.0 so the ALB can reach it"
    assert 'CMD ["python", "app.py"]' in text, "runs the app.py entry point"


def test_dockerfile_runs_as_non_root():
    """A least-privilege container: the running process drops to a non-root user."""
    text = _read(_DOCKERFILE)
    assert "useradd" in text and "USER appuser" in text, "creates and switches to a non-root user"


def test_dockerignore_excludes_secrets_and_bulk_data():
    """The build context must not carry env files (secrets) or the large corpus into the image."""
    text = _read(_DOCKERIGNORE)
    for pattern in (".env", "assets/", "__pycache__/", "terraform/"):
        assert pattern in text, f".dockerignore must exclude {pattern}"


def test_requirements_are_pinned():
    """V2.1/V2.3: every runtime dependency is pinned to an exact version (== ), so the build repeats."""
    lines = [
        ln.strip()
        for ln in _read(_REQUIREMENTS).splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert lines, "requirements.txt has dependency lines"
    unpinned = [ln for ln in lines if "==" not in ln and not ln.startswith("-")]
    assert not unpinned, f"every dependency must be pinned with ==, found unpinned: {unpinned}"


def test_inherited_app_imports_inside_the_packaging():
    """V2.3: the inherited medassist brain still imports cleanly (the image carries a runnable app)."""
    import importlib

    medassist = importlib.import_module("medassist")
    assert medassist is not None
