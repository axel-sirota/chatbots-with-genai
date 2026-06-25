"""Smoke checks for the ALB health endpoint (Module 8, video 2, V2.2). No cloud, no network.

The ALB target group health-checks each task at HEALTH_PATH; the check must be trivial (no model, no
retrieval) and return a 200-worthy payload. These tests verify the health helper directly and confirm
it mounts onto a FastAPI-like app object, with a tiny fake stand-in for the Gradio internal so no real
server is started.
"""

from __future__ import annotations

from medassist.health import HEALTH_PATH, health_status, mount_health


def test_health_status_is_trivial_and_ok():
    """health_status returns a small ok payload (no model/retrieval/network involved)."""
    status = health_status()
    assert status["status"] == "ok"
    assert status["service"] == "medassist"


def test_health_path_is_the_shared_constant():
    """The ALB target group (alb.tf) and the app agree on the same path via this one constant."""
    assert HEALTH_PATH == "/health"


def test_mount_health_registers_route_on_a_fastapi_like_app():
    """mount_health attaches a GET route to demo.app (the Gradio FastAPI server)."""

    class _FakeFastAPI:
        def __init__(self):
            self.routes = []

        def get(self, path):
            def _decorator(fn):
                self.routes.append((path, fn))
                return fn

            return _decorator

    class _FakeDemo:
        def __init__(self):
            self.app = _FakeFastAPI()

    demo = _FakeDemo()
    mounted = mount_health(demo)
    assert mounted is True
    assert any(path == HEALTH_PATH for path, _ in demo.app.routes), "GET /health was registered"
    # the registered handler returns the ok payload
    handler = next(fn for path, fn in demo.app.routes if path == HEALTH_PATH)
    assert handler()["status"] == "ok"


def test_mount_health_is_a_safe_noop_without_a_fastapi_app():
    """If the Gradio internal FastAPI app is not available, mount_health is a no-op (ALB falls back to /)."""

    class _NoApp:
        app = None

    assert mount_health(_NoApp()) is False
