"""health.py - a tiny health endpoint for the ALB target-group health check (Module 8, video 2).

When MedAssist runs on ECS Fargate behind an Application Load Balancer (Module 8), the ALB target
group health-checks each task before it sends real traffic to it. The check is a plain HTTP GET to a
path that must return 200 quickly and cheaply - it proves the container is up and serving, nothing
more. It must NOT run the agent, call a model, or touch the corpus (those are slow and would make a
healthy task look unhealthy under load).

This module exposes that check two ways so it works no matter how the app is served:

  - `health_status()` -> a small dict the app can return as JSON; the single source of truth for what
    "healthy" means here (just "the process is up and the Gradio app object was built").
  - `mount_health(demo)` -> attaches a GET `/health` route to the Gradio app's underlying FastAPI
    server so the ALB can probe it directly. Gradio is built on FastAPI/Starlette, so the route is
    added to `demo.app` (the FastAPI instance Gradio serves). If that internal is unavailable, this
    is a no-op and the ALB can fall back to checking `/` (the Gradio UI itself returns 200).

No model call, no retrieval, no network: the check is intentionally trivial so it is fast and never
flaps. The inherited bot brain is untouched; this only adds an operability probe.
"""

from __future__ import annotations

from typing import Any

# The ALB health-check path. The Terraform target group (alb.tf, video 6) points its health_check at
# this exact path, so the constant is the single source of truth shared by the app and the infra.
HEALTH_PATH = "/health"


def health_status() -> dict[str, str]:
    """Return the health payload (200-worthy). Trivial by design: no model, no retrieval, no network.

    "ok" means the Python process is up and importable; that is all the ALB needs to route traffic.
    """
    return {"status": "ok", "service": "medassist"}


def mount_health(demo: Any) -> bool:
    """Attach a GET /health route to the Gradio app's FastAPI server.

    Gradio serves a Blocks app via an internal FastAPI instance reachable at `demo.app`. We add a
    lightweight route there so the ALB target group can probe HEALTH_PATH directly. Returns True if
    the route was mounted, False if the internal FastAPI app was not available (in which case the ALB
    health check can target "/" instead - the Gradio UI returns 200 on its own).
    """
    fastapi_app = getattr(demo, "app", None)
    if fastapi_app is None or not hasattr(fastapi_app, "get"):
        return False

    @fastapi_app.get(HEALTH_PATH)
    def _health() -> dict[str, str]:
        return health_status()

    return True
