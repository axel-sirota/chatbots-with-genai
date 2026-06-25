"""prod_probe.py - run the probe set against the PRODUCTION ALB URL (Module 8, video 11).

Module 8 deploys MedAssist to ECS Fargate behind an Application Load Balancer. The finished-product
check (v11) runs the SAME inherited probe set against that production URL - the deployed stack is the
system under test, not a local instance - and renders a scoreboard, so correctness and operability are
shown together (the requests also appear live in Grafana, V11.3, on camera).

This is a thin production wrapper over the inherited deploy.probe_runner (built in Module 7): it reuses
`run_probes_against` and `scoreboard_markdown` by exact name and only changes WHERE the URL comes from
(the ALB URL via MEDASSIST_PROD_URL, e.g. http://<alb-dns-name>, instead of the HF Space URL). The
network client is injected so the unit layer mocks it - no live call in tests (V11.2). On camera the
default client targets the real ALB URL.
"""

from __future__ import annotations

import os

from medassist.deploy import probe_runner

# The env var that holds the production ALB URL (the `alb_dns_name` Terraform output, video 6/8).
PROD_URL_ENV = "MEDASSIST_PROD_URL"


def resolve_prod_url(base_url: str | None = None) -> str:
    """Resolve the production ALB URL from the argument or MEDASSIST_PROD_URL; raise if neither is set.

    Configurable on purpose (V11.1) so the probe set targets the deployed production stack. A clear
    error beats silently scoring nothing.
    """
    url = base_url or os.environ.get(PROD_URL_ENV)
    if not url:
        raise RuntimeError(
            f"No production URL. Pass base_url or set {PROD_URL_ENV} to the ALB URL "
            f"(the alb_dns_name terraform output, e.g. http://<alb-dns-name>) so the probe set "
            f"targets the deployed production MedAssist."
        )
    return url


def run_production_probes(base_url: str | None = None, probes=None, client_factory=None):
    """Run the inherited probe set against the production ALB URL (the deployed stack under test).

    Reuses deploy.probe_runner.run_probes_against by exact name; only the URL source differs. The
    client_factory is injected so the unit layer mocks the network (no live call in tests, V11.2).
    """
    url = resolve_prod_url(base_url)
    return probe_runner.run_probes_against(
        base_url=url, probes=probes, client_factory=client_factory
    )


def production_scoreboard_markdown(results, base_url: str | None = None) -> str:
    """Render the production probe results as a markdown scoreboard (reuses the inherited renderer)."""
    url = resolve_prod_url(base_url)
    return probe_runner.scoreboard_markdown(results, url)
