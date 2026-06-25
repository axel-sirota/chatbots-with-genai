"""medassist.tools.web_search - a serper.dev web search function.

Video 5 (web-search-serper) adds MedAssist's first external tool: a plain Python function that
queries Google via serper.dev and returns the top results. In Module 1 it is called DIRECTLY (no
agent decides to use it yet - that arrives in Module 2 when the agent loop can choose tools).
"""

from __future__ import annotations

import httpx

from medassist.config import get_settings

SERPER_URL = "https://google.serper.dev/search"


def web_search(query: str) -> list[dict]:
    """Search the web via serper.dev and return the top organic results.

    Returns a list of {"title", "link", "snippet"} dicts. Raises a clear error if SERPER_API_KEY
    is not set.
    """
    settings = get_settings()
    if not settings.serper_api_key:
        raise RuntimeError(
            "SERPER_API_KEY is not set. Copy .env.example to .env and fill it in, "
            "or export SERPER_API_KEY before using web_search."
        )

    response = httpx.post(
        SERPER_URL,
        headers={
            "X-API-KEY": settings.serper_api_key,
            "Content-Type": "application/json",
        },
        json={"q": query},
        timeout=20.0,
    )
    response.raise_for_status()
    data = response.json()

    results = []
    for item in data.get("organic", []):
        results.append(
            {
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            }
        )
    return results
