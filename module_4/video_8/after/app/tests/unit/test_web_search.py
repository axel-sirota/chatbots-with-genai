"""Light smoke test for web_search (video 5: web-search-serper).

Educational app: real proof is a live serper query. These confirm parsing + the missing-key error.
serper (httpx.post) is mocked - no live call.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from medassist.tools import web_search


def test_web_search_parses_organic(monkeypatch):
    """web_search returns title/link/snippet dicts from the serper organic array (mocked)."""
    monkeypatch.setenv("SERPER_API_KEY", "serper-test")
    fake_resp = MagicMock()
    fake_resp.json.return_value = {
        "organic": [
            {"title": "Heart rate", "link": "https://x.org", "snippet": "60-100 bpm"},
        ]
    }
    fake_resp.raise_for_status.return_value = None
    with patch.object(web_search.httpx, "post", return_value=fake_resp):
        out = web_search.web_search("normal heart rate")
    assert out == [{"title": "Heart rate", "link": "https://x.org", "snippet": "60-100 bpm"}]


def test_web_search_requires_key(monkeypatch):
    """web_search raises a clear error when SERPER_API_KEY is missing."""
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="SERPER_API_KEY"):
        web_search.web_search("x")
