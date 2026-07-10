"""Module 7 video 4 (manage-secrets) unit checks: env-only secrets, no hardcoded keys.

V4.1 / V4.3: every API key is read from the environment (config does this already), and:
  - a static scan asserts NO hardcoded key literal appears anywhere in the medassist source or the
    deploy files (a key committed to a public Space repo would leak it to the world);
  - config.require_secret raises a clear error when a required env var is missing, and returns the
    value when it is present (the explicit "I need this secret now" gate).
V4.2: .env.example documents every required secret name.

No network. This reads source files and exercises require_secret with a controlled environment.
"""

from __future__ import annotations

import os
import re

import pytest

from medassist import config

_MODULE7_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PKG = os.path.join(_MODULE7_ROOT, "medassist")


def _source_files() -> list[str]:
    """Every .py under the medassist package plus the deploy files at the repo root."""
    files: list[str] = []
    for root, _dirs, names in os.walk(_PKG):
        if "__pycache__" in root:
            continue
        for name in names:
            if name.endswith(".py"):
                files.append(os.path.join(root, name))
    for extra in ("app.py", "Dockerfile"):
        path = os.path.join(_MODULE7_ROOT, extra)
        if os.path.exists(path):
            files.append(path)
    return files


# Real key shapes we must never see committed: an OpenAI key (sk-...) or an assignment of a known
# secret env var to a non-empty string literal in source.
_OPENAI_KEY = re.compile(r"sk-[A-Za-z0-9]{16,}")
_HARDCODED_ASSIGN = re.compile(
    r"""(OPENAI_API_KEY|SERPER_API_KEY|PINECONE_API_KEY|LANGFUSE_SECRET_KEY)\s*=\s*['"][^'"\s]+['"]"""
)


def test_no_hardcoded_key_literal_in_source():
    """V4.3: no real key literal or hardcoded secret assignment in the source or deploy files."""
    for path in _source_files():
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        assert not _OPENAI_KEY.search(text), f"a key-shaped literal appears in {path}"
        assert not _HARDCODED_ASSIGN.search(text), f"a secret is hardcoded in {path}"


def test_config_reads_keys_from_environment(monkeypatch):
    """V4.1: get_settings reads OPENAI_API_KEY / SERPER_API_KEY from os.environ, not from a literal."""
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-value")
    monkeypatch.setenv("SERPER_API_KEY", "env-serper-value")
    settings = config.get_settings()
    assert settings.openai_api_key == "env-openai-value"
    assert settings.serper_api_key == "env-serper-value"


def test_require_secret_raises_clear_error_when_missing(monkeypatch):
    """V4.3: require_secret raises a clear, actionable error when a required secret is absent."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as excinfo:
        config.require_secret("OPENAI_API_KEY")
    msg = str(excinfo.value)
    assert "OPENAI_API_KEY" in msg
    assert "Secret" in msg  # points the operator at the Space Secrets setting


def test_require_secret_returns_value_when_present(monkeypatch):
    """V4.3: require_secret returns the env value when the secret is set."""
    monkeypatch.setenv("OPENAI_API_KEY", "present")
    assert config.require_secret("OPENAI_API_KEY") == "present"


def test_env_example_documents_every_required_secret():
    """V4.2: .env.example lists every required (and the optional) secret name."""
    with open(os.path.join(_MODULE7_ROOT, ".env.example"), "r", encoding="utf-8") as fh:
        text = fh.read()
    for name in config.REQUIRED_SECRET_ENV_VARS + config.OPTIONAL_SECRET_ENV_VARS:
        assert name in text, f".env.example must document {name}"
