"""Test for PII-safe memory (Module 4 video 8: memory-rag-pii).

Educational app: real proof is the bot recalling a preference but not echoing stored PII. These
confirm safe_to_remember blocks private-file PII and allows preferences, and that the gated write path
safe_remember only calls mem0_store.remember for safe text. mem0 is mocked; no live calls.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist.memory import pii_filter


def test_preference_is_safe_to_remember():
    """V8.1: an ordinary preference is safe for long-term memory."""
    assert pii_filter.safe_to_remember("I prefer metric units and short answers.") is True


def test_private_file_pii_is_not_safe():
    """V8.1: identifiers and private-file detail are blocked."""
    assert pii_filter.safe_to_remember("Patient name: Jane Doe, SSN 123-45-6789") is False
    assert pii_filter.safe_to_remember("email jane@example.com") is False
    assert pii_filter.safe_to_remember("date of birth 03/14/1980") is False
    assert pii_filter.safe_to_remember("From the uploaded file: MRN 99887") is False


def test_safe_remember_stores_preference_but_not_pii():
    """V8.2/V8.3: safe_remember calls mem0_store.remember for a preference, never for private-file PII."""
    with patch.object(pii_filter.mem0_store, "remember") as rem:
        stored_pref = pii_filter.safe_remember("u1", "I prefer metric units.")
        stored_pii = pii_filter.safe_remember("u1", "Patient SSN 123-45-6789 from the uploaded file.")
    assert stored_pref is True
    assert stored_pii is False
    # remember was called exactly once - for the preference, not the PII
    rem.assert_called_once_with("u1", "I prefer metric units.")
