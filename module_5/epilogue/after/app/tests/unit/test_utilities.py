"""Light smoke test for the small utility tools (video 8: small-tools).

Educational app: these are pure functions, so a couple of direct checks suffice. No mocking needed.
"""

from __future__ import annotations

from medassist.tools import utilities


def test_calculator():
    """V8.3: calculator evaluates simple arithmetic; bad input is handled cleanly."""
    assert utilities.calculator("2 + 2 * 3") == "8"
    assert "Error" in utilities.calculator("import os")


def test_now_is_isoformat():
    """now() returns an ISO-8601 timestamp string."""
    out = utilities.now()
    assert "T" in out and len(out) >= 19


def test_bmi():
    """V8.3: bmi computes kg/m^2 and handles a zero/invalid height cleanly."""
    assert utilities.bmi(70, 1.75) == 22.9
    assert utilities.bmi(70, 0) == -1.0
