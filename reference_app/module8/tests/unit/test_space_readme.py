"""Module 7 video 3 (create-and-push) unit check: the Space README YAML frontmatter is valid.

V3.2: a static lint (no network) that the README.md frontmatter block parses as YAML and configures a
Gradio Space whose `app_file` points at the v2 entry point. This is what the Hugging Face Space build
reads to know how to build and run MedAssist; if it does not parse or points at the wrong file, the
Space never comes up.

No network. This reads the committed README.md only.
"""

from __future__ import annotations

import os

import yaml

_MODULE7_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_README = os.path.join(_MODULE7_ROOT, "README.md")


def _read_frontmatter() -> dict:
    """Parse the YAML frontmatter block (between the leading --- fences) from README.md."""
    with open(_README, "r", encoding="utf-8") as fh:
        text = fh.read()
    assert text.startswith("---"), "README.md must open with a YAML frontmatter fence (---)"
    # split on the fence: ['', '<yaml>', '<body>...']
    parts = text.split("---", 2)
    assert len(parts) >= 3, "README.md must have an opening and closing frontmatter fence"
    data = yaml.safe_load(parts[1])
    assert isinstance(data, dict), "the frontmatter must parse to a YAML mapping"
    return data


def test_readme_frontmatter_parses_as_yaml_mapping():
    """V3.2: the frontmatter parses as a YAML mapping (the Space build can read it)."""
    fm = _read_frontmatter()
    assert fm, "frontmatter must not be empty"


def test_readme_declares_gradio_sdk_pointing_at_app_py():
    """V3.2: sdk is gradio and app_file points at the v2 entry point app.py (which must exist)."""
    fm = _read_frontmatter()
    assert fm.get("sdk") == "gradio", "the Space must declare sdk: gradio"
    assert fm.get("app_file") == "app.py", "app_file must point at the app.py entry from v2"
    assert os.path.exists(os.path.join(_MODULE7_ROOT, fm["app_file"])), "app_file target must exist"


def test_readme_carries_the_required_space_fields():
    """V3.1: the frontmatter carries sdk_version, python_version, title, emoji, colors, pinned."""
    fm = _read_frontmatter()
    for key in (
        "title",
        "emoji",
        "colorFrom",
        "colorTo",
        "sdk",
        "sdk_version",
        "app_file",
        "python_version",
        "pinned",
    ):
        assert key in fm, f"README frontmatter must declare {key}"
    # colors must be from the HF-accepted palette
    palette = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
    assert fm["colorFrom"] in palette, "colorFrom must be an accepted HF gradient color"
    assert fm["colorTo"] in palette, "colorTo must be an accepted HF gradient color"
