"""Module 7 video 2 (prepare-the-app) unit checks: the Space entry point + the pinned requirements.

These are LIGHT deploy checks, not bot-behavior tests. They prove the packaging is correct OFFLINE:
  - V2.3: importing the Space entry point `app.py` builds the Gradio app object WITHOUT launching a
    server and WITHOUT any live external call (the providers are never touched on import), and the
    exposed `demo` is a Gradio Blocks.
  - V2.4: `requirements.txt` pins every runtime dependency to an exact version (each runtime line
    carries `==`), so the Space build is reproducible.

No network, no server launch, no live provider call.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import gradio as gr

# The Space entry point app.py lives at the module7 root (the Space repo root), NOT inside the
# medassist package, so we load it by file path. tests/unit/ -> tests/ -> module7 root is two levels up.
_MODULE7_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_APP_PY = os.path.join(_MODULE7_ROOT, "app.py")
_REQUIREMENTS = os.path.join(_MODULE7_ROOT, "requirements.txt")


def _load_space_entry():
    """Import the Space entry point app.py by path (it builds `demo`, never launches a server)."""
    if _MODULE7_ROOT not in sys.path:
        sys.path.insert(0, _MODULE7_ROOT)
    spec = importlib.util.spec_from_file_location("medassist_space_entry", _APP_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_space_entry_exposes_demo_blocks_without_launching():
    """V2.3: importing app.py exposes `demo` as a gr.Blocks and does not launch a server."""
    entry = _load_space_entry()
    assert hasattr(entry, "demo"), "app.py must expose `demo` (the Space app object)"
    assert isinstance(entry.demo, gr.Blocks), "the exposed `demo` must be a Gradio Blocks app"
    # main() must exist (the launch helper) but importing the module must NOT have called it: a
    # launched Blocks records a running server URL; on import there is none.
    assert callable(entry.main), "app.py must expose a callable main() launch helper"
    assert getattr(entry.demo, "local_url", None) is None, "import must not launch a server"


def test_space_entry_does_not_redefine_the_bot():
    """V2.3: the entry reuses the inherited brain; the served app is built from the multi-user wrapper.

    app.py's `demo` is the multi-user-safe Space app (video 6) built by deploy.space_app.build_demo,
    which wires the chat to the INHERITED medassist.app.respond by exact name (the bot is not rebuilt).
    We assert the deploy layer reuses respond rather than redefining the bot.
    """
    import inspect

    from medassist.app import respond as inherited_respond
    from medassist.deploy import space_app

    src = inspect.getsource(space_app)
    assert "from medassist.app import respond" in src, "the Space app must reuse the inherited respond"
    assert callable(inherited_respond)


def _runtime_requirement_lines() -> list[str]:
    """Return the non-comment, non-blank dependency lines from requirements.txt."""
    with open(_REQUIREMENTS, "r", encoding="utf-8") as fh:
        lines = []
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            lines.append(line)
    return lines


def test_requirements_pins_every_runtime_dep_exactly():
    """V2.4: every runtime dependency in requirements.txt is an EXACT pin (==), no floating ranges."""
    lines = _runtime_requirement_lines()
    assert lines, "requirements.txt must list runtime dependencies"
    for line in lines:
        assert "==" in line, f"dependency is not exactly pinned (needs ==): {line!r}"
        # reject range / inequality specifiers that would make the build non-reproducible
        residue = line.replace("==", "")
        for bad in (">=", "<=", "~=", ">", "<", "!="):
            assert bad not in residue, f"dependency uses a floating range: {line!r}"


def test_requirements_pins_the_space_critical_deps():
    """V2.2/V2.4: gradio (the SDK the Space serves) and the brain's core deps are pinned by name."""
    lines = _runtime_requirement_lines()
    names = {line.split("==")[0].lower() for line in lines}
    for needed in ("gradio", "litellm", "langgraph", "faiss-cpu", "sentence-transformers"):
        assert needed in names, f"requirements.txt must pin {needed} for the Space build"
