"""Tool registry test for the integrated agent (Module 4 video 3: register-all-tools).

Educational app: real proof is the UI. This confirms build_medassist registers the full tool set
(web + local RAG + remote RAG + utilities) by exact name, that an OPTIONAL specialist slot is wired
in when present and that the agent still builds when no specialist is present. create_react_agent is
mocked so no live model is built; we inspect the tools list it would receive.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agent import medassist as medassist_agent


def _tools_passed(specialists=None):
    """Build the agent with create_react_agent mocked and return the tool name list it received."""
    with patch.object(medassist_agent.graph_mod, "create_react_agent", return_value=MagicMock()) as cra:
        medassist_agent.build_medassist(specialists=specialists)
    _, kwargs = cra.call_args
    return [getattr(t, "name", getattr(t, "__name__", str(t))) for t in kwargs["tools"]]


def test_default_tools_register_full_set_by_name():
    """V3.1: web_search, retrieve (local), remote_retrieve, retrieve_local, and the utilities are all
    registered by their exact Module 2/3/4 names in the single tools=[...] list."""
    names = [getattr(t, "name", getattr(t, "__name__", str(t))) for t in medassist_agent.default_tools()]
    for expected in ["web_search", "retrieve", "retrieve_local", "remote_retrieve",
                     "calculator", "now", "bmi"]:
        assert expected in names, f"{expected} not registered"


def test_build_medassist_passes_full_tool_list():
    """V3.3: the built agent can reach each registered tool (the list reaches create_react_agent)."""
    names = _tools_passed()
    assert "web_search" in names
    assert "remote_retrieve" in names
    assert "calculator" in names


def test_optional_specialist_slot_registered_when_present():
    """V3.2: a present specialist tool is appended to the tool list."""
    def summarize(text: str) -> str:
        """A Module 5 specialist slot (stand-in for the fine-tuned summarizer)."""
        return text

    names = _tools_passed(specialists=[summarize])
    assert "summarize" in names


def test_missing_specialist_slot_does_not_break_startup():
    """V3.2/V3.3: with no specialist present the agent still builds (no error)."""
    names_none = _tools_passed(specialists=None)
    names_empty = _tools_passed(specialists=[])
    assert "web_search" in names_none
    assert "web_search" in names_empty
    # no specialist name leaks in when absent
    assert "summarize" not in names_none
