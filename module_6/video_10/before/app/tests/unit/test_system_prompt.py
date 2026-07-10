"""Test for the one coherent system prompt (Module 4 video 5: coherent-system-prompt).

Educational app: real proof is persona/scope staying consistent in the UI. These confirm the single
SYSTEM_PROMPT carries each required section (persona, scope, tool policy, refusals) and that
build_medassist passes THIS prompt to the agent (not the old Module 1 fragment). create_react_agent
is mocked so no model is built.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agent import medassist as medassist_agent
from medassist.agent.system_prompt import SYSTEM_PROMPT
from medassist.memory.conversation import SYSTEM_PROMPT as M1_SYSTEM_PROMPT


def test_prompt_has_each_required_section():
    """V5.1: the structured prompt contains persona, scope, tool policy, and refusal sections."""
    for section in ["PERSONA", "SCOPE", "TOOL POLICY", "REFUSALS"]:
        assert section in SYSTEM_PROMPT, f"{section} missing from SYSTEM_PROMPT"


def test_prompt_supersedes_module1_fragment():
    """V5.1: the Module 4 prompt is its own coherent prompt, not the bare Module 1 persona string."""
    assert SYSTEM_PROMPT != M1_SYSTEM_PROMPT
    assert len(SYSTEM_PROMPT) > len(M1_SYSTEM_PROMPT)


def test_build_medassist_uses_the_structured_prompt():
    """V5.2/V5.3: build_medassist passes the Module 4 SYSTEM_PROMPT through to the agent."""
    with patch.object(medassist_agent.graph_mod, "create_react_agent", return_value=MagicMock()) as cra:
        medassist_agent.build_medassist()
    _, kwargs = cra.call_args
    assert kwargs["prompt"] == SYSTEM_PROMPT
    assert kwargs["prompt"] != M1_SYSTEM_PROMPT
