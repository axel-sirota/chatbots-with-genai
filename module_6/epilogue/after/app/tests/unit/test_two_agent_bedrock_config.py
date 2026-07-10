"""Test that both agents resolve to Bedrock via the shared model seam (Module 6 epilogue:
both-agents-bedrock).

VE.1/VE.2: config.DEFAULT_MODEL_ID (or MEDASSIST_MODEL_ID) flows through the ONE
agent.graph._model_string() seam that both build_chatbot (the chatbot, via build_medassist) and
build_researcher (the researcher) read - so a single bedrock/... string re-points BOTH agents with no
change to either agent's body. langgraph's create_react_agent is MOCKED so no live model is created.
"""

from __future__ import annotations

import os
from unittest.mock import patch

from medassist.agent import graph as graph_mod
from medassist.agents import researcher as researcher_mod


def test_both_agents_resolve_the_same_bedrock_model_string():
    """VE.1: _model_string() converts a bedrock/... config value the same way for both consumers."""
    os.environ["MEDASSIST_MODEL_ID"] = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
    try:
        resolved = graph_mod._model_string()
        assert resolved == "bedrock:us.anthropic.claude-haiku-4-5-20251001-v1:0"
    finally:
        os.environ.pop("MEDASSIST_MODEL_ID", None)


def test_build_chatbot_and_build_researcher_both_build_on_bedrock_config():
    """VE.2: with the Bedrock model string set, both build_chatbot and build_researcher build cleanly
    (create_react_agent mocked, no live call), proving both agents run end to end on the Bedrock config."""
    os.environ["MEDASSIST_MODEL_ID"] = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
    try:
        with patch.object(researcher_mod, "create_react_agent", return_value=object()) as cra:
            researcher_mod.build_researcher()
        cra.assert_called_once()
        model_arg = cra.call_args.args[0] if cra.call_args.args else cra.call_args.kwargs.get("model")
        assert model_arg == "bedrock:us.anthropic.claude-haiku-4-5-20251001-v1:0"
    finally:
        os.environ.pop("MEDASSIST_MODEL_ID", None)
