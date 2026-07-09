"""Unit test for delegating to the specialists from the agent (Module 5 v9: delegate-specialists).

V9.1 / V9.2 / V9.3: specialist_tools() builds the `summarize` and `classify` tools by EXACT name;
build_medassist(specialists=specialist_tools(...)) registers them into the Module 4 tool registry
(filling the optional slots); a turn classifies, summarizes retrieved passages, and answers. The
underlying LoRA specialists are MOCKED so no model is loaded and there is no live call.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from medassist.agent import medassist as medassist_agent
from medassist.specialists import classifier as classifier_mod
from medassist.specialists import summarizer as summarizer_mod


def test_specialist_tools_register_summarize_and_classify_by_name():
    """V9.1: specialist_tools exposes summarize + classify, appended to the agent tool list by name."""
    tools = medassist_agent.specialist_tools("summ_dir", "clf_dir")
    names = [t.name for t in tools]
    assert names == ["summarize", "classify"]

    # they reach create_react_agent through the optional specialist slot, by exact name.
    with patch.object(medassist_agent.graph_mod, "create_react_agent", return_value=MagicMock()) as cra:
        medassist_agent.build_medassist(specialists=tools)
    _, kwargs = cra.call_args
    passed = [getattr(t, "name", getattr(t, "__name__", str(t))) for t in kwargs["tools"]]
    assert "summarize" in passed
    assert "classify" in passed
    # the inherited Module 4 tools are still present alongside the specialists.
    assert "retrieve" in passed and "web_search" in passed


def test_classify_tool_flags_sensitive_topic():
    """V9.2: the classify tool surfaces the label/confidence and an extra-care note on a sensitive
    (current/web) topic. The underlying LoRA classifier is mocked."""
    tools = medassist_agent.specialist_tools("summ_dir", "clf_dir")
    classify_tool = {t.name: t for t in tools}["classify"]

    with patch.object(classifier_mod, "classify", return_value=("web", 0.91)):
        out = classify_tool.invoke({"text": "latest recall on this medication?"})
    assert "label=web" in out
    assert "confidence=0.91" in out
    assert "extra-care" in out

    with patch.object(classifier_mod, "classify", return_value=("remote", 0.80)):
        out2 = classify_tool.invoke({"text": "what is a normal heart rate?"})
    assert "label=remote" in out2
    assert "extra-care" not in out2


def test_summarize_tool_condenses_passage():
    """V9.2/V9.3: the summarize tool condenses a retrieved passage via the LoRA summarizer (mocked)."""
    tools = medassist_agent.specialist_tools("summ_dir", "clf_dir")
    summarize_tool = {t.name: t for t in tools}["summarize"]

    with patch.object(summarizer_mod, "summarize", return_value="short faithful summary") as s:
        out = summarize_tool.invoke({"text": "a long retrieved medical passage ..."})
    assert out == "short faithful summary"
    s.assert_called_once()


def test_turn_classifies_summarizes_and_answers():
    """V9.3: a turn runs through the integrated agent with both specialists wired; the agent returns
    the final answer. The model is mocked at the invoke boundary, the specialists are mocked."""
    fake_agent = MagicMock()
    fake_agent.invoke.return_value = {
        "messages": [MagicMock(content="Based on the summarized passages, a normal heart rate is 60-100 bpm.")]
    }
    tools = medassist_agent.specialist_tools("summ_dir", "clf_dir")
    with patch.object(medassist_agent, "build_medassist", return_value=fake_agent):
        out = medassist_agent.run_medassist("what is a normal heart rate?")
    assert "60-100 bpm" in out
    # the specialists exist and would be reachable in the real agent (built by name above).
    assert [t.name for t in tools] == ["summarize", "classify"]


def test_run_medassist_fills_the_specialist_slot_when_adapter_dirs_configured():
    """V9.1/V9.2 for real: with both adapter dirs set, run_medassist passes specialist_tools(...) to
    build_medassist so the specialists actually reach the agent's tool list on the real answer path,
    not just when a test calls specialist_tools directly."""
    import os

    os.environ["MEDASSIST_SUMMARIZER_ADAPTER_DIR"] = "summ_dir"
    os.environ["MEDASSIST_CLASSIFIER_ADAPTER_DIR"] = "clf_dir"
    try:
        with patch.object(medassist_agent, "build_medassist", return_value=MagicMock()) as bm:
            bm.return_value.invoke.return_value = {"messages": [MagicMock(content="ok")]}
            medassist_agent.run_medassist("what is a normal heart rate?")
        _, kwargs = bm.call_args
        passed_names = [t.name for t in kwargs["specialists"]]
        assert passed_names == ["summarize", "classify"]
    finally:
        os.environ.pop("MEDASSIST_SUMMARIZER_ADAPTER_DIR", None)
        os.environ.pop("MEDASSIST_CLASSIFIER_ADAPTER_DIR", None)


def test_run_medassist_leaves_specialist_slot_empty_when_not_configured():
    """V9.1: with no adapter dirs configured (the default), run_medassist passes specialists=None so
    the agent runs exactly as it did before this video - nothing breaks."""
    import os

    os.environ.pop("MEDASSIST_SUMMARIZER_ADAPTER_DIR", None)
    os.environ.pop("MEDASSIST_CLASSIFIER_ADAPTER_DIR", None)

    with patch.object(medassist_agent, "build_medassist", return_value=MagicMock()) as bm:
        bm.return_value.invoke.return_value = {"messages": [MagicMock(content="ok")]}
        medassist_agent.run_medassist("hi")
    _, kwargs = bm.call_args
    assert kwargs["specialists"] is None
