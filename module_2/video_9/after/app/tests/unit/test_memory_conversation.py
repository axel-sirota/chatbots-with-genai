"""Light smoke test for conversation memory (video 4: simple-memory).

Educational app: real proof is a multi-turn chat in the UI. These confirm the messages-list helpers
seed the persona and preserve turn order. (In Module 2 the agent path carries conversation context;
these helpers are still used by the hand loop and remain the short-term memory model.)
"""

from __future__ import annotations

from medassist.memory import conversation


def test_conversation_seeds_persona_and_preserves_order():
    """new_conversation() seeds SYSTEM_PROMPT; add_user/add_assistant keep order."""
    msgs = conversation.new_conversation()
    conversation.add_user(msgs, "hi")
    conversation.add_assistant(msgs, "hello")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == conversation.SYSTEM_PROMPT


def test_helpers_build_a_multi_turn_messages_list():
    """The helpers thread a multi-turn conversation in order (the loop relies on this)."""
    msgs = conversation.new_conversation()
    conversation.add_user(msgs, "I have a headache")
    conversation.add_assistant(msgs, "Tell me more.")
    conversation.add_user(msgs, "it is worse today")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "it is worse today"
