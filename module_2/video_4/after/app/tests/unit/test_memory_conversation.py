"""Light smoke test for conversation memory (video 4: simple-memory).

Educational app: real proof is a multi-turn chat in the UI. These confirm the helpers build the
messages list in order and that respond() threads history. llm mocked.
"""

from __future__ import annotations

from unittest.mock import patch

from medassist import app
from medassist.memory import conversation


def test_conversation_seeds_persona_and_preserves_order():
    """new_conversation() seeds SYSTEM_PROMPT; add_user/add_assistant keep order."""
    msgs = conversation.new_conversation()
    conversation.add_user(msgs, "hi")
    conversation.add_assistant(msgs, "hello")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == conversation.SYSTEM_PROMPT


def test_respond_threads_history():
    """respond() replays prior history into the messages list sent to the model."""
    history = [
        {"role": "user", "content": "I have a headache"},
        {"role": "assistant", "content": "Tell me more."},
    ]
    with patch.object(app.client, "chat", return_value="ok") as m:
        app.respond("it is worse today", history=history)
    sent = m.call_args[0][0]
    roles = [x["role"] for x in sent]
    assert roles == ["system", "user", "assistant", "user"]
    assert sent[-1]["content"] == "it is worse today"
