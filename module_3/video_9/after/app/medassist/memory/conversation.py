"""medassist.memory.conversation - simple conversation memory.

Video 4 (simple-memory) fixes the felt gap from video 3: the bot forgot everything between turns.
Memory here is the simplest thing that works - a growing list of chat messages that is resent on
every call. The list is seeded with a SYSTEM_PROMPT that sets the MedAssist persona. Later modules
replace this raw list with mem0 (persistent, summarized memory); the messages list stays the model.
"""

from __future__ import annotations

# The MedAssist persona. Informational, not diagnostic - this constraint rides on every call.
SYSTEM_PROMPT = (
    "You are MedAssist, an informational medical assistant. "
    "You provide general, educational health information drawn from reputable medical knowledge. "
    "You are not a doctor: you do not diagnose, you do not prescribe, and you do not give "
    "personalized dosing. For any personal medical decision, you tell the user to consult a "
    "qualified healthcare professional. You are clear, calm, and concise."
)


def new_conversation() -> list[dict]:
    """Start a new conversation: a messages list seeded with the system prompt."""
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def add_user(messages: list[dict], text: str) -> list[dict]:
    """Append a user turn and return the messages list."""
    messages.append({"role": "user", "content": text})
    return messages


def add_assistant(messages: list[dict], text: str) -> list[dict]:
    """Append an assistant turn and return the messages list."""
    messages.append({"role": "assistant", "content": text})
    return messages
