"""medassist.agent.loop - the hand-rolled reason-act-observe loop.

This is the one thing that separates a chatbot from an agent: a loop. We place the same Module 1
model inside a plain Python for loop that keeps calling it, feeds its own output back in, and keeps
going until the model signals it is done OR we hit a hard step cap.

With no tools yet the model can only talk to itself, so a plain text reply is treated as the final
answer and the loop returns it. The hard max_steps cap guarantees termination even if a stop is
never reached - the brake lives in our code, not in the prompt. The next video gives this loop
HANDS: it exposes a tool to the model, detects when the model asks to call it, runs the real
function, feeds the result back, and loops.
"""

from __future__ import annotations

from medassist.llm import client
from medassist.memory import conversation

# Default safety cap so the loop can never run forever. ReAct itself uses a small 5-7 step ceiling.
DEFAULT_MAX_STEPS = 6


def run_loop(user_message: str, max_steps: int = DEFAULT_MAX_STEPS) -> str:
    """Run the agent loop for one user message and return the final answer.

    Seeds a fresh conversation with the system prompt, appends the user turn, then loops up to
    max_steps times. Each step calls the model via the Module 1 client.chat(messages), appends the
    reply, and decides whether the model is done. With no tools yet, a plain text reply is treated
    as the final answer and the loop returns it. The for _ in range(max_steps) guarantees
    termination even if a stop is never reached, returning the last reply at the cap.
    """
    messages = conversation.new_conversation()
    conversation.add_user(messages, user_message)

    last = ""
    for _ in range(max_steps):
        reply = client.chat(messages)
        last = reply
        conversation.add_assistant(messages, reply)

        # No tools yet: a plain text reply is the final answer, so we are done.
        return reply

    # Reached only if a stop is never emitted within the budget: return the last reply at the cap.
    return last
