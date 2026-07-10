"""medassist.agent.loop - the hand-rolled reason-act-observe loop.

Video 2 builds the agent mechanic by hand: a model placed in a while loop that keeps running until
it decides it is done or a hard step cap is hit. This is deliberately simple and a little clunky;
video 5 replaces it with a LangGraph react agent. We keep loop.py as the teaching reference.

In video 2 there are no tools yet: each step calls the model with the running messages and the loop
stops when the model returns a normal answer (no tool request) or max_steps is reached. Videos 3-4
add tool detection and dispatch on top of this same loop shape.
"""

from __future__ import annotations

from medassist.llm import client
from medassist.memory import conversation

# Default safety cap so the loop can never run forever.
DEFAULT_MAX_STEPS = 6


def run_loop(user_message: str, max_steps: int = DEFAULT_MAX_STEPS) -> str:
    """Run the agent loop for one user message and return the final answer.

    The model is called repeatedly with the growing messages list. Each step, if the model returns
    a plain answer the loop is done; otherwise it would act on a tool (added in video 3) and loop
    again. A hard max_steps cap guarantees termination.
    """
    messages = conversation.new_conversation()
    conversation.add_user(messages, user_message)

    last = ""
    for _ in range(max_steps):
        reply = client.chat(messages)
        last = reply
        conversation.add_assistant(messages, reply)
        if _is_done(reply):
            return reply
    # Hit the cap without a clean stop: return the best we have.
    return last


def _is_done(reply: str) -> bool:
    """Stop condition for video 2: a plain text answer (no tool request) means done.

    Videos 3-4 extend this to recognize tool-call requests and keep looping; for now any reply that
    is not an empty string ends the loop after one model turn.
    """
    return bool(reply and reply.strip())
