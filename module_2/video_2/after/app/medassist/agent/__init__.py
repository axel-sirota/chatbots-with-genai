"""medassist.agent - the agent layer (Module 2).

Module 2 turns the Module 1 chatbot into an agent: a model placed in a loop that keeps calling
itself and feeding back its own output until it is done or a hard step cap is reached. We build it
by hand first (loop.py) to teach the mechanic. With no tools yet the model can only talk to itself,
which sets up the next video where the loop is given hands.
"""
