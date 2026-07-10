"""medassist.observability - tracing for the agent (lightweight in Module 2, Langfuse audit in 6.5).

Module 2 ships a small, dependency-free tracer (trace.py: step name, latency, optional token/cost) - a
DEBUGGING tool. Module 6.5 adds langfuse_audit.py ALONGSIDE it: a compliance-grade, durable Langfuse
AUDIT trail (who asked what, every prompt/tool/retrieval/specialist/decision, the sources used, the
cost) across both agents. The lightweight trace.py stays; Langfuse is added, not a replacement.
"""
