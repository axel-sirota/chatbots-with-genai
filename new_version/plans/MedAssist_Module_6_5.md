# MedAssist Course

## Module 6.5 (Optional): Langfuse for Reasoning Traces and Auditability

Goal of the module: a short, optional module that goes beyond the lightweight tracing from earlier and builds a compliance grade audit trail. For a medical assistant you often need to show not just that an answer was given but exactly how it was reached, which prompts, tools, retrievals, and decisions produced it. This is two videos: the why, then the wiring.

---

### Video 1 - Slide: Why Auditability, Not Just Debugging

**Topic to introduce:** Tracing for debugging tells you why a run was slow or wrong, but auditability answers a different question for regulated settings, namely who asked what, what the agent did, what sources it used, and why it answered as it did, kept as a durable record. This slide separates the debugging traces we already have from the audit trail a medical deployment needs.

---

### Video 2: Wire Langfuse for Full Reasoning Traces

**Description:** We instrument the agent with Langfuse so every prompt, tool call, retrieval, specialist call, and decision is captured with metadata like session, user reference, sources, and cost, then explore the dashboard as a searchable audit trail. The learner sees a single past answer reconstructed step by step.

**Explained with:** screenshots of a Langfuse trace reconstructing one answer end to end, plus a Mermaid diagram of where the tracing hooks attach across the agent.

**Before:** lightweight traces meant only for debugging.

**After:** a durable, searchable audit trail of how each answer was produced.

**Learning objective towards:** instrument the agent with Langfuse to produce a compliance grade audit trail.
