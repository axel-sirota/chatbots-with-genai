"""medassist.memory.mem0_store - persistent, summarized memory with mem0.

Video 7: the Module 1 messages list remembers a single conversation, but forgets across sessions and
grows without bound. mem0 adds real memory: add() runs an extract-facts -> dedupe -> store pipeline,
and search() retrieves the salient facts for a user. We keep the messages list (short-term turn
context) AND mem0 (long-term salient facts) side by side.

remember(user_id, text) and recall(user_id, query) are the thin wrappers the agent path uses. The
mem0 Memory client is created lazily so importing this module does nothing heavy (and tests mock it).
"""

from __future__ import annotations

from mem0 import Memory

_memory: Memory | None = None

# Pin mem0's extraction LLM to gpt-4o-mini. mem0's default model rejects a custom temperature
# (it only accepts the default 1), which silently breaks fact extraction; gpt-4o-mini accepts the
# low temperature mem0 uses, so extraction and recall work.
_MEM0_CONFIG = {
    "llm": {
        "provider": "openai",
        "config": {"model": "gpt-4o-mini", "temperature": 0.1},
    },
}


def _get_memory() -> Memory:
    """Lazily create the mem0 Memory client (local vector store + gpt-4o-mini extraction LLM)."""
    global _memory
    if _memory is None:
        _memory = Memory.from_config(_MEM0_CONFIG)
    return _memory


def remember(user_id: str, text: str) -> None:
    """Store a piece of conversation for a user; mem0 extracts and dedupes the salient facts."""
    _get_memory().add([{"role": "user", "content": text}], user_id=user_id)


def recall(user_id: str, query: str, top_k: int = 5) -> list[str]:
    """Return up to top_k salient memories for a user relevant to the query, as plain strings."""
    result = _get_memory().search(query, top_k=top_k, filters={"user_id": user_id})
    # mem0 search returns {"results": [{"memory": str, ...}, ...]} (or a bare list in some versions).
    items = result.get("results", result) if isinstance(result, dict) else result
    return [item["memory"] for item in items if isinstance(item, dict) and "memory" in item]
