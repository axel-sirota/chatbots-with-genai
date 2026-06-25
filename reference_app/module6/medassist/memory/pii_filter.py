"""medassist.memory.pii_filter - keep PII out of long-term memory (Module 4 video 8).

Integration risk: mem0 happily remembers anything it is handed. That is good for a stated PREFERENCE
("I prefer metric units") but wrong for a sensitive detail pulled from a user's UPLOADED private file
(a name, a date of birth, a medical-record number, a phone, an email). This holds the Module 3 PII
line at the memory layer: safe_to_remember(text) returns False for text that looks like private-file
PII so it is never stored, and True for ordinary preferences/context.

safe_remember(user_id, text) is the gated write path the agent uses: it runs safe_to_remember and only
then calls the inherited mem0_store.remember by exact name. This is a lightweight rule-based check (the
course teaching point); production would layer a model-based PII detector on top.
"""

from __future__ import annotations

import re

from medassist.memory import mem0_store

# Patterns that signal PII from a private file (block these from long-term memory).
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_DOB = re.compile(r"\b(0?[1-9]|1[0-2])[/-](0?[1-9]|[12]\d|3[01])[/-](19|20)\d{2}\b")
_MRN = re.compile(r"\b(mrn|medical record (number|no|#))\b", re.IGNORECASE)

# Phrases that flag a sensitive private-file detail even without a pattern hit.
_PII_PHRASES = (
    "patient name",
    "date of birth",
    "social security",
    "from the uploaded file",
    "in my uploaded",
    "my medical record",
)


def safe_to_remember(text: str) -> bool:
    """Return True if text is safe for long-term memory, False if it looks like private-file PII.

    Preferences and ordinary context are safe; identifiers (SSN, phone, email, DOB, MRN) and explicit
    private-file detail phrases are blocked.
    """
    if not text or not text.strip():
        return False
    for pattern in (_SSN, _PHONE, _EMAIL, _DOB, _MRN):
        if pattern.search(text):
            return False
    low = text.lower()
    if any(phrase in low for phrase in _PII_PHRASES):
        return False
    return True


def safe_remember(user_id: str, text: str) -> bool:
    """Gated memory write: store text via mem0_store.remember only if safe_to_remember(text).

    Returns True if the text was stored, False if it was blocked as PII. This is the write path the
    integrated agent uses so a preference is kept while private-file PII is never silently stored.
    """
    if not safe_to_remember(text):
        return False
    mem0_store.remember(user_id, text)
    return True
