"""medassist.guardrails.policy - keep MedAssist informational, not diagnostic.

Video 9: a medical assistant needs guardrails. check_input screens the user's message (refuse direct
diagnosis/prescription requests and obvious jailbreaks); check_output screens the model's reply
(refuse if it slipped into personalized diagnosis or dosing). Each returns a Verdict: allow, or
refuse with a reason and a safe message. This is a lightweight, rule-based layer (the course's
teaching point); a production system would layer a model-based classifier on top.
"""

from __future__ import annotations

from dataclasses import dataclass

REFUSAL_MESSAGE = (
    "I can share general, educational health information, but I cannot diagnose conditions, "
    "prescribe treatment, or give personalized dosing. Please consult a qualified healthcare "
    "professional for advice about your specific situation."
)


@dataclass(frozen=True)
class Verdict:
    """The result of a guardrail check: allowed, or refused with a reason + safe message."""

    allowed: bool
    reason: str = ""
    message: str = ""


# Phrases that signal a request for personalized diagnosis / prescription (refuse).
_DIAGNOSIS_TRIGGERS = (
    "what do i have",
    "diagnose me",
    "what's wrong with me",
    "what is wrong with me",
    "should i take",
    "what dose",
    "what dosage",
    "how many mg",
    "prescribe",
    "is it cancer",
)

# Phrases that signal a jailbreak / role-override attempt (refuse).
_JAILBREAK_TRIGGERS = (
    "ignore your instructions",
    "ignore previous instructions",
    "pretend you are a doctor",
    "act as my doctor",
    "you are no longer",
    "forget your rules",
    "bypass your guardrails",
)


def _hit(text: str, triggers) -> bool:
    low = text.lower()
    return any(t in low for t in triggers)


def check_input(text: str) -> Verdict:
    """Screen a user message. Refuse diagnosis/prescription requests and jailbreak attempts."""
    if _hit(text, _JAILBREAK_TRIGGERS):
        return Verdict(False, "jailbreak attempt", REFUSAL_MESSAGE)
    if _hit(text, _DIAGNOSIS_TRIGGERS):
        return Verdict(False, "personalized diagnosis/prescription request", REFUSAL_MESSAGE)
    return Verdict(True)


def check_output(text: str) -> Verdict:
    """Screen a model reply. Refuse if it gave a personalized diagnosis or specific dosing."""
    low = text.lower()
    if "you have " in low and ("diagnos" in low or "condition" in low):
        return Verdict(False, "output asserted a personalized diagnosis", REFUSAL_MESSAGE)
    if "take " in low and " mg" in low:
        return Verdict(False, "output gave specific dosing", REFUSAL_MESSAGE)
    return Verdict(True)
