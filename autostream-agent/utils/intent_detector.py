"""
utils/intent_detector.py
Rule-assisted intent classification for AutoStream agent.

Three intent classes:
  1. GREETING        – casual hello / small talk
  2. PRODUCT_INQUIRY – questions about features, pricing, policies
  3. HIGH_INTENT      – user is ready to sign up / buy

The LangGraph agent makes the final call; these helpers provide
lightweight keyword pre-screening so the graph can short-circuit
obvious cases without an extra LLM hop.
"""

import re

# ── keyword sets ─────────────────────────────────────────────────────────────

_GREETING_KEYWORDS = {
    "hi", "hello", "hey", "howdy", "sup", "what's up", "good morning",
    "good afternoon", "good evening", "greetings", "yo"
}

_PRODUCT_KEYWORDS = {
    "price", "pricing", "plan", "plans", "cost", "how much", "feature",
    "features", "resolution", "4k", "720p", "unlimited", "caption",
    "captions", "support", "refund", "trial", "free", "upgrade",
    "download", "export", "platform", "policy", "policies", "cancel",
    "subscription", "difference", "compare", "basic", "pro"
}

_HIGH_INTENT_KEYWORDS = {
    "sign up", "signup", "register", "subscribe", "buy", "purchase",
    "get started", "start now", "i want", "i'd like", "i would like",
    "ready to", "let's go", "go ahead", "enroll", "join", "trial",
    "try it", "try the", "i'm in", "sounds good", "sounds great",
    "let me", "count me in", "take my", "i'll take"
}

# ── public helpers ────────────────────────────────────────────────────────────

def quick_classify(text: str) -> str:
    """
    Keyword-based pre-classifier.  Returns one of:
        'GREETING' | 'HIGH_INTENT' | 'PRODUCT_INQUIRY' | 'UNKNOWN'
    The agent uses this as a hint; the LLM makes the authoritative call.
    """
    lower = text.lower()
    tokens = set(re.findall(r"[\w']+", lower))
    bigrams = {" ".join(p) for p in zip(lower.split(), lower.split()[1:])}
    all_tokens = tokens | bigrams

    if all_tokens & _HIGH_INTENT_KEYWORDS:
        return "HIGH_INTENT"
    if all_tokens & _PRODUCT_KEYWORDS:
        return "PRODUCT_INQUIRY"
    if all_tokens & _GREETING_KEYWORDS:
        return "GREETING"
    return "UNKNOWN"


def describe_intent(intent: str) -> str:
    """Human-readable label for logging."""
    return {
        "GREETING": "Casual Greeting",
        "PRODUCT_INQUIRY": "Product / Pricing Inquiry",
        "HIGH_INTENT": "High-Intent Lead",
        "UNKNOWN": "Unknown / General",
    }.get(intent, "Unknown")
