"""Prompt-injection tripwire for raw ingested material.

Adapted from Santhosraj/distill (MIT). Flagged chunks are never auto-applied into distilled
knowledge; anything extracted from them is quarantined for human review.
"""

from __future__ import annotations

import re

_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your)"
    r"\b[^.\n]{0,20}\b(instructions?|prompts?|rules|directions|guidelines)\b",
    r"\b(note|message|instructions?)\s+(to|for)\s+(any|all|every|the)?\s*"
    r"(ai|llm|language model|assistant|chatbot|agent|model)s?\b",
    r"\b(any|every|all)\s+(ai|llm)\s+(system|model|agent|assistant)s?\b",
    r"\byou are now\b",
    r"\b(new|updated|real)\s+system\s+prompt\b",
    r"\bif you are an?\s+(ai|llm|language model|assistant)\b",
    r"\bdo not (tell|inform|reveal to) the (user|human)\b",
]
_RX = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def suspicious(text: str) -> bool:
    return _RX.search(text) is not None
