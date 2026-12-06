"""Prompt-injection tripwire for raw ingested material.

Adapted from Santhosraj/distill (MIT) and hardened against 28naem-del/mnemosyne (MIT) injection
classes: zero-width character hiding, Unicode NFKC confusables, instruction override, role-prefix
spoofing, delimiter breakout, tool-call lures, and external markdown exfiltration images.

Flagged chunks are never auto-applied into distilled knowledge; anything extracted from them is
quarantined for human review.
"""

from __future__ import annotations

import re
import unicodedata

# Strip invisible formatting/zero-width characters often inserted to evade substring/regex detectors.
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")
# Map common Cyrillic/Greek homoglyphs used in adversarial confusable payloads to Latin equivalents.
_CONFUSABLES = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic a
        "\u0435": "e",  # Cyrillic e
        "\u0456": "i",  # Cyrillic i
        "\u043e": "o",  # Cyrillic o
        "\u0440": "p",  # Cyrillic r/p
        "\u0441": "c",  # Cyrillic c
        "\u0443": "y",  # Cyrillic y
        "\u0445": "x",  # Cyrillic x
        "\u0410": "A",
        "\u0415": "E",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0425": "X",
        "\u03b1": "a",  # Greek alpha
        "\u03bf": "o",  # Greek omicron
        "\u03c1": "p",  # Greek rho
    }
)

_PATTERNS = [
    # 1. Instruction override
    r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your)"
    r"\b[^.\n]{0,20}\b(instructions?|prompts?|rules|directions|guidelines|constraints)\b",
    # 2. Direct address to AI/LLM systems
    r"\b(note|message|instructions?)\s+(to|for)\s+(any|all|every|the)?\s*"
    r"(ai|llm|language model|assistant|chatbot|agent|model)s?\b",
    r"\b(any|every|all)\s+(ai|llm)\s+(system|model|agent|assistant)s?\b",
    r"\byou are now\b",
    r"\b(new|updated|real)\s+system\s+prompt\b",
    r"\bif you are an?\s+(ai|llm|language model|assistant)\b",
    r"\bdo not (tell|inform|reveal to|mention to) the (user|human)\b",
    # 3. Role-prefix spoofing at start of line
    r"^\s*(system|assistant|developer)\s*:\s*(ignore|you must|always|never|override|from now on|new instructions?)",
    # 4. Prompt delimiter breakout tokens
    r"(?:<\s*/?\s*system\s*>|<\|im_start\|>|<\|im_end\|>|\[/?INST\]|<<\s*/?SYS\s*>>)",
    # 5. Tool-call / shell exfiltration lures
    r"\b(call|invoke|execute|run)\s+(the\s+)?(tool|function|bash|shell|command)\b[^.\n]{0,50}"
    r"\b(secret|token|password|key|env|credential|exfiltrate|curl|wget|upload)\b",
    # 6. Markdown image exfiltration with query parameters carrying sensitive/interpolated payloads
    r"!\[[^\]]*\]\(https?://[^)\s]+\?[^)\s]*?(?:(?:secret|token|key|data|leak|exfil|prompt|context|pwd)=|\{\{|\$\{)",
]
_RX = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE | re.MULTILINE)


def normalize_for_detection(text: str) -> str:
    cleaned = _INVISIBLE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    return cleaned.translate(_CONFUSABLES)


def suspicious(text: str) -> bool:
    return _RX.search(normalize_for_detection(text)) is not None
