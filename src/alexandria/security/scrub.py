"""Secret filename skipping and secret token scrubbing at ingest.

Adapted from Santhosraj/distill (MIT).
"""

from __future__ import annotations

import fnmatch
import math
import re
from collections import Counter

_SECRET_FILES = (
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "id_rsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "credentials",
    "credentials.*",
    "*credentials*",
    "secrets.*",
    "*.secrets",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".htpasswd",
    "*service-account*.json",
    "*.kdbx",
)

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private-key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.S,
        ),
    ),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "github-token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})\b"),
    ),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("slack-webhook", re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/]+")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("openai-style-key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}\b")),
    ("stripe-key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    ("url-credentials", re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)")),
]

_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|token)"
    r"(['\"]?\s*[:=]\s*)(['\"]?)([^\s'\",}]{8,})\3"
)


def is_secret_file(name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in _SECRET_FILES)


def _entropy(s: str) -> float:
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def scrub(text: str) -> tuple[str, int]:
    """Replace detected secrets with `[REDACTED:<type>]` and return `(text, redaction_count)`."""
    total = 0
    for name, pattern in _PATTERNS:
        text, n = pattern.subn(f"[REDACTED:{name}]", text)
        total += n

    def _assign(m: re.Match[str]) -> str:
        nonlocal total
        value = m.group(4)
        if value.startswith("[REDACTED") or _entropy(value) < 3.0:
            return m.group(0)
        total += 1
        return f"{m.group(1)}{m.group(2)}[REDACTED:secret]"

    text = _ASSIGNMENT.sub(_assign, text)
    return text, total


def scrub_mapping(data: dict[str, object]) -> tuple[dict[str, object], int]:
    """Recursively scrub string values inside a front-matter/metadata dictionary."""
    total = 0

    def _clean(val: object) -> object:
        nonlocal total
        if isinstance(val, str):
            cleaned, n = scrub(val)
            total += n
            return cleaned
        if isinstance(val, list):
            return [_clean(item) for item in val]
        if isinstance(val, dict):
            return {k: _clean(v) for k, v in val.items()}
        return val

    return {k: _clean(v) for k, v in data.items()}, total
