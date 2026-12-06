"""Secret-filename skipping and credential scrubbing before chunking or embedding.

Adapted from Santhosraj/distill (MIT) and hardened against Unicode homoglyph/invisible evasion,
quadratic private-key ReDoS, Alexandria `ax_` tokens, `Bearer` headers, and quoted-comma secrets.
"""

from __future__ import annotations

import fnmatch
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..text import confusable_skeleton, strip_invisible_and_marks

_SECRET_FILES = (
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "id_rsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "id_dsa*",
    "credentials",
    "credentials.*",
    "*credentials*",
    "secrets.*",
    "*.secrets",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".htpasswd",
    "token.json",
    "*service-account*.json",
    "*service_account*.json",
    "*.kdbx",
)
_SECRET_DIR_NAMES = {".ssh", ".gnupg", ".aws", "secrets", "credentials"}

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("alexandria-key", re.compile(r"\bax_[A-Za-z0-9_-]{32,}\b")),
    ("bearer-token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("slack-webhook", re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/]+")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("openai-style-key", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{20,}\b")),
    ("stripe-key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("url-credentials", re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)")),
]

_ASSIGNMENT_QUOTED = re.compile(
    r"(?i)\b([a-z0-9_.-]*(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key|token)[a-z0-9_.-]*)"
    r"(['\"]?\s*[:=]\s*)(['\"])([^\n'\"]{8,})\3"
)
_ASSIGNMENT_UNQUOTED = re.compile(
    r"(?i)\b([a-z0-9_.-]*(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key|token)[a-z0-9_.-]*)"
    r"(['\"]?\s*[:=]\s*)([^\s'\",}]{8,})"
)

_PEM_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----")
_PEM_END = re.compile(r"-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----")


def _norm_filename_part(part: str) -> str:
    return confusable_skeleton(part).rstrip(" .")


def is_secret_file(path: str | Path) -> bool:
    """Return True if a filename or parent directory looks like credentials, keys, or `.env`."""
    p = Path(path)
    name = _norm_filename_part(p.name)
    if not name:
        return False
    if any(fnmatch.fnmatch(name, pat) for pat in _SECRET_FILES):
        return True
    return any(_norm_filename_part(parent) in _SECRET_DIR_NAMES for parent in p.parts[:-1])


def _entropy(s: str) -> float:
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _looks_like_secret(val: str) -> bool:
    if val.startswith("[REDACTED"):
        return False
    if val.lower() in {"true", "false", "null", "none", "changeme", "example"}:
        return False
    return _entropy(val) >= 3.0


def _scrub_private_keys_linear(text: str) -> tuple[str, int]:
    """Linear O(N) PEM private-key scrubber (immune to quadratic unclosed-header ReDoS)."""
    out: list[str] = []
    pos = 0
    count = 0
    while True:
        m_begin = _PEM_BEGIN.search(text, pos)
        if m_begin is None:
            out.append(text[pos:])
            break
        m_end = _PEM_END.search(text, m_begin.end())
        if m_end is None:
            out.append(text[pos:])
            break
        # Only redact the innermost valid BEGIN..END block if multiple BEGIN headers precede END.
        next_begin = _PEM_BEGIN.search(text, m_begin.end(), m_end.start())
        if next_begin is not None:
            out.append(text[pos : next_begin.start()])
            pos = next_begin.start()
            continue
        out.append(text[pos : m_begin.start()])
        out.append("[REDACTED:private-key]")
        pos = m_end.end()
        count += 1
    return "".join(out), count


def scrub(text: str) -> tuple[str, int]:
    """Replace detected secrets with `[REDACTED:<type>]` and return `(text, redaction_count)`."""
    if not text:
        return text, 0
    out, count = _scrub_private_keys_linear(text)
    for label, rx in _PATTERNS:
        out, n = rx.subn(f"[REDACTED:{label}]", out)
        count += n

    def _redact_quoted(m: re.Match[str]) -> str:
        nonlocal count
        val = m.group(4).strip()
        if not _looks_like_secret(val):
            return m.group(0)
        count += 1
        return f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED:secret]{m.group(3)}"

    def _redact_unquoted(m: re.Match[str]) -> str:
        nonlocal count
        val = m.group(3).strip()
        if not _looks_like_secret(val):
            return m.group(0)
        count += 1
        return f"{m.group(1)}{m.group(2)}[REDACTED:secret]"

    out = _ASSIGNMENT_QUOTED.sub(_redact_quoted, out)
    out = _ASSIGNMENT_UNQUOTED.sub(_redact_unquoted, out)

    if any(ord(ch) > 127 for ch in out):
        lines = out.splitlines(keepends=True)
        changed = False
        for i, line in enumerate(lines):
            if any(ord(ch) > 127 for ch in line):
                norm_line = strip_invisible_and_marks(line, preserve_newlines=True)
                skel_line = confusable_skeleton(line, preserve_newlines=True)
                if _ASSIGNMENT_QUOTED.search(skel_line) or _ASSIGNMENT_UNQUOTED.search(skel_line):
                    red = _ASSIGNMENT_QUOTED.sub(_redact_quoted, norm_line)
                    red = _ASSIGNMENT_UNQUOTED.sub(_redact_unquoted, red)
                    if red == norm_line:
                        sep = re.search(r"[:=]\s*", norm_line)
                        val_part = norm_line[sep.end() :].strip().strip("'\"") if sep else ""
                        if sep and len(val_part) >= 8 and _looks_like_secret(val_part):
                            nl = "\n" if line.endswith("\n") else ""
                            red = f"{norm_line[: sep.end()]}[REDACTED:secret]{nl}"
                            count += 1
                    lines[i] = red
                    changed = True
        if changed:
            out = "".join(lines)
    return out, count


def scrub_mapping(data: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Recursively scrub string values inside a front-matter/metadata dictionary."""
    total = 0

    def _clean(val: Any) -> Any:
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
