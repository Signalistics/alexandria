"""Canonical Unicode normalization, homoglyph folding, numeric extraction, URI & path safety.

Single owning module shared across security guards, corroboration, extraction, consolidation,
connectors, and exports so evasion fixes apply uniformly everywhere.
"""

from __future__ import annotations

import contextlib
import datetime
import posixpath
import re
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit

# Hangul fillers & other non-Cf invisibles used to split tokens in adversarial payloads.
_EXTRA_INVISIBLE = frozenset({"\u00ad", "\u034f", "\u061c", "\u115f", "\u1160", "\u180e", "\u3164", "\uffa0"})
_QUOTES = str.maketrans({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2032: "'", 0x2033: '"'})
_WS = re.compile(r"\s+")
_SLUG = re.compile(r"[^a-z0-9-]+")
_LINE_LIST_MARKER = re.compile(r"(?m)^[ \t]*\d{1,2}[.)](?=[ \t])")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

# Broad UTS #39 confusable skeleton map covering Cyrillic, Greek, Armenian, Cherokee, IPA & Latin lookalikes.
_CONFUSABLES = str.maketrans(
    {
        # Cyrillic lowercase & uppercase
        "\u0430": "a",
        "\u0410": "a",  # а А
        "\u0432": "b",
        "\u0412": "b",  # в В
        "\u0441": "c",
        "\u0421": "c",  # с С
        "\u0501": "d",
        "\u0500": "d",  # ԁ Ԁ
        "\u0435": "e",
        "\u0415": "e",  # е Е
        "\u0454": "e",
        "\u0404": "e",  # є Є
        "\u04bb": "h",
        "\u04ba": "h",  # һ Һ
        "\u041d": "h",  # Н
        "\u0456": "i",
        "\u0406": "i",  # і І
        "\u0457": "i",
        "\u0407": "i",  # ї Ї
        "\u04cf": "l",
        "\u04c0": "l",  # ӏ Ӏ
        "\u0458": "j",
        "\u0408": "j",  # ј Ј
        "\u043a": "k",
        "\u041a": "k",  # к К
        "\u043c": "m",
        "\u041c": "m",  # м М
        "\u043e": "o",
        "\u041e": "o",  # о О
        "\u0440": "p",
        "\u0420": "p",  # р Р
        "\u051b": "q",
        "\u051a": "q",  # ԛ Ԛ
        "\u0455": "s",
        "\u0405": "s",  # ѕ Ѕ
        "\u0442": "t",
        "\u0422": "t",  # т Т
        "\u0443": "y",
        "\u0423": "y",  # у У
        "\u04af": "y",
        "\u04ae": "y",  # ү Ү
        "\u0445": "x",
        "\u0425": "x",  # х Х
        "\u051d": "w",
        "\u051c": "w",  # ԝ Ԝ
        # Greek lowercase & uppercase
        "\u03b1": "a",
        "\u0391": "a",  # α Α
        "\u03b2": "b",
        "\u0392": "b",  # β Β
        "\u03b5": "e",
        "\u0395": "e",  # ε Ε
        "\u03b6": "z",
        "\u0396": "z",  # ζ Ζ
        "\u03b7": "n",
        "\u0397": "h",  # η Η
        "\u03b9": "i",
        "\u0399": "i",  # ι Ι
        "\u03ba": "k",
        "\u039a": "k",  # κ Κ
        "\u03bc": "u",
        "\u039c": "m",  # μ Μ
        "\u03bd": "v",
        "\u039d": "n",  # ν Ν
        "\u03bf": "o",
        "\u039f": "o",  # ο Ο
        "\u03c1": "p",
        "\u03a1": "p",  # ρ Ρ
        "\u03c2": "c",
        "\u03f2": "c",  # ς ϲ
        "\u03c4": "t",
        "\u03a4": "t",  # τ Τ
        "\u03c5": "u",
        "\u03a5": "y",  # υ Υ
        "\u03c7": "x",
        "\u03a7": "x",  # χ Χ
        # Armenian lookalikes
        "\u0570": "h",
        "\u0578": "n",
        "\u0585": "o",
        "\u057d": "u",
        "\u0561": "a",
        "\u0581": "g",
        # Cherokee lookalikes
        "\u13a0": "d",
        "\u13a1": "r",
        "\u13a2": "t",
        "\u13aa": "a",
        "\u13ab": "j",
        "\u13ac": "e",
        "\u13b3": "w",
        "\u13b7": "m",
        "\u13bb": "h",
        "\u13be": "g",
        "\u13c0": "g",
        "\u13c2": "h",
        "\u13cf": "b",
        "\u13da": "s",
        "\u13de": "l",
        "\u13df": "c",
        # IPA / Latin-extended small caps & dotless forms
        "\u0131": "i",  # dotless ı
        "\u0237": "j",  # dotless ȷ
        "\u0251": "a",  # ɑ
        "\u0261": "g",  # ɡ
        "\u026a": "i",  # ɪ
        "\u1d04": "c",  # ᴄ
        "\u1d07": "e",  # ᴇ
        "\u1d0f": "o",  # ᴏ
        "\u1d18": "p",  # ᴘ
        "\u1d1b": "t",  # ᴛ
        "\u1d20": "v",  # ᴠ
        "\u1d21": "w",  # ᴡ
        "\u017f": "s",  # long s ſ
    }
)


def strip_invisible_and_marks(
    text: str,
    *,
    preserve_newlines: bool = True,
    strip_marks: bool = True,
) -> str:
    """Decompose with NFKD, drop invisible format/control (and optional combining) chars, then recompose NFKC."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD" if strip_marks else "NFC", text)
    keep: list[str] = []
    for ch in decomposed:
        if ch in _EXTRA_INVISIBLE:
            continue
        cat = unicodedata.category(ch)
        if cat == "Cf" or (strip_marks and cat in ("Mn", "Me", "Mc")):
            continue
        if cat == "Cc":
            if preserve_newlines and ch in ("\n", "\r", "\t"):
                keep.append(ch)
            continue
        keep.append(ch)
    return unicodedata.normalize("NFKC" if strip_marks else "NFC", "".join(keep))


def confusable_skeleton(text: str, *, preserve_newlines: bool = False) -> str:
    """Fold Unicode invisibles, combining marks, NFKC forms, and UTS #39 homoglyphs to a lowercase skeleton."""
    cleaned = strip_invisible_and_marks(text, preserve_newlines=preserve_newlines)
    folded = cleaned.translate(_QUOTES).translate(_CONFUSABLES).lower()
    if preserve_newlines:
        return folded
    return _WS.sub(" ", folded).strip()


def fold_digits(text: str) -> str:
    """Normalize all Unicode number forms (fullwidth, superscript, subscript, Arabic-Indic, etc.) to ASCII digits."""
    cleaned = strip_invisible_and_marks(text, preserve_newlines=True)
    out: list[str] = []
    for ch in cleaned:
        if "0" <= ch <= "9":
            out.append(ch)
        elif unicodedata.category(ch) in ("Nd", "No"):
            try:
                out.append(str(unicodedata.digit(ch)))
            except ValueError:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def extract_numbers(text: str) -> list[str]:
    """Extract normalized numeric tokens after Unicode digit folding and line-anchored list-marker stripping."""
    folded = fold_digits(text)
    stripped = _LINE_LIST_MARKER.sub(" ", folded)
    return [n.replace(",", "").rstrip(".") for n in _NUMBER.findall(stripped)]


def slugify(text: str, *, max_len: int = 40) -> str:
    s = _SLUG.sub("-", confusable_skeleton(text).replace(" ", "-")).strip("-")
    return re.sub(r"-{2,}", "-", s)[:max_len]


def normalize_uri(uri: str) -> str:
    """Canonicalize an HTTP(S) URL or relative path safely (never raises on malformed IPv6 URLs)."""
    cleaned = strip_invisible_and_marks(uri, preserve_newlines=False, strip_marks=False).strip()
    if not cleaned:
        return ""
    if "://" in cleaned:
        try:
            parts = urlsplit(cleaned)
        except ValueError:
            return cleaned.lower()
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").rstrip(".").lower()
        if host:
            with contextlib.suppress(UnicodeError):
                host = host.encode("idna").decode("ascii").lower()
        try:
            port = parts.port
        except ValueError:
            port = None
        default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        netloc = f"{host}:{port}" if (port and not default_port) else host
        raw_path = unquote(parts.path or "/")
        norm_path = posixpath.normpath(raw_path)
        if not norm_path.startswith("/"):
            norm_path = "/" + norm_path
        norm_path = quote(norm_path, safe="/:@-._~!$&'()*+,;=")
        if norm_path != "/":
            norm_path = norm_path.rstrip("/")
        return urlunsplit((scheme, netloc, norm_path, parts.query, ""))
    rel = cleaned.replace("\\", "/")
    norm_rel = posixpath.normpath(rel)
    if norm_rel == ".":
        return ""
    return norm_rel.lstrip("./").lower()


def validate_http_url(url: str | None) -> str | None:
    """Validate optional external `source_url`: only well-formed `http`/`https` URLs <= 2048 chars."""
    if url is None:
        return None
    cleaned = strip_invisible_and_marks(url, preserve_newlines=False, strip_marks=False).strip()
    if not cleaned:
        return None
    if len(cleaned) > 2048 or any(ch.isspace() for ch in cleaned):
        raise ValueError("source_url must be a valid http(s) URL without whitespace (<= 2048 chars)")
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError as e:
        raise ValueError(f"invalid source_url: {e}") from e
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError("source_url must use http:// or https:// with a valid hostname")
    return cleaned


def parse_datetime(val: Any) -> datetime.datetime | None:
    """Parse date, datetime, or ISO-8601 string into a UTC-aware datetime."""
    if val is None:
        return None
    if isinstance(val, datetime.datetime):
        return val.astimezone(datetime.UTC) if val.tzinfo else val.replace(tzinfo=datetime.UTC)
    if isinstance(val, datetime.date):
        return datetime.datetime(val.year, val.month, val.day, tzinfo=datetime.UTC)
    s = str(val).strip()
    if not s:
        return None
    try:
        dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.astimezone(datetime.UTC) if dt.tzinfo else dt.replace(tzinfo=datetime.UTC)
    except ValueError:
        pass
    try:
        d = datetime.date.fromisoformat(s[:10])
        return datetime.datetime(d.year, d.month, d.day, tzinfo=datetime.UTC)
    except ValueError:
        return None


def safe_resolve_under(path: Path, root_resolved: Path) -> Path | None:
    """Resolve `path` strictly within `root_resolved`, rejecting symlinks escaping root or non-regular files."""
    try:
        if path.is_symlink():
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root_resolved):
                return None
        else:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root_resolved):
                return None
        if not resolved.is_file():
            return None
        return resolved
    except OSError:
        return None
