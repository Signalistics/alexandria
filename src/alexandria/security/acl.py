"""ACL algebra: visibility, intersection (`combine`), audience comparison, and containment.

Invariants:
- `"everyone"` is the universal open group: every authenticated caller implicitly holds `"everyone"`.
- `"*"` (`ADMIN`) sees everything and is always collapsed to a singleton `["*"]`.
- `combine` intersects audiences so permissions NEVER widen across combined sources.
- Invisible/control/combining characters are stripped and NFKC-normalized so confusable spoofing fails.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ..model import ADMIN, EVERYONE
from ..text import strip_invisible_and_marks


def _clean_group(raw: str) -> str:
    return strip_invisible_and_marks(raw, preserve_newlines=False).strip()


def normalize(groups: Sequence[str] | None) -> list[str]:
    """Normalize an ACL list: strip invisibles, collapse singleton `*`, default empty to `["everyone"]`."""
    if not groups:
        return [EVERYONE]
    cleaned = sorted({_clean_group(g) for g in groups if g and _clean_group(g)})
    if not cleaned:
        return [EVERYONE]
    if ADMIN in cleaned:
        return [ADMIN]
    if EVERYONE in cleaned and len(cleaned) > 1:
        cleaned = [g for g in cleaned if g != EVERYONE]
    return cleaned


def visible(item_acl: Sequence[str], caller_groups: Sequence[str]) -> bool:
    """Return True iff `caller_groups` may read an item guarded by `item_acl`."""
    caller = {_clean_group(g) for g in caller_groups if g and _clean_group(g)}
    if ADMIN in caller:
        return True
    caller.add(EVERYONE)
    norm_acl = normalize(item_acl)
    if norm_acl == [EVERYONE]:
        return True
    if norm_acl == [ADMIN]:
        return False
    return bool(caller & set(norm_acl))


def combine(acls: Iterable[Sequence[str]]) -> list[str]:
    """Intersect multiple ACLs without ever widening access."""
    sets: list[set[str]] = []
    for raw in acls:
        norm = normalize(raw)
        if norm == [EVERYONE]:
            continue
        if norm == [ADMIN]:
            return [ADMIN]
        sets.append(set(norm))
    if not sets:
        return [EVERYONE]
    inter = set.intersection(*sets)
    return sorted(inter) if inter else [ADMIN]


def same_audience(a: Sequence[str], b: Sequence[str]) -> bool:
    return normalize(a) == normalize(b)


def covers(wider: Sequence[str], narrower: Sequence[str]) -> bool:
    """Return True iff every reader allowed by `narrower` is also allowed by `wider`."""
    w, n = normalize(wider), normalize(narrower)
    if w == [EVERYONE] or n == [ADMIN]:
        return True
    if w == [ADMIN] or n == [EVERYONE]:
        return False
    return set(n).issubset(set(w))
