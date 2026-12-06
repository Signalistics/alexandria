"""Access-control algebra.

`"everyone"` is the universal open group held implicitly by every authenticated caller.
Permissions only ever intersect (narrow); combining ACLs can never widen visibility.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ..model import ADMIN, EVERYONE


def normalize(acl: Sequence[str]) -> list[str]:
    cleaned = sorted({g.strip() for g in acl if g and g.strip()})
    if not cleaned:
        return [EVERYONE]
    if EVERYONE in cleaned and len(cleaned) > 1:
        cleaned = [g for g in cleaned if g != EVERYONE]
    return cleaned


def combine(acls: Iterable[Sequence[str]]) -> list[str]:
    """Intersect ACLs without ever widening access.

    `["everyone"]` acts as the identity element for intersection (`everyone ∩ ops = ops`).
    Disjoint non-everyone ACLs narrow to a synthetic conjunction that requires holding all groups
    or admin access (handled as empty -> `["__restricted__"]`).
    """
    lists = [normalize(a) for a in acls]
    if not lists:
        return [EVERYONE]
    specific = [set(a) for a in lists if a != [EVERYONE]]
    if not specific:
        return [EVERYONE]
    common = set.intersection(*specific)
    if common:
        return sorted(common)
    # Disjoint specific groups: no single group covers both, so restrict to admin only.
    return [ADMIN]


def visible(resource_acl: Sequence[str], caller_groups: Sequence[str]) -> bool:
    """Whether a caller holding `caller_groups` may read a resource with `resource_acl`."""
    res = normalize(resource_acl)
    held = {g.strip() for g in caller_groups if g and g.strip()} | {EVERYONE}
    if ADMIN in held:
        return True
    if res == [ADMIN]:
        return False
    if res == [EVERYONE]:
        return True
    return bool(set(res) & held)


def same_audience(a: Sequence[str], b: Sequence[str]) -> bool:
    return normalize(a) == normalize(b)


def covers(wider: Sequence[str], narrower: Sequence[str]) -> bool:
    """True when every caller who can see `narrower` can also see `wider`."""
    w = normalize(wider)
    n = normalize(narrower)
    if w == [EVERYONE]:
        return True
    if n == [EVERYONE]:
        return False
    if n == [ADMIN]:
        return True
    if w == [ADMIN]:
        return False
    return set(n).issubset(set(w))
