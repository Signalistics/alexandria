"""Human-centric views: ACL-scoped What's New digest and Expert finder."""

from __future__ import annotations

import collections
import datetime
from typing import TYPE_CHECKING, Any

from .model import Caller, ChangeStatus, SignalKind, SignalStatus, utcnow
from .security.acl import visible
from .serve.service import change_visible
from .store.search import hybrid_search

if TYPE_CHECKING:
    from .app import App


def build_digest(app: App, caller: Caller, *, days: int = 7) -> dict[str, Any]:
    """Per-caller ACL-scoped digest of recent changes (questions reported as counts only)."""
    since = utcnow() - datetime.timedelta(days=max(1, days))
    recent = app.index.list_changes(status=ChangeStatus.APPLIED, since=since, limit=200)
    pending_raw = app.index.list_changes(status=ChangeStatus.PENDING, limit=200)
    target_ids = {tid for c in (*recent, *pending_raw) for tid in c.target_ids}
    units_cache = app.index.units_by_id(target_ids) if target_ids else {}
    visible_applied = [
        c for c in recent if c.unit is not None and change_visible(app, c, caller.groups, units_cache=units_cache)
    ]
    pending = [c for c in pending_raw if change_visible(app, c, caller.groups, units_cache=units_cache)]
    open_gaps = [
        s
        for s in app.index.list_signals(kind=SignalKind.UNANSWERED, status=SignalStatus.OPEN)
        if visible(s.acl, caller.groups)
    ]
    producers = collections.Counter(c.unit.generated_by or "unknown" for c in visible_applied if c.unit is not None)
    return {
        "days": days,
        "since": since.isoformat(),
        "applied_count": len(visible_applied),
        "pending_review_count": len(pending) if caller.is_reviewer else None,
        "unanswered_questions_count": len(open_gaps),
        "producers": dict(producers),
        "changes": [
            {
                "id": c.id,
                "op": c.op.value,
                "title": c.title,
                "subject": c.unit.subject if c.unit else "general",
                "decided_by": c.decided_by or "auto",
                "at": (c.decided_at or c.created_at).isoformat(),
            }
            for c in visible_applied[:30]
        ],
    }


def find_experts(app: App, query: str, caller: Caller, *, k: int = 5) -> list[dict[str, Any]]:
    """Rank owners, verifiers, and authors of visible units/docs closest to `query`."""
    hits = hybrid_search(app.index, app.vectors, app.embedder, query, caller.groups, k=12, reranker=app.reranker)
    scores: collections.Counter[str] = collections.Counter()
    evidence: dict[str, set[str]] = collections.defaultdict(set)

    for h in hits:
        if h.unit is not None:
            u = h.unit
            if u.owner:
                scores[u.owner] += 3
                evidence[u.owner].add(f"owns {u.title}")
            if u.verified_by:
                scores[u.verified_by] += 2
                evidence[u.verified_by].add(f"verified {u.title}")
            for s in u.sources:
                if s.author and s.connector != "traces":
                    scores[s.author] += 1
                    evidence[s.author].add(f"authored {s.title or s.uri}")
        elif h.chunk is not None and h.chunk.author:
            scores[h.chunk.author] += 1
            evidence[h.chunk.author].add(f"authored {h.title}")

    return [
        {"person": person, "score": score, "reasons": sorted(evidence[person])[:5]}
        for person, score in scores.most_common(k)
    ]
