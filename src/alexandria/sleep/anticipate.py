"""Sleep stage 5 — anticipation (per-(subject, topic, acl) briefs) & usage-promoted context.

Adapted from Santhosraj/distill (MIT).
"""

from __future__ import annotations

import collections
import datetime
import json
from typing import TYPE_CHECKING

from ..errors import LLMError
from ..llm.router import is_outage
from ..model import KnowledgeUnit, SourceRef, UnitKind, UnitStatus, sha256, utcnow
from .prompts import BRIEF_SYSTEM, BriefOut

if TYPE_CHECKING:
    from ..app import App

PROMOTED_KEY = "context_promoted"
_NON_BRIEF = [k.value for k in UnitKind if k != UnitKind.BRIEF]


def brief_id(subject: str, topic: str, acl: tuple[str, ...]) -> str:
    return "br_" + sha256(f"{subject}|{topic}|{','.join(acl)}")[:12]


def _render_brief_body(out: BriefOut) -> str:
    parts = [out.summary.strip()]
    if out.faq:
        parts.append("\n## Likely questions\n")
        for qa in out.faq:
            q = (qa.get("q") or qa.get("question") or "").strip()
            a = (qa.get("a") or qa.get("answer") or "").strip()
            if q and a:
                parts.append(f"**Q:** {q}\n**A:** {a}")
    return "\n\n".join(parts).strip()


def refresh_briefs(app: App, subjects: set[str]) -> tuple[list[KnowledgeUnit], int]:
    """Rebuild subject overview briefs (`topic=''`) and per-topic briefs without mixing ACLs.

    Returns `(written_briefs, archived_count)` so callers commit even when briefs are only archived.
    """
    written: list[KnowledgeUnit] = []
    archived = 0
    cfg = app.cfg.sleep
    for subject in sorted(subjects):
        if len(written) >= cfg.max_briefs_per_run:
            break
        all_units = app.index.list_units(
            subject=subject,
            kinds=_NON_BRIEF,
            statuses=[UnitStatus.ACTIVE.value],
        )
        # Group into (topic_key, sorted_acl_tuple) buckets; topic_key="" is the subject overview.
        buckets: dict[tuple[str, tuple[str, ...]], list[KnowledgeUnit]] = collections.defaultdict(list)
        for u in all_units:
            acl_key = tuple(sorted(u.acl))
            buckets[("", acl_key)].append(u)
            for t in u.topics:
                buckets[(t, acl_key)].append(u)

        # Archive any existing active briefs whose topic/ACL bucket dropped to 0 active units.
        valid_ids = {brief_id(subject, topic, acl_key) for (topic, acl_key) in buckets}
        for existing_brief in app.index.list_units(
            subject=subject,
            kinds=[UnitKind.BRIEF.value],
            statuses=[UnitStatus.ACTIVE.value],
        ):
            if existing_brief.id not in valid_ids:
                app.save_unit(
                    existing_brief.model_copy(
                        update={
                            "status": UnitStatus.ARCHIVED,
                            "dirty": False,
                            "dirty_reason": None,
                            "version": existing_brief.version + 1,
                            "updated_at": utcnow(),
                        }
                    )
                )
                archived += 1

        for (topic, acl_key), units in sorted(buckets.items()):
            if len(written) >= cfg.max_briefs_per_run:
                break
            bid = brief_id(subject, topic, acl_key)
            existing = app.index.get_unit(bid)
            if len(units) < cfg.brief_min_units:
                if existing is not None and existing.status == UnitStatus.ACTIVE:
                    app.save_unit(
                        existing.model_copy(
                            update={
                                "status": UnitStatus.ARCHIVED,
                                "dirty": False,
                                "dirty_reason": None,
                                "version": existing.version + 1,
                                "updated_at": utcnow(),
                            }
                        )
                    )
                    archived += 1
                continue

            units_sorted = sorted(units, key=lambda u: u.id)
            listing = "\n\n".join(f"[{u.id}] ({u.kind.value}) {u.title}\n{u.body}" for u in units_sorted)
            label = f"{subject} / {topic}" if topic else subject
            try:
                out = app.llm.json(
                    "fast",
                    BRIEF_SYSTEM.format(name=app.cfg.name),
                    f"Subject/Topic: {label}\n\nUnits:\n\n{listing}",
                    BriefOut,
                    purpose="brief",
                )
            except LLMError as e:
                if is_outage(e):
                    raise
                continue

            now = utcnow()
            unit = KnowledgeUnit(
                id=bid,
                kind=UnitKind.BRIEF,
                title=out.title.strip() or f"{label} brief",
                body=_render_brief_body(out),
                subject=subject,
                topics=[topic] if topic else [],
                sources=[
                    SourceRef(
                        doc_id=f"unit:{u.id}",
                        doc_hash=f"v{u.version}",
                        uri=f"unit:{u.id}",
                        title=u.title,
                    )
                    for u in units_sorted
                ],
                status=UnitStatus.ACTIVE,
                dirty=False,
                acl=list(acl_key),
                version=(existing.version + 1) if existing else 1,
                created_at=existing.created_at if existing else now,
                updated_at=now,
                generated_by=app.llm.model_id("fast", "brief"),
            )
            app.save_unit(unit)
            written.append(unit)
    return written, archived


def promote(app: App) -> list[str]:
    """Select the top usage-weighted active units to inject at MCP session start until next sleep."""
    cfg = app.cfg.context
    since = utcnow() - datetime.timedelta(days=cfg.window_days)
    demand = app.index.unit_demand(since)
    chosen: list[str] = []
    for uid, _score in sorted(demand.items(), key=lambda kv: -kv[1]):
        u = app.index.get_unit(uid)
        if u is None or u.status != UnitStatus.ACTIVE or u.kind == UnitKind.BRIEF or u.dirty:
            continue
        chosen.append(uid)
        if len(chosen) >= cfg.promote * 3:
            break
    app.index.set_meta(PROMOTED_KEY, json.dumps({"at": utcnow().isoformat(), "ids": chosen}))
    return chosen


def promoted_ids(app: App) -> list[str]:
    raw = app.index.get_meta(PROMOTED_KEY)
    return list(json.loads(raw).get("ids", [])) if raw else []
