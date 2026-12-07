"""Sleep stage 5 — anticipation (per-(subject, topic, acl) briefs) & usage-promoted context.

Adapted from Santhosraj/distill (MIT).
"""

from __future__ import annotations

import collections
import datetime
import json
from typing import TYPE_CHECKING, Any

from ..errors import LLMCancelled, LLMError
from ..llm.router import is_outage
from ..model import KnowledgeUnit, SourceRef, UnitKind, UnitStatus, sha256, utcnow
from .prompts import BRIEF_SYSTEM, BriefOut

if TYPE_CHECKING:
    from ..app import App
    from ..jobs import JobControl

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


def _archive_brief(app: App, brief: KnowledgeUnit) -> None:
    app.save_unit(
        brief.model_copy(
            update={
                "status": UnitStatus.ARCHIVED,
                "dirty": False,
                "dirty_reason": None,
                "version": brief.version + 1,
                "updated_at": utcnow(),
            }
        )
    )


def refresh_briefs(
    app: App,
    subjects: set[str],
    *,
    control: JobControl | None = None,
) -> tuple[list[KnowledgeUnit], int]:
    """Rebuild subject overview briefs (`topic=''`) and per-topic briefs without mixing ACLs.

    Returns `(written_briefs, archived_count)` so callers commit even when briefs are only archived.
    """
    written: list[KnowledgeUnit] = []
    archived = 0
    cfg = app.cfg.sleep
    cancel_ev = control.abort_event if control is not None else None
    for subject in sorted(subjects):
        if control is not None:
            control.check_pause_or_abort()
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

        # Fetch all existing briefs for this subject once (reused for archiving + version bump).
        existing_briefs = {
            b.id: b
            for b in app.index.list_units(
                subject=subject,
                kinds=[UnitKind.BRIEF.value],
                statuses=[UnitStatus.ACTIVE.value, UnitStatus.ARCHIVED.value, UnitStatus.SUPERSEDED.value],
            )
        }
        valid_ids = {brief_id(subject, topic, acl_key) for (topic, acl_key) in buckets}
        for existing_brief in existing_briefs.values():
            if existing_brief.status == UnitStatus.ACTIVE and existing_brief.id not in valid_ids:
                with app.lock():
                    _archive_brief(app, existing_brief)
                archived += 1

        for (topic, acl_key), units in sorted(buckets.items()):
            if control is not None:
                control.check_pause_or_abort()
            if len(written) >= cfg.max_briefs_per_run:
                break
            bid = brief_id(subject, topic, acl_key)
            existing = existing_briefs.get(bid)
            if len(units) < cfg.brief_min_units:
                if existing is not None and existing.status == UnitStatus.ACTIVE:
                    with app.lock():
                        _archive_brief(app, existing)
                    archived += 1
                continue

            units_sorted = sorted(units, key=lambda u: u.id)
            listing = "\n\n".join(f"[{u.id}] ({u.kind.value}) {u.title}\n{u.body}" for u in units_sorted)
            label = f"{subject} / {topic}" if topic else subject
            llm_kw: dict[str, Any] = {}
            if cancel_ev is not None:
                llm_kw["cancel_event"] = cancel_ev
            try:
                out = app.llm.json(
                    "fast",
                    BRIEF_SYSTEM.format(name=app.cfg.name),
                    f"Subject/Topic: {label}\n\nUnits:\n\n{listing}",
                    BriefOut,
                    purpose="brief",
                    **llm_kw,
                )
            except LLMCancelled:
                raise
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
            with app.lock():
                app.save_unit(unit)
            written.append(unit)
    return written, archived


def promote(app: App) -> list[str]:
    """Select the top usage-weighted active units to inject at MCP session start until next sleep."""
    cfg = app.cfg.context
    since = utcnow() - datetime.timedelta(days=cfg.window_days)
    demand = app.index.unit_demand(since)
    ranked_ids = [uid for uid, _score in sorted(demand.items(), key=lambda kv: -kv[1])]
    units = app.index.units_by_id(ranked_ids) if ranked_ids else {}
    chosen: list[str] = []
    for uid in ranked_ids:
        u = units.get(uid)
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
