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
_BRIEF_MAX_CHARS = 18_000
_BRIEF_MAX_UNIT_CHARS = 1_200
_BRIEF_MAX_MAP_BATCHES = 6
_BRIEF_MAX_SOURCES = 60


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


def _prioritize_units(units: list[KnowledgeUnit]) -> list[KnowledgeUnit]:
    """Deterministic priority ordering: verified first, higher confidence, newer updated_at."""
    return sorted(
        units,
        key=lambda u: (
            not bool(u.verified_by),
            -float(u.confidence),
            -u.updated_at.timestamp(),
            u.id,
        ),
    )


def _format_brief_entry(u: KnowledgeUnit) -> str:
    body = u.body.strip()
    if len(body) > _BRIEF_MAX_UNIT_CHARS:
        body = body[: _BRIEF_MAX_UNIT_CHARS - 1].rstrip() + "…"
    return f"[{u.id}] ({u.kind.value}) {u.title}\n{body}"


def _pack_entries(entries: list[str], *, max_chars: int = _BRIEF_MAX_CHARS) -> list[list[str]]:
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for entry in entries:
        elen = len(entry) + 2
        if cur and cur_len + elen > max_chars:
            batches.append(cur)
            cur = [entry]
            cur_len = elen
        else:
            cur.append(entry)
            cur_len += elen
    if cur:
        batches.append(cur)
    return batches


def _synthesize_brief(
    app: App,
    label: str,
    entries: list[str],
    *,
    total_units: int,
    control: JobControl | None = None,
    progress_prefix: str | None = None,
) -> BriefOut:
    """Synthesize a BriefOut within a strict prompt char budget, using 2-level map-reduce when oversized."""
    cancel_ev = control.abort_event if control is not None else None
    llm_kw: dict[str, Any] = {}
    if cancel_ev is not None:
        llm_kw["cancel_event"] = cancel_ev

    batches = _pack_entries(entries, max_chars=_BRIEF_MAX_CHARS)
    if len(batches) <= 1:
        listing = "\n\n".join(batches[0]) if batches else ""
        return app.llm.json(
            "fast",
            BRIEF_SYSTEM.format(name=app.cfg.name),
            f"Subject/Topic: {label} ({total_units} active units)\n\nUnits:\n\n{listing}",
            BriefOut,
            purpose="brief",
            **llm_kw,
        )

    # Hierarchical map-reduce: summarize bounded chunks (capped at _BRIEF_MAX_MAP_BATCHES) then roll up.
    selected_batches = batches[:_BRIEF_MAX_MAP_BATCHES]
    digests: list[str] = []
    for idx, batch in enumerate(selected_batches, 1):
        if control is not None:
            control.check_pause_or_abort()
            if progress_prefix:
                control.report(
                    stage="briefs",
                    message=f"{progress_prefix} (section {idx}/{len(selected_batches)})…",
                )
        sub = app.llm.json(
            "fast",
            BRIEF_SYSTEM.format(name=app.cfg.name),
            (
                f"Subject/Topic: {label} (section {idx}/{len(selected_batches)} of {total_units} active units)\n\n"
                "Units:\n\n" + "\n\n".join(batch)
            ),
            BriefOut,
            purpose="brief",
            **llm_kw,
        )
        digests.append(f"## Section {idx}: {sub.title.strip() or label}\n{sub.summary.strip()}")

    combined = "\n\n".join(digests)
    if len(combined) > _BRIEF_MAX_CHARS:
        combined = combined[: _BRIEF_MAX_CHARS - 1].rstrip() + "…"
    if control is not None and progress_prefix:
        control.report(stage="briefs", message=f"{progress_prefix} (rolling up overview)…")
    return app.llm.json(
        "fast",
        BRIEF_SYSTEM.format(name=app.cfg.name),
        (
            f"Subject/Topic: {label} (synthesized overview covering {total_units} active units)\n\n"
            f"Section summaries:\n\n{combined}"
        ),
        BriefOut,
        purpose="brief",
        **llm_kw,
    )


def _source_signature(refs: list[SourceRef]) -> list[tuple[str, str]]:
    return sorted((s.doc_id, s.doc_hash) for s in refs)


def refresh_briefs(
    app: App,
    subjects: set[str],
    *,
    max_briefs: int | None = None,
    control: JobControl | None = None,
) -> tuple[list[KnowledgeUnit], int]:
    """Rebuild per-topic briefs first, then subject overview briefs (`topic=''`), without mixing ACLs.

    Oversized subjects/topics automatically use bounded hierarchical synthesis (rolling up topic
    briefs + prioritized units) so large corpora never overflow the LLM context window.
    Returns `(written_briefs, archived_count)` so callers commit even when briefs are only archived.
    """
    written: list[KnowledgeUnit] = []
    archived = 0
    cfg = app.cfg.sleep
    brief_cap = cfg.max_briefs_per_run if max_briefs is None else max(1, int(max_briefs))

    # Pre-plan buckets across subjects so we have an exact total for live progress reporting.
    planned_subjects: list[
        tuple[
            str,
            list[tuple[tuple[str, tuple[str, ...]], list[KnowledgeUnit]]],
            dict[str, KnowledgeUnit],
        ]
    ] = []
    planned_total = 0
    for subject in sorted(subjects):
        if control is not None:
            control.check_pause_or_abort()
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

        # Fetch all existing briefs for this subject once (reused for archiving + version bump + roll-up).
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

        # Build per-topic briefs BEFORE subject overview (`topic == ""`) so overviews can roll them up.
        ordered_buckets = sorted(buckets.items(), key=lambda kv: (kv[0][0] == "", kv[0][0], kv[0][1]))
        eligible_buckets: list[tuple[tuple[str, tuple[str, ...]], list[KnowledgeUnit]]] = []
        for (topic, acl_key), units in ordered_buckets:
            bid = brief_id(subject, topic, acl_key)
            existing = existing_briefs.get(bid)
            if len(units) < cfg.brief_min_units:
                if existing is not None and existing.status == UnitStatus.ACTIVE:
                    with app.lock():
                        _archive_brief(app, existing)
                    archived += 1
                continue
            eligible_buckets.append(((topic, acl_key), units))
        planned_total += len(eligible_buckets)
        planned_subjects.append((subject, eligible_buckets, existing_briefs))

    if control is not None and planned_total > 0:
        control.report(
            stage="briefs",
            stage_done=0,
            stage_total=planned_total,
            stage_unit="briefs",
            message=f"Refreshing briefs (0/{planned_total} across {len(planned_subjects)} subjects)…",
        )

    buckets_done = 0
    for subject, eligible_buckets, existing_briefs in planned_subjects:
        if control is not None:
            control.check_pause_or_abort()
        if len(written) >= brief_cap:
            break
        topic_briefs_by_acl: dict[tuple[str, ...], list[KnowledgeUnit]] = collections.defaultdict(list)

        for (topic, acl_key), units in eligible_buckets:
            if control is not None:
                control.check_pause_or_abort()
            if len(written) >= brief_cap:
                break
            bid = brief_id(subject, topic, acl_key)
            existing = existing_briefs.get(bid)
            label = f"{subject} / {topic}" if topic else subject

            prioritized = _prioritize_units(units)
            raw_entries = [_format_brief_entry(u) for u in prioritized]
            raw_chars = sum(len(e) + 2 for e in raw_entries)

            # For oversized subject overviews, roll up generated/existing topic briefs + top untopicked units.
            used_topic_briefs: list[KnowledgeUnit] = []
            if topic == "" and raw_chars > _BRIEF_MAX_CHARS:
                avail_tb = list(topic_briefs_by_acl.get(acl_key, []))
                if not avail_tb:
                    avail_tb = [
                        b
                        for b in existing_briefs.values()
                        if b.status == UnitStatus.ACTIVE and b.topics and tuple(sorted(b.acl)) == acl_key
                    ]
                if avail_tb:
                    used_topic_briefs = sorted(avail_tb, key=lambda b: b.id)
                    covered_topics = {t for tb in used_topic_briefs for t in tb.topics}
                    untopicked = [u for u in prioritized if not any(t in covered_topics for t in u.topics)]
                    entries = [_format_brief_entry(tb) for tb in used_topic_briefs]
                    entries.extend(_format_brief_entry(u) for u in untopicked[:40])
                else:
                    entries = raw_entries
            else:
                entries = raw_entries

            # Build bounded, deterministic source refs (topic briefs + top prioritized units).
            source_units: list[KnowledgeUnit] = list(used_topic_briefs)
            seen_src_ids = {u.id for u in source_units}
            for u in prioritized:
                if len(source_units) >= _BRIEF_MAX_SOURCES:
                    break
                if u.id not in seen_src_ids:
                    source_units.append(u)
                    seen_src_ids.add(u.id)
            source_refs = [
                SourceRef(
                    doc_id=f"unit:{u.id}",
                    doc_hash=f"v{u.version}",
                    uri=f"unit:{u.id}",
                    title=u.title,
                )
                for u in sorted(source_units, key=lambda u: u.id)
            ]

            # Skip unchanged clean briefs to avoid redundant LLM calls.
            if (
                existing is not None
                and existing.status == UnitStatus.ACTIVE
                and not existing.dirty
                and _source_signature(existing.sources) == _source_signature(source_refs)
            ):
                if topic:
                    topic_briefs_by_acl[acl_key].append(existing)
                buckets_done += 1
                if control is not None:
                    control.report(
                        stage="briefs",
                        stage_done=buckets_done,
                        stage_total=planned_total,
                        stage_unit="briefs",
                        message=f"Briefs: {buckets_done}/{planned_total} ({len(written)} refreshed, {label} unchanged)",
                    )
                continue

            prefix = f"Brief {buckets_done + 1}/{planned_total}: {label}"
            if control is not None:
                control.report(stage="briefs", message=f"{prefix}…")
            try:
                out = _synthesize_brief(
                    app,
                    label,
                    entries,
                    total_units=len(units),
                    control=control,
                    progress_prefix=prefix,
                )
            except LLMCancelled:
                raise
            except LLMError as e:
                if is_outage(e):
                    raise
                buckets_done += 1
                if control is not None:
                    control.report(
                        stage="briefs",
                        stage_done=buckets_done,
                        stage_total=planned_total,
                        stage_unit="briefs",
                        message=f"Briefs: {buckets_done}/{planned_total} ({len(written)} refreshed, skipped {label})",
                    )
                continue

            now = utcnow()
            unit = KnowledgeUnit(
                id=bid,
                kind=UnitKind.BRIEF,
                title=out.title.strip() or f"{label} brief",
                body=_render_brief_body(out),
                subject=subject,
                topics=[topic] if topic else [],
                sources=source_refs,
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
            existing_briefs[bid] = unit
            if topic:
                topic_briefs_by_acl[acl_key].append(unit)
            written.append(unit)
            buckets_done += 1
            if control is not None:
                control.report(
                    stage="briefs",
                    stage_done=buckets_done,
                    stage_total=planned_total,
                    stage_unit="briefs",
                    message=f"Briefs: {buckets_done}/{planned_total} ({len(written)} refreshed) — {label}",
                )
    if control is not None and planned_total > 0 and buckets_done < planned_total and len(written) >= brief_cap:
        control.report(
            stage="briefs",
            stage_done=buckets_done,
            stage_total=buckets_done,
            stage_unit="briefs",
            message=f"Briefs: reached cap ({len(written)} refreshed)",
        )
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
