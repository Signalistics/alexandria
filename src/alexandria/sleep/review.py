"""Sleep stage 4 — version-pinned human review gate, approvals, rejections, verify & retire.

Adapted from Santhosraj/distill (MIT). Every mutation acquires `app.lock()` to prevent races
between concurrent HTTP/CLI reviews and background wake/sleep cycles.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import ReviewError, StaleChange
from ..model import (
    Change,
    ChangeStatus,
    DistillMode,
    KnowledgeUnit,
    Op,
    SignalStatus,
    TrustLevel,
    UnitStatus,
    utcnow,
)
from ..security import acl as acl_mod

if TYPE_CHECKING:
    from ..app import App

ALWAYS_REVIEW = {Op.SUPERSEDE, Op.CONTRADICT, Op.ARCHIVE}
REGRESSION_KEY = "regression_open"


def needs_review(app: App, change: Change, regression_open: bool) -> bool:
    """Decide whether a proposed change waits in the Review Inbox or auto-applies."""
    if change.op == Op.NOOP:
        return False
    cfg = app.cfg.review
    unit = change.unit
    has_trace = unit is not None and any(s.connector == "traces" or s.trust == TrustLevel.TRACE for s in unit.sources)
    has_external = unit is not None and any(s.trust == TrustLevel.EXTERNAL for s in unit.sources)
    op_auto_allowed = change.op in cfg.auto_apply_ops or (
        change.op == Op.UPDATE and cfg.auto_apply_same_doc_updates and change.same_doc_refinement
    )
    return (
        change.op in ALWAYS_REVIEW
        or not op_auto_allowed
        or change.distill_mode != DistillMode.AUTO
        or change.signal_id is not None
        or change.quarantine
        or change.shared_ancestry
        or change.depends_on is not None
        or regression_open
        or change.confidence < cfg.min_confidence
        or has_external
        or (cfg.traces_need_review and has_trace)
        or (unit is not None and unit.kind in cfg.review_kinds)
    )


def _check_versions(app: App, change: Change) -> None:
    for uid, version in change.target_versions.items():
        cur = app.index.get_unit(uid)
        if cur is None:
            raise StaleChange(f"{change.id}: target {uid} no longer exists")
        if cur.version != version:
            raise StaleChange(f"{change.id}: target {uid} is at version {cur.version}, change pinned version {version}")
        if change.op != Op.ARCHIVE and cur.status != UnitStatus.ACTIVE:
            raise StaleChange(f"{change.id}: target {uid} is {cur.status.value}")


def _cascade_dirty_dependents(app: App, unit_ids: list[str], *, reason: str | None = None) -> None:
    """Transitively mark dependent Layer 2 units and citing briefs dirty and sync VectorStore."""
    dirty = app.index.mark_units_dirty_cascade(unit_ids, reason=reason, include_seeds=False)
    if dirty:
        app.vectors.set_units_dirty(dirty, dirty=True)


def _mark_descendants_stale(app: App, root_change_id: str, reason: str) -> None:
    """Transitively mark all pending changes depending on `root_change_id` as STALE."""
    queue: collections.deque[str] = collections.deque([root_change_id])
    seen: set[str] = set()
    now = utcnow()
    while queue:
        parent_id = queue.popleft()
        for child in app.index.dependent_changes(parent_id):
            if child.id in seen:
                continue
            seen.add(child.id)
            child.status = ChangeStatus.STALE
            child.note = reason
            child.decided_at = now
            app.index.save_change(child)
            queue.append(child.id)


def apply_change(app: App, change: Change) -> list[Path]:
    """Apply a pending change to the git store, SQLite index, and VectorStore (caller holds app.lock)."""
    if change.status != ChangeStatus.PENDING:
        raise ReviewError(f"{change.id} is {change.status.value}, not pending")
    paths: list[Path] = []
    affected_units: list[str] = []
    now = utcnow()
    u = change.unit
    if change.op != Op.NOOP:
        _check_versions(app, change)
    if u is None:
        if change.op != Op.NOOP:
            raise ReviewError(f"{change.id}: {change.op.value} carries no unit")
    elif change.op in (Op.ADD, Op.MERGE, Op.UPDATE, Op.ARCHIVE):
        paths.append(app.save_unit(u))
        affected_units.append(u.id)
        if change.op in (Op.MERGE, Op.UPDATE, Op.ARCHIVE):
            app.index.deactivate_probes(u.id)
    elif change.op in (Op.SUPERSEDE, Op.CONTRADICT):
        new_u = u.model_copy(
            update={"status": UnitStatus.ACTIVE, "supersedes": list(change.target_ids), "updated_at": now}
        )
        change.unit = new_u
        paths.append(app.save_unit(new_u))
        affected_units.append(new_u.id)
        for tid in change.target_ids:
            old = app.index.get_unit(tid)
            if old is None:
                continue
            retired = old.model_copy(
                update={
                    "status": UnitStatus.SUPERSEDED,
                    "superseded_by": new_u.id,
                    "dirty": False,
                    "dirty_reason": None,
                    "version": old.version + 1,
                    "updated_at": now,
                }
            )
            paths.append(app.save_unit(retired))
            affected_units.append(tid)
            app.index.deactivate_probes(tid)
    if affected_units:
        _cascade_dirty_dependents(app, affected_units)
    change.status = ChangeStatus.APPLIED
    change.decided_at = now
    app.index.save_change(change)
    if change.signal_id:
        app.index.set_signal_status(change.signal_id, SignalStatus.CONSUMED)
    return paths


def approve(
    app: App,
    change_id: str,
    by: str,
    *,
    title: str | None = None,
    body: str | None = None,
    note: str | None = None,
    redact_trace_quotes: bool = False,
) -> Change:
    """Approve a pending change with optional human edits under the App OS file lock."""
    with app.lock():
        change = app.index.get_change(change_id)
        if change is None:
            raise ReviewError(f"no change {change_id}")
        if change.status != ChangeStatus.PENDING:
            raise ReviewError(f"{change_id} is already {change.status.value}")
        if change.depends_on:
            parent = app.index.get_change(change.depends_on)
            if parent is None or parent.status != ChangeStatus.APPLIED:
                raise ReviewError(f"{change_id} depends on {change.depends_on}, which is not applied yet")

        if change.unit is not None:
            updates: dict[str, object] = {}
            if body is not None:
                stripped_body = body.strip()
                if stripped_body and stripped_body != change.unit.body:
                    updates["body"] = stripped_body
            if title is not None:
                stripped_title = title.strip()
                if stripped_title and stripped_title != change.unit.title:
                    updates["title"] = stripped_title
            if redact_trace_quotes:
                new_sources = [
                    s.model_copy(update={"quote": ""}) if s.trust == TrustLevel.TRACE else s
                    for s in change.unit.sources
                ]
                if new_sources != change.unit.sources:
                    updates["sources"] = new_sources
            if updates:
                updates["generated_by"] = f"human:{by}"
                change.unit = change.unit.model_copy(update=updates)

        change.decided_by = by
        change.note = note
        try:
            paths = apply_change(app, change)
        except StaleChange as e:
            change.status = ChangeStatus.STALE
            change.note = str(e)
            change.decided_at = utcnow()
            app.index.save_change(change)
            _mark_descendants_stale(app, change_id, f"depends on stale change {change_id}")
            raise

        app.git_store.commit(
            f"Approve {change.op.value}: {change.title} ({change.id})\n\nApproved by {by}."
            + (f"\n\n{note}" if note else ""),
            paths,
        )
        if change.unit is not None:
            app.webhooks.enqueue(
                "unit.approved",
                {
                    "change_id": change.id,
                    "unit_id": change.unit.id,
                    "kind": change.unit.kind.value,
                    "subject": change.unit.subject,
                    "title": change.unit.title,
                    "version": change.unit.version,
                    "approved_by": by,
                },
            )
        return change


def reject(app: App, change_id: str, by: str, *, note: str | None = None) -> Change:
    with app.lock():
        change = app.index.get_change(change_id)
        if change is None:
            raise ReviewError(f"no change {change_id}")
        if change.status != ChangeStatus.PENDING:
            raise ReviewError(f"{change_id} is already {change.status.value}")
        change.status = ChangeStatus.REJECTED
        change.decided_by = by
        change.decided_at = utcnow()
        change.note = note
        app.index.save_change(change)
        if change.signal_id:
            app.index.set_signal_status(change.signal_id, SignalStatus.DISMISSED)
        _mark_descendants_stale(app, change_id, f"depends on rejected change {change_id}")
        return change


def verify_unit(app: App, unit_id: str, by: str) -> KnowledgeUnit:
    with app.lock():
        u = app.index.get_unit(unit_id)
        if u is None:
            raise ReviewError(f"no unit {unit_id}")
        now = utcnow()
        updated = u.model_copy(
            update={
                "last_verified": now,
                "verified_by": by,
                "dirty": False,
                "dirty_reason": None,
                "version": u.version + 1,
                "updated_at": now,
            }
        )
        path = app.save_unit(updated)
        app.git_store.commit(f"Verify {u.id}: {u.title}\n\nVerified by {by}.", [path])
        return updated


def edit_unit(
    app: App,
    unit_id: str,
    by: str,
    *,
    title: str | None = None,
    body: str | None = None,
    note: str | None = None,
) -> KnowledgeUnit:
    """Human edit of an active Layer 2 unit: commits to git, bumps version, refreshes doc_hash, cascades."""
    with app.lock():
        u = app.index.get_unit(unit_id)
        if u is None:
            raise ReviewError(f"no unit {unit_id}")
        if u.status != UnitStatus.ACTIVE:
            raise ReviewError(f"{unit_id} is {u.status.value}, not active")
        if title is not None and not title.strip():
            raise ReviewError("title cannot be empty")
        if body is not None and not body.strip():
            raise ReviewError("body cannot be empty")
        new_title = title.strip() if title is not None else u.title
        new_body = body.strip() if body is not None else u.body
        content_changed = new_title != u.title or new_body != u.body
        if not content_changed and not u.dirty:
            return u

        # Refresh doc_hash on live cited Layer 1 docs so a future reindex won't re-dirty the unit.
        refreshed_sources = []
        for s in u.sources:
            if s.doc_id and not s.doc_id.startswith(("signal:", "unit:")):
                live_doc = app.index.get_document(s.doc_id, include_traces=True)
                if live_doc is not None and live_doc.content_hash != s.doc_hash:
                    refreshed_sources.append(s.model_copy(update={"doc_hash": live_doc.content_hash}))
                    continue
            refreshed_sources.append(s)

        now = utcnow()
        updated = u.model_copy(
            update={
                "title": new_title,
                "body": new_body,
                "sources": refreshed_sources,
                "dirty": False,
                "dirty_reason": None,
                "last_verified": now,
                "verified_by": by,
                "generated_by": f"human:{by}" if content_changed else u.generated_by,
                "version": u.version + 1,
                "updated_at": now,
            }
        )
        path = app.save_unit(updated)
        if content_changed:
            app.index.deactivate_probes(u.id)
            _cascade_dirty_dependents(app, [u.id], reason=f"premise {u.id} edited by {by}")
        app.git_store.commit(
            f"Edit {u.id}: {new_title}\n\nEdited by {by}." + (f"\n\n{note}" if note else ""),
            [path],
        )
        return updated


def retire_unit(app: App, unit_id: str, by: str, *, note: str | None = None) -> KnowledgeUnit:
    with app.lock():
        u = app.index.get_unit(unit_id)
        if u is None:
            raise ReviewError(f"no unit {unit_id}")
        now = utcnow()
        retired = u.model_copy(
            update={
                "status": UnitStatus.ARCHIVED,
                "dirty": False,
                "dirty_reason": None,
                "version": u.version + 1,
                "updated_at": now,
            }
        )
        path = app.save_unit(retired)
        app.index.deactivate_probes(u.id)
        _cascade_dirty_dependents(app, [u.id], reason=f"premise {u.id} archived")
        app.git_store.commit(
            f"Retire {u.id}: {u.title}\n\nRetired by {by}." + (f"\n\n{note}" if note else ""),
            [path],
        )
        app.webhooks.enqueue(
            "unit.retired",
            {
                "unit_id": retired.id,
                "kind": retired.kind.value,
                "subject": retired.subject,
                "title": retired.title,
                "version": retired.version,
                "retired_by": by,
            },
        )
        return retired


def clear_regression(app: App) -> None:
    with app.lock(), app.index.tx() as conn:
        conn.execute("DELETE FROM meta WHERE key=?", (REGRESSION_KEY,))


def change_visible_to(
    app: App,
    change: Change,
    groups: Sequence[str],
    *,
    units_cache: Mapping[str, KnowledgeUnit] | None = None,
) -> bool:
    """Return True iff `groups` may see the change's unit AND every targeted existing unit."""
    if change.unit is not None and not acl_mod.visible(change.unit.acl, groups):
        return False
    if change.target_ids:
        if units_cache is not None:
            targets = {tid: units_cache[tid] for tid in change.target_ids if tid in units_cache}
        else:
            targets = app.index.units_by_id(change.target_ids)
        for tid in change.target_ids:
            t = targets.get(tid)
            if t is not None and not acl_mod.visible(t.acl, groups):
                return False
    return True


def approve_ready_changes(
    app: App,
    by: str,
    *,
    caller_groups: Sequence[str],
    change_ids: Sequence[str] | None = None,
    subject: str | None = None,
    op: Op | None = None,
    min_confidence: float | None = None,
    max_count: int = 100,
    skip_quarantined: bool = True,
    skip_contradict: bool = True,
    note: str | None = None,
) -> dict[str, Any]:
    """Bulk-approve ready pending changes in oldest-first dependency order under a single lock & git commit."""
    with app.lock():
        if change_ids is not None:
            requested = [cid for cid in dict.fromkeys(change_ids) if cid]
            fetched = app.index.changes_by_id(requested)
            candidates = [fetched[cid] for cid in requested if cid in fetched]
        else:
            scan_limit = (
                10_000 if (subject or op is not None or min_confidence is not None) else max(max_count * 10, 2000)
            )
            candidates = app.index.list_changes(status=ChangeStatus.PENDING, limit=scan_limit, order="asc")

        all_target_ids = {tid for c in candidates for tid in c.target_ids}
        units_cache = app.index.units_by_id(all_target_ids) if all_target_ids else {}

        approved_ids: list[str] = []
        stale_ids: list[str] = []
        skipped_ids: list[str] = []
        all_paths: list[Path] = []
        applied_this_pass: set[str] = set()

        for change in candidates:
            if len(approved_ids) >= max_count:
                break
            if change.status != ChangeStatus.PENDING:
                skipped_ids.append(change.id)
                continue
            if not change_visible_to(app, change, caller_groups, units_cache=units_cache):
                skipped_ids.append(change.id)
                continue
            if subject and (change.unit is None or change.unit.subject != subject):
                continue
            if op is not None and change.op != op:
                continue
            if min_confidence is not None and change.confidence < min_confidence:
                continue
            if skip_quarantined and change.quarantine:
                skipped_ids.append(change.id)
                continue
            if skip_contradict and change.op == Op.CONTRADICT and change_ids is None and op != Op.CONTRADICT:
                skipped_ids.append(change.id)
                continue
            if change.depends_on and change.depends_on not in applied_this_pass:
                parent = app.index.get_change(change.depends_on)
                if parent is None or parent.status != ChangeStatus.APPLIED:
                    skipped_ids.append(change.id)
                    continue

            change.decided_by = by
            change.note = note or "Bulk-approved"
            try:
                paths = apply_change(app, change)
            except StaleChange as e:
                change.status = ChangeStatus.STALE
                change.note = str(e)
                change.decided_at = utcnow()
                app.index.save_change(change)
                _mark_descendants_stale(app, change.id, f"depends on stale change {change.id}")
                stale_ids.append(change.id)
                continue

            all_paths.extend(paths)
            approved_ids.append(change.id)
            applied_this_pass.add(change.id)

        commit_sha: str | None = None
        if all_paths:
            unique_paths = list(dict.fromkeys(all_paths))
            commit_sha = app.git_store.commit(
                f"Bulk-approve {len(approved_ids)} change(s)\n\nApproved by {by}." + (f"\n\n{note}" if note else ""),
                unique_paths,
            )
        return {
            "approved": approved_ids,
            "approved_count": len(approved_ids),
            "stale": stale_ids,
            "skipped": skipped_ids,
            "commit": commit_sha,
        }


def reject_pending_changes(
    app: App,
    by: str,
    *,
    caller_groups: Sequence[str],
    change_ids: Sequence[str] | None = None,
    subject: str | None = None,
    op: Op | None = None,
    max_confidence: float | None = None,
    max_count: int = 100,
    note: str | None = None,
) -> dict[str, Any]:
    """Bulk-reject matching pending changes visible to the reviewer, cascading STALE to dependents."""
    with app.lock():
        if change_ids is not None:
            requested = [cid for cid in dict.fromkeys(change_ids) if cid]
            fetched = app.index.changes_by_id(requested)
            candidates = [fetched[cid] for cid in requested if cid in fetched]
        else:
            scan_limit = (
                10_000 if (subject or op is not None or max_confidence is not None) else max(max_count * 10, 2000)
            )
            candidates = app.index.list_changes(status=ChangeStatus.PENDING, limit=scan_limit, order="asc")

        all_target_ids = {tid for c in candidates for tid in c.target_ids}
        units_cache = app.index.units_by_id(all_target_ids) if all_target_ids else {}

        rejected_ids: list[str] = []
        skipped_ids: list[str] = []
        now = utcnow()

        for change in candidates:
            if len(rejected_ids) >= max_count:
                break
            # Re-fetch status in case a prior rejection in this pass marked this descendant STALE.
            live = app.index.get_change(change.id)
            if live is None or live.status != ChangeStatus.PENDING:
                skipped_ids.append(change.id)
                continue
            if not change_visible_to(app, live, caller_groups, units_cache=units_cache):
                skipped_ids.append(live.id)
                continue
            if subject and (live.unit is None or live.unit.subject != subject):
                continue
            if op is not None and live.op != op:
                continue
            if max_confidence is not None and live.confidence > max_confidence:
                continue

            live.status = ChangeStatus.REJECTED
            live.decided_by = by
            live.decided_at = now
            live.note = note or "Bulk-rejected"
            app.index.save_change(live)
            if live.signal_id:
                app.index.set_signal_status(live.signal_id, SignalStatus.DISMISSED)
            _mark_descendants_stale(app, live.id, f"depends on rejected change {live.id}")
            rejected_ids.append(live.id)

        return {
            "rejected": rejected_ids,
            "rejected_count": len(rejected_ids),
            "skipped": skipped_ids,
        }


def sweep_stale_changes(app: App, *, caller_groups: Sequence[str]) -> dict[str, Any]:
    """Mark pending changes whose pinned target moved on or whose parent was rejected/stale as STALE."""
    with app.lock():
        pending = app.index.list_changes(status=ChangeStatus.PENDING, limit=10_000, order="asc")
        all_target_ids = {tid for c in pending for tid in c.target_ids}
        units_cache = app.index.units_by_id(all_target_ids) if all_target_ids else {}
        stale_ids: list[str] = []
        now = utcnow()
        for chg in pending:
            live = app.index.get_change(chg.id)
            if live is None or live.status != ChangeStatus.PENDING:
                continue
            if not change_visible_to(app, live, caller_groups, units_cache=units_cache):
                continue
            reason: str | None = None
            if live.depends_on:
                parent = app.index.get_change(live.depends_on)
                if parent is None or parent.status in (ChangeStatus.REJECTED, ChangeStatus.STALE):
                    st_lbl = "missing" if parent is None else parent.status.value
                    reason = f"depends on {st_lbl} change {live.depends_on}"
            if reason is None and live.op != Op.NOOP:
                try:
                    _check_versions(app, live)
                except StaleChange as exc:
                    reason = str(exc)
            if reason is not None:
                live.status = ChangeStatus.STALE
                live.note = reason
                live.decided_at = now
                app.index.save_change(live)
                _mark_descendants_stale(app, live.id, f"depends on stale change {live.id}")
                stale_ids.append(live.id)
        return {"stale": stale_ids, "stale_count": len(stale_ids)}


def describe_change(
    app: App,
    change: Change,
    *,
    caller_groups: Sequence[str] | None = None,
    units_cache: Mapping[str, KnowledgeUnit] | None = None,
    changes_cache: Mapping[str, Change] | None = None,
) -> dict[str, object]:
    if change.target_ids:
        if units_cache is not None:
            targets_map: Mapping[str, KnowledgeUnit] = units_cache
        else:
            targets_map = app.index.units_by_id(change.target_ids)
    else:
        targets_map = {}
    targets = [
        u
        for tid in change.target_ids
        if (u := targets_map.get(tid)) is not None and (caller_groups is None or acl_mod.visible(u.acl, caller_groups))
    ]
    dep: Change | None = None
    if change.depends_on:
        if changes_cache is not None and change.depends_on in changes_cache:
            dep = changes_cache[change.depends_on]
        else:
            dep = app.index.get_change(change.depends_on)
    ready = (not change.depends_on) or (dep is not None and dep.status == ChangeStatus.APPLIED)
    if dep is not None and caller_groups is not None:
        if dep.unit is not None and not acl_mod.visible(dep.unit.acl, caller_groups):
            dep = None
        elif dep.target_ids:
            dep_targets = (
                {tid: units_cache[tid] for tid in dep.target_ids if tid in units_cache}
                if units_cache is not None
                else app.index.units_by_id(dep.target_ids)
            )
            if any(not acl_mod.visible(u.acl, caller_groups) for u in dep_targets.values()):
                dep = None
    return {
        "change": change.model_dump(mode="json"),
        "targets": [t.model_dump(mode="json") for t in targets],
        "depends_on": dep.model_dump(mode="json") if dep is not None else None,
        "ready": ready,
    }
