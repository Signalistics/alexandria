"""Shared application service helpers for REST, MCP, and digest views.

Single owning module for ACL-filtered subject summaries, document detail (with ACL-filtered links),
change visibility, flag creation, and inbox assembly so REST and MCP never drift.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..model import (
    Caller,
    Change,
    ChangeStatus,
    KnowledgeUnit,
    Signal,
    SignalKind,
    SignalStatus,
    UnitKind,
    UnitStatus,
)
from ..security.acl import combine, normalize, visible
from ..security.auth import personal_group
from ..sleep.review import change_visible_to, describe_change

if TYPE_CHECKING:
    from ..app import App


def caller_personal_group(caller: Caller) -> str | None:
    """Return the caller's personal ACL group (`user:...` or `key:...`) if present."""
    for g in caller.groups:
        if g.startswith(("user:", "key:")):
            return g
    return personal_group(caller.name)


def list_subject_summaries(app: App, groups: Sequence[str]) -> list[dict[str, Any]]:
    """Summarize visible canonical documents, active distilled units, and briefs per subject."""
    docs = [d for d in app.index.list_document_summaries() if visible(d["acl"], groups)]
    units = [u for u in app.index.list_unit_summaries(statuses=[UnitStatus.ACTIVE.value]) if visible(u["acl"], groups)]
    doc_c = collections.Counter(d["subject"] for d in docs)
    unit_c = collections.Counter(u["subject"] for u in units if u["kind"] != UnitKind.BRIEF.value)
    briefs = {u["subject"] for u in units if u["kind"] == UnitKind.BRIEF.value}
    return [
        {
            "subject": subj,
            "documents": doc_c[subj],
            "units": unit_c[subj],
            "has_brief": subj in briefs,
        }
        for subj in sorted(set(doc_c) | set(unit_c) | briefs)
    ]


def change_visible(
    app: App,
    change: Change,
    groups: Sequence[str],
    *,
    units_cache: Mapping[str, KnowledgeUnit] | None = None,
) -> bool:
    """Return True iff `groups` may see the change's unit AND every targeted existing unit."""
    return change_visible_to(app, change, groups, units_cache=units_cache)


def get_document_detail(app: App, doc_id: str, caller: Caller) -> dict[str, Any] | None:
    """Fetch a Layer 1 document with ACL-filtered inbound/outbound links and citing units."""
    doc = app.index.get_document(doc_id)
    if doc is None or not visible(doc.acl, caller.groups):
        return None
    links = app.index.links_for_document(doc.id)

    # ACL-filter both inbound and outbound links so restricted docs never leak URIs/IDs across ACLs.
    linked_doc_ids: set[str] = set()
    for lk in links["inbound"]:
        if lk.source_doc_id:
            linked_doc_ids.add(lk.source_doc_id)
    for lk in links["outbound"]:
        if lk.target_doc_id:
            linked_doc_ids.add(lk.target_doc_id)
    doc_acls = app.index.document_acls(linked_doc_ids) if linked_doc_ids else {}

    visible_inbound = [
        lk.model_dump()
        for lk in links["inbound"]
        if (acl := doc_acls.get(lk.source_doc_id)) is not None and visible(acl, caller.groups)
    ]
    visible_outbound = [
        lk.model_dump()
        for lk in links["outbound"]
        if lk.target_doc_id is None
        or ((acl := doc_acls.get(lk.target_doc_id)) is not None and visible(acl, caller.groups))
    ]

    linked_units = [
        u
        for u in app.index.units_citing_document(doc.id)
        if visible(u.acl, caller.groups) and (u.status != UnitStatus.DRAFT or caller.is_reviewer)
    ]
    return {
        "id": doc.id,
        "source": doc.source,
        "uri": doc.uri,
        "title": doc.title,
        "subject": doc.subject,
        "bucket": doc.bucket,
        "status": doc.doc_status,
        "superseded_by": doc.superseded_by,
        "front_matter": doc.front_matter,
        "text": doc.text,
        "links": {
            "outbound": visible_outbound,
            "inbound": visible_inbound,
        },
        "distilled_units": [
            {"id": u.id, "kind": u.kind.value, "title": u.title, "dirty": u.dirty} for u in linked_units
        ],
    }


def create_flag(
    app: App,
    caller: Caller,
    text: str,
    *,
    suggested_update: str | None = None,
    unit_id: str | None = None,
    doc_id: str | None = None,
) -> Signal:
    """Create an ACL-intersected FLAG signal; raises LookupError if a referenced unit/doc is missing or hidden."""
    sig_acl = normalize(caller.groups)
    if unit_id:
        target_u = app.index.get_unit(unit_id)
        if target_u is None or not visible(target_u.acl, caller.groups):
            raise LookupError(f"referenced unit not found: {unit_id}")
        sig_acl = combine([sig_acl, target_u.acl])
    if doc_id:
        target_d = app.index.get_document(doc_id)
        if target_d is None or not visible(target_d.acl, caller.groups):
            raise LookupError(f"referenced document not found: {doc_id}")
        sig_acl = combine([sig_acl, target_d.acl])
    sig = Signal(
        kind=SignalKind.FLAG,
        text=text.strip(),
        suggested_update=suggested_update.strip() if suggested_update else None,
        unit_id=unit_id,
        doc_id=doc_id,
        reporter=caller.name,
        acl=sig_acl,
    )
    app.index.add_signal(sig)
    app.webhooks.enqueue(
        "signal.created",
        {
            "signal_id": sig.id,
            "kind": sig.kind.value,
            "unit_id": sig.unit_id,
            "doc_id": sig.doc_id,
            "reporter": sig.reporter,
            "text": sig.text,
        },
    )
    return sig


def build_inbox_payload(
    app: App,
    caller: Caller,
    *,
    include_auto_applied: bool = True,
    include_lint: bool = True,
    lint_limit: int | None = None,
    pending_limit: int = 100,
    pending_offset: int = 0,
) -> dict[str, Any]:
    """Assemble an ACL-filtered reviewer inbox payload with batched unit/dependency lookups.

    Pending changes are ordered actionable-first (ready before blocked) and oldest-first within each
    group so parent changes always surface before their dependent children.
    """
    fetch_cap = max(pending_limit + pending_offset, 2000)
    pending_raw = app.index.list_changes(status=ChangeStatus.PENDING, limit=fetch_cap, order="asc")
    applied_raw = app.index.list_changes(status=ChangeStatus.APPLIED, limit=40) if include_auto_applied else []

    dep_ids = {c.depends_on for c in pending_raw if c.depends_on}
    changes_cache: dict[str, Change] = {c.id: c for c in pending_raw}
    missing_dep_ids = dep_ids - set(changes_cache)
    if missing_dep_ids:
        changes_cache.update(app.index.changes_by_id(missing_dep_ids))

    all_target_ids = {tid for c in (*pending_raw, *applied_raw, *changes_cache.values()) for tid in c.target_ids}
    units_cache = app.index.units_by_id(all_target_ids) if all_target_ids else {}

    visible_pending = [c for c in pending_raw if change_visible(app, c, caller.groups, units_cache=units_cache)]
    ready_pending: list[Change] = []
    blocked_pending: list[Change] = []
    for c in visible_pending:
        dep = changes_cache.get(c.depends_on) if c.depends_on else None
        if not c.depends_on or (dep is not None and dep.status == ChangeStatus.APPLIED):
            ready_pending.append(c)
        else:
            blocked_pending.append(c)

    ordered_pending = [*ready_pending, *blocked_pending]
    pending_total = len(ordered_pending)
    ready_count = len(ready_pending)
    page = ordered_pending[pending_offset : pending_offset + pending_limit]

    pending = [
        describe_change(
            app,
            c,
            caller_groups=caller.groups,
            units_cache=units_cache,
            changes_cache=changes_cache,
        )
        for c in page
    ]
    flags = [
        s.model_dump(mode="json")
        for s in app.index.list_signals(kind=SignalKind.FLAG, status=SignalStatus.OPEN)
        if visible(s.acl, caller.groups)
    ]
    gaps = [
        s.model_dump(mode="json")
        for s in app.index.list_signals(kind=SignalKind.UNANSWERED, status=SignalStatus.OPEN)
        if visible(s.acl, caller.groups)
    ]
    lint_all = app.visible_lint_issues(caller)
    lint_count = len(lint_all)
    if include_lint:
        lint_slice = lint_all[:lint_limit] if lint_limit is not None else lint_all
        lint_payload = [i.model_dump() for i in lint_slice]
    else:
        lint_payload = []

    payload: dict[str, Any] = {
        "pending_changes": pending,
        "pending_total": pending_total,
        "ready_count": ready_count,
        "flags": flags,
        "gaps": gaps,
        "lint_count": lint_count,
        "lint_issues": lint_payload,
    }
    if include_auto_applied:
        payload["auto_applied"] = [
            c.model_dump(mode="json")
            for c in applied_raw
            if not c.needs_review
            and c.op.value != "NOOP"
            and change_visible(app, c, caller.groups, units_cache=units_cache)
        ]
    return payload
