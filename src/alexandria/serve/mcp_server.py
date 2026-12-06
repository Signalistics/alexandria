"""MCP server for Alexandria: Streamable HTTP (`/mcp`) and stdio (`alexandria mcp`)."""

from __future__ import annotations

import collections
from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal

try:
    from mcp.server.mcpserver import Context
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover -- MCP SDK 1.x fallback
    from mcp.server.fastmcp import Context, FastMCP  # type: ignore[no-redef,attr-defined]
    from mcp.server.fastmcp.exceptions import ToolError  # type: ignore[no-redef,import-not-found]

from mcp.types import ToolAnnotations

from ..errors import AlexandriaError
from ..ingest.wake import run_wake
from ..model import (
    EVERYONE,
    Caller,
    Role,
    Signal,
    SignalKind,
    SignalStatus,
    UnitKind,
    UnitStatus,
)
from ..security.acl import visible
from ..security.auth import normalize_caller_groups
from ..store.search import SearchFilters, hybrid_search
from .answer import ask

if TYPE_CHECKING:
    from ..app import App

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
REPORTS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
CHANGES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

REQUEST_CALLER: ContextVar[Caller | None] = ContextVar("alexandria_mcp_caller", default=None)

USAGE = (
    "This is {name}'s knowledge & document store. Vault and library documents remain canonical "
    "source-of-truth files, paired with a curated distilled knowledge layer. Before answering "
    "questions specific to {name}, use `search`, `ask`, `list_subjects`, `browse_subject`, or "
    "`get_document`. Never guess. If something is wrong, missing, or outdated, call "
    "`flag_knowledge` — agents read and flag; they do not directly edit canonical knowledge."
)


def build_context(app: App, caller: Caller, *, max_chars: int = 3500) -> str:
    """Render dynamic per-caller instructions for MCP session start (strictly ACL-filtered)."""
    lines = [f"# {app.cfg.name}", "", USAGE.format(name=app.cfg.name)]

    docs = [d for d in app.index.list_documents() if visible(d.acl, caller.groups)]
    units = [
        u
        for u in app.index.list_units(statuses=[UnitStatus.ACTIVE.value])
        if visible(u.acl, caller.groups)
    ]

    doc_counts = collections.Counter(d.subject for d in docs)
    unit_counts = collections.Counter(u.subject for u in units if u.kind != UnitKind.BRIEF)
    brief_subjects = {u.subject for u in units if u.kind == UnitKind.BRIEF}
    subjects = sorted(set(doc_counts) | set(unit_counts) | brief_subjects)

    if subjects:
        lines.extend(["", "## Subjects", ""])
        for subj in subjects[:30]:
            parts = []
            if doc_counts[subj]:
                parts.append(f"{doc_counts[subj]} docs")
            if unit_counts[subj]:
                parts.append(f"{unit_counts[subj]} units")
            if subj in brief_subjects:
                parts.append("brief ready")
            lines.append(f"- `{subj}`: {', '.join(parts)}")

    gaps = [
        s
        for s in app.index.list_signals(kind=SignalKind.UNANSWERED, status=SignalStatus.OPEN)
        if visible(s.acl, caller.groups)
    ][:5]
    if gaps:
        lines.extend(["", "## Open knowledge gaps (do not guess)", ""])
        for g in gaps:
            lines.append(f"- {g.text[:160]}")

    lint_issues = app.visible_lint_issues(caller)
    if lint_issues:
        by_check = collections.Counter(i.check for i in lint_issues)
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(by_check.items()))
        lines.extend(["", f"## Vault health: {len(lint_issues)} upkeep items ({summary})"])

    out = "\n".join(lines)
    return out if len(out) <= max_chars else out[: max_chars - 1] + "…"


def _attach_dynamic_instructions(server: FastMCP, render: Callable[[], str]) -> None:
    low = getattr(server, "_lowlevel_server", None)
    if low is None:  # pragma: no cover
        return
    cls = type(low)
    dynamic = type(
        f"PerCaller{cls.__name__}",
        (cls,),
        {"instructions": property(lambda _self: render(), lambda _self, _v: None)},
    )
    low.__class__ = dynamic


def build_mcp_server(
    app: App,
    *,
    default_name: str = "local-agent",
    default_groups: list[str] | None = None,
    default_role: Role = Role.READER,
) -> FastMCP:
    """Build the Alexandria MCP server.

    Stdio mode uses `default_role=Role.READER` strictly so local coding agents never inherit
    reviewer/admin operator capabilities unless explicitly configured.
    """
    fixed = Caller(
        name=default_name,
        groups=normalize_caller_groups(list(default_groups or [EVERYONE]), default_role),
        role=default_role,
    )

    def current_caller(ctx: Context | None, action: str) -> Caller:
        caller = REQUEST_CALLER.get() or fixed
        app.index.log_call(caller.name, action)
        return caller

    def render_instructions() -> str:
        caller = REQUEST_CALLER.get() or fixed
        try:
            return build_context(app, caller)
        except Exception:
            return USAGE.format(name=app.cfg.name)

    mcp = FastMCP("alexandria", instructions=USAGE.format(name=app.cfg.name))
    _attach_dynamic_instructions(mcp, render_instructions)

    @mcp.tool(annotations=READ_ONLY)
    def list_subjects(ctx: Context | None = None) -> list[dict[str, Any]]:
        """List all visible subjects with canonical document counts, distilled unit counts, and briefs."""
        caller = current_caller(ctx, "mcp:list_subjects")
        docs = [d for d in app.index.list_documents() if visible(d.acl, caller.groups)]
        units = [
            u
            for u in app.index.list_units(statuses=[UnitStatus.ACTIVE.value])
            if visible(u.acl, caller.groups)
        ]
        doc_c = collections.Counter(d.subject for d in docs)
        unit_c = collections.Counter(u.subject for u in units if u.kind != UnitKind.BRIEF)
        briefs = {u.subject for u in units if u.kind == UnitKind.BRIEF}
        return [
            {
                "subject": subj,
                "documents": doc_c[subj],
                "units": unit_c[subj],
                "has_brief": subj in briefs,
            }
            for subj in sorted(set(doc_c) | set(unit_c) | briefs)
        ]

    @mcp.tool(annotations=READ_ONLY)
    def browse_subject(subject: str, ctx: Context | None = None) -> dict[str, Any]:
        """Browse one subject: its visible canonical documents, distilled units, and briefs."""
        caller = current_caller(ctx, "mcp:browse_subject")
        docs = [d for d in app.index.list_documents(subject=subject) if visible(d.acl, caller.groups)]
        units = [
            u
            for u in app.index.list_units(subject=subject, statuses=[UnitStatus.ACTIVE.value])
            if visible(u.acl, caller.groups)
        ]
        return {
            "subject": subject,
            "documents": [
                {
                    "id": d.id,
                    "uri": d.uri,
                    "title": d.title,
                    "bucket": d.bucket,
                    "status": d.doc_status,
                    "superseded_by": d.superseded_by,
                }
                for d in docs
            ],
            "units": [
                {
                    "id": u.id,
                    "kind": u.kind.value,
                    "title": u.title,
                    "dirty": u.dirty,
                }
                for u in units
            ],
        }

    @mcp.tool(annotations=READ_ONLY)
    def search(
        query: str,
        k: int = 8,
        layer: Literal["all", "docs", "units", "briefs"] = "all",
        subject: str | None = None,
        topic: str | None = None,
        bucket: str | None = None,
        kind: str | None = None,
        include_history: bool = False,
        ctx: Context | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid BM25 + vector search across canonical documents and parallel distilled units."""
        caller = current_caller(ctx, "mcp:search")
        hits = hybrid_search(
            app.index,
            app.vectors,
            app.embedder,
            query,
            caller.groups,
            k=max(1, min(k, 30)),
            filters=SearchFilters(
                layer=layer,
                subject=subject,
                topic=topic,
                bucket=bucket,
                kind=kind,
                include_history=include_history,
            ),
        )
        return [
            {
                "layer": h.layer,
                "id": h.id,
                "doc_id": h.doc_id,
                "title": h.title,
                "uri": h.uri,
                "section": h.section,
                "subject": h.subject,
                "bucket": h.bucket,
                "kind": h.kind,
                "status": h.status,
                "superseded_by": h.superseded_by,
                "stale": h.stale,
                "dirty": h.dirty,
                "trust": h.trust.value,
                "score": round(h.score, 4),
                "snippet": h.text[:600],
            }
            for h in hits
        ]

    @mcp.tool(annotations=READ_ONLY)
    def get_document(doc_id: str, ctx: Context | None = None) -> dict[str, Any]:
        """Fetch a canonical Layer 1 document with its front matter, wikilinks, and linked distilled units."""
        caller = current_caller(ctx, "mcp:get_document")
        doc = app.index.get_document(doc_id)
        if doc is None or not visible(doc.acl, caller.groups):
            raise ToolError(f"document not found or not accessible: {doc_id}")
        links = app.index.links_for_document(doc.id)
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
                "outbound": [lk.model_dump() for lk in links["outbound"]],
                "inbound": [lk.model_dump() for lk in links["inbound"]],
            },
            "distilled_units": [
                {"id": u.id, "kind": u.kind.value, "title": u.title, "dirty": u.dirty}
                for u in linked_units
            ],
        }

    @mcp.tool(annotations=READ_ONLY)
    def get_unit(unit_id: str, ctx: Context | None = None) -> dict[str, Any]:
        """Fetch a Layer 2 distilled unit in full with verified citations and staleness/dirty status."""
        caller = current_caller(ctx, "mcp:get_unit")
        u = app.index.get_unit(unit_id)
        if u is None or not visible(u.acl, caller.groups) or (u.status == UnitStatus.DRAFT and not caller.is_reviewer):
            raise ToolError(f"unit not found or not accessible: {unit_id}")
        return u.model_dump(mode="json")

    @mcp.tool(annotations=READ_ONLY)
    def get_brief(subject: str, topic: str | None = None, ctx: Context | None = None) -> list[dict[str, Any]]:
        """Fetch all visible precomputed briefs for a subject (and optional topic)."""
        caller = current_caller(ctx, "mcp:get_brief")
        units = app.index.list_units(
            subject=subject,
            kinds=[UnitKind.BRIEF.value],
            statuses=[UnitStatus.ACTIVE.value],
        )
        out = []
        for u in units:
            if not visible(u.acl, caller.groups):
                continue
            if topic and topic not in u.topics:
                continue
            out.append(u.model_dump(mode="json"))
        return out

    @mcp.tool(annotations=READ_ONLY)
    def ask_knowledge(
        question: str,
        subject: str | None = None,
        include_history: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Answer a question with verified citations from briefs, distilled units, and canonical docs."""
        caller = current_caller(ctx, "mcp:ask")
        try:
            ans = ask(
                app,
                question,
                caller.groups,
                caller=caller.name,
                subject=subject,
                include_history=include_history,
            )
        except AlexandriaError as e:
            raise ToolError(str(e)) from e
        return {
            "question": ans.question,
            "answered": ans.answered,
            "answer": ans.text,
            "citations": [
                {
                    "n": c.n,
                    "kind": c.kind,
                    "id": c.id,
                    "title": c.title,
                    "uri": c.uri,
                    "doc_id": c.doc_id,
                    "stale": c.stale,
                    "dirty": c.dirty,
                }
                for c in ans.citations
            ],
        }

    @mcp.tool(annotations=READ_ONLY)
    def vault_health(subject: str | None = None, ctx: Context | None = None) -> dict[str, Any]:
        """Report read-only vault-lint upkeep issues visible to this caller."""
        caller = current_caller(ctx, "mcp:vault_health")
        issues = app.visible_lint_issues(caller, subject=subject)
        by_check = collections.Counter(i.check for i in issues)
        return {
            "total": len(issues),
            "by_check": dict(by_check),
            "issues": [i.model_dump() for i in issues[:50]],
        }

    @mcp.tool(annotations=READ_ONLY)
    def get_context(ctx: Context | None = None) -> str:
        """Return the session-start knowledge summary for clients that do not load MCP instructions."""
        caller = current_caller(ctx, "mcp:get_context")
        return build_context(app, caller)

    @mcp.tool(annotations=REPORTS)
    def flag_knowledge(
        description: str,
        suggested_update: str | None = None,
        unit_id: str | None = None,
        doc_id: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Report missing, outdated, or wrong knowledge for human review (agents never edit directly)."""
        caller = current_caller(ctx, "mcp:flag_knowledge")
        sig = Signal(
            kind=SignalKind.FLAG,
            text=description.strip(),
            suggested_update=suggested_update.strip() if suggested_update else None,
            unit_id=unit_id,
            doc_id=doc_id,
            reporter=caller.name,
            acl=list(caller.groups),
        )
        app.index.add_signal(sig)
        return {"id": sig.id, "status": sig.status.value}

    @mcp.tool(annotations=CHANGES)
    def run_ingest(ctx: Context | None = None) -> dict[str, Any]:
        """Trigger an incremental wake sync (reviewer/admin only)."""
        caller = current_caller(ctx, "mcp:run_ingest")
        if not caller.is_reviewer:
            raise ToolError("run_ingest requires reviewer or admin role; this caller is read-only")
        rep = run_wake(app)
        return rep.__dict__

    return mcp
