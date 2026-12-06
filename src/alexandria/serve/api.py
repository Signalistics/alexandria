"""FastAPI REST API + Streamable HTTP MCP gateway."""

from __future__ import annotations

import collections
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http.cookies import SimpleCookie
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..auto import Scheduler
from ..errors import AlexandriaError, AuthError, ForbiddenError
from ..ingest.drops import save_drop
from ..ingest.wake import run_wake
from ..model import (
    EVERYONE,
    Caller,
    Change,
    ChangeStatus,
    Signal,
    SignalKind,
    SignalStatus,
    UnitKind,
    UnitStatus,
)
from ..people import build_digest, find_experts
from ..security.acl import combine, normalize, visible
from ..security.auth import SESSION_COOKIE
from ..sleep.cycle import run_sleep
from ..sleep.review import approve, describe_change, reject, retire_unit, verify_unit
from ..store.bisect import bisect_retrieval
from ..store.search import SearchFilters, hybrid_search
from .answer import ask
from .context import build_query_context
from .mcp_server import REQUEST_CALLER, build_mcp_server

if TYPE_CHECKING:
    from ..app import App


class LoginBody(BaseModel):
    key: str


class AskBody(BaseModel):
    question: str
    subject: str | None = None
    include_history: bool = False


class FlagBody(BaseModel):
    text: str
    suggested_update: str | None = None
    unit_id: str | None = None
    doc_id: str | None = None


class DropBody(BaseModel):
    text: str = Field(min_length=1)
    title: str | None = None
    source_url: str | None = None
    subject: str = "general"
    acl: list[str] | None = None


class ApproveBody(BaseModel):
    title: str | None = None
    body: str | None = None
    note: str | None = None
    redact_trace_quotes: bool = False


class NoteBody(BaseModel):
    note: str | None = None


def _build_transport_security(app: App) -> Any | None:
    try:
        from mcp.server.transport_security import TransportSecuritySettings
    except ImportError:
        return None
    if app.cfg.auth.mode == "proxy":
        # Behind an authenticating reverse proxy (e.g. Caddy/Authelia), allow configured public host
        # or disable localhost-only Host restriction so proxied LAN/domain Hosts aren't rejected with 421.
        if app.cfg.serve.public_url:
            host = urlparse(app.cfg.serve.public_url).netloc
            if host:
                return TransportSecuritySettings(
                    enable_dns_rebinding_protection=True,
                    allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", "testserver", host],
                )
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    allowed = ["127.0.0.1:*", "localhost:*", "[::1]:*", "testserver"]
    if app.cfg.serve.public_url:
        host = urlparse(app.cfg.serve.public_url).netloc
        if host:
            allowed.append(host)
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=allowed)


def _wrap_mcp_asgi(app: App, inner: Any) -> Any:
    """Pure ASGI auth wrapper for Streamable HTTP MCP (safe for SSE, no BaseHTTPMiddleware buffering)."""

    async def asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await inner(scope, receive, send)
            return
        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        cookie_token: str | None = None
        if "cookie" in headers:
            jar = SimpleCookie()
            jar.load(headers["cookie"])
            if SESSION_COOKIE in jar:
                cookie_token = jar[SESSION_COOKIE].value
        client = scope.get("client")
        client_ip = client[0] if client else None
        try:
            caller = app.auth.resolve_headers(
                headers,
                client_ip=client_ip,
                cookie_token=cookie_token,
                key_lookup=app.index.lookup_api_key,
            )
        except AuthError as e:
            resp = JSONResponse(status_code=401, content={"detail": str(e)})
            await resp(scope, receive, send)
            return

        # Normalize empty mount subpath to "/" so `streamable_http_path="/"` matches both `/mcp` and `/mcp/`.
        patched_scope = dict(scope)
        if not patched_scope.get("path"):
            patched_scope["path"] = "/"

        tok = REQUEST_CALLER.set(caller)
        try:
            await inner(patched_scope, receive, send)
        finally:
            REQUEST_CALLER.reset(tok)

    return asgi


def create_app(app: App) -> FastAPI:
    """Create the FastAPI server mounting REST `/api/*` and stateless Streamable HTTP MCP `/mcp`."""
    mcp_server = build_mcp_server(app)
    mcp_http_app: Any | None = None
    if hasattr(mcp_server, "streamable_http_app"):
        mcp_http_app = mcp_server.streamable_http_app(
            streamable_http_path="/",
            stateless_http=True,
            json_response=True,
            transport_security=_build_transport_security(app),
        )

    scheduler = Scheduler(app)

    @asynccontextmanager
    async def lifespan(_api: FastAPI) -> AsyncIterator[None]:
        scheduler.start()
        try:
            if mcp_http_app is not None and hasattr(mcp_server, "session_manager"):
                async with mcp_server.session_manager.run():
                    yield
            else:
                yield
        finally:
            scheduler.stop()

    api = FastAPI(title=f"{app.cfg.name} — Alexandria Engine", version="0.1.0", lifespan=lifespan)

    def resolve_request_caller(request: Request) -> Caller:
        client_ip = request.client.host if request.client else None
        cookie_token = request.cookies.get(SESSION_COOKIE)
        try:
            return app.auth.resolve_headers(
                request.headers,
                client_ip=client_ip,
                cookie_token=cookie_token,
                key_lookup=app.index.lookup_api_key,
            )
        except AuthError as e:
            raise HTTPException(status_code=401, detail=str(e)) from e

    def require_reviewer(caller: Caller = Depends(resolve_request_caller)) -> Caller:
        if not caller.is_reviewer:
            raise HTTPException(status_code=403, detail="reviewer or admin role required")
        return caller

    @api.exception_handler(ForbiddenError)
    async def _forbidden(_req: Request, exc: ForbiddenError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @api.exception_handler(AlexandriaError)
    async def _domain_error(_req: Request, exc: AlexandriaError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # -- public liveness & auth ---------------------------------------------------------------

    @api.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "name": app.cfg.name}

    @api.post("/api/auth/login")
    def login(body: LoginBody, response: Response) -> dict[str, Any]:
        caller = app.auth.resolve_token(body.key.strip(), key_lookup=app.index.lookup_api_key)
        if caller is None:
            raise HTTPException(status_code=401, detail="invalid API key")
        response.set_cookie(
            key=SESSION_COOKIE,
            value=body.key.strip(),
            httponly=True,
            samesite="lax",
            secure=bool(app.cfg.serve.public_url and app.cfg.serve.public_url.startswith("https://")),
        )
        return {"name": caller.name, "groups": caller.groups, "role": caller.role.value}

    @api.post("/api/auth/logout")
    def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(SESSION_COOKIE)
        return {"ok": True}

    @api.get("/api/auth/me")
    def me(caller: Caller = Depends(resolve_request_caller)) -> dict[str, Any]:
        return {"name": caller.name, "groups": caller.groups, "role": caller.role.value}

    # -- status, subjects, search, ask --------------------------------------------------------

    @api.get("/api/status")
    def status(caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:status")
        return app.doctor()

    @api.get("/api/subjects")
    def subjects(caller: Caller = Depends(resolve_request_caller)) -> list[dict[str, Any]]:
        app.index.log_call(caller.name, "api:subjects")
        docs = [d for d in app.index.list_documents() if visible(d.acl, caller.groups)]
        units = [u for u in app.index.list_units(statuses=[UnitStatus.ACTIVE.value]) if visible(u.acl, caller.groups)]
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

    @api.get("/api/search")
    def search_endpoint(
        q: str = Query(..., min_length=1),
        k: int = Query(8, ge=1, le=50),
        layer: Literal["all", "docs", "units", "briefs"] = "all",
        subject: str | None = None,
        topic: str | None = None,
        bucket: str | None = None,
        kind: str | None = None,
        include_history: bool = False,
        caller: Caller = Depends(resolve_request_caller),
    ) -> list[dict[str, Any]]:
        app.index.log_call(caller.name, "api:search")
        hits = hybrid_search(
            app.index,
            app.vectors,
            app.embedder,
            q,
            caller.groups,
            k=k,
            filters=SearchFilters(
                layer=layer,
                subject=subject,
                topic=topic,
                bucket=bucket,
                kind=kind,
                include_history=include_history,
            ),
            reranker=app.reranker,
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
                "dirty_reason": h.dirty_reason,
                "trust": h.trust.value,
                "score": round(h.score, 4),
                "similarity": round(h.similarity, 4),
                "text": h.text,
            }
            for h in hits
        ]

    @api.post("/api/ask")
    def ask_endpoint(body: AskBody, caller: Caller = Depends(resolve_request_caller)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:ask")
        ans = ask(
            app,
            body.question,
            caller.groups,
            caller=caller.name,
            subject=body.subject,
            include_history=body.include_history,
        )
        return {
            "question": ans.question,
            "answered": ans.answered,
            "abstention_reason": ans.abstention_reason,
            "answer": ans.text,
            "latency_ms": ans.latency_ms,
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

    @api.get("/api/context")
    def context_endpoint(
        q: str = Query(..., min_length=1),
        max_tokens: int = Query(2000, ge=64, le=32000),
        k: int = Query(12, ge=1, le=30),
        subject: str | None = None,
        include_history: bool = False,
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:context")
        return build_query_context(
            app,
            q,
            caller.groups,
            max_tokens=max_tokens,
            k=k,
            filters=SearchFilters(subject=subject, include_history=include_history),
        ).to_dict()

    @api.get("/api/bisect")
    def bisect_endpoint(
        q: str = Query(..., min_length=1),
        target: str = Query(..., min_length=1),
        k: int = Query(8, ge=1, le=50),
        subject: str | None = None,
        include_history: bool = False,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:bisect")
        return bisect_retrieval(
            app,
            q,
            target,
            caller.groups,
            k=k,
            filters=SearchFilters(subject=subject, include_history=include_history),
            allow_acl_diagnostics=caller.is_admin,
        ).to_dict()

    # -- documents & units --------------------------------------------------------------------

    @api.get("/api/documents")
    def list_documents_endpoint(
        subject: str | None = None,
        bucket: str | None = None,
        caller: Caller = Depends(resolve_request_caller),
    ) -> list[dict[str, Any]]:
        app.index.log_call(caller.name, "api:documents")
        docs = [d for d in app.index.list_documents(subject=subject, bucket=bucket) if visible(d.acl, caller.groups)]
        return [
            {
                "id": d.id,
                "source": d.source,
                "uri": d.uri,
                "title": d.title,
                "subject": d.subject,
                "bucket": d.bucket,
                "status": d.doc_status,
                "superseded_by": d.superseded_by,
                "effective_date": d.effective_date.isoformat() if d.effective_date else None,
            }
            for d in docs
        ]

    @api.get("/api/documents/{doc_id}")
    def get_document_endpoint(
        doc_id: str,
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:get_document")
        doc = app.index.get_document(doc_id)
        if doc is None or not visible(doc.acl, caller.groups):
            raise HTTPException(status_code=404, detail="document not found")
        links = app.index.links_for_document(doc.id)
        units = [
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
            "distilled_units": [{"id": u.id, "kind": u.kind.value, "title": u.title, "dirty": u.dirty} for u in units],
        }

    @api.get("/api/units")
    def list_units_endpoint(
        subject: str | None = None,
        kind: str | None = None,
        caller: Caller = Depends(resolve_request_caller),
    ) -> list[dict[str, Any]]:
        app.index.log_call(caller.name, "api:units")
        units = app.index.list_units(
            subject=subject,
            kinds=[kind] if kind else None,
            statuses=[UnitStatus.ACTIVE.value],
        )
        return [u.model_dump(mode="json") for u in units if visible(u.acl, caller.groups)]

    @api.get("/api/units/{unit_id}")
    def get_unit_endpoint(
        unit_id: str,
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:get_unit")
        u = app.index.get_unit(unit_id)
        if u is None or not visible(u.acl, caller.groups) or (u.status == UnitStatus.DRAFT and not caller.is_reviewer):
            raise HTTPException(status_code=404, detail="unit not found")
        return u.model_dump(mode="json")

    # -- lint, flags, ingest ------------------------------------------------------------------

    @api.get("/api/lint")
    def lint_endpoint(
        source: str | None = None,
        subject: str | None = None,
        check: str | None = None,
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:lint")
        issues = app.visible_lint_issues(caller, source=source, subject=subject, check=check)
        by_check = collections.Counter(i.check for i in issues)
        return {
            "total": len(issues),
            "by_check": dict(by_check),
            "issues": [i.model_dump() for i in issues],
        }

    @api.post("/api/flags")
    def flag_endpoint(body: FlagBody, caller: Caller = Depends(resolve_request_caller)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:flag")
        sig_acl = normalize(caller.groups)
        if body.unit_id:
            target_u = app.index.get_unit(body.unit_id)
            if target_u is None or not visible(target_u.acl, caller.groups):
                raise HTTPException(status_code=404, detail="referenced unit not found")
            sig_acl = combine([sig_acl, target_u.acl])
        if body.doc_id:
            target_d = app.index.get_document(body.doc_id)
            if target_d is None or not visible(target_d.acl, caller.groups):
                raise HTTPException(status_code=404, detail="referenced document not found")
            sig_acl = combine([sig_acl, target_d.acl])
        sig = Signal(
            kind=SignalKind.FLAG,
            text=body.text.strip(),
            suggested_update=body.suggested_update.strip() if body.suggested_update else None,
            unit_id=body.unit_id,
            doc_id=body.doc_id,
            reporter=caller.name,
            acl=sig_acl,
        )
        app.index.add_signal(sig)
        return {"id": sig.id, "status": sig.status.value}

    @api.post("/api/ingest")
    def ingest_endpoint(caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:ingest")
        rep = run_wake(app)
        return rep.__dict__

    def _change_visible(change: Change, caller: Caller) -> bool:
        if change.unit is not None and not visible(change.unit.acl, caller.groups):
            return False
        for tid in change.target_ids:
            t = app.index.get_unit(tid)
            if t is not None and not visible(t.acl, caller.groups):
                return False
        return True

    @api.post("/api/drops")
    def drop_endpoint(body: DropBody, caller: Caller = Depends(resolve_request_caller)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:drop")
        requested_acl = normalize(body.acl or [EVERYONE])
        # Caller may only drop into audiences they belong to (unless admin).
        if not caller.is_admin:
            held = set(caller.groups) | {EVERYONE}
            if requested_acl != [EVERYONE] and not set(requested_acl).issubset(held):
                raise HTTPException(status_code=403, detail="cannot drop into an ACL group you do not belong to")
        res = save_drop(
            app,
            text=body.text,
            title=body.title,
            source_url=body.source_url,
            subject=body.subject,
            acl=requested_acl,
            reporter=caller.name,
        )
        return res.__dict__

    @api.get("/api/inbox")
    def inbox_endpoint(caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:inbox")
        pending = [
            describe_change(app, c)
            for c in app.index.list_changes(status=ChangeStatus.PENDING)
            if _change_visible(c, caller)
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
        lint_items = [i.model_dump() for i in app.visible_lint_issues(caller)]
        return {
            "pending_changes": pending,
            "flags": flags,
            "gaps": gaps,
            "lint_issues": lint_items,
        }

    @api.post("/api/changes/{change_id}/approve")
    def approve_endpoint(
        change_id: str,
        body: ApproveBody | None = None,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:approve")
        chg = app.index.get_change(change_id)
        if chg is None or not _change_visible(chg, caller):
            raise HTTPException(status_code=404, detail="change not found")
        payload = body or ApproveBody()
        res = approve(
            app,
            change_id,
            by=caller.name,
            title=payload.title,
            body=payload.body,
            note=payload.note,
            redact_trace_quotes=payload.redact_trace_quotes,
        )
        return res.model_dump(mode="json")

    @api.post("/api/changes/{change_id}/reject")
    def reject_endpoint(
        change_id: str,
        body: NoteBody | None = None,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:reject")
        chg = app.index.get_change(change_id)
        if chg is None or not _change_visible(chg, caller):
            raise HTTPException(status_code=404, detail="change not found")
        res = reject(app, change_id, by=caller.name, note=(body.note if body else None))
        return res.model_dump(mode="json")

    @api.post("/api/units/{unit_id}/verify")
    def verify_endpoint(unit_id: str, caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:verify")
        u = app.index.get_unit(unit_id)
        if u is None or not visible(u.acl, caller.groups):
            raise HTTPException(status_code=404, detail="unit not found")
        return verify_unit(app, unit_id, by=caller.name).model_dump(mode="json")

    @api.post("/api/units/{unit_id}/retire")
    def retire_endpoint(
        unit_id: str,
        body: NoteBody | None = None,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:retire")
        u = app.index.get_unit(unit_id)
        if u is None or not visible(u.acl, caller.groups):
            raise HTTPException(status_code=404, detail="unit not found")
        return retire_unit(app, unit_id, by=caller.name, note=(body.note if body else None)).model_dump(mode="json")

    @api.post("/api/sleep")
    def sleep_endpoint(caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:sleep")
        return run_sleep(app).stats()

    @api.get("/api/digest")
    def digest_endpoint(
        days: int = Query(7, ge=1, le=90),
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:digest")
        return build_digest(app, caller, days=days)

    @api.get("/api/experts")
    def experts_endpoint(
        q: str = Query(..., min_length=1),
        k: int = Query(5, ge=1, le=20),
        caller: Caller = Depends(resolve_request_caller),
    ) -> list[dict[str, Any]]:
        app.index.log_call(caller.name, "api:experts")
        return find_experts(app, q, caller, k=k)

    if mcp_http_app is not None:
        api.mount("/mcp", _wrap_mcp_asgi(app, mcp_http_app))

    return api
