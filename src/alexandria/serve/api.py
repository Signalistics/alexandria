"""FastAPI REST API + Streamable HTTP MCP gateway."""

from __future__ import annotations

import base64
import collections
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..auto import Scheduler
from ..config import save_config
from ..errors import AlexandriaError, AuthError, ForbiddenError
from ..ingest.drops import delete_drop, save_drop
from ..ingest.library import read_document_text
from ..ingest.wake import run_wake
from ..jobs import JobMode
from ..llm.router import list_available_models
from ..model import (
    EVERYONE,
    Caller,
    ChangeStatus,
    DistillMode,
    Op,
    SignalStatus,
    UnitKind,
    UnitStatus,
)
from ..people import build_digest, find_experts
from ..security.acl import normalize, visible
from ..security.auth import SESSION_COOKIE
from ..security.scrub import is_secret_file
from ..sleep.cycle import run_sleep
from ..sleep.review import (
    ALWAYS_REVIEW,
    REGRESSION_KEY,
    approve,
    approve_ready_changes,
    clear_regression,
    edit_unit,
    reject,
    reject_pending_changes,
    retire_unit,
    sweep_stale_changes,
    verify_unit,
)
from ..store.bisect import bisect_retrieval
from ..store.search import SearchFilters, hybrid_search
from ..text import validate_http_url
from .answer import ask
from .context import build_query_context
from .mcp_server import REQUEST_CALLER, build_mcp_server
from .service import (
    build_inbox_payload,
    caller_personal_group,
    change_visible,
    create_flag,
    get_document_detail,
    list_subject_summaries,
)

if TYPE_CHECKING:
    from ..app import App


class LoginBody(BaseModel):
    key: str = Field(min_length=1, max_length=512)


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    subject: str | None = None
    include_history: bool = False


class FlagBody(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    suggested_update: str | None = Field(default=None, max_length=16_000)
    unit_id: str | None = None
    doc_id: str | None = None


class DropBody(BaseModel):
    text: str = Field(min_length=1, max_length=2_000_000)
    title: str | None = Field(default=None, max_length=500)
    source_url: str | None = Field(default=None, max_length=2048)
    subject: str = Field(default="general", max_length=120)
    acl: list[str] | None = None


class UploadDropBody(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_b64: str = Field(min_length=1, max_length=21_000_000)
    title: str | None = Field(default=None, max_length=500)
    source_url: str | None = Field(default=None, max_length=2048)
    subject: str = Field(default="general", max_length=120)
    acl: list[str] | None = None


_UPLOAD_EXTS = {".md", ".markdown", ".txt", ".rst", ".pdf", ".docx", ".html", ".htm"}
_MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class ApproveBody(BaseModel):
    title: str | None = None
    body: str | None = None
    note: str | None = None
    redact_trace_quotes: bool = False


class BulkApproveBody(BaseModel):
    change_ids: list[str] | None = None
    subject: str | None = None
    op: Op | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    max_count: int = Field(default=100, ge=1, le=500)
    note: str | None = None


class BulkRejectBody(BaseModel):
    change_ids: list[str] | None = None
    subject: str | None = None
    op: Op | None = None
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    max_count: int = Field(default=100, ge=1, le=500)
    note: str | None = None


class NoteBody(BaseModel):
    note: str | None = None


class EditUnitBody(BaseModel):
    title: str | None = None
    body: str | None = None
    note: str | None = None


class StartJobBody(BaseModel):
    mode: JobMode = "catchup"
    max_chunks: int | None = Field(default=None, ge=1, le=5000)
    wave_size: int | None = Field(default=None, ge=1, le=2000)
    briefs_at_end: bool | None = None
    rehearsal_at_end: bool | None = None


class SettingsLLMUpdate(BaseModel):
    fast: str | None = Field(default=None, min_length=1, max_length=200)
    strong: str | None = Field(default=None, min_length=1, max_length=200)
    answer: str | None = Field(default=None, min_length=1, max_length=200)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=256, le=32768)
    stream: bool | None = None
    timeout_s: float | None = Field(default=None, ge=10.0, le=3600.0)
    read_timeout_s: float | None = Field(default=None, ge=5.0, le=600.0)
    enable_thinking: bool | None = None


class SettingsReviewUpdate(BaseModel):
    auto_apply_ops: list[Op] | None = None
    auto_apply_same_doc_updates: bool | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    traces_need_review: bool | None = None


class SettingsSleepUpdate(BaseModel):
    batch_chunks: int | None = Field(default=None, ge=1, le=64)
    max_chunks_per_run: int | None = Field(default=None, ge=1, le=5000)
    concurrency: int | None = Field(default=None, ge=1, le=16)
    catchup_wave_size: int | None = Field(default=None, ge=1, le=2000)
    catchup_briefs_at_end: bool | None = None
    catchup_rehearsal_at_end: bool | None = None
    probe_sample: int | None = Field(default=None, ge=0, le=100)


class SettingsAutoUpdate(BaseModel):
    enabled: bool | None = None
    ingest_every_minutes: int | None = Field(default=None, ge=1, le=1440)
    sleep_at: str | None = Field(default=None, max_length=16)
    sleep_when_buffer: int | None = Field(default=None, ge=0, le=100000)
    sleep_when_flags: int | None = Field(default=None, ge=0, le=1000)
    min_minutes_between_sleeps: int | None = Field(default=None, ge=1, le=1440)


class SettingsSourceUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    distill: bool | None = None
    distill_policy: dict[str, DistillMode] | None = None


class SettingsUpdateBody(BaseModel):
    llm: SettingsLLMUpdate | None = None
    sleep: SettingsSleepUpdate | None = None
    review: SettingsReviewUpdate | None = None
    auto: SettingsAutoUpdate | None = None
    sources: list[SettingsSourceUpdate] | None = None


STATIC_DIR = Path(__file__).resolve().parent / "static"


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


def _origin_allowed(raw_origin: str, headers: Any, public_url: str | None) -> bool:
    try:
        parsed = urlparse(raw_origin)
        _ = parsed.port
    except ValueError:
        return False
    origin_scheme = parsed.scheme.lower()
    origin_netloc = parsed.netloc.lower()
    if not origin_scheme or not origin_netloc:
        return False
    allowed_netlocs: set[str] = set()
    allowed_pairs: set[tuple[str, str]] = set()
    host_hdr = str(headers.get("host") or "").strip().lower()
    if host_hdr:
        allowed_netlocs.add(host_hdr)
    if public_url:
        try:
            pub = urlparse(public_url)
            if pub.netloc:
                allowed_netlocs.add(pub.netloc.lower())
                if pub.scheme:
                    allowed_pairs.add((pub.scheme.lower(), pub.netloc.lower()))
        except ValueError:
            pass
    if allowed_pairs and (origin_scheme, origin_netloc) in allowed_pairs:
        return True
    # When public_url specifies scheme+netloc, require scheme match if targeting public host.
    if public_url and allowed_pairs and any(origin_netloc == nl for _, nl in allowed_pairs):
        return False
    return not allowed_netlocs or origin_netloc in allowed_netlocs


def _is_csrf_violation(
    method: str,
    headers: Any,
    *,
    public_url: str | None = None,
) -> bool:
    """Detect cross-site / sibling-port / scheme-mismatch CSRF on browser-authenticated writes."""
    if method.upper() in ("GET", "HEAD", "OPTIONS"):
        return False
    auth_hdr = str(headers.get("authorization") or "").strip().lower()
    if auth_hdr.startswith("bearer "):
        return False

    sfs = str(headers.get("sec-fetch-site") or "").strip().lower()
    if sfs and sfs not in ("same-origin", "none"):
        return True

    origin = str(headers.get("origin") or "").strip()
    if origin:
        return not _origin_allowed(origin, headers, public_url)

    referer = str(headers.get("referer") or "").strip()
    if referer:
        return not _origin_allowed(referer, headers, public_url)

    # Cookie-authenticated browser form POST omitting Origin/Sec-Fetch-Site/Referer: block non-JSON.
    if not sfs and headers.get("cookie"):
        ct = str(headers.get("content-type") or "").strip().lower()
        if ct and not ct.startswith("application/json"):
            return True
    return False


def _collect_asgi_headers(raw_headers: list[tuple[bytes, bytes]]) -> dict[str, str]:
    """Join duplicate ASGI headers properly (`; ` for Cookie, `, ` for multi-value headers)."""
    out: dict[str, str] = {}
    for k_b, v_b in raw_headers:
        k = k_b.decode("latin1").lower()
        v = v_b.decode("latin1")
        if k in out:
            sep = "; " if k == "cookie" else ", "
            out[k] = f"{out[k]}{sep}{v}"
        else:
            out[k] = v
    return out


def _wrap_mcp_asgi(app: App, inner: Any) -> Any:
    """Pure ASGI auth wrapper for Streamable HTTP MCP (safe for SSE, no BaseHTTPMiddleware buffering)."""

    async def asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await inner(scope, receive, send)
            return
        headers = _collect_asgi_headers(scope.get("headers", []))
        if _is_csrf_violation(str(scope.get("method", "GET")), headers, public_url=app.cfg.serve.public_url):
            resp = JSONResponse(status_code=403, content={"detail": "cross-site write blocked"})
            await resp(scope, receive, send)
            return
        cookie_token: str | None = None
        if "cookie" in headers:
            jar: SimpleCookie[str] = SimpleCookie()
            try:
                jar.load(headers["cookie"])
                if SESSION_COOKIE in jar:
                    cookie_token = jar[SESSION_COOKIE].value
            except CookieError:
                cookie_token = None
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
        app.webhooks.start()
        try:
            if mcp_http_app is not None and hasattr(mcp_server, "session_manager"):
                async with mcp_server.session_manager.run():
                    yield
            else:
                yield
        finally:
            app.webhooks.stop()
            scheduler.stop()

    api = FastAPI(title=f"{app.cfg.name} — Alexandria Engine", version=__version__, lifespan=lifespan)

    def _enforce_csrf(request: Request) -> None:
        if _is_csrf_violation(request.method, request.headers, public_url=app.cfg.serve.public_url):
            raise HTTPException(status_code=403, detail="cross-site write blocked")

    def resolve_request_caller(request: Request) -> Caller:
        _enforce_csrf(request)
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

    def require_admin(caller: Caller = Depends(resolve_request_caller)) -> Caller:
        if not caller.is_admin:
            raise HTTPException(status_code=403, detail="admin role required")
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

    @api.get("/api/auth/info")
    def auth_info() -> dict[str, str]:
        return {"name": app.cfg.name, "auth_mode": app.cfg.auth.mode}

    @api.post("/api/auth/login")
    def login(body: LoginBody, request: Request, response: Response) -> dict[str, Any]:
        _enforce_csrf(request)
        caller = app.auth.resolve_token(body.key.strip(), key_lookup=app.index.lookup_api_key)
        if caller is None:
            raise HTTPException(status_code=401, detail="invalid API key")
        is_https = bool(app.cfg.serve.public_url and app.cfg.serve.public_url.startswith("https://"))
        response.set_cookie(
            key=SESSION_COOKIE,
            value=body.key.strip(),
            httponly=True,
            samesite="lax",
            secure=is_https,
        )
        return {
            "name": caller.name,
            "groups": caller.groups,
            "role": caller.role.value,
            "personal_group": caller_personal_group(caller),
        }

    @api.post("/api/auth/logout")
    def logout(request: Request, response: Response) -> dict[str, bool]:
        _enforce_csrf(request)
        is_https = bool(app.cfg.serve.public_url and app.cfg.serve.public_url.startswith("https://"))
        response.delete_cookie(SESSION_COOKIE, httponly=True, samesite="lax", secure=is_https)
        return {"ok": True}

    @api.get("/api/auth/me")
    def me(caller: Caller = Depends(resolve_request_caller)) -> dict[str, Any]:
        return {
            "name": caller.name,
            "groups": caller.groups,
            "role": caller.role.value,
            "personal_group": caller_personal_group(caller),
        }

    # -- status, subjects, search, ask --------------------------------------------------------

    @api.get("/api/status")
    def status(caller: Caller = Depends(require_admin)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:status")
        return app.doctor()

    @api.get("/api/subjects")
    def subjects(caller: Caller = Depends(resolve_request_caller)) -> list[dict[str, Any]]:
        app.index.log_call(caller.name, "api:subjects")
        return list_subject_summaries(app, caller.groups)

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
                "acl": h.chunk.acl if h.chunk is not None else (h.unit.acl if h.unit is not None else [EVERYONE]),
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
            "citations": [c.to_dict() for c in ans.citations],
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
        docs = [
            d
            for d in app.index.list_document_summaries(subject=subject, bucket=bucket)
            if visible(d["acl"], caller.groups)
        ]
        return [
            {
                "id": d["id"],
                "source": d["source"],
                "uri": d["uri"],
                "title": d["title"],
                "subject": d["subject"],
                "bucket": d["bucket"],
                "status": d["doc_status"],
                "superseded_by": d["superseded_by"],
                "acl": d["acl"],
                "effective_date": d["effective_date"],
            }
            for d in docs
        ]

    @api.get("/api/documents/{doc_id}")
    def get_document_endpoint(
        doc_id: str,
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:get_document")
        detail = get_document_detail(app, doc_id, caller)
        if detail is None:
            raise HTTPException(status_code=404, detail="document not found")
        return detail

    @api.get("/api/units")
    def list_units_endpoint(
        response: Response,
        subject: str | None = None,
        kind: str | None = None,
        dirty_only: bool = False,
        q: str | None = None,
        limit: int | None = Query(None, ge=1, le=500),
        offset: int = Query(0, ge=0),
        caller: Caller = Depends(resolve_request_caller),
    ) -> list[dict[str, Any]]:
        app.index.log_call(caller.name, "api:units")
        units = app.index.list_units(
            subject=subject,
            kinds=[kind] if kind else None,
            statuses=[UnitStatus.ACTIVE.value],
            dirty_only=dirty_only,
            query=q,
        )
        vis = [u for u in units if visible(u.acl, caller.groups)]
        response.headers["X-Total-Count"] = str(len(vis))
        page = vis[offset : offset + limit] if limit is not None else vis[offset:]
        return [u.model_dump(mode="json") for u in page]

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

    @api.get("/api/units/{unit_id}/history")
    def unit_history_endpoint(
        unit_id: str,
        caller: Caller = Depends(resolve_request_caller),
    ) -> list[dict[str, str]]:
        app.index.log_call(caller.name, "api:unit_history")
        u = app.index.get_unit(unit_id)
        if u is None or not visible(u.acl, caller.groups) or (u.status == UnitStatus.DRAFT and not caller.is_reviewer):
            raise HTTPException(status_code=404, detail="unit not found")
        return app.git_store.history(u)

    @api.patch("/api/units/{unit_id}")
    def edit_unit_endpoint(
        unit_id: str,
        body: EditUnitBody,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:edit_unit")
        u = app.index.get_unit(unit_id)
        if u is None or not visible(u.acl, caller.groups):
            raise HTTPException(status_code=404, detail="unit not found")
        return edit_unit(
            app,
            unit_id,
            by=caller.name,
            title=body.title,
            body=body.body,
            note=body.note,
        ).model_dump(mode="json")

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
        try:
            sig = create_flag(
                app,
                caller,
                body.text,
                suggested_update=body.suggested_update,
                unit_id=body.unit_id,
                doc_id=body.doc_id,
            )
        except LookupError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return {"id": sig.id, "status": sig.status.value}

    @api.post("/api/ingest")
    def ingest_endpoint(caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:ingest")
        with app.jobs.track_foreground("wake") as ctrl:
            rep = run_wake(app, control=ctrl)
            return rep.__dict__

    def _resolve_drop_acl(requested: list[str] | None, caller: Caller) -> list[str]:
        if requested:
            acl = normalize(requested)
        else:
            pg = caller_personal_group(caller)
            if pg:
                acl = [pg]
            elif caller.is_admin:
                acl = [EVERYONE]
            else:
                raise HTTPException(
                    status_code=400,
                    detail="private bucket unavailable for this identity; pass an explicit acl",
                )
        if not caller.is_admin:
            held = set(caller.groups) | {EVERYONE}
            if acl != [EVERYONE] and not set(acl).issubset(held):
                raise HTTPException(status_code=403, detail="cannot drop into an ACL group you do not belong to")
        return acl

    def _validated_source_url(raw_url: str | None) -> str | None:
        try:
            return validate_http_url(raw_url)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @api.post("/api/drops")
    def drop_endpoint(body: DropBody, caller: Caller = Depends(resolve_request_caller)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:drop")
        clean_url = _validated_source_url(body.source_url)
        requested_acl = _resolve_drop_acl(body.acl, caller)
        res = save_drop(
            app,
            text=body.text,
            title=body.title,
            source_url=clean_url,
            subject=body.subject,
            acl=requested_acl,
            reporter=caller.name,
        )
        return {**res.__dict__, "acl": requested_acl}

    @api.delete("/api/drops")
    def delete_drop_endpoint(
        source_url: str = Query(min_length=1, max_length=2048),
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:drop_delete")
        clean_url = _validated_source_url(source_url)
        if not clean_url:
            raise HTTPException(status_code=400, detail="source_url is required")
        return delete_drop(app, source_url=clean_url, acl=_resolve_drop_acl(None, caller))

    @api.get("/api/webhooks")
    def list_webhooks_endpoint(_caller: Caller = Depends(require_admin)) -> dict[str, Any]:
        return {
            "webhooks": app.webhooks.list_endpoints(),
            "allow_local": app.cfg.webhooks.allow_local,
        }

    @api.post("/api/webhooks/{name}/test")
    def test_webhook_endpoint(name: str, caller: Caller = Depends(require_admin)) -> JSONResponse:
        try:
            delivery = app.webhooks.send_test(name, sent_by=caller.name)
        except LookupError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return JSONResponse({"delivery": delivery}, status_code=202)

    @api.get("/api/webhooks/{name}/deliveries")
    def webhook_deliveries_endpoint(
        name: str,
        limit: int = Query(default=50, ge=1, le=100),
        _caller: Caller = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            deliveries = app.webhooks.list_deliveries(name, limit=limit)
        except LookupError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return {"deliveries": deliveries}

    @api.post("/api/drops/upload")
    def upload_drop_endpoint(body: UploadDropBody, caller: Caller = Depends(resolve_request_caller)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:drop_upload")
        if any(ord(ch) < 32 or ch == "\x7f" for ch in body.filename):
            raise HTTPException(status_code=400, detail="filename contains control characters")
        safe_name = Path(body.filename).name
        if not safe_name or safe_name in (".", "..") or is_secret_file(safe_name):
            raise HTTPException(status_code=400, detail="filename is not allowed")
        suffix = Path(safe_name).suffix.lower()
        if suffix not in _UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported file type {suffix!r}; allowed: {', '.join(sorted(_UPLOAD_EXTS))}",
            )
        clean_url = _validated_source_url(body.source_url)
        try:
            raw_bytes = base64.b64decode(body.content_b64, validate=True)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"invalid base64 payload: {e}") from e
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="uploaded file is empty")
        if len(raw_bytes) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="uploaded file exceeds 15 MiB limit")

        requested_acl = _resolve_drop_acl(body.acl, caller)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / safe_name
            tmp_file.write_bytes(raw_bytes)
            try:
                extracted_title, _fm, text, _dt = read_document_text(tmp_file)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"could not extract text from {safe_name}: {e}") from e
        if not text.strip():
            raise HTTPException(status_code=400, detail="no extractable text found in file")

        res = save_drop(
            app,
            text=text,
            title=body.title or extracted_title or Path(safe_name).stem,
            source_url=clean_url,
            subject=body.subject,
            acl=requested_acl,
            reporter=caller.name,
        )
        return {**res.__dict__, "acl": requested_acl}

    @api.get("/api/inbox")
    def inbox_endpoint(
        include_lint: bool = True,
        include_auto_applied: bool = True,
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:inbox")
        return build_inbox_payload(
            app,
            caller,
            include_auto_applied=include_auto_applied,
            include_lint=include_lint,
            pending_limit=limit,
            pending_offset=offset,
        )

    @api.post("/api/changes/bulk-approve")
    def bulk_approve_endpoint(
        body: BulkApproveBody | None = None,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:bulk_approve")
        payload = body or BulkApproveBody()
        return approve_ready_changes(
            app,
            by=caller.name,
            caller_groups=caller.groups,
            change_ids=payload.change_ids,
            subject=payload.subject,
            op=payload.op,
            min_confidence=payload.min_confidence,
            max_count=payload.max_count,
            note=payload.note,
        )

    @api.post("/api/changes/bulk-reject")
    def bulk_reject_endpoint(
        body: BulkRejectBody | None = None,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:bulk_reject")
        payload = body or BulkRejectBody()
        return reject_pending_changes(
            app,
            by=caller.name,
            caller_groups=caller.groups,
            change_ids=payload.change_ids,
            subject=payload.subject,
            op=payload.op,
            max_confidence=payload.max_confidence,
            max_count=payload.max_count,
            note=payload.note,
        )

    @api.post("/api/changes/sweep-stale")
    def sweep_stale_endpoint(caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:sweep_stale")
        return sweep_stale_changes(app, caller_groups=caller.groups)

    @api.post("/api/changes/{change_id}/approve")
    def approve_endpoint(
        change_id: str,
        body: ApproveBody | None = None,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:approve")
        chg = app.index.get_change(change_id)
        if chg is None or not change_visible(app, chg, caller.groups):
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
        if chg is None or not change_visible(app, chg, caller.groups):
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
        with app.jobs.track_foreground("sleep") as ctrl:
            rep = run_sleep(
                app,
                control=ctrl,
                progress=(lambda msg: ctrl.report(message=msg)) if ctrl is not None else None,
            )
            return rep.stats()

    @api.get("/api/digest")
    def digest_endpoint(
        days: int = Query(7, ge=1, le=90),
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:digest")
        return build_digest(app, caller, days=days)

    @api.post("/api/signals/{signal_id}/dismiss")
    def dismiss_signal_endpoint(
        signal_id: str,
        caller: Caller = Depends(require_reviewer),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:dismiss_signal")
        sig = app.index.get_signal(signal_id)
        if sig is None or not visible(sig.acl, caller.groups):
            raise HTTPException(status_code=404, detail="signal not found")
        app.index.set_signal_status(signal_id, SignalStatus.DISMISSED)
        return {"id": signal_id, "status": SignalStatus.DISMISSED.value}

    @api.post("/api/regression/clear")
    def clear_regression_endpoint(caller: Caller = Depends(require_admin)) -> dict[str, bool]:
        app.index.log_call(caller.name, "api:clear_regression")
        clear_regression(app)
        return {"cleared": True}

    @api.get("/api/graph")
    def graph_endpoint(
        subject: str | None = None,
        limit: int = Query(160, ge=10, le=400),
        caller: Caller = Depends(resolve_request_caller),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:graph")
        docs = [d for d in app.index.list_document_summaries(subject=subject) if visible(d["acl"], caller.groups)][
            :limit
        ]
        units = [
            u
            for u in app.index.list_units(subject=subject, statuses=[UnitStatus.ACTIVE.value])
            if visible(u.acl, caller.groups)
        ][:limit]
        nodes: list[dict[str, Any]] = []
        node_ids: set[str] = set()
        for d in docs:
            nodes.append(
                {
                    "id": d["id"],
                    "label": d["title"],
                    "layer": "doc",
                    "kind": d["bucket"],
                    "subject": d["subject"],
                    "uri": d["uri"],
                }
            )
            node_ids.add(d["id"])
        for u in units:
            nodes.append(
                {
                    "id": u.id,
                    "label": u.title,
                    "layer": "brief" if u.kind == UnitKind.BRIEF else "unit",
                    "kind": u.kind.value,
                    "subject": u.subject,
                    "dirty": u.dirty,
                }
            )
            node_ids.add(u.id)

        edges: list[dict[str, str]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        doc_ids = [d["id"] for d in docs]
        for lk in app.index.doc_links_between(doc_ids):
            if lk.source_doc_id in node_ids and lk.target_doc_id in node_ids and lk.source_doc_id != lk.target_doc_id:
                key = (lk.source_doc_id, lk.target_doc_id, "wikilink")
                if key not in seen_edges:
                    seen_edges.add(key)
                    edges.append({"source": lk.source_doc_id, "target": lk.target_doc_id, "type": "wikilink"})
        for u in units:
            for src in u.sources:
                tgt = src.doc_id[5:] if src.doc_id.startswith("unit:") else src.doc_id
                if tgt in node_ids and tgt != u.id:
                    etype = "summarizes" if u.kind == UnitKind.BRIEF else "cites"
                    key = (u.id, tgt, etype)
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append({"source": u.id, "target": tgt, "type": etype})
            for dep in u.depends_on:
                if dep in node_ids and dep != u.id:
                    key = (u.id, dep, "depends_on")
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append({"source": u.id, "target": dep, "type": "depends_on"})
        return {"nodes": nodes, "edges": edges}

    @api.get("/api/factory")
    def factory_endpoint(caller: Caller = Depends(require_admin)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:factory")
        applied_raw = app.index.list_changes(status=ChangeStatus.APPLIED, limit=40)
        target_ids = {tid for c in applied_raw for tid in c.target_ids}
        units_cache = app.index.units_by_id(target_ids) if target_ids else {}
        auto_applied = [
            c.model_dump(mode="json")
            for c in applied_raw
            if not c.needs_review
            and c.op.value != "NOOP"
            and change_visible(app, c, caller.groups, units_cache=units_cache)
        ]
        return {
            "stats": app.index.stats(),
            "regression_open": app.index.get_meta(REGRESSION_KEY),
            "sleep_runs": app.index.recent_sleep_runs(limit=15),
            "llm_usage": app.index.llm_usage_summary(),
            "answers": app.index.answer_stats(),
            "auto_applied": auto_applied,
            "job": app.jobs.snapshot(),
        }

    # -- background job control (Pause / Resume / Abandon / Catch-Up) -------------------------

    @api.get("/api/jobs/current")
    def job_current_endpoint(caller: Caller = Depends(require_reviewer)) -> dict[str, Any]:
        return app.jobs.snapshot()

    @api.post("/api/jobs/start")
    def job_start_endpoint(
        body: StartJobBody | None = None,
        caller: Caller = Depends(require_admin),
    ) -> dict[str, Any]:
        payload = body or StartJobBody()
        app.index.log_call(caller.name, f"api:job_start:{payload.mode}")
        return app.jobs.start_or_resume(
            mode=payload.mode,
            max_chunks=payload.max_chunks,
            wave_size=payload.wave_size,
            briefs_at_end=payload.briefs_at_end,
            rehearsal_at_end=payload.rehearsal_at_end,
        )

    @api.post("/api/jobs/pause")
    def job_pause_endpoint(caller: Caller = Depends(require_admin)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:job_pause")
        return app.jobs.pause()

    @api.post("/api/jobs/abandon")
    def job_abandon_endpoint(caller: Caller = Depends(require_admin)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:job_abandon")
        return app.jobs.abandon()

    # -- live admin settings ------------------------------------------------------------------

    def _serialize_settings(*, discover_models: bool = True) -> dict[str, Any]:
        llm = app.cfg.llm
        ctk = llm.extra_body.get("chat_template_kwargs")
        enable_thinking = bool(ctk.get("enable_thinking", llm.think)) if isinstance(ctk, dict) else bool(llm.think)

        def _model_str(role: str) -> str:
            spec = llm.models.get(role, "")
            return spec.id if hasattr(spec, "id") else str(spec)

        return {
            "config_path": str(app.cfg.config_path) if app.cfg.config_path else None,
            "llm": {
                "base_url": llm.base_url,
                "models": {
                    "fast": _model_str("fast"),
                    "strong": _model_str("strong"),
                    "answer": _model_str("answer"),
                },
                "temperature": llm.temperature,
                "max_tokens": llm.max_tokens,
                "stream": llm.stream,
                "timeout_s": llm.timeout_s,
                "read_timeout_s": llm.read_timeout_s,
                "enable_thinking": enable_thinking,
                "available_models": list_available_models(llm) if discover_models else [],
            },
            "sleep": {
                "batch_chunks": app.cfg.sleep.batch_chunks,
                "max_chunks_per_run": app.cfg.sleep.max_chunks_per_run,
                "concurrency": app.cfg.sleep.concurrency,
                "catchup_wave_size": app.cfg.sleep.catchup_wave_size,
                "catchup_briefs_at_end": app.cfg.sleep.catchup_briefs_at_end,
                "catchup_rehearsal_at_end": app.cfg.sleep.catchup_rehearsal_at_end,
                "probe_sample": app.cfg.sleep.probe_sample,
                "retention_drop_threshold": app.cfg.sleep.retention_drop_threshold,
            },
            "review": {
                "auto_apply_ops": [op.value for op in app.cfg.review.auto_apply_ops],
                "auto_apply_same_doc_updates": app.cfg.review.auto_apply_same_doc_updates,
                "min_confidence": app.cfg.review.min_confidence,
                "traces_need_review": app.cfg.review.traces_need_review,
            },
            "auto": {
                "enabled": app.cfg.auto.enabled,
                "ingest_every_minutes": app.cfg.auto.ingest_every_minutes,
                "sleep_at": app.cfg.auto.sleep_at or "",
                "sleep_when_buffer": app.cfg.auto.sleep_when_buffer,
                "sleep_when_flags": app.cfg.auto.sleep_when_flags,
                "min_minutes_between_sleeps": app.cfg.auto.min_minutes_between_sleeps,
            },
            "sources": [
                {
                    "name": s.name,
                    "type": s.type,
                    "acl": list(s.acl),
                    "distill": False if (s.type == "traces" or s.resolved_trust().value == "trace") else s.distill,
                    "distill_policy": {k: v.value for k, v in s.distill_policy.items()},
                }
                for s in app.cfg.sources
            ],
        }

    @api.get("/api/settings")
    def get_settings_endpoint(caller: Caller = Depends(require_admin)) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:get_settings")
        return _serialize_settings(discover_models=True)

    @api.patch("/api/settings")
    def update_settings_endpoint(
        body: SettingsUpdateBody,
        caller: Caller = Depends(require_admin),
    ) -> dict[str, Any]:
        app.index.log_call(caller.name, "api:update_settings")
        llm_changed = False
        policy_changed = False

        if body.llm is not None:
            for role in ("fast", "strong", "answer"):
                val = getattr(body.llm, role)
                if val is not None:
                    app.cfg.llm.models[role] = val.strip()
                    llm_changed = True
            if body.llm.temperature is not None:
                app.cfg.llm.temperature = body.llm.temperature
                llm_changed = True
            if body.llm.max_tokens is not None:
                app.cfg.llm.max_tokens = body.llm.max_tokens
                llm_changed = True
            if body.llm.stream is not None:
                app.cfg.llm.stream = body.llm.stream
                llm_changed = True
            if body.llm.timeout_s is not None:
                app.cfg.llm.timeout_s = body.llm.timeout_s
                llm_changed = True
            if body.llm.read_timeout_s is not None:
                app.cfg.llm.read_timeout_s = body.llm.read_timeout_s
                llm_changed = True
            if body.llm.enable_thinking is not None:
                app.cfg.llm.think = body.llm.enable_thinking
                ctk = dict(app.cfg.llm.extra_body.get("chat_template_kwargs") or {})
                ctk["enable_thinking"] = body.llm.enable_thinking
                app.cfg.llm.extra_body["chat_template_kwargs"] = ctk
                llm_changed = True

        if body.review is not None:
            if body.review.auto_apply_ops is not None:
                forbidden_ops = [op.value for op in body.review.auto_apply_ops if op in ALWAYS_REVIEW]
                if forbidden_ops:
                    raise HTTPException(
                        status_code=400,
                        detail=f"operations always require human review: {', '.join(forbidden_ops)}",
                    )
                app.cfg.review.auto_apply_ops = list(dict.fromkeys(body.review.auto_apply_ops))
            if body.review.auto_apply_same_doc_updates is not None:
                app.cfg.review.auto_apply_same_doc_updates = body.review.auto_apply_same_doc_updates
            if body.review.min_confidence is not None:
                app.cfg.review.min_confidence = body.review.min_confidence
            if body.review.traces_need_review is not None:
                app.cfg.review.traces_need_review = body.review.traces_need_review

        if body.sleep is not None:
            for field_name in (
                "batch_chunks",
                "max_chunks_per_run",
                "concurrency",
                "catchup_wave_size",
                "catchup_briefs_at_end",
                "catchup_rehearsal_at_end",
                "probe_sample",
            ):
                val = getattr(body.sleep, field_name)
                if val is not None:
                    setattr(app.cfg.sleep, field_name, val)

        if body.auto is not None:
            if body.auto.sleep_at is not None:
                raw_hhmm = body.auto.sleep_at.strip()
                if raw_hhmm:
                    parts = raw_hhmm.split(":")
                    if len(parts) != 2 or not all(p.isdigit() for p in parts):
                        raise HTTPException(status_code=400, detail="sleep_at must be HH:MM (24h) or empty")
                    h, m = int(parts[0]), int(parts[1])
                    if not (0 <= h <= 23 and 0 <= m <= 59):
                        raise HTTPException(status_code=400, detail="sleep_at must be valid 24h HH:MM")
                    app.cfg.auto.sleep_at = f"{h:02d}:{m:02d}"
                else:
                    app.cfg.auto.sleep_at = None
            for field_name in (
                "enabled",
                "ingest_every_minutes",
                "sleep_when_buffer",
                "sleep_when_flags",
                "min_minutes_between_sleeps",
            ):
                val = getattr(body.auto, field_name)
                if val is not None:
                    setattr(app.cfg.auto, field_name, val)

        if body.sources is not None:
            by_name = {s.name: s for s in app.cfg.sources}
            for upd in body.sources:
                src = by_name.get(upd.name)
                if src is None:
                    raise HTTPException(status_code=400, detail=f"unknown source: {upd.name!r}")
                if src.type == "traces" or src.resolved_trust().value == "trace":
                    if src.distill:
                        src.distill = False
                        policy_changed = True
                elif upd.distill is not None and upd.distill != src.distill:
                    src.distill = upd.distill
                    policy_changed = True
                if upd.distill_policy is not None and upd.distill_policy != src.distill_policy:
                    src.distill_policy = dict(upd.distill_policy)
                    policy_changed = True

        if llm_changed:
            app.reload_llm()

        persisted = False
        if app.cfg.config_path is not None:
            save_config(app.cfg)
            persisted = True

        # If distill policies changed and no job is active, trigger a fast metadata-only wake sync!
        wake_triggered = False
        if policy_changed and not app.jobs.is_active:
            app.jobs.start_or_resume(mode="wake")
            wake_triggered = True

        return {
            "saved": True,
            "persisted": persisted,
            "policy_changed": policy_changed,
            "wake_triggered": wake_triggered,
            "settings": _serialize_settings(discover_models=False),
        }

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

    if STATIC_DIR.is_dir():
        _allowed_assets = {
            "app.js": "application/javascript; charset=utf-8",
            "styles.css": "text/css; charset=utf-8",
        }
        _ui_headers = {
            "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "SAMEORIGIN",
        }

        @api.get("/assets/{asset_name}", include_in_schema=False)
        def ui_asset(asset_name: str) -> FileResponse:
            media_type = _allowed_assets.get(asset_name)
            if media_type is None:
                raise HTTPException(status_code=404, detail="asset not found")
            return FileResponse(STATIC_DIR / asset_name, media_type=media_type, headers=_ui_headers)

        @api.get("/", include_in_schema=False)
        def ui_index() -> FileResponse:
            return FileResponse(
                STATIC_DIR / "index.html",
                headers={
                    **_ui_headers,
                    "Content-Security-Policy": (
                        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'"
                    ),
                },
            )

    return api
