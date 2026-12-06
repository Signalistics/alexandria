"""Tests for Task 6: REST API, proxy/key auth, MCP server (reader default + instructions), and CLI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from alexandria.app import App
from alexandria.cli import cli
from alexandria.config import AuthConfig, Config, ProxyAuthConfig, SourceConfig
from alexandria.ingest.wake import run_wake
from alexandria.llm.router import TextResult
from alexandria.model import (
    KnowledgeUnit,
    Role,
    SignalKind,
    SourceRef,
    UnitKind,
    UnitStatus,
    new_id,
)
from alexandria.security.auth import SESSION_COOKIE, generate_key, hash_key
from alexandria.serve.api import create_app
from alexandria.serve.mcp_server import build_context, build_mcp_server


class _StubLLM:
    def json(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def text(self, role: str, system: str, user: str, *, purpose: str, **kwargs: Any) -> TextResult:
        return TextResult(
            text="WireGuard uses UDP port 51820 [1].",
            prompt_tokens=40,
            completion_tokens=10,
            latency_ms=2,
        )

    def model_id(self, role: str, purpose: str) -> str:
        return "stub-answer"


def _setup_app(tmp_path: Path, auth: AuthConfig | None = None) -> tuple[App, Path]:
    vault = tmp_path / "vault"
    (vault / "net" / "reference").mkdir(parents=True)
    (vault / "net" / "reference" / "vpn.md").write_text(
        "# VPN\n\nWireGuard uses UDP port 51820. See [[missing-doc]].\n",
        encoding="utf-8",
    )
    cfg = Config(
        name="TestKB",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault), lint_profile="obsidian")],
        auth=auth or AuthConfig(mode="none"),
    )
    cfg.config_dir = tmp_path
    app = App(cfg, llm=_StubLLM())
    run_wake(app)
    doc = app.index.list_documents()[0]
    u = KnowledgeUnit(
        id="ku_wg",
        kind=UnitKind.FACT,
        title="WireGuard Port",
        body="WireGuard uses UDP port 51820.",
        subject="net",
        sources=[SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri)],
        status=UnitStatus.ACTIVE,
    )
    app.index.upsert_unit(u, app.embedder.embed([u.embed_text()])[0])
    return app, vault


def test_api_search_ask_document_subjects_lint_and_flag(tmp_path: Path) -> None:
    app, _ = _setup_app(tmp_path)
    client = TestClient(create_app(app))

    assert client.get("/api/health").json()["status"] == "ok"
    subjs = client.get("/api/subjects").json()
    assert subjs == [{"subject": "net", "documents": 1, "units": 1, "has_brief": False}]

    hits = client.get("/api/search", params={"q": "WireGuard 51820"}).json()
    assert len(hits) >= 2

    doc_id = app.index.list_documents()[0].id
    doc_resp = client.get(f"/api/documents/{doc_id}").json()
    assert doc_resp["title"] == "VPN"
    assert len(doc_resp["distilled_units"]) == 1
    assert doc_resp["distilled_units"][0]["id"] == "ku_wg"

    ans = client.post("/api/ask", json={"question": "What port does WireGuard use?"}).json()
    assert ans["answered"] is True
    assert len(ans["citations"]) == 1

    lint = client.get("/api/lint").json()
    assert lint["total"] == 1
    assert lint["by_check"]["links"] == 1

    flagged = client.post(
        "/api/flags",
        json={"text": "Port changed to 51821", "suggested_update": "Use 51821", "unit_id": "ku_wg"},
    ).json()
    assert flagged["status"] == "open"
    assert len(app.index.list_signals(kind=SignalKind.FLAG)) == 1
    app.close()


def test_proxy_auth_rejects_untrusted_client_ip(tmp_path: Path) -> None:
    app, _ = _setup_app(
        tmp_path,
        auth=AuthConfig(
            mode="proxy",
            proxy=ProxyAuthConfig(
                trusted_proxies=["127.0.0.1"],
                reviewer_groups=["reviewers"],
                admin_users=["alice"],
            ),
        ),
    )
    fastapi_app = create_app(app)

    # Trusted loopback client succeeds
    trusted_client = TestClient(fastapi_app, client=("127.0.0.1", 50000))
    ok = trusted_client.get("/api/auth/me", headers={"Remote-User": "alice"})
    assert ok.status_code == 200
    assert ok.json()["role"] == "admin"

    # Untrusted non-loopback IP is rejected with 401
    untrusted_client = TestClient(fastapi_app, client=("10.0.0.55", 50000))
    denied = untrusted_client.get("/api/auth/me", headers={"Remote-User": "alice"})
    assert denied.status_code == 401
    app.close()


def test_api_key_auth_cookie_login_and_role_enforcement(tmp_path: Path) -> None:
    app, _ = _setup_app(tmp_path, auth=AuthConfig(mode="api_keys"))
    reader_key = generate_key()
    admin_key = generate_key()
    app.index.add_api_key(new_id("key"), "reader-bot", hash_key(reader_key), ["everyone"], Role.READER)
    app.index.add_api_key(new_id("key"), "admin-bot", hash_key(admin_key), ["everyone", "*"], Role.ADMIN)

    client = TestClient(create_app(app))
    assert client.get("/api/subjects").status_code == 401

    # Bearer token works for reader, refused on /api/ingest (403)
    headers = {"Authorization": f"Bearer {reader_key}"}
    assert client.get("/api/subjects", headers=headers).status_code == 200
    assert client.post("/api/ingest", headers=headers).status_code == 403

    # Cookie login flow sets HttpOnly session cookie
    login = client.post("/api/auth/login", json={"key": admin_key})
    assert login.status_code == 200
    assert SESSION_COOKIE in login.cookies
    assert client.post("/api/ingest").status_code == 200
    app.close()


def test_mcp_stdio_defaults_to_reader_and_dynamic_instructions(tmp_path: Path) -> None:
    app, _ = _setup_app(tmp_path)
    mcp = build_mcp_server(app)  # default_role == Role.READER

    # Dynamic instructions include subject summary and vault health
    ctx_text = build_context(app, app.auth.resolve_headers({}, client_ip="127.0.0.1"))
    assert "`net`: 1 docs, 1 units" in ctx_text
    assert "Vault health: 1 upkeep items" in ctx_text

    # Calling tools through MCP server: search & flag work, run_ingest is refused for reader.
    async def _exercise() -> tuple[Any, Any, str]:
        res_search = await mcp.call_tool("search", {"query": "WireGuard 51820"})
        res_flag = await mcp.call_tool("flag_knowledge", {"description": "Check port"})
        err_msg = ""
        try:
            await mcp.call_tool("run_ingest", {})
        except Exception as exc:
            err_msg = str(exc)
        return res_search, res_flag, err_msg

    search_out, flag_out, err_msg = asyncio.run(_exercise())
    assert search_out is not None
    assert flag_out is not None
    assert "reviewer or admin" in err_msg or "read-only" in err_msg
    assert len(app.index.list_signals(kind=SignalKind.FLAG)) == 1
    app.close()


def test_cli_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    vault = tmp_path / "vault"
    (vault / "proj" / "reference").mkdir(parents=True)
    (vault / "proj" / "reference" / "readme_guide.md").write_text(
        "# Guide\n\nUse `uv` for local Python environments.\n",
        encoding="utf-8",
    )

    r_init = runner.invoke(cli, ["init", str(tmp_path), "--name", "DemoKB", "--vault", str(vault)])
    assert r_init.exit_code == 0, r_init.output
    cfg_file = str(tmp_path / "alexandria.yaml")

    assert runner.invoke(cli, ["ingest", "--config", cfg_file]).exit_code == 0
    r_search = runner.invoke(cli, ["search", "local Python", "--config", cfg_file])
    assert r_search.exit_code == 0
    assert "Guide" in r_search.output

    assert runner.invoke(cli, ["lint", "--config", cfg_file]).exit_code == 0
    assert runner.invoke(cli, ["status", "--config", cfg_file]).exit_code == 0
    r_key = runner.invoke(cli, ["keys", "add", "my-agent", "--config", cfg_file])
    assert r_key.exit_code == 0 and "ax_" in r_key.output
    assert runner.invoke(cli, ["reindex", "--config", cfg_file]).exit_code == 0
