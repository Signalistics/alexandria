"""Tests for Phase 3 Web UI hosting, auth/CSRF, graph, factory, unit editing, and signal dismissal."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from alexandria.app import App
from alexandria.config import AuthConfig, Config, SourceConfig
from alexandria.ingest.wake import run_wake
from alexandria.model import (
    ADMIN,
    EVERYONE,
    Change,
    ChangeStatus,
    KnowledgeUnit,
    Op,
    Role,
    Signal,
    SignalKind,
    SourceRef,
    UnitKind,
)
from alexandria.security.auth import generate_key, hash_key
from alexandria.serve.api import create_app
from alexandria.sleep.review import REGRESSION_KEY


def _setup_app(tmp_path: Path, *, auth_mode: str = "api_keys") -> tuple[App, str, str, str]:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "a.md").write_text(
        "# Service A\n\nLinks to [[b]] for database backups.\n",
        encoding="utf-8",
    )
    (vault / "ops" / "reference" / "b.md").write_text(
        "# Service B\n\nHandles nightly database backups.\n",
        encoding="utf-8",
    )
    secret_vault = tmp_path / "secret_vault"
    (secret_vault / "hr" / "reference").mkdir(parents=True)
    (secret_vault / "hr" / "reference" / "salaries.md").write_text(
        "# Salaries\n\nConfidential bands.\n",
        encoding="utf-8",
    )

    cfg = Config(
        name="WebUITest",
        data_dir=str(tmp_path / "data"),
        sources=[
            SourceConfig(name="pub", type="vault", path=str(vault), acl=[EVERYONE]),
            SourceConfig(name="sec", type="vault", path=str(secret_vault), acl=["hr-only"]),
        ],
        auth=AuthConfig(mode=auth_mode),  # type: ignore[arg-type]
    )
    cfg.config_dir = tmp_path
    app = App(cfg)
    run_wake(app)

    reader_key = generate_key()
    reviewer_key = generate_key()
    admin_key = generate_key()
    app.index.add_api_key("k_r", "reader", hash_key(reader_key), [EVERYONE], Role.READER)
    app.index.add_api_key("k_rev", "reviewer", hash_key(reviewer_key), [EVERYONE], Role.REVIEWER)
    app.index.add_api_key("k_adm", "admin", hash_key(admin_key), [ADMIN], Role.ADMIN)
    return app, reader_key, reviewer_key, admin_key


def test_static_webui_served_and_cookie_csrf_enforced(tmp_path: Path) -> None:
    app, reader_key, _reviewer_key, _admin_key = _setup_app(tmp_path)
    try:
        client = TestClient(create_app(app))

        # Static HTML & assets served cleanly with security headers + CSP; /assets/index.html is NOT exposed.
        root = client.get("/")
        assert root.status_code == 200
        assert "Alexandria" in root.text
        assert root.headers.get("x-content-type-options") == "nosniff"
        assert root.headers.get("x-frame-options") == "SAMEORIGIN"
        assert "default-src 'self'" in (root.headers.get("content-security-policy") or "")
        assert client.get("/assets/app.js").status_code == 200
        assert client.get("/assets/styles.css").status_code == 200
        assert client.get("/assets/index.html").status_code == 404

        # Public auth info endpoint tells UI which mode is active without leaking keys.
        info = client.get("/api/auth/info")
        assert info.status_code == 200
        assert info.json() == {"name": "WebUITest", "auth_mode": "api_keys"}

        # Login sets HttpOnly cookie and unlocks /api/auth/me.
        login = client.post("/api/auth/login", json={"key": reader_key})
        assert login.status_code == 200
        assert client.get("/api/auth/me").json()["name"] == "reader"

        # Cookie-authenticated write with same-origin succeeds; cross-site/same-site/mismatched-Origin blocked!
        ok_write = client.post(
            "/api/flags",
            json={"text": "Minor typo"},
            headers={"Sec-Fetch-Site": "same-origin"},
        )
        assert ok_write.status_code == 200

        csrf_cross = client.post(
            "/api/flags",
            json={"text": "CSRF attempt"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert csrf_cross.status_code == 403

        csrf_sibling = client.post(
            "/api/flags",
            json={"text": "Sibling port CSRF"},
            headers={"Sec-Fetch-Site": "same-site"},
        )
        assert csrf_sibling.status_code == 403

        csrf_origin_only = client.post(
            "/api/flags",
            json={"text": "Origin mismatch without Sec-Fetch-Site"},
            headers={"Origin": "https://evil.example"},
        )
        assert csrf_origin_only.status_code == 403

        csrf_logout = client.post("/api/auth/logout", headers={"Sec-Fetch-Site": "cross-site"})
        assert csrf_logout.status_code == 403
    finally:
        app.close()


def test_unit_edit_history_dismiss_graph_and_factory_endpoints(tmp_path: Path) -> None:
    app, reader_key, reviewer_key, admin_key = _setup_app(tmp_path)
    try:
        pub_doc = [d for d in app.index.list_documents() if d.source == "pub"][0]
        u_prem = KnowledgeUnit(
            id="ku_prem",
            kind=UnitKind.FACT,
            title="Backup time",
            body="Backups run at 02:00 UTC.",
            subject="ops",
            dirty=True,
            dirty_reason="source changed",
            sources=[SourceRef(doc_id=pub_doc.id, uri=pub_doc.uri, quote="database backups")],
        )
        u_dep = KnowledgeUnit(
            id="ku_dep",
            kind=UnitKind.PROCEDURE,
            title="Check backups",
            body="Check backup logs at 03:00 UTC.",
            subject="ops",
            depends_on=[u_prem.id],
            sources=[SourceRef(doc_id=pub_doc.id, uri=pub_doc.uri)],
        )
        u_secret = KnowledgeUnit(
            id="ku_sec_u",
            kind=UnitKind.FACT,
            title="Secret comp band",
            body="Confidential.",
            subject="hr",
            acl=["hr-only"],
        )
        for u in (u_prem, u_dep, u_secret):
            app.save_unit(u)
        app.git_store.commit("Seed units")

        sig_pub = Signal(kind=SignalKind.FLAG, text="Public flag", reporter="reader", acl=[EVERYONE])
        sig_sec = Signal(kind=SignalKind.FLAG, text="HR flag", reporter="hr", acl=["hr-only"])
        app.index.add_signal(sig_pub)
        app.index.add_signal(sig_sec)
        app.index.save_change(
            Change(
                run_id="run_1",
                op=Op.ADD,
                status=ChangeStatus.APPLIED,
                needs_review=False,
                unit=u_prem,
                confidence=0.95,
            )
        )
        app.index.set_meta(REGRESSION_KEY, "run_bad")

        client = TestClient(create_app(app))
        h_reader = {"Authorization": f"Bearer {reader_key}"}
        h_rev = {"Authorization": f"Bearer {reviewer_key}"}
        h_adm = {"Authorization": f"Bearer {admin_key}"}

        # 1. PATCH /api/units/{id}: reader forbidden, reviewer edits pub unit, commits to git, cascades dirty to dep.
        assert client.patch(f"/api/units/{u_prem.id}", json={"body": "Nope"}, headers=h_reader).status_code == 403
        assert client.patch(f"/api/units/{u_secret.id}", json={"body": "Sneak"}, headers=h_rev).status_code == 404

        edited = client.patch(
            f"/api/units/{u_prem.id}",
            json={"title": "Backup schedule", "body": "Backups run at 02:30 UTC.", "note": "Verified schedule"},
            headers=h_rev,
        )
        assert edited.status_code == 200
        assert edited.json()["version"] == 2
        assert edited.json()["dirty"] is False
        assert edited.json()["generated_by"] == "human:reviewer"

        dep_after = app.index.get_unit(u_dep.id)
        assert dep_after is not None and dep_after.dirty is True
        assert "edited by reviewer" in (dep_after.dirty_reason or "")

        # 2. GET /api/units/{id}/history: returns git commits and enforces ACL.
        hist = client.get(f"/api/units/{u_prem.id}/history", headers=h_reader)
        assert hist.status_code == 200 and len(hist.json()) >= 2
        assert client.get(f"/api/units/{u_secret.id}/history", headers=h_reader).status_code == 404

        # 3. POST /api/signals/{id}/dismiss: enforces role + ACL.
        assert client.post(f"/api/signals/{sig_pub.id}/dismiss", headers=h_reader).status_code == 403
        assert client.post(f"/api/signals/{sig_sec.id}/dismiss", headers=h_rev).status_code == 404
        dis = client.post(f"/api/signals/{sig_pub.id}/dismiss", headers=h_rev)
        assert dis.status_code == 200 and dis.json()["status"] == "dismissed"

        # 4. GET /api/graph: strictly ACL-filtered (zero hr-only nodes/edges for reader).
        g_pub = client.get("/api/graph", headers=h_reader).json()
        pub_ids = {n["id"] for n in g_pub["nodes"]}
        assert u_prem.id in pub_ids and u_dep.id in pub_ids
        assert u_secret.id not in pub_ids
        assert all(n["subject"] != "hr" for n in g_pub["nodes"])
        assert any(
            e["type"] == "depends_on" and e["source"] == u_dep.id and e["target"] == u_prem.id for e in g_pub["edges"]
        )
        assert any(e["type"] == "wikilink" for e in g_pub["edges"])

        # No-op edit on clean unit returns unchanged (no version bump); blank body rejected with 400.
        noop_edit = client.patch(
            f"/api/units/{u_prem.id}",
            json={"title": "Backup schedule", "body": "Backups run at 02:30 UTC."},
            headers=h_rev,
        )
        assert noop_edit.status_code == 200 and noop_edit.json()["version"] == 2
        assert client.patch(f"/api/units/{u_prem.id}", json={"body": "   "}, headers=h_rev).status_code == 400

        # 5. GET /api/factory & POST /api/regression/clear: strictly admin-only (scoped reviewer gets 403);
        #    scoped reviewer still gets ACL-filtered auto_applied via GET /api/inbox!
        assert client.get("/api/factory", headers=h_reader).status_code == 403
        assert client.get("/api/factory", headers=h_rev).status_code == 403
        inbox_rev = client.get("/api/inbox", headers=h_rev)
        assert inbox_rev.status_code == 200 and len(inbox_rev.json()["auto_applied"]) == 1

        fac = client.get("/api/factory", headers=h_adm)
        assert fac.status_code == 200
        body = fac.json()
        assert body["regression_open"] == "run_bad"
        assert len(body["auto_applied"]) == 1

        assert client.post("/api/regression/clear", headers=h_reader).status_code == 403
        assert client.post("/api/regression/clear", headers=h_rev).status_code == 403
        assert client.post("/api/regression/clear", headers=h_adm).status_code == 200
        assert client.get("/api/factory", headers=h_adm).json()["regression_open"] is None
    finally:
        app.close()
