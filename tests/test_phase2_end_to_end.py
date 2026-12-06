"""End-to-end tests for Phase 2 Task 4: scheduler, exports, digest/experts, REST/MCP/CLI review."""

from __future__ import annotations

import datetime
import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from alexandria.app import App
from alexandria.auto import Scheduler
from alexandria.cli import cli
from alexandria.config import AuthConfig, AutoConfig, Config, SourceConfig
from alexandria.export import export_dream, export_okf, export_skills
from alexandria.ingest.wake import run_wake
from alexandria.model import (
    Caller,
    Change,
    ChangeStatus,
    KnowledgeUnit,
    Op,
    Probe,
    Role,
    Signal,
    SignalKind,
    SourceRef,
    UnitKind,
    UnitStatus,
    new_id,
)
from alexandria.people import build_digest, find_experts
from alexandria.security.auth import generate_key, hash_key
from alexandria.serve.api import create_app
from alexandria.serve.mcp_server import build_context
from alexandria.sleep.anticipate import promote


def _make_app(tmp_path: Path, auth: AuthConfig | None = None) -> App:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "reference" / "deploy.md").write_text(
        "---\nauthor: alice\n---\n\n# Deploy\n\nRun migrations before restarting billing workers.\n",
        encoding="utf-8",
    )
    cfg = Config(
        name="TestKB",
        data_dir=str(tmp_path / "data"),
        sources=[SourceConfig(name="vault", type="vault", path=str(vault))],
        auth=auth or AuthConfig(mode="api_keys"),
    )
    cfg.config_dir = tmp_path
    app = App(cfg)
    run_wake(app)
    return app


def test_exports_okf_skills_and_dream_strict_everyone_only(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    pub_proc = KnowledgeUnit(
        id="ku_pub_proc",
        kind=UnitKind.PROCEDURE,
        title="Restart Workers",
        body="Run migrations before restarting workers.",
        subject="ops",
        acl=["everyone"],
        status=UnitStatus.ACTIVE,
        owner="alice",
        verified_by="bob",
        last_verified=datetime.datetime(2026, 12, 5, tzinfo=datetime.UTC),
    )
    priv_fact = KnowledgeUnit(
        id="ku_priv_fact",
        kind=UnitKind.FACT,
        title="Acquisition Price",
        body="Confidential valuation is $500M.",
        subject="finance",
        acl=["leadership"],
        status=UnitStatus.ACTIVE,
    )
    app.save_unit(pub_proc)
    app.save_unit(priv_fact)
    app.index.add_probe(
        Probe(unit_id=pub_proc.id, unit_version=1, question="How to restart?", answer="Run migrations.")
    )
    app.index.add_probe(Probe(unit_id=priv_fact.id, unit_version=1, question="Price?", answer="$500M"))

    okf_res = export_okf(app, tmp_path / "okf", groups=["everyone"])
    assert okf_res["units"] == 1
    bundle = json.loads((tmp_path / "okf" / "okf-bundle.json").read_text(encoding="utf-8"))
    assert bundle["okf_version"] == "0.3"
    assert bundle["units"][0]["id"] == "ku_pub_proc"
    assert bundle["units"][0]["events"][0]["actor"] == "human:bob"

    skills_res = export_skills(app, tmp_path / "skills", groups=["everyone"])
    assert skills_res["skills"] == 1
    assert (tmp_path / "skills" / "ops-restart-workers" / "SKILL.md").exists()

    dream_path = tmp_path / "dream.jsonl"
    dream_res = export_dream(app, dream_path)
    assert dream_res["examples"] == 1
    lines = [json.loads(ln) for ln in dream_path.read_text(encoding="utf-8").splitlines()]
    assert all(r["unit_id"] == "ku_pub_proc" for r in lines)
    assert "500M" not in dream_path.read_text(encoding="utf-8")
    app.close()


def test_digest_experts_promoted_context_and_scheduler_triggers(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    u = KnowledgeUnit(
        id="ku_hot",
        kind=UnitKind.FACT,
        title="Worker Restart Policy",
        body="Always run migrations before restarting workers.",
        subject="ops",
        owner="alice",
        verified_by="bob",
        sources=[SourceRef(doc_id="doc_1", uri="ops/reference/deploy.md", author="carol")],
        acl=["everyone"],
        status=UnitStatus.ACTIVE,
    )
    app.save_unit(u)
    app.index.save_change(
        Change(
            run_id="r1",
            op=Op.ADD,
            status=ChangeStatus.APPLIED,
            needs_review=False,
            unit=u,
        )
    )
    app.index.log_unit_usage("agent-1", [u.id, u.id], "cited")
    promoted = promote(app)
    assert promoted == [u.id]

    reader = Caller(name="reader", groups=["everyone"], role=Role.READER)
    ctx = build_context(app, reader)
    assert "## Most used knowledge" in ctx
    assert "Worker Restart Policy" in ctx

    digest = build_digest(app, reader, days=7)
    assert digest["applied_count"] == 1
    assert digest["pending_review_count"] is None  # hidden from reader

    experts = find_experts(app, "migrations restarting workers", reader)
    assert experts[0]["person"] == "alice"

    # Scheduler trigger logic
    app.cfg.auto = AutoConfig(
        enabled=True,
        ingest_every_minutes=10,
        sleep_at="02:00",
        sleep_when_buffer=1,
        sleep_when_flags=2,
        min_minutes_between_sleeps=60,
    )
    sched = Scheduler(app)
    now = datetime.datetime(2026, 12, 6, 15, 0, tzinfo=datetime.UTC)
    assert sched.should_wake(now) is True
    assert sched.should_sleep(now) is not None  # unconsolidated chunks >= 1
    app.index.add_signal(Signal(kind=SignalKind.FLAG, text="f1"))
    app.index.add_signal(Signal(kind=SignalKind.FLAG, text="f2"))
    app.close()


def test_rest_and_mcp_review_inbox_drops_acl_and_cli(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    reader_key = generate_key()
    rev_pub_key = generate_key()
    admin_key = generate_key()
    app.index.add_api_key(new_id("key"), "reader", hash_key(reader_key), ["everyone"], Role.READER)
    app.index.add_api_key(new_id("key"), "rev-pub", hash_key(rev_pub_key), ["everyone"], Role.REVIEWER)
    app.index.add_api_key(new_id("key"), "admin", hash_key(admin_key), ["everyone"], Role.ADMIN)

    # Create one public pending change and one leadership-only pending change.
    pub_u = KnowledgeUnit(
        id="ku_pend_pub",
        kind=UnitKind.FACT,
        title="Public Change",
        body="Public update.",
        subject="ops",
        acl=["everyone"],
    )
    priv_u = KnowledgeUnit(
        id="ku_pend_priv",
        kind=UnitKind.FACT,
        title="Leadership Change",
        body="Secret update.",
        subject="finance",
        acl=["leadership"],
    )
    c_pub = Change(run_id="r1", op=Op.ADD, unit=pub_u, status=ChangeStatus.PENDING)
    c_priv = Change(run_id="r1", op=Op.ADD, unit=priv_u, status=ChangeStatus.PENDING)
    app.index.save_change(c_pub)
    app.index.save_change(c_priv)

    with TestClient(create_app(app)) as client:
        r_hdr = {"Authorization": f"Bearer {reader_key}"}
        rev_hdr = {"Authorization": f"Bearer {rev_pub_key}"}
        adm_hdr = {"Authorization": f"Bearer {admin_key}"}

        # Reader cannot drop into a group they don't hold (403), CAN drop into everyone (200)
        assert client.post("/api/drops", json={"text": "x", "acl": ["leadership"]}, headers=r_hdr).status_code == 403
        drop_ok = client.post(
            "/api/drops",
            json={"text": "External note on migrations.", "source_url": "https://example.org/m", "subject": "ops"},
            headers=r_hdr,
        )
        assert drop_ok.status_code == 200 and drop_ok.json()["status"] == "created"

        # Reader cannot view /api/inbox (403); public reviewer sees ONLY public pending change!
        assert client.get("/api/inbox", headers=r_hdr).status_code == 403
        inbox_pub = client.get("/api/inbox", headers=rev_hdr).json()
        assert [item["change"]["id"] for item in inbox_pub["pending_changes"]] == [c_pub.id]
        # Public reviewer cannot approve leadership change (404)
        assert client.post(f"/api/changes/{c_priv.id}/approve", headers=rev_hdr).status_code == 404

        # Public reviewer approves public change, verifies it, then retires it
        assert client.post(f"/api/changes/{c_pub.id}/approve", headers=rev_hdr).status_code == 200
        assert client.post(f"/api/units/{pub_u.id}/verify", headers=rev_hdr).status_code == 200
        assert client.post(f"/api/units/{pub_u.id}/retire", headers=rev_hdr).status_code == 200

        # Admin sees and rejects leadership change
        inbox_adm = client.get("/api/inbox", headers=adm_hdr).json()
        assert [item["change"]["id"] for item in inbox_adm["pending_changes"]] == [c_priv.id]
        assert client.post(f"/api/changes/{c_priv.id}/reject", json={"note": "no"}, headers=adm_hdr).status_code == 200

        # Digest & experts endpoints work for reader
        assert client.get("/api/digest", headers=r_hdr).status_code == 200
        assert client.get("/api/experts", params={"q": "migrations"}, headers=r_hdr).status_code == 200

        # MCP HTTP operator tool refused for reader, allowed for admin
        mcp_hdr = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        r_mcp_deny = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "inbox", "arguments": {}}},
            headers={**mcp_hdr, **r_hdr},
        )
        assert r_mcp_deny.status_code == 200 and "reviewer or admin" in r_mcp_deny.text

        r_mcp_ok = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "inbox", "arguments": {}}},
            headers={**mcp_hdr, **adm_hdr},
        )
        assert r_mcp_ok.status_code == 200 and '"pending_changes"' in r_mcp_ok.text
    app.close()

    # CLI commands: drop, review list, export dream, import-claude-mem
    runner = CliRunner()
    cfg_path = tmp_path / "alexandria.yaml"
    cfg_path.write_text(f"name: Demo\ndata_dir: {tmp_path / 'cli-data'}\n", encoding="utf-8")
    cm_db = tmp_path / "cm.db"
    conn = sqlite3.connect(str(cm_db))
    conn.execute("CREATE TABLE observations(id INTEGER PRIMARY KEY, project TEXT, title TEXT, narrative TEXT)")
    conn.execute("INSERT INTO observations VALUES (1, 'ops', 'Tip', 'Always test restores.')")
    conn.commit()
    conn.close()

    assert runner.invoke(cli, ["drop", "--text", "Quick note", "--config", str(cfg_path)]).exit_code == 0
    assert runner.invoke(cli, ["import-claude-mem", str(cm_db), "--config", str(cfg_path)]).exit_code == 0
    assert runner.invoke(cli, ["review", "list", "--config", str(cfg_path)]).exit_code == 0
    assert (
        runner.invoke(cli, ["export", "dream", str(tmp_path / "cli-dream.jsonl"), "--config", str(cfg_path)]).exit_code
        == 0
    )
