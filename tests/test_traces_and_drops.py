"""Tests for Phase 2 Task 2: trace parsers, idle window, claude-mem import, and push drops."""

from __future__ import annotations

import datetime
import json
import os
import sqlite3
from pathlib import Path

from alexandria.app import App
from alexandria.config import Config, SourceConfig, TracesConfig
from alexandria.ingest.drops import save_drop
from alexandria.ingest.traces import import_claude_mem_db, parse_transcript, scan_traces, speaker_of
from alexandria.ingest.wake import run_wake
from alexandria.model import DistillMode, TrustLevel
from alexandria.store.search import hybrid_search


def test_parse_antigravity_claude_code_and_omp_transcripts() -> None:
    agy = "\n".join(
        [
            json.dumps(
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-06T14:00:00Z",
                    "content": "<USER_REQUEST>\nBilling deploys freeze on Fridays.\n</USER_REQUEST>",
                }
            ),
            json.dumps(
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "thinking": "private chain of thought should be dropped",
                    "content": "Got it, noting Friday deploy freeze.",
                    "tool_calls": [{"name": "run_command", "args": {"CommandLine": "deploy"}}],
                }
            ),
            json.dumps(
                {
                    "step_index": 2,
                    "type": "GENERIC",
                    "status": "DONE",
                    "content": "Command exited with code 1\nPermission denied",
                }
            ),
        ]
    )
    turns, started = parse_transcript(agy)
    assert started is not None and started.year == 2026
    joined = "\n".join(turns)
    assert "USER: Billing deploys freeze on Fridays." in joined
    assert "private chain of thought" not in joined
    assert "TOOL ERROR:" in joined
    assert speaker_of("Billing deploys freeze on Fridays", joined) == "USER"
    assert speaker_of("Got it, noting Friday deploy freeze", joined) == "AGENT"

    cc = "\n".join(
        [
            json.dumps(
                {
                    "type": "user",
                    "timestamp": "2026-12-05T10:00:00Z",
                    "message": {"role": "user", "content": "Table moved to finance.churn_v2"},
                }
            ),
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Updated query to finance.churn_v2."}],
                    },
                }
            ),
        ]
    )
    cc_turns, _ = parse_transcript(cc)
    assert any("USER: Table moved to finance.churn_v2" in t for t in cc_turns)

    omp = "\n".join(
        [
            json.dumps({"type": "session", "created_at": "2026-12-04T09:00:00Z"}),
            json.dumps({"type": "message", "message": {"role": "user", "content": "Use Qdrant on port 6333."}}),
        ]
    )
    omp_turns, _ = parse_transcript(omp)
    assert omp_turns == ["USER: Use Qdrant on port 6333."]


def test_scan_traces_idle_window_and_blocked_from_search(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    (traces_dir / "homelab-session").mkdir(parents=True)
    old_file = traces_dir / "homelab-session" / "transcript.jsonl"
    active_file = traces_dir / "active.jsonl"

    payload = json.dumps({"role": "user", "content": "Always run migrations before restarting workers."}) + "\n"
    old_file.write_text(payload, encoding="utf-8")
    active_file.write_text(payload, encoding="utf-8")

    now = datetime.datetime(2026, 12, 6, 15, 0, tzinfo=datetime.UTC)
    old_ts = (now - datetime.timedelta(minutes=30)).timestamp()
    fresh_ts = (now - datetime.timedelta(minutes=2)).timestamp()
    os.utime(old_file, (old_ts, old_ts))
    os.utime(active_file, (fresh_ts, fresh_ts))

    src = SourceConfig(name="agent-traces", type="traces", path=str(traces_dir))
    docs, active_ids = scan_traces(
        src,
        traces_dir,
        TracesConfig(idle_minutes=10, subject_map={"*homelab*": "homelab"}),
        now=now,
    )
    assert len(docs) == 1
    assert len(active_ids) == 1
    assert docs[0].subject == "homelab"
    assert docs[0].trust == TrustLevel.TRACE
    assert docs[0].distill_mode == DistillMode.SKIP

    # Ingesting via wake stores trace chunks with distill_mode=skip, never queues them for sleep,
    # and NEVER returns them in search.
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        sources=[src],
        traces=TracesConfig(idle_minutes=0),
    )
    cfg.config_dir = tmp_path
    app = App(cfg)
    rep = run_wake(app)
    assert rep.docs_added >= 1
    assert len(app.index.all_chunks()) >= 1
    assert app.index.count_unconsolidated_chunks() == 0
    assert hybrid_search(app.index, app.vectors, app.embedder, "migrations restarting workers", ["*"]) == []
    app.close()


def test_claude_mem_importer_and_push_drops_drift(tmp_path: Path) -> None:
    # Build synthetic claude-mem SQLite DB
    cm_db = tmp_path / "claude-mem.db"
    conn = sqlite3.connect(str(cm_db))
    conn.execute(
        "CREATE TABLE observations(id INTEGER PRIMARY KEY, project TEXT, title TEXT, narrative TEXT, created_at TEXT)"
    )
    conn.execute(
        "INSERT INTO observations VALUES (1, 'folio', 'Export timeout', 'Set Chrome timeout to 30s.', '2026-10-20T12:00:00Z')"
    )
    conn.commit()
    conn.close()

    imported = import_claude_mem_db(cm_db)
    assert len(imported) == 1
    assert imported[0].subject == "folio"
    assert imported[0].trust == TrustLevel.TRACE

    # Push-only drops with drift detection
    cfg = Config(data_dir=str(tmp_path / "data"))
    cfg.config_dir = tmp_path
    app = App(cfg)
    r1 = save_drop(
        app,
        text="Postgres 17 adds faster VACUUM. Token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.",
        title="PG17 notes",
        source_url="https://example.org/pg17",
        subject="infra",
    )
    assert r1.status == "created" and r1.drift_detected is False and r1.secrets_redacted == 1

    r2 = save_drop(
        app,
        text="Postgres 17 adds faster VACUUM. Token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.",
        title="PG17 notes",
        source_url="https://example.org/pg17",
        subject="infra",
    )
    assert r2.status == "unchanged" and r2.drift_detected is False

    r3 = save_drop(
        app,
        text="Postgres 17.2 also improves logical replication failover.",
        title="PG17 notes",
        source_url="https://example.org/pg17",
        subject="infra",
    )
    assert r3.status == "updated" and r3.drift_detected is True
    hits = hybrid_search(app.index, app.vectors, app.embedder, "logical replication failover", ["everyone"])
    assert len(hits) == 1 and hits[0].trust == TrustLevel.EXTERNAL
    app.close()


def test_traces_never_distilled_for_any_harness_or_legacy_rows(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from alexandria.config import AuthConfig
    from alexandria.serve.api import create_app
    from alexandria.sleep.triage import plan_batches

    harness_a = tmp_path / "future-harness-x"
    harness_b = tmp_path / "custom-lib-traces"
    harness_a.mkdir()
    harness_b.mkdir()
    (harness_a / "s1.jsonl").write_text(
        json.dumps({"role": "user", "content": "Always verify backups before migrating production databases."}) + "\n",
        encoding="utf-8",
    )
    (harness_b / "notes.md").write_text(
        "# Imported Trace Log\n\nUSER: Never distill raw session logs regardless of harness or model.\n",
        encoding="utf-8",
    )

    cfg = Config(
        name="TraceNoDistill",
        data_dir=str(tmp_path / "data"),
        auth=AuthConfig(mode="none"),
        traces=TracesConfig(idle_minutes=0),
        sources=[
            SourceConfig(name="future-harness-x", type="traces", path=str(harness_a), distill=True),
            SourceConfig(
                name="custom-trace-lib",
                type="library",
                path=str(harness_b),
                trust=TrustLevel.TRACE,
                distill=True,
            ),
        ],
    )
    cfg.config_dir = tmp_path
    app = App(cfg)
    try:
        rep = run_wake(app)
        assert rep.docs_added == 2
        assert app.index.count_unconsolidated_chunks() == 0
        assert app.index.unconsolidated_chunks(limit=50) == []
        assert app.index.stats()["unconsolidated_chunks"] == 0
        assert plan_batches(app).batches == []

        # Even if legacy rows in SQLite still have distill_mode='review', traces stay excluded from sleep.
        with app.index.tx() as conn:
            conn.execute("UPDATE chunks SET distill_mode='review', consolidated=0")
        assert app.index.count_unconsolidated_chunks() == 0
        assert app.index.unconsolidated_chunks(limit=50) == []
        assert app.index.stats()["unconsolidated_chunks"] == 0
        assert plan_batches(app).batches == []

        # Settings API cannot re-enable distill on trace sources.
        client = TestClient(create_app(app))
        got = client.get("/api/settings").json()
        by_name = {s["name"]: s for s in got["sources"]}
        assert by_name["future-harness-x"]["distill"] is False
        assert by_name["custom-trace-lib"]["distill"] is False

        patched = client.patch(
            "/api/settings",
            json={"sources": [{"name": "future-harness-x", "distill": True}]},
        ).json()
        by_name_after = {s["name"]: s for s in patched["settings"]["sources"]}
        assert by_name_after["future-harness-x"]["distill"] is False
    finally:
        app.close()
