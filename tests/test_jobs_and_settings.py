"""Tests for pauseable/abandonable background jobs, catch-up, live settings API, and fast policy sync."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from alexandria.app import App
from alexandria.config import AuthConfig, Config, SourceConfig, load_config, save_config
from alexandria.ingest.wake import run_wake
from alexandria.llm.router import TextResult
from alexandria.model import ADMIN, EVERYONE, DistillMode, Role
from alexandria.security.auth import generate_key, hash_key
from alexandria.serve.api import create_app


class _SlowStubLLM:
    """Thread-safe stub LLM that lets tests deterministically observe pause/resume/abandon."""

    def __init__(self, delay_s: float = 0.05) -> None:
        self.delay_s = delay_s
        self.calls = 0
        self.entered = threading.Event()
        self.lock = threading.Lock()

    def model_id(self, role: str, purpose: str) -> str:
        return f"stub-{role}"

    def text(self, role: str, system: str, user: str, *, purpose: str, **kwargs: Any) -> TextResult:
        return TextResult(text="Stub answer [1].")

    def json(self, role: str, system: str, user: str, schema: Any, *, purpose: str, **kwargs: Any) -> Any:
        with self.lock:
            self.calls += 1
        self.entered.set()
        if self.delay_s:
            time.sleep(self.delay_s)
        if purpose == "extract":
            return schema.model_validate({"candidates": []})
        if purpose == "probe":
            return schema.model_validate({"question": "What is this?", "answer": "Fact."})
        return schema.model_validate({"op": "ADD", "target_ids": [], "rationale": "new", "confidence": 0.9})


def _make_app_with_keys(tmp_path: Path, *, llm: Any | None = None) -> tuple[App, str, str, Path]:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    (vault / "ops" / "plans").mkdir(parents=True)
    for i in range(6):
        (vault / "ops" / "reference" / f"doc_{i}.md").write_text(
            f"# Reference Doc {i}\n\nOperational runbook fact number {i} with enough characters to pass min length.\n",
            encoding="utf-8",
        )
    (vault / "ops" / "plans" / "draft.md").write_text(
        "# Old Draft Plan\n\nSome old draft plan notes that can be skipped cleanly during distillation.\n",
        encoding="utf-8",
    )

    cfg = Config(
        name="JobsSettingsTest",
        data_dir=str(tmp_path / "data"),
        sources=[
            SourceConfig(
                name="vault",
                type="vault",
                path=str(vault),
                acl=[EVERYONE],
                distill_policy={"reference": DistillMode.AUTO, "plans": DistillMode.REVIEW},
            )
        ],
        auth=AuthConfig(mode="api_keys"),
    )
    cfg.config_dir = tmp_path
    cfg_path = save_config(cfg, tmp_path / "alexandria.yaml")
    loaded = load_config(cfg_path)
    loaded.sleep.batch_chunks = 1
    loaded.sleep.catchup_wave_size = 2
    loaded.sleep.catchup_briefs_at_end = False
    loaded.sleep.catchup_rehearsal_at_end = False
    app = App(loaded, llm=llm or _SlowStubLLM(delay_s=0.02))
    run_wake(app)

    reader_key = generate_key()
    admin_key = generate_key()
    app.index.add_api_key("kr", "reader", hash_key(reader_key), [EVERYONE], Role.READER)
    app.index.add_api_key("ka", "admin", hash_key(admin_key), [ADMIN], Role.ADMIN)
    return app, reader_key, admin_key, cfg_path


def test_fast_distill_mode_policy_update_skips_reembedding(tmp_path: Path) -> None:
    app, _reader_key, _admin_key, _cfg_path = _make_app_with_keys(tmp_path)
    try:
        before_uncons = app.index.count_unconsolidated_chunks()
        assert before_uncons == 7

        # Flip `plans` from `review` to `skip` and run wake -> chunks_written MUST be 0 (no re-embedding!).
        app.cfg.sources[0].distill_policy["plans"] = DistillMode.SKIP
        rep = run_wake(app)
        assert rep.docs_updated == 1
        assert rep.chunks_written == 0
        assert app.index.count_unconsolidated_chunks() == 6
    finally:
        app.close()


def test_settings_api_admin_only_persists_backup_and_applies_live(tmp_path: Path) -> None:
    app, reader_key, admin_key, cfg_path = _make_app_with_keys(tmp_path)
    try:
        client = TestClient(create_app(app))
        h_r = {"Authorization": f"Bearer {reader_key}"}
        h_a = {"Authorization": f"Bearer {admin_key}"}

        # Non-admin blocked.
        assert client.get("/api/settings", headers=h_r).status_code == 403
        assert client.patch("/api/settings", json={"sleep": {"concurrency": 2}}, headers=h_r).status_code == 403

        # Admin reads settings cleanly.
        got = client.get("/api/settings", headers=h_a)
        assert got.status_code == 200
        assert got.json()["config_path"] == str(cfg_path)

        # Admin updates models, concurrency, catchup wave, and source distill policy.
        upd = client.patch(
            "/api/settings",
            json={
                "llm": {"fast": "qwen4-35b", "strong": "qwen4-35b", "answer": "qwen4-35b", "enable_thinking": False},
                "sleep": {"batch_chunks": 8, "concurrency": 4, "catchup_wave_size": 300},
                "auto": {"sleep_at": "03:15", "ingest_every_minutes": 15},
                "sources": [
                    {
                        "name": "vault",
                        "distill": True,
                        "distill_policy": {"reference": "auto", "plans": "skip", "other": "skip"},
                    }
                ],
            },
            headers=h_a,
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["saved"] is True
        assert body["persisted"] is True
        assert body["policy_changed"] is True

        # Wait briefly if fast wake triggered.
        for _ in range(40):
            if not app.jobs.is_active:
                break
            time.sleep(0.05)

        assert app.cfg.llm.models["fast"] == "qwen4-35b"
        assert app.cfg.sleep.concurrency == 4
        assert app.cfg.sleep.catchup_wave_size == 300
        assert app.cfg.auto.sleep_at == "03:15"
        assert list(tmp_path.glob("alexandria.yaml.bak-*"))

        # Reloading YAML from disk reflects saved changes.
        reloaded = load_config(cfg_path)
        assert reloaded.llm.models["strong"] == "qwen4-35b"
        assert reloaded.sleep.concurrency == 4
        assert reloaded.sources[0].distill_policy["plans"] == DistillMode.SKIP

        # Invalid HH:MM rejected with 400.
        assert client.patch("/api/settings", json={"auto": {"sleep_at": "99:99"}}, headers=h_a).status_code == 400
    finally:
        app.close()


def test_job_manager_pause_resume_and_abandon_via_api(tmp_path: Path) -> None:
    llm = _SlowStubLLM(delay_s=0.06)
    app, reader_key, admin_key, _cfg_path = _make_app_with_keys(tmp_path, llm=llm)
    try:
        client = TestClient(create_app(app))
        h_r = {"Authorization": f"Bearer {reader_key}"}
        h_a = {"Authorization": f"Bearer {admin_key}"}

        # Reader forbidden from controlling jobs.
        assert client.post("/api/jobs/start", json={"mode": "catchup"}, headers=h_r).status_code == 403
        assert client.post("/api/jobs/pause", headers=h_r).status_code == 403
        assert client.post("/api/jobs/abandon", headers=h_r).status_code == 403

        # Start catch-up job -> wait until it enters LLM -> pause -> verify paused -> resume -> wait to finish!
        start = client.post("/api/jobs/start", json={"mode": "catchup"}, headers=h_a)
        assert start.status_code == 200
        assert start.json()["state"] == "running"
        assert llm.entered.wait(timeout=3.0)

        paused = client.post("/api/jobs/pause", headers=h_a)
        assert paused.status_code == 200
        assert paused.json()["state"] == "paused"

        # Resume with Start -> completes draining all 7 chunks!
        resumed = client.post("/api/jobs/start", json={"mode": "catchup"}, headers=h_a)
        assert resumed.status_code == 200
        assert resumed.json()["state"] == "running"

        for _ in range(80):
            cur = client.get("/api/jobs/current", headers=h_a).json()
            if cur["state"] == "idle":
                break
            time.sleep(0.05)
        final = client.get("/api/jobs/current", headers=h_a).json()
        assert final["state"] == "idle"
        assert final["last_status"] == "ok"
        assert final["remaining_unconsolidated"] == 0

        # Add fresh docs and verify Abandon cleanly stops a paused run!
        vault = tmp_path / "vault"
        for i in range(6, 12):
            (vault / "ops" / "reference" / f"doc_{i}.md").write_text(
                f"# Extra Doc {i}\n\nExtra operational content for abandon test number {i}.\n",
                encoding="utf-8",
            )
        run_wake(app)
        assert app.index.count_unconsolidated_chunks() == 6

        llm.entered.clear()
        client.post("/api/jobs/start", json={"mode": "catchup"}, headers=h_a)
        assert llm.entered.wait(timeout=3.0)
        client.post("/api/jobs/pause", headers=h_a)
        ab = client.post("/api/jobs/abandon", headers=h_a)
        assert ab.status_code == 200
        for _ in range(60):
            cur = client.get("/api/jobs/current", headers=h_a).json()
            if cur["state"] == "idle":
                break
            time.sleep(0.05)
        after_ab = client.get("/api/jobs/current", headers=h_a).json()
        assert after_ab["state"] == "idle"
        assert after_ab["last_status"] == "abandoned"
    finally:
        app.close()


def test_wake_job_reports_chunk_progress_and_slices_large_embeddings(tmp_path: Path) -> None:
    app, _reader_key, admin_key, _cfg_path = _make_app_with_keys(tmp_path)
    try:
        # Write a single large document producing > 64 chunks so embedding must slice cleanly.
        vault = tmp_path / "vault"
        big_sections = [
            f"## Section {i}\n\n" + ("Detailed operational architecture notes. " * 25) + "\n"
            for i in range(90)
        ]
        (vault / "ops" / "reference" / "big_doc.md").write_text(
            "# Big Wake Progress Doc\n\n" + "\n".join(big_sections),
            encoding="utf-8",
        )

        # Wrap embedder to record batch sizes and capture mid-flight job snapshots.
        orig_embed = app.embedder.embed
        seen_batch_sizes: list[int] = []
        mid_snapshots: list[dict] = []
        client = TestClient(create_app(app))
        h_a = {"Authorization": f"Bearer {admin_key}"}

        def _spy_embed(texts):
            seen_batch_sizes.append(len(texts))
            vecs = orig_embed(texts)
            mid_snapshots.append(client.get("/api/jobs/current", headers=h_a).json())
            return vecs

        app.embedder.embed = _spy_embed  # type: ignore[method-assign]

        start = client.post("/api/jobs/start", json={"mode": "wake"}, headers=h_a)
        assert start.status_code == 200
        for _ in range(120):
            cur = client.get("/api/jobs/current", headers=h_a).json()
            if cur["state"] == "idle":
                break
            time.sleep(0.05)

        final = client.get("/api/jobs/current", headers=h_a).json()
        assert final["state"] == "idle"
        assert final["last_status"] == "ok"
        assert final["chunks_total"] > 64
        assert final["chunks_done"] == final["chunks_total"]
        assert final["percent"] == 100.0
        assert final["batches_total"] >= 1
        assert final["batches_done"] == final["batches_total"]
        assert len(seen_batch_sizes) >= 2
        assert max(seen_batch_sizes) <= 64
        # Mid-flight snapshots saw a real total and progressive chunk count
        assert any(s["chunks_total"] > 64 and s["state"] == "running" for s in mid_snapshots)
        assert any(0 < s["chunks_done"] < s["chunks_total"] for s in mid_snapshots)
    finally:
        app.close()


def test_reindex_job_mode_slices_chunks_and_units_with_progress(tmp_path: Path) -> None:
    from alexandria.model import KnowledgeUnit, SourceRef, UnitKind, UnitStatus

    app, _reader_key, admin_key, _cfg_path = _make_app_with_keys(tmp_path)
    try:
        vault = tmp_path / "vault"
        big_sections = [
            f"## Section {i}\n\n" + ("Reindex architecture details and operational notes. " * 25) + "\n"
            for i in range(85)
        ]
        (vault / "ops" / "reference" / "big_reindex.md").write_text(
            "# Big Reindex Doc\n\n" + "\n".join(big_sections),
            encoding="utf-8",
        )
        run_wake(app)

        # Also seed > 64 distilled units in git store so unit re-embedding must slice cleanly.
        doc = app.index.list_documents()[0]
        for i in range(72):
            u = KnowledgeUnit(
                id=f"ku_reidx_{i:03d}",
                kind=UnitKind.FACT,
                title=f"Reindex Fact {i}",
                body=f"Operational fact number {i} stored in git for reindex slicing verification.",
                subject="ops",
                sources=[SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri)],
                status=UnitStatus.ACTIVE,
            )
            app.git_store.write(u)
            app.index.upsert_unit(u, None)

        orig_embed = app.embedder.embed
        seen_batch_sizes: list[int] = []
        mid_snapshots: list[dict[str, Any]] = []
        client = TestClient(create_app(app))
        h_a = {"Authorization": f"Bearer {admin_key}"}

        def _spy_embed(texts: Any) -> Any:
            seen_batch_sizes.append(len(texts))
            vecs = orig_embed(texts)
            mid_snapshots.append(app.jobs.snapshot())
            return vecs

        app.embedder.embed = _spy_embed  # type: ignore[method-assign]

        start = client.post("/api/jobs/start", json={"mode": "reindex"}, headers=h_a)
        assert start.status_code == 200
        for _ in range(160):
            cur = client.get("/api/jobs/current", headers=h_a).json()
            if cur["state"] == "idle":
                break
            time.sleep(0.05)

        final = client.get("/api/jobs/current", headers=h_a).json()
        assert final["state"] == "idle"
        assert final["last_status"] == "ok"
        assert final["kind"] == "reindex"
        assert final["chunks_total"] > 130
        assert final["chunks_done"] == final["chunks_total"]
        assert final["percent"] == 100.0
        assert final["last_summary"]["mode"] == "reindex"
        assert final["last_summary"]["units"] == 72
        assert len(seen_batch_sizes) >= 4
        assert max(seen_batch_sizes) <= 64
        assert any(s["state"] == "running" and s["kind"] == "reindex" and s["chunks_total"] > 130 for s in mid_snapshots)
        assert any(0 < s["chunks_done"] < s["chunks_total"] for s in mid_snapshots)
    finally:
        app.close()


def test_sleep_post_extract_stages_report_live_progress(tmp_path: Path) -> None:
    from alexandria.model import KnowledgeUnit, Probe, SourceRef, UnitKind, UnitStatus

    snaps_by_purpose: dict[str, list[dict[str, Any]]] = {"brief": [], "probe": [], "judge": []}
    app_ref: list[App] = []

    class _StageSpyLLM(_SlowStubLLM):
        def json(self, role: str, system: str, user: str, schema: Any, *, purpose: str, **kwargs: Any) -> Any:
            if app_ref and purpose in snaps_by_purpose:
                snaps_by_purpose[purpose].append(app_ref[0].jobs.snapshot())
            if purpose == "brief":
                return schema.model_validate({"title": "Ops Brief", "summary": "Summary of ops.", "faq": []})
            if purpose == "judge":
                return schema.model_validate({"correct": True, "reason": "matches"})
            return super().json(role, system, user, schema, purpose=purpose, **kwargs)

    llm = _StageSpyLLM(delay_s=0.01)
    app, _reader_key, admin_key, _cfg_path = _make_app_with_keys(tmp_path, llm=llm)
    app_ref.append(app)
    try:
        app.cfg.sleep.concurrency = 2
        app.cfg.sleep.probe_sample = 2
        app.cfg.sleep.brief_min_units = 2

        doc = app.index.list_documents()[0]
        # Seed 3 active units so briefs + probe generation + rehearsal all run.
        seeded_ids: set[str] = set()
        for i in range(3):
            u = KnowledgeUnit(
                id=f"ku_stage_{i}",
                kind=UnitKind.FACT,
                title=f"Stage Fact {i}",
                body=f"Detailed fact {i} for stage progress verification.",
                subject="ops",
                topics=["runbooks"],
                sources=[SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri)],
                status=UnitStatus.ACTIVE,
            )
            app.save_unit(u)
            seeded_ids.add(u.id)

        # Add an untouched unit with an existing probe so `rehearse()` has something to sample.
        u_old = KnowledgeUnit(
            id="ku_rehearse_old",
            kind=UnitKind.FACT,
            title="Existing probed fact",
            body="WireGuard runs on UDP 51820.",
            subject="net",
            sources=[SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri)],
            status=UnitStatus.ACTIVE,
        )
        app.save_unit(u_old)
        app.index.add_probe(
            Probe(unit_id=u_old.id, unit_version=u_old.version, question="What port?", answer="UDP 51820")
        )

        # Mark chunks already consolidated so catchup jumps straight to final pass (briefs + probes + rehearsal).
        all_ch = [c.id for c in app.index.all_chunks()]
        app.index.mark_chunks_consolidated(all_ch)

        client = TestClient(create_app(app))
        h_a = {"Authorization": f"Bearer {admin_key}"}
        start = client.post(
            "/api/jobs/start",
            json={"mode": "catchup", "briefs_at_end": True, "rehearsal_at_end": True},
            headers=h_a,
        )
        assert start.status_code == 200
        for _ in range(120):
            cur = client.get("/api/jobs/current", headers=h_a).json()
            if cur["state"] == "idle":
                break
            time.sleep(0.05)

        final = client.get("/api/jobs/current", headers=h_a).json()
        assert final["state"] == "idle"
        assert final["last_status"] == "ok"
        assert final["stage_total"] == 0
        assert final["percent"] == 100.0

        assert snaps_by_purpose["brief"]
        assert any(
            s["stage"] == "briefs" and s["stage_total"] >= 2 and s["stage_unit"] == "briefs"
            for s in snaps_by_purpose["brief"]
        )
        assert snaps_by_purpose["probe"]
        assert any(
            s["stage"] == "probes" and s["stage_total"] >= 2 and s["stage_unit"] == "probes"
            for s in snaps_by_purpose["probe"]
        )
        assert snaps_by_purpose["judge"]
        assert any(
            s["stage"] == "rehearse" and s["stage_total"] >= 1 and s["stage_unit"] == "probes"
            for s in snaps_by_purpose["judge"]
        )
    finally:
        app.close()


def test_foreground_rest_ingest_tracks_progress_and_scan_events(tmp_path: Path) -> None:
    app, _reader_key, admin_key, _cfg_path = _make_app_with_keys(tmp_path)
    try:
        vault = tmp_path / "vault"
        (vault / "ops" / "reference" / "fresh_note.md").write_text(
            "# Fresh Note\n\nNew content to trigger live wake progress via synchronous POST /api/ingest.\n",
            encoding="utf-8",
        )

        orig_embed = app.embedder.embed
        seen_during_rest: list[dict[str, Any]] = []

        def _spy_embed(texts: Any) -> Any:
            seen_during_rest.append(app.jobs.snapshot())
            return orig_embed(texts)

        app.embedder.embed = _spy_embed  # type: ignore[method-assign]
        client = TestClient(create_app(app))
        h_a = {"Authorization": f"Bearer {admin_key}"}

        resp = client.post("/api/ingest", headers=h_a)
        assert resp.status_code == 200
        assert resp.json()["docs_added"] == 1
        assert any(s["state"] == "running" and s["kind"] == "wake" for s in seen_during_rest)

        after = client.get("/api/jobs/current", headers=h_a).json()
        assert after["state"] == "idle"
        assert after["last_status"] == "ok"

        # Direct run_wake with CLI progress callback emits scan + wake stages.
        stages: list[str] = []
        (vault / "ops" / "reference" / "cli_prog.md").write_text("# CLI Prog\n\nHello progress.\n", encoding="utf-8")
        app.embedder.embed = orig_embed  # type: ignore[method-assign]
        run_wake(app, progress=lambda st, _d, _t, _m: stages.append(st))
        assert "scan" in stages
        assert "wake" in stages
    finally:
        app.close()
