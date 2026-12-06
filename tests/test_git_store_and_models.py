"""Tests for Phase 2 Task 1: GitStore, Phase 2 models, config, and SQLite tables."""

from __future__ import annotations

from pathlib import Path

from alexandria.app import App
from alexandria.config import Config
from alexandria.model import Change, ChangeStatus, KnowledgeUnit, Op, Probe, SourceRef, UnitKind, UnitStatus
from alexandria.store.git_store import GitStore


def test_git_store_write_read_commit_and_history(tmp_path: Path) -> None:
    store = GitStore(tmp_path / "distilled")
    store.init()
    assert store.versioned is True

    unit = KnowledgeUnit(
        id="ku_01",
        kind=UnitKind.FACT,
        title="Deploy Freeze",
        body="No billing deploys after 14:00 UTC on Fridays.",
        subject="ops",
        topics=["deploy"],
        sources=[SourceRef(doc_id="doc_1", doc_hash="abc", uri="ops/reference/deploy.md", quote="No billing deploys")],
        status=UnitStatus.ACTIVE,
        generated_by="qwen3:8b",
    )
    path = store.write(unit)
    sha1 = store.commit("Add deploy freeze", [path])
    assert sha1 is not None

    loaded = GitStore.read(path)
    assert loaded.id == "ku_01"
    assert loaded.body == unit.body
    assert loaded.sources[0].quote == "No billing deploys"

    unit_v2 = unit.model_copy(update={"version": 2, "body": "No billing deploys after 13:00 UTC on Fridays."})
    store.write(unit_v2)
    sha2 = store.commit("Update deploy freeze")
    assert sha2 is not None and sha2 != sha1
    hist = store.history(unit_v2)
    assert len(hist) == 2
    assert hist[0]["message"] == "Update deploy freeze"


def test_app_save_unit_and_reindex_rebuilds_from_git(tmp_path: Path) -> None:
    cfg = Config(name="Test", data_dir=str(tmp_path / "data"))
    cfg.config_dir = tmp_path
    app = App(cfg)

    u = KnowledgeUnit(
        id="ku_git",
        kind=UnitKind.LESSON,
        title="Always verify backups",
        body="Verify checksums before deleting old copies.",
        subject="ops",
        status=UnitStatus.ACTIVE,
    )
    app.save_unit(u)
    app.git_store.commit("Save lesson")

    # Wipe SQLite DB completely and re-open App + reindex -> Layer 2 rebuilt from git!
    app.close()
    (tmp_path / "data" / "index.db").unlink()
    app2 = App(cfg)
    assert app2.index.get_unit("ku_git") is None
    counts = app2.reindex()
    assert counts["units"] == 1
    rebuilt = app2.index.get_unit("ku_git")
    assert rebuilt is not None
    assert rebuilt.title == "Always verify backups"

    # Exercise changes + probes tables
    chg = Change(run_id="run_1", op=Op.ADD, unit=rebuilt, status=ChangeStatus.PENDING)
    app2.index.save_change(chg)
    assert app2.index.get_change(chg.id) is not None
    pr = Probe(unit_id=rebuilt.id, unit_version=1, question="How do we verify backups?", answer="Verify checksums.")
    app2.index.add_probe(pr)
    assert app2.index.probe_for_unit(rebuilt.id) is not None
    app2.close()
