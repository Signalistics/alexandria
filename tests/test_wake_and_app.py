"""Tests for Task 4: wake sync, secret scrubbing, dirty propagation on edit/delete, reindex, lock."""

from __future__ import annotations

from pathlib import Path

import pytest

from alexandria.app import App
from alexandria.config import Config, SourceConfig
from alexandria.errors import StoreError
from alexandria.ingest.wake import run_wake
from alexandria.model import KnowledgeUnit, SourceRef, UnitKind, UnitStatus
from alexandria.store.search import hybrid_search


def _make_app(tmp_path: Path) -> tuple[App, Path]:
    vault = tmp_path / "vault"
    (vault / "ops" / "reference").mkdir(parents=True)
    cfg = Config(
        name="TestAlexandria",
        data_dir=str(tmp_path / "data"),
        sources=[
            SourceConfig(
                name="vault",
                type="vault",
                path=str(vault),
                lint_profile="obsidian",
            )
        ],
    )
    cfg.config_dir = tmp_path
    return App(cfg), vault


def test_wake_incremental_and_secret_scrub(tmp_path: Path) -> None:
    app, vault = _make_app(tmp_path)
    doc_path = vault / "ops" / "reference" / "deploy.md"
    doc_path.write_text(
        "# Deploy\n\nUse token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 to push.\n",
        encoding="utf-8",
    )

    rep1 = run_wake(app)
    assert rep1.docs_added == 1
    assert rep1.secrets_redacted == 1
    chunks = app.index.all_chunks()
    assert len(chunks) == 1
    assert "ghp_" not in chunks[0].text
    assert "[REDACTED:github-token]" in chunks[0].text

    # Unchanged on second wake
    rep2 = run_wake(app)
    assert rep2.docs_added == 0
    assert rep2.docs_unchanged == 1

    # Modified on third wake
    doc_path.write_text("# Deploy\n\nDeployments now require two approvals.\n", encoding="utf-8")
    rep3 = run_wake(app)
    assert rep3.docs_updated == 1
    assert "two approvals" in app.index.all_chunks()[0].text

    # Deleted on fourth wake
    doc_path.unlink()
    rep4 = run_wake(app)
    assert rep4.docs_deleted == 1
    assert app.index.all_chunks() == []
    app.close()


def test_wake_marks_dependent_units_dirty_on_edit_and_delete(tmp_path: Path) -> None:
    app, vault = _make_app(tmp_path)
    doc_path = vault / "ops" / "reference" / "billing.md"
    doc_path.write_text("# Billing\n\nBilling deploys run on Tuesdays.\n", encoding="utf-8")
    run_wake(app)

    docs = app.index.list_documents()
    assert len(docs) == 1
    doc = docs[0]

    # Attach a Layer 2 unit citing this document + a parent brief citing that unit.
    unit = KnowledgeUnit(
        id="ku_billing",
        kind=UnitKind.FACT,
        title="Billing deploy day",
        body="Billing deploys run on Tuesdays.",
        subject="ops",
        sources=[SourceRef(doc_id=doc.id, doc_hash=doc.content_hash, uri=doc.uri)],
        status=UnitStatus.ACTIVE,
    )
    brief = KnowledgeUnit(
        id="br_ops",
        kind=UnitKind.BRIEF,
        title="Ops brief",
        body="Billing deploys run on Tuesdays.",
        subject="ops",
        sources=[SourceRef(doc_id=f"unit:{unit.id}", doc_hash="v1", uri=f"unit:{unit.id}")],
        status=UnitStatus.ACTIVE,
    )
    app.index.upsert_unit(unit, app.embedder.embed([unit.embed_text()])[0])
    app.index.upsert_unit(brief, app.embedder.embed([brief.embed_text()])[0])

    # Edit canonical doc -> both unit and parent brief immediately become dirty and demoted.
    doc_path.write_text("# Billing\n\nBilling deploys run on Thursdays.\n", encoding="utf-8")
    rep = run_wake(app)
    assert rep.dirty_units_marked == 2

    u_after = app.index.get_unit("ku_billing")
    b_after = app.index.get_unit("br_ops")
    assert u_after is not None and u_after.dirty is True
    assert b_after is not None and b_after.dirty is True

    hits = hybrid_search(app.index, app.vectors, app.embedder, "billing deploys", ["everyone"], k=5)
    assert hits[0].layer == "chunk"
    assert "Thursdays" in hits[0].text

    # Reset dirty flag, then delete the canonical file -> dirty flag trips again.
    u_after.dirty = False
    app.index.upsert_unit(u_after, app.embedder.embed([u_after.embed_text()])[0])
    doc_path.unlink()
    rep_del = run_wake(app)
    assert rep_del.docs_deleted == 1
    assert rep_del.dirty_units_marked >= 1
    u_del = app.index.get_unit("ku_billing")
    assert u_del is not None and u_del.dirty is True
    app.close()


def test_reindex_rebuilds_vectors_and_lock_blocks_concurrent(tmp_path: Path) -> None:
    app, vault = _make_app(tmp_path)
    (vault / "ops" / "reference" / "net.md").write_text("# Net\n\nWireGuard runs on port 51820.\n", encoding="utf-8")
    run_wake(app)

    counts = app.reindex()
    assert counts["chunks"] == 1
    hits = hybrid_search(app.index, app.vectors, app.embedder, "WireGuard 51820", ["everyone"], k=3)
    assert len(hits) == 1

    with app.lock(blocking=False), pytest.raises(StoreError), app.lock(blocking=False):
        pass
    app.close()
