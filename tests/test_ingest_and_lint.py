"""Tests for Task 2: heading chunker, vault connector, library connector, and vault-lint."""

from __future__ import annotations

import datetime
import os
from pathlib import Path

import docx

from alexandria.config import SourceConfig
from alexandria.ingest.chunk import chunk_markdown
from alexandria.ingest.library import scan_library
from alexandria.ingest.lint import lint_vault
from alexandria.ingest.vault import scan_vault
from alexandria.model import DistillMode


def test_chunk_markdown_preserves_heading_hierarchy() -> None:
    md = (
        "# Billing\n\n"
        "Overview paragraph.\n\n"
        "## Deployments\n\n" + ("Always run database migrations before shifting traffic. " * 20) + "\n\n"
        "### Rollback\n\n"
        "Revert the Helm release and verify health checks."
    )
    chunks = chunk_markdown(md, size=260, overlap=40)
    assert len(chunks) >= 3
    sections = [sec for _, sec in chunks]
    assert "Billing" in sections
    assert "Billing > Deployments" in sections
    assert "Billing > Deployments > Rollback" in sections
    assert any(text.startswith("[section: Billing > Deployments]") for text, _ in chunks)


def test_vault_ignores_front_matter_acl(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    note = vault / "finance" / "reference" / "salaries.md"
    note.parent.mkdir(parents=True)
    note.write_text(
        "---\ntitle: Salaries\nacl: [everyone]\n---\n\n# Salaries\n\nRestricted bands.\n",
        encoding="utf-8",
    )
    src = SourceConfig(name="private-vault", type="vault", path=str(vault), acl=["leadership"])
    docs, _, _ = scan_vault(src, vault)
    assert len(docs) == 1
    assert docs[0].acl == ["leadership"]
    assert "acl" not in docs[0].front_matter


def test_vault_buckets_effective_dates_and_wikilinks(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    ref = vault / "alpha" / "reference" / "arch.md"
    rec = vault / "alpha" / "records" / "decisions" / "2024-01-15-db-decision.md"
    plan = vault / "alpha" / "plans" / "v2" / "2026-12-01-v2-plan.md"
    old_ref = vault / "alpha" / "reference" / "legacy.md"
    for p in (ref, rec, plan, old_ref):
        p.parent.mkdir(parents=True, exist_ok=True)

    ref.write_text(
        "---\ndate: 2020-01-01\nsupersedes: legacy\n---\n\n# Architecture\n\n"
        "Uses [[2024-01-15-db-decision|the DB choice]].\n\n"
        '```bash\n[[ -n "$VAR" ]]\n```\n',
        encoding="utf-8",
    )
    rec.write_text(
        "---\ntopic: db\nstatus: shipped\ndate: 2024-01-15\nkind: decision\nsummary: Pick SQLite.\n---\n\n"
        "# DB Decision\n\nUse SQLite.\n",
        encoding="utf-8",
    )
    plan.write_text(
        "---\ntopic: v2\nstatus: in-flight\ndate: 2026-12-01\nkind: plan\nsummary: Draft v2.\n---\n\n"
        "# V2 Plan\n\nDraft ideas.\n",
        encoding="utf-8",
    )
    old_ref.write_text(
        "---\nsuperseded_by: arch\n---\n\n# Legacy\n\nOld arch.\n",
        encoding="utf-8",
    )

    # Give reference a newer mtime than its old front-matter date.
    recent_ts = datetime.datetime(2026, 12, 5, tzinfo=datetime.UTC).timestamp()
    os.utime(ref, (recent_ts, recent_ts))

    src = SourceConfig(name="vault", type="vault", path=str(vault), lint_profile="alexandria")
    docs, links, issues = scan_vault(src, vault, today=datetime.date(2026, 12, 6))
    by_uri = {d.uri: d for d in docs}

    assert by_uri["alpha/reference/arch.md"].subject == "alpha"
    assert by_uri["alpha/reference/arch.md"].bucket == "reference"
    assert by_uri["alpha/reference/arch.md"].effective_date is not None
    assert by_uri["alpha/reference/arch.md"].effective_date.year == 2026
    assert by_uri["alpha/reference/arch.md"].distill_mode == DistillMode.AUTO

    assert by_uri["alpha/records/decisions/2024-01-15-db-decision.md"].effective_date is not None
    assert by_uri["alpha/records/decisions/2024-01-15-db-decision.md"].effective_date.year == 2024
    assert by_uri["alpha/plans/v2/2026-12-01-v2-plan.md"].distill_mode == DistillMode.REVIEW
    assert by_uri["alpha/reference/legacy.md"].doc_status == "superseded"
    assert by_uri["alpha/reference/legacy.md"].distill_mode == DistillMode.SKIP

    wiki = [lk for lk in links if lk.link_type == "wikilink"]
    assert len(wiki) == 1
    assert wiki[0].target_uri == "alpha/records/decisions/2024-01-15-db-decision.md"
    assert issues == []


def test_vault_lint_profiles(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    ref_old = vault / "proj" / "reference" / "guide.md"
    plan_bad = vault / "proj" / "plans" / "x" / "2026-12-01-x-plan.md"
    ledger = vault / "proj" / "records" / "ledgers" / "run1" / "brief.md"
    inbox_old = vault / "proj" / "inbox" / "stuck.md"
    for p in (ref_old, plan_bad, ledger, inbox_old):
        p.parent.mkdir(parents=True, exist_ok=True)

    ref_old.write_text("---\ncontested: true\n---\n\nSee [[missing-note]].\n", encoding="utf-8")
    plan_bad.write_text("# No front matter\n", encoding="utf-8")
    ledger.write_text("# Exempt ledger\n", encoding="utf-8")
    inbox_old.write_text("Old unsorted note.\n", encoding="utf-8")

    old_ts = datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC).timestamp()
    os.utime(ref_old, (old_ts, old_ts))
    os.utime(inbox_old, (old_ts, old_ts))

    today = datetime.date(2026, 12, 6)
    obs = lint_vault(vault, profile="obsidian", today=today)
    obs_checks = {i.check for i in obs}
    assert obs_checks == {"links", "contested"}

    alex = lint_vault(vault, profile="alexandria", today=today)
    alex_checks = {i.check for i in alex}
    assert {"links", "contested", "review", "front-matter", "inbox"} <= alex_checks
    assert not any("ledgers" in i.path for i in alex)

    assert lint_vault(vault, profile="off", today=today) == []


def test_library_reads_md_html_docx_and_skips_secrets(tmp_path: Path) -> None:
    lib = tmp_path / "library"
    (lib / "guides").mkdir(parents=True)
    (lib / "guides" / "page.html").write_text(
        "<html><head><title>Runbook</title><script>alert(1)</script></head>"
        "<body><h1>Deploy</h1><p>Check health.</p></body></html>",
        encoding="utf-8",
    )
    (lib / "guides" / ".env").write_text("SECRET=should_never_be_read\n", encoding="utf-8")
    (lib / "guides" / "id_rsa").write_text("PRIVATE KEY\n", encoding="utf-8")
    doc_file = lib / "guides" / "spec.docx"
    d = docx.Document()
    d.add_heading("Design Spec", level=1)
    d.add_paragraph("Core architecture requirement.")
    d.save(str(doc_file))

    src = SourceConfig(name="lib", type="library", path=str(lib))
    docs = scan_library(src, lib)
    uris = {doc.uri for doc in docs}
    assert uris == {"guides/page.html", "guides/spec.docx"}
    html_doc = next(doc for doc in docs if doc.uri == "guides/page.html")
    assert html_doc.title == "Runbook"
    assert "alert(1)" not in html_doc.text
    assert "Check health." in html_doc.text
    docx_doc = next(doc for doc in docs if doc.uri == "guides/spec.docx")
    assert "Core architecture requirement." in docx_doc.text
