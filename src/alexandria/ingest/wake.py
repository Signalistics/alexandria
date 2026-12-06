"""Wake pipeline: incremental, zero-LLM sync, secret scrub, chunk, embed, links, lint, dirty propagation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..model import Chunk, RawDocument, sha256
from ..security.injection import suspicious
from ..security.scrub import scrub, scrub_mapping
from ..store.vectors import VectorPoint, chunk_payload
from .chunk import chunk_markdown
from .library import scan_library
from .traces import scan_traces
from .vault import scan_vault

if TYPE_CHECKING:
    from ..app import App


@dataclass
class WakeReport:
    sources_synced: int = 0
    docs_added: int = 0
    docs_updated: int = 0
    docs_unchanged: int = 0
    docs_deleted: int = 0
    chunks_written: int = 0
    secrets_redacted: int = 0
    injections_flagged: int = 0
    dirty_units_marked: int = 0
    lint_issues: int = 0
    errors: list[str] = field(default_factory=list)


def _scrub_document(doc: RawDocument) -> tuple[RawDocument, int]:
    """Scrub secrets from text, title, and front matter before hashing, chunking, or storing."""
    clean_text, n_text = scrub(doc.text)
    clean_title, n_title = scrub(doc.title)
    clean_fm, n_fm = scrub_mapping(doc.front_matter)
    total = n_text + n_title + n_fm
    if total == 0:
        return doc, 0
    return (
        doc.model_copy(update={"text": clean_text, "title": clean_title, "front_matter": clean_fm}),
        total,
    )


def _ingest_document(app: App, clean_doc: RawDocument, report: WakeReport) -> None:
    raw_chunks = chunk_markdown(
        clean_doc.text,
        size=app.cfg.chunking.size,
        overlap=app.cfg.chunking.overlap,
    )
    chunks: list[Chunk] = []
    for ord_idx, (chunk_text, section) in enumerate(raw_chunks):
        is_suspicious = suspicious(chunk_text)
        if is_suspicious:
            report.injections_flagged += 1
        cid = "ch_" + sha256(f"{clean_doc.id}\0{ord_idx}\0{chunk_text}")[:16]
        chunks.append(
            Chunk(
                id=cid,
                doc_id=clean_doc.id,
                ord=ord_idx,
                text=chunk_text,
                section=section,
                acl=list(clean_doc.acl),
                subject=clean_doc.subject,
                topic=clean_doc.topic,
                bucket=clean_doc.bucket,
                doc_title=clean_doc.title,
                doc_uri=clean_doc.uri,
                source=clean_doc.source,
                connector=clean_doc.connector,
                trust=clean_doc.trust,
                distill_mode=clean_doc.distill_mode,
                doc_status=clean_doc.doc_status,
                superseded_by=clean_doc.superseded_by,
                review_after=clean_doc.review_after,
                author=clean_doc.author,
                effective_date=clean_doc.effective_date,
                quarantine=is_suspicious,
            )
        )

    if not chunks:
        vecs = []
    elif clean_doc.connector == "traces":
        # Raw traces are permanently excluded from search; skip unnecessary neural embedding work.
        vecs = [np.zeros(app.embedder.dimensions, dtype=np.float32) for _ in chunks]
    else:
        vecs = app.embedder.embed([c.text for c in chunks])

    # Upsert external vectors BEFORE advancing documents.content_hash in SQLite so transient
    # vector-store errors never leave a document marked up-to-date while missing its vectors.
    if chunks and clean_doc.connector != "traces" and app.cfg.vector_store.backend != "sqlite":
        app.vectors.upsert(
            [
                VectorPoint(id=c.id, layer="chunk", vector=v, payload=chunk_payload(c))
                for c, v in zip(chunks, vecs, strict=True)
            ]
        )

    old_chunk_ids = app.index.replace_doc_chunks(clean_doc.id, chunks, vecs)
    new_chunk_ids = {c.id for c in chunks}
    removed_ids = [cid for cid in old_chunk_ids if cid not in new_chunk_ids]
    if removed_ids and app.cfg.vector_store.backend != "sqlite":
        app.vectors.delete("chunk", removed_ids)
    app.index.upsert_document(clean_doc)
    report.chunks_written += len(chunks)


def run_wake(app: App, *, sources: Sequence[str] | None = None) -> WakeReport:
    """Sync all (or selected) Layer 1 sources into the index, never mutating source files."""
    report = WakeReport()
    wanted = set(sources) if sources else None

    with app.lock():
        for src in app.cfg.sources:
            if wanted is not None and src.name not in wanted:
                continue
            if src.type not in ("vault", "library", "traces"):
                continue
            root = app.cfg.resolve_path(src.path)
            if not root.exists():
                report.errors.append(f"source {src.name!r} path does not exist: {root}")
                continue
            active_skipped_ids: set[str] = set()
            try:
                if src.type == "vault":
                    docs, links, issues = scan_vault(src, root)
                elif src.type == "traces":
                    docs, active_skipped_ids = scan_traces(src, root, app.cfg.traces)
                    links, issues = [], []
                else:
                    docs = scan_library(src, root)
                    links, issues = [], []
            except Exception as e:
                report.errors.append(f"source {src.name!r} scan failed: {e}")
                continue

            existing_hashes = app.index.document_hashes(src.name)
            seen_ids: set[str] = set(active_skipped_ids)

            for doc in docs:
                seen_ids.add(doc.id)
                clean_doc, redacted = _scrub_document(doc)
                prev_hash = existing_hashes.get(clean_doc.id)
                if prev_hash == clean_doc.content_hash:
                    report.docs_unchanged += 1
                    continue
                report.secrets_redacted += redacted
                _ingest_document(app, clean_doc, report)
                if prev_hash is None:
                    report.docs_added += 1
                else:
                    report.docs_updated += 1
                # Always check dependent Layer 2 units (covers both edits and delete->recreate).
                dirty = app.index.mark_units_dirty_for_doc(clean_doc.id, new_hash=clean_doc.content_hash)
                if dirty:
                    app.vectors.set_units_dirty(dirty, dirty=True)
                    report.dirty_units_marked += len(dirty)

            # Handle deleted documents
            for gone_id in set(existing_hashes) - seen_ids:
                deleted_chunk_ids = app.index.mark_document_deleted(gone_id)
                if deleted_chunk_ids:
                    app.vectors.delete("chunk", deleted_chunk_ids)
                dirty = app.index.mark_units_dirty_for_doc(gone_id, new_hash=None)
                if dirty:
                    app.vectors.set_units_dirty(dirty, dirty=True)
                    report.dirty_units_marked += len(dirty)
                report.docs_deleted += 1

            app.index.replace_source_links(src.name, links)
            app.index.replace_lint_issues(src.name, issues)
            report.lint_issues += len(issues)
            report.sources_synced += 1

    return report
