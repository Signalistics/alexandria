"""Wake pipeline: incremental, zero-LLM sync, secret scrub, batched chunk/embed, links, lint, dirty propagation."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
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
    from ..jobs import JobControl

_EMBED_BATCH_CHUNKS = 256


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
    """Scrub secrets out of text, title, front matter, and metadata BEFORE hashing/chunking/storing."""
    clean_text, n_text = scrub(doc.text)
    clean_title, n_title = scrub(doc.title)
    clean_fm, n_fm = scrub_mapping(doc.front_matter)
    clean_meta, n_meta = scrub_mapping(doc.metadata)
    total = n_text + n_title + n_fm + n_meta
    if total == 0:
        return doc, 0
    return (
        doc.model_copy(
            update={
                "text": clean_text,
                "title": clean_title,
                "front_matter": clean_fm,
                "metadata": clean_meta,
            }
        ),
        total,
    )


def _build_chunks_for_doc(app: App, clean_doc: RawDocument, report: WakeReport) -> list[Chunk]:
    """Chunk one scrubbed document and run prompt-injection detection across title, author, and body."""
    raw_chunks = chunk_markdown(
        clean_doc.text,
        size=app.cfg.chunking.size,
        overlap=app.cfg.chunking.overlap,
    )
    meta_suspicious = suspicious(f"{clean_doc.title}\n{clean_doc.author or ''}")
    chunks: list[Chunk] = []
    for ord_idx, (chunk_text, section) in enumerate(raw_chunks):
        is_suspicious = meta_suspicious or suspicious(chunk_text)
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
    return chunks


def _commit_doc_batch(
    app: App,
    batch: list[tuple[RawDocument, list[Chunk]]],
    report: WakeReport,
    *,
    acquire_lock: bool = True,
) -> None:
    """Embed non-trace chunks in one batched pass, upsert external vectors, and persist to SQLite."""
    if not batch:
        return
    non_trace_texts: list[str] = []
    for doc, chunks in batch:
        if doc.connector != "traces":
            non_trace_texts.extend(c.text for c in chunks)

    embedded_all = app.embedder.embed(non_trace_texts) if non_trace_texts else []
    offset = 0
    zero_vec = np.zeros(app.embedder.dimensions, dtype=np.float32)

    external_upserts: list[VectorPoint] = []
    per_doc_vecs: list[tuple[RawDocument, list[Chunk], list[np.ndarray]]] = []
    for doc, chunks in batch:
        if not chunks:
            vecs: list[np.ndarray] = []
        elif doc.connector == "traces":
            vecs = [zero_vec for _ in chunks]
        else:
            vecs = embedded_all[offset : offset + len(chunks)]
            offset += len(chunks)
            if app.cfg.vector_store.backend != "sqlite":
                external_upserts.extend(
                    VectorPoint(id=c.id, layer="chunk", vector=v, payload=chunk_payload(c))
                    for c, v in zip(chunks, vecs, strict=True)
                )
        per_doc_vecs.append((doc, chunks, vecs))

    # Upsert external vectors BEFORE advancing documents.content_hash in SQLite so transient
    # vector-store errors never leave a document marked up-to-date while missing its vectors.
    lock_ctx = app.lock() if acquire_lock else nullcontext()
    with lock_ctx:
        if external_upserts:
            app.vectors.upsert(external_upserts)

        removed_external: list[str] = []
        for doc, chunks, vecs in per_doc_vecs:
            old_chunk_ids = app.index.replace_doc_chunks(doc.id, chunks, vecs)
            if doc.connector != "traces" and app.cfg.vector_store.backend != "sqlite":
                new_ids = {c.id for c in chunks}
                removed_external.extend(cid for cid in old_chunk_ids if cid not in new_ids)
            app.index.upsert_document(doc)
            report.chunks_written += len(chunks)

        if removed_external:
            app.vectors.delete("chunk", removed_external)


def _ingest_document(app: App, clean_doc: RawDocument, report: WakeReport) -> None:
    """Ingest a single already-scrubbed document (callers already hold `app.lock()`)."""
    chunks = _build_chunks_for_doc(app, clean_doc, report)
    _commit_doc_batch(app, [(clean_doc, chunks)], report, acquire_lock=False)


def run_wake(
    app: App,
    *,
    sources: Sequence[str] | None = None,
    control: JobControl | None = None,
) -> WakeReport:
    """Sync all (or selected) Layer 1 sources into the index, never mutating source files."""
    report = WakeReport()
    wanted = set(sources) if sources else None

    with app.wake_lock():
        for src in app.cfg.sources:
            if control is not None:
                control.check_pause_or_abort()
            if wanted is not None and src.name not in wanted:
                continue
            if not src.path:
                continue
            root = app.cfg.resolve_path(src.path)
            if not root.exists():
                report.errors.append(f"source {src.name!r}: path does not exist: {root}")
                continue
            if control is not None:
                control.report(stage="wake", message=f"Scanning {src.name}…")

            active_skipped_ids: set[str] = set()
            if src.type == "vault":
                docs, links, issues = scan_vault(src, root)
                with app.lock():
                    app.index.replace_lint_issues(src.name, issues)
                report.lint_issues += len(issues)
            elif src.type == "library":
                docs, links = scan_library(src, root), []
            elif src.type == "traces":
                docs, active_skipped_ids = scan_traces(src, root, app.cfg.traces)
                links = []
            else:
                continue

            existing_hashes = app.index.document_hashes(src.name)
            seen_ids: set[str] = set(active_skipped_ids)
            pending_batch: list[tuple[RawDocument, list[Chunk]]] = []
            pending_chunk_count = 0
            updated_hashes: list[tuple[str, str]] = []

            for doc in docs:
                if control is not None:
                    control.check_pause_or_abort()
                seen_ids.add(doc.id)
                clean_doc, redacted = _scrub_document(doc)
                cur_hash = clean_doc.content_hash
                prev_hash = existing_hashes.get(clean_doc.id)
                if prev_hash == cur_hash:
                    report.docs_unchanged += 1
                    continue

                # Fast path: if only `distill_mode` policy changed, update metadata without re-embedding!
                if prev_hash is not None:
                    with app.lock():
                        fast_ok = app.index.update_doc_distill_mode_if_text_unchanged(clean_doc)
                    if fast_ok:
                        report.docs_updated += 1
                        continue

                report.secrets_redacted += redacted
                chunks = _build_chunks_for_doc(app, clean_doc, report)
                pending_batch.append((clean_doc, chunks))
                pending_chunk_count += len(chunks) if clean_doc.connector != "traces" else 0
                if prev_hash is None:
                    report.docs_added += 1
                else:
                    report.docs_updated += 1
                    updated_hashes.append((clean_doc.id, cur_hash))

                if pending_chunk_count >= _EMBED_BATCH_CHUNKS or len(pending_batch) >= 64:
                    _commit_doc_batch(app, pending_batch, report)
                    if control is not None:
                        control.report(
                            stage="wake",
                            message=f"Syncing {src.name}: +{report.docs_added} added, ~{report.docs_updated} updated",
                        )
                    pending_batch.clear()
                    pending_chunk_count = 0

            if pending_batch:
                _commit_doc_batch(app, pending_batch, report)

            deleted_ids = set(existing_hashes) - seen_ids
            if updated_hashes or deleted_ids or src.type == "vault":
                with app.lock():
                    for doc_id, new_hash in updated_hashes:
                        dirty = app.index.mark_units_dirty_for_doc(doc_id, new_hash=new_hash)
                        if dirty:
                            app.vectors.set_units_dirty(dirty, dirty=True)
                            report.dirty_units_marked += len(dirty)

                    # Handle deleted source documents: remove chunks + mark citing Layer 2 units dirty.
                    for deleted_id in deleted_ids:
                        removed_chunks = app.index.mark_document_deleted(deleted_id)
                        if removed_chunks and app.cfg.vector_store.backend != "sqlite":
                            app.vectors.delete("chunk", removed_chunks)
                        dirty = app.index.mark_units_dirty_for_doc(deleted_id, new_hash=None)
                        if dirty:
                            app.vectors.set_units_dirty(dirty, dirty=True)
                            report.dirty_units_marked += len(dirty)
                        report.docs_deleted += 1

                    if src.type == "vault":
                        app.index.replace_source_links(src.name, links)

            report.sources_synced += 1

    return report
