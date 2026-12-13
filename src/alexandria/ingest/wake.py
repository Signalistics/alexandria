"""Wake pipeline: incremental, zero-LLM sync, secret scrub, batched chunk/embed, links, lint, dirty propagation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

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
_EMBED_SLICE_CHUNKS = 64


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
    control: JobControl | None = None,
    on_chunks_done: Callable[[int], None] | None = None,
) -> None:
    """Embed non-trace chunks in bounded slices, upsert external vectors, and persist to SQLite."""
    if not batch:
        return
    non_trace_texts: list[str] = []
    trace_chunk_count = 0
    for doc, chunks in batch:
        if doc.connector != "traces":
            non_trace_texts.extend(c.text for c in chunks)
        else:
            trace_chunk_count += len(chunks)

    embedded_all: list[np.ndarray] = []
    if non_trace_texts:
        for start in range(0, len(non_trace_texts), _EMBED_SLICE_CHUNKS):
            if control is not None:
                control.check_pause_or_abort()
            sub = non_trace_texts[start : start + _EMBED_SLICE_CHUNKS]
            embedded_all.extend(app.embedder.embed(sub))
            if control is not None:
                control.add_chunks_done(len(sub))
            if on_chunks_done is not None:
                on_chunks_done(len(sub))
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

    if trace_chunk_count > 0:
        if control is not None:
            control.add_chunks_done(trace_chunk_count)
        if on_chunks_done is not None:
            on_chunks_done(trace_chunk_count)


def _ingest_document(app: App, clean_doc: RawDocument, report: WakeReport) -> None:
    """Ingest a single already-scrubbed document (callers already hold `app.lock()`)."""
    chunks = _build_chunks_for_doc(app, clean_doc, report)
    _commit_doc_batch(app, [(clean_doc, chunks)], report, acquire_lock=False)


def run_wake(
    app: App,
    *,
    sources: Sequence[str] | None = None,
    control: JobControl | None = None,
    progress: Callable[[str, int, int, str], None] | None = None,
) -> WakeReport:
    """Sync all (or selected) Layer 1 sources into the index, never mutating source files."""
    report = WakeReport()
    wanted = set(sources) if sources else None

    with app.wake_lock():
        planned_sources: list[
            tuple[
                Any,
                list[tuple[RawDocument, list[Chunk], bool]],
                set[str],
                list[Any],
            ]
        ] = []
        total_docs_planned = 0
        total_chunks_planned = 0

        # Phase 1: fast scan, diff, scrub, and chunk so we know exact doc/chunk totals upfront.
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
                control.report(
                    stage="scan",
                    stage_done=0,
                    stage_total=0,
                    stage_unit="files",
                    message=f"Scanning {src.name}…",
                )
            if progress is not None:
                progress("scan", 0, 0, f"Scanning {src.name}…")

            def _scan_cb(done: int, total: int, _rel: str, *, _src_name: str = src.name) -> None:
                if control is not None:
                    control.check_pause_or_abort()
                    control.report(
                        stage="scan",
                        stage_done=done,
                        stage_total=total,
                        stage_unit="files",
                        message=f"Scanning {_src_name}: {done}/{total} files…",
                    )
                if progress is not None:
                    progress("scan", done, total, f"Scanning {_src_name}: {done}/{total} files")

            active_skipped_ids: set[str] = set()
            if src.type == "vault":
                docs, links, issues = scan_vault(src, root, on_progress=_scan_cb if (control or progress) else None)
                with app.lock():
                    app.index.replace_lint_issues(src.name, issues)
                report.lint_issues += len(issues)
            elif src.type == "library":
                docs, links = scan_library(src, root, on_progress=_scan_cb if (control or progress) else None), []
            elif src.type == "traces":
                docs, active_skipped_ids = scan_traces(
                    src, root, app.cfg.traces, on_progress=_scan_cb if (control or progress) else None
                )
                links = []
            else:
                continue

            existing_hashes = app.index.document_hashes(src.name)
            seen_ids: set[str] = set(active_skipped_ids)
            to_commit: list[tuple[RawDocument, list[Chunk], bool]] = []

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
                to_commit.append((clean_doc, chunks, prev_hash is not None))
                total_chunks_planned += len(chunks)

            total_docs_planned += len(to_commit)
            deleted_ids = set(existing_hashes) - seen_ids
            planned_sources.append((src, to_commit, deleted_ids, links))

        if total_docs_planned > 0:
            if control is not None:
                control.report(
                    stage="wake",
                    stage_done=0,
                    stage_total=0,
                    stage_unit="",
                    chunks_done=0,
                    chunks_total=total_chunks_planned,
                    batches_done=0,
                    batches_total=total_docs_planned,
                    message=f"Indexing {total_docs_planned} docs ({total_chunks_planned} chunks)…",
                )
            if progress is not None:
                progress(
                    "wake",
                    0,
                    total_chunks_planned,
                    f"Indexing {total_docs_planned} docs ({total_chunks_planned} chunks)…",
                )

        # Phase 2: embed in bounded slices and commit per batch, updating progress continuously.
        docs_done_overall = 0
        chunks_done_overall = 0

        def _on_wake_chunks(delta: int, *, _src_name: str = "") -> None:
            nonlocal chunks_done_overall
            chunks_done_overall += delta
            if progress is not None:
                label = f"Indexing {_src_name}" if _src_name else "Indexing chunks"
                progress("wake", chunks_done_overall, total_chunks_planned, label)

        for src, to_commit, deleted_ids, links in planned_sources:
            pending_batch: list[tuple[RawDocument, list[Chunk]]] = []
            pending_meta: list[tuple[str, str, bool]] = []
            pending_chunk_count = 0
            updated_hashes: list[tuple[str, str]] = []
            src_docs_done = 0
            src_docs_total = len(to_commit)

            try:
                for idx, (clean_doc, chunks, is_update) in enumerate(to_commit):
                    if control is not None:
                        control.check_pause_or_abort()
                    pending_batch.append((clean_doc, chunks))
                    pending_meta.append((clean_doc.id, clean_doc.content_hash, is_update))
                    pending_chunk_count += len(chunks) if clean_doc.connector != "traces" else 0
                    is_last = idx == src_docs_total - 1
                    if is_last or pending_chunk_count >= _EMBED_BATCH_CHUNKS or len(pending_batch) >= 64:
                        _commit_doc_batch(
                            app,
                            pending_batch,
                            report,
                            control=control,
                            on_chunks_done=(lambda d, n=src.name: _on_wake_chunks(d, _src_name=n))
                            if progress is not None
                            else None,
                        )
                        for doc_id, cur_hash, was_update in pending_meta:
                            if was_update:
                                report.docs_updated += 1
                                updated_hashes.append((doc_id, cur_hash))
                            else:
                                report.docs_added += 1
                        batch_len = len(pending_batch)
                        src_docs_done += batch_len
                        docs_done_overall += batch_len
                        if control is not None:
                            control.report(
                                stage="wake",
                                batches_done=docs_done_overall,
                                batches_total=total_docs_planned,
                                message=(
                                    f"Syncing {src.name}: {src_docs_done}/{src_docs_total} docs "
                                    f"(+{report.docs_added} added, ~{report.docs_updated} updated)"
                                ),
                            )
                        pending_batch.clear()
                        pending_meta.clear()
                        pending_chunk_count = 0
            finally:
                if updated_hashes:
                    with app.lock():
                        for doc_id, new_hash in updated_hashes:
                            dirty = app.index.mark_units_dirty_for_doc(doc_id, new_hash=new_hash)
                            if dirty:
                                app.vectors.set_units_dirty(dirty, dirty=True)
                                report.dirty_units_marked += len(dirty)

            if deleted_ids or src.type == "vault":
                with app.lock():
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
