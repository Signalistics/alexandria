"""Application container: ties config, SQLite index, VectorStore, embedder, LLM router, and OS lock."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import Config, load_config
from .errors import StoreError
from .jobs import JobManager
from .llm.router import LLM, LLMRouter
from .model import Caller, KnowledgeUnit, LintIssue
from .security.acl import visible
from .security.auth import AuthResolver
from .store.embed import Embedder, build_embedder
from .store.git_store import GitStore
from .store.index import Index
from .store.rerank import Reranker, build_reranker
from .store.vectors import (
    VectorPoint,
    VectorStore,
    build_vector_store,
    chunk_payload,
    unit_payload,
)
from .webhooks import WebhookDispatcher

if TYPE_CHECKING:
    from .jobs import JobControl

_REINDEX_SLICE = 64


class App:
    """Single-process service container shared across CLI, REST, MCP, and scheduler."""

    def __init__(
        self,
        cfg: Config,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        vectors: VectorStore | None = None,
        llm: LLM | None = None,
    ) -> None:
        self.cfg = cfg
        self.data_dir = cfg.resolved_data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.git_store = GitStore(self.data_dir / "distilled")
        self.git_store.init()
        self.index = Index(self.data_dir / "index.db")
        self.embedder: Embedder = embedder or build_embedder(cfg.embedding)
        self.reranker: Reranker = reranker or build_reranker(cfg.reranker)
        self.vectors: VectorStore = vectors or build_vector_store(cfg.vector_store, self.index)
        self.llm: LLM = llm or LLMRouter(cfg.llm, index=self.index)
        self.auth = AuthResolver(cfg.auth)
        self._lock_path = self.data_dir / "alexandria.lock"
        self._sleep_lock_path = self.data_dir / "alexandria-sleep.lock"
        self._wake_lock_path = self.data_dir / "alexandria-wake.lock"
        self.jobs = JobManager(self)
        self.webhooks = WebhookDispatcher(self)
        # Sweep any orphaned `running` sleep_runs from a prior crash/restart if no sleep process is live.
        try:
            with self.sleep_lock(blocking=False):
                self.index.mark_orphaned_sleep_runs()
        except StoreError:
            pass

    def reload_llm(self) -> None:
        """Rebuild the live LLMRouter after config edits without closing in-flight HTTP streams."""
        if isinstance(self.llm, LLMRouter):
            old = self.llm
            self.llm = LLMRouter(self.cfg.llm, index=self.index)
            old.retire()

    def close(self) -> None:
        self.jobs.shutdown()
        self.webhooks.close()
        for comp in (self.llm, self.embedder, self.reranker):
            close_fn = getattr(comp, "close", None)
            if callable(close_fn):
                close_fn()
        self.index.close()

    @contextmanager
    def _file_lock(self, path: Path, *, blocking: bool = True, busy_msg: str) -> Iterator[None]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            import fcntl

            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            try:
                fcntl.flock(fd, flags)
            except BlockingIOError as e:
                raise StoreError(busy_msg) from e
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    @contextmanager
    def lock(self, *, blocking: bool = True) -> Iterator[None]:
        """Short-lived cross-process OS lock serializing SQLite/GitStore mutations."""
        with self._file_lock(
            self._lock_path,
            blocking=blocking,
            busy_msg="another Alexandria write operation holds the lock",
        ):
            yield

    @contextmanager
    def sleep_lock(self, *, blocking: bool = True) -> Iterator[None]:
        """Cross-process OS lock serializing background sleep/catchup runs without blocking review actions."""
        with self._file_lock(
            self._sleep_lock_path,
            blocking=blocking,
            busy_msg="another Alexandria sleep process holds the lock",
        ):
            yield

    @contextmanager
    def wake_lock(self, *, blocking: bool = True) -> Iterator[None]:
        """Cross-process OS lock serializing wake ingest passes without blocking review actions during I/O."""
        with self._file_lock(
            self._wake_lock_path,
            blocking=blocking,
            busy_msg="another Alexandria wake process holds the lock",
        ):
            yield

    def visible_lint_issues(
        self,
        caller: Caller,
        *,
        source: str | None = None,
        subject: str | None = None,
        check: str | None = None,
    ) -> list[LintIssue]:
        """Return only vault-lint issues belonging to sources visible to `caller`."""
        visible_sources = {s.name for s in self.cfg.sources if visible(s.acl, caller.groups)}
        return [
            issue
            for issue in self.index.list_lint_issues(source=source, subject=subject, check=check)
            if issue.source in visible_sources
        ]

    def save_unit(self, unit: KnowledgeUnit) -> Path:
        """Persist a Layer 2 unit to the git store, SQLite index, and active VectorStore."""
        path = self.git_store.write(unit)
        vec = self.embedder.embed([unit.embed_text()])[0]
        if self.cfg.vector_store.backend != "sqlite":
            self.vectors.upsert([VectorPoint(id=unit.id, layer="unit", vector=vec, payload=unit_payload(unit))])
        self.index.upsert_unit(unit, vec)
        return path

    def reindex(
        self,
        *,
        control: JobControl | None = None,
        progress: Callable[[str, int, int, str], None] | None = None,
    ) -> dict[str, int]:
        """Reset the vector collection and rebuild Layer 2 from git + re-embed all chunks and units."""
        with self.wake_lock():
            if control is not None:
                control.check_pause_or_abort()
                control.report(stage="reindex", message="Syncing git store and resetting vector index…")
            if progress is not None:
                progress("reindex", 0, 0, "Syncing git store and resetting vector index…")

            with self.lock():
                self.vectors.reset()
                # Sync canonical git-backed distilled units into SQLite, pruning ghost units removed from git.
                git_units = list(self.git_store.iter_units())
                git_ids = {u.id for u in git_units}
                existing_by_id = {u.id: u for u in self.index.list_units()}
                for existing_id in existing_by_id:
                    if existing_id not in git_ids:
                        self.index.delete_unit(existing_id)

                doc_hashes = (
                    self.index.all_document_hashes() if any(u.id not in existing_by_id for u in git_units) else {}
                )
                for git_unit in git_units:
                    existing = existing_by_id.get(git_unit.id)
                    if existing is not None:
                        git_unit.dirty = existing.dirty
                        git_unit.dirty_reason = existing.dirty_reason
                    else:
                        # Recompute dirty flag against Layer 1 documents when rebuilding into a fresh DB.
                        doc_refs = [s for s in git_unit.sources if not s.doc_id.startswith(("signal:", "unit:"))]
                        git_unit.dirty = any(
                            (h := doc_hashes.get(s.doc_id)) is None or (bool(s.doc_hash) and h != s.doc_hash)
                            for s in doc_refs
                        )
                        if git_unit.dirty:
                            git_unit.dirty_reason = "source changed before reindex"
                    self.index.upsert_unit(git_unit, None)

                # Propagate dirty flags transitively across Layer 2 unit_dependencies and missing/retired premises.
                bad_premises = [
                    u.id for u in self.index.list_units() if u.dirty or u.status.value in ("superseded", "archived")
                ]
                bad_premises.extend(self.index.missing_dependency_targets())
                if bad_premises:
                    self.index.mark_units_dirty_cascade(bad_premises, include_seeds=False)

                chunks = self.index.all_chunks()
                units = self.index.list_units()

            total_items = len(chunks) + len(units)
            total_slices = (
                ((len(chunks) + _REINDEX_SLICE - 1) // _REINDEX_SLICE if chunks else 0)
                + ((len(units) + _REINDEX_SLICE - 1) // _REINDEX_SLICE if units else 0)
            )
            if control is not None:
                control.report(
                    stage="reindex",
                    chunks_done=0,
                    chunks_total=total_items,
                    batches_done=0,
                    batches_total=total_slices,
                    message=f"Reindexing {len(chunks)} chunks and {len(units)} units…",
                )
            if progress is not None:
                progress("reindex", 0, total_items, f"Reindexing {len(chunks)} chunks and {len(units)} units…")

            zero_vec = np.zeros(self.embedder.dimensions, dtype=np.float32)
            items_done = 0
            slices_done = 0

            if chunks:
                chunks_done = 0
                for i in range(0, len(chunks), _REINDEX_SLICE):
                    if control is not None:
                        control.check_pause_or_abort()
                    batch = chunks[i : i + _REINDEX_SLICE]
                    non_trace = [c for c in batch if c.connector != "traces"]
                    non_trace_vecs = self.embedder.embed([c.text for c in non_trace]) if non_trace else []
                    vec_iter = iter(non_trace_vecs)
                    pairs: list[tuple[str, np.ndarray]] = []
                    ext_points: list[VectorPoint] = []
                    for ch in batch:
                        if ch.connector == "traces":
                            pairs.append((ch.id, zero_vec))
                        else:
                            vec = next(vec_iter)
                            pairs.append((ch.id, vec))
                            if self.cfg.vector_store.backend != "sqlite":
                                ext_points.append(
                                    VectorPoint(id=ch.id, layer="chunk", vector=vec, payload=chunk_payload(ch))
                                )
                    with self.lock():
                        self.index.update_chunk_embeddings(pairs)
                        if ext_points:
                            self.vectors.upsert(ext_points)
                    chunks_done += len(batch)
                    items_done += len(batch)
                    slices_done += 1
                    msg = f"Reindexing chunks: {chunks_done}/{len(chunks)}"
                    if control is not None:
                        control.add_chunks_done(len(batch))
                        control.report(
                            stage="reindex",
                            batches_done=slices_done,
                            batches_total=total_slices,
                            message=msg,
                        )
                    if progress is not None:
                        progress("reindex", items_done, total_items, msg)

            if units:
                units_done = 0
                for i in range(0, len(units), _REINDEX_SLICE):
                    if control is not None:
                        control.check_pause_or_abort()
                    batch = units[i : i + _REINDEX_SLICE]
                    uvecs = self.embedder.embed([u.embed_text() for u in batch])
                    upairs = [(u.id, vec) for u, vec in zip(batch, uvecs, strict=True)]
                    ext_upoints = (
                        [
                            VectorPoint(id=u.id, layer="unit", vector=vec, payload=unit_payload(u))
                            for u, vec in zip(batch, uvecs, strict=True)
                        ]
                        if self.cfg.vector_store.backend != "sqlite"
                        else []
                    )
                    with self.lock():
                        self.index.update_unit_embeddings(upairs)
                        if ext_upoints:
                            self.vectors.upsert(ext_upoints)
                    units_done += len(batch)
                    items_done += len(batch)
                    slices_done += 1
                    msg = f"Reindexing units: {units_done}/{len(units)}"
                    if control is not None:
                        control.add_chunks_done(len(batch))
                        control.report(
                            stage="reindex",
                            batches_done=slices_done,
                            batches_total=total_slices,
                            message=msg,
                        )
                    if progress is not None:
                        progress("reindex", items_done, total_items, msg)

            return {"chunks": len(chunks), "units": len(units)}

    def doctor(self) -> dict[str, Any]:
        """Admin/operator health report for config, sources, data dir, and index."""
        sources_report = []
        for src in self.cfg.sources:
            resolved = self.cfg.resolve_path(src.path) if src.path else None
            sources_report.append(
                {
                    "name": src.name,
                    "type": src.type,
                    "path": str(resolved) if resolved else "",
                    "exists": bool(resolved and resolved.exists()),
                    "acl": src.acl,
                }
            )
        return {
            "name": self.cfg.name,
            "data_dir": str(self.data_dir),
            "embedding_provider": self.cfg.embedding.provider,
            "vector_backend": self.cfg.vector_store.backend,
            "auth_mode": self.cfg.auth.mode,
            "sources": sources_report,
            "index": self.index.stats(),
        }


def find_config(config_path: Path | None = None, *, root: Path | None = None) -> Path:
    if config_path is not None:
        return config_path.resolve()
    env = os.environ.get("ALEXANDRIA_CONFIG", "").strip()
    if env:
        return Path(os.path.expanduser(env)).resolve()
    base = (root or Path.cwd()).resolve()
    for name in ("alexandria.yaml", "alexandria.yml"):
        candidate = base / name
        if candidate.exists():
            return candidate
    return base / "alexandria.yaml"


def open_app(config_path: Path | None = None, *, root: Path | None = None) -> App:
    cfg = load_config(find_config(config_path, root=root))
    return App(cfg)
