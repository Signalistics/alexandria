"""Application container: ties config, SQLite index, VectorStore, embedder, LLM router, and OS lock."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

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

    def reindex(self) -> dict[str, int]:
        """Reset the vector collection and rebuild Layer 2 from git + re-embed all chunks and units."""
        with self.lock():
            self.vectors.reset()
            # Sync canonical git-backed distilled units into SQLite, pruning ghost units removed from git.
            git_units = list(self.git_store.iter_units())
            git_ids = {u.id for u in git_units}
            existing_by_id = {u.id: u for u in self.index.list_units()}
            for existing_id in existing_by_id:
                if existing_id not in git_ids:
                    self.index.delete_unit(existing_id)

            doc_hashes = self.index.all_document_hashes() if any(u.id not in existing_by_id for u in git_units) else {}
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
            if chunks:
                embed_batch = 256
                for i in range(0, len(chunks), embed_batch):
                    batch = chunks[i : i + embed_batch]
                    vecs = self.embedder.embed([c.text for c in batch])
                    self.index.update_chunk_embeddings([(ch.id, vec) for ch, vec in zip(batch, vecs, strict=True)])
                    if self.cfg.vector_store.backend != "sqlite":
                        points = [
                            VectorPoint(id=ch.id, layer="chunk", vector=vec, payload=chunk_payload(ch))
                            for ch, vec in zip(batch, vecs, strict=True)
                        ]
                        self.vectors.upsert(points)

            units = self.index.list_units()
            if units:
                uvecs = self.embedder.embed([u.embed_text() for u in units])
                self.index.update_unit_embeddings([(u.id, vec) for u, vec in zip(units, uvecs, strict=True)])
                if self.cfg.vector_store.backend != "sqlite":
                    upoints = [
                        VectorPoint(id=u.id, layer="unit", vector=vec, payload=unit_payload(u))
                        for u, vec in zip(units, uvecs, strict=True)
                    ]
                    self.vectors.upsert(upoints)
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
