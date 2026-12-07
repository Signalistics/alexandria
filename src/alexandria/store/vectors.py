"""Pluggable VectorStore protocol: zero-dependency SQLite default + Qdrant backend."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from ..config import VectorStoreConfig
from ..errors import ConfigError
from ..model import ADMIN, EVERYONE, Chunk, KnowledgeUnit, UnitKind, UnitStatus
from ..security.acl import visible
from ..text import strip_invisible_and_marks
from .embed import Vector
from .index import Index


@dataclass
class SearchFilters:
    layer: Literal["all", "docs", "units", "briefs"] = "all"
    subject: str | None = None
    topic: str | None = None
    bucket: str | None = None
    kind: str | None = None
    include_history: bool = False


def chunk_matches_filters(ch: Chunk, filters: SearchFilters | None) -> bool:
    if ch.connector == "traces":
        return False
    flt = filters or SearchFilters()
    is_hist = bool(ch.superseded_by) or ch.doc_status in ("superseded", "archived")
    if is_hist and not flt.include_history:
        return False
    if flt.subject and ch.subject != flt.subject:
        return False
    if flt.topic and ch.topic != flt.topic:
        return False
    return not (flt.bucket and ch.bucket != flt.bucket)


def unit_matches_filters(u: KnowledgeUnit, filters: SearchFilters | None) -> bool:
    if u.status == UnitStatus.DRAFT:
        return False
    flt = filters or SearchFilters()
    is_hist = u.status in (UnitStatus.SUPERSEDED, UnitStatus.ARCHIVED)
    if is_hist and not flt.include_history:
        return False
    if flt.layer == "briefs" and u.kind != UnitKind.BRIEF:
        return False
    if flt.subject and u.subject != flt.subject:
        return False
    if flt.topic and flt.topic not in u.topics:
        return False
    return not (flt.kind and u.kind.value != flt.kind)


def chunk_payload(ch: Chunk) -> dict[str, Any]:
    is_hist = bool(ch.superseded_by) or ch.doc_status in ("superseded", "archived")
    return {
        "doc_id": ch.doc_id,
        "source": ch.source,
        "connector": ch.connector,
        "subject": ch.subject,
        "topic": ch.topic,
        "bucket": ch.bucket,
        "acl": ch.acl,
        "trust": ch.trust.value,
        "doc_status": ch.doc_status,
        "superseded_by": ch.superseded_by,
        "is_history": is_hist,
        "effective_date": ch.effective_date.isoformat() if ch.effective_date else None,
    }


def unit_payload(u: KnowledgeUnit) -> dict[str, Any]:
    is_hist = u.status in (UnitStatus.SUPERSEDED, UnitStatus.ARCHIVED)
    dt = u.newest_source_date()
    return {
        "subject": u.subject,
        "topics": list(u.topics),
        "kind": u.kind.value,
        "status": u.status.value,
        "is_history": is_hist,
        "dirty": u.dirty,
        "superseded_by": u.superseded_by,
        "acl": u.acl,
        "date": dt.isoformat() if dt else None,
    }


@dataclass(frozen=True)
class VectorPoint:
    id: str
    layer: Literal["chunk", "unit"]
    vector: Vector
    payload: dict[str, Any]


@dataclass(frozen=True)
class VectorHit:
    id: str
    layer: Literal["chunk", "unit"]
    similarity: float


class VectorStore(Protocol):
    def upsert(self, points: Sequence[VectorPoint]) -> None: ...

    def delete(self, layer: Literal["chunk", "unit"], ids: Sequence[str]) -> None: ...

    def reset(self) -> None: ...

    def set_units_dirty(self, unit_ids: Sequence[str], dirty: bool = True) -> None: ...

    def search(
        self,
        layer: Literal["chunk", "unit"],
        query_vector: Vector,
        groups: Sequence[str],
        *,
        limit: int = 50,
        min_similarity: float = 0.05,
        filters: SearchFilters | None = None,
    ) -> list[VectorHit]: ...


def _point_uuid(layer: str, item_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"alexandria:{layer}:{item_id}"))


@dataclass
class _VectorMatrixCache:
    ids: list[str]
    matrix: np.ndarray
    dim: int
    unique_acls: list[list[str]]
    acl_ids: np.ndarray
    subjects: list[str]
    is_history: np.ndarray
    # Chunk-specific fields
    topics_single: list[str | None] | None = None
    buckets: list[str] | None = None
    # Unit-specific fields
    topics_multi: list[frozenset[str]] | None = None
    kinds: list[str] | None = None


class SqliteVectorStore:
    """In-process NumPy cosine similarity over float32 BLOBs with generation-invalidated matrix cache."""

    def __init__(self, index: Index) -> None:
        self.index = index
        self._cache_lock = threading.Lock()
        self._chunk_cache: tuple[tuple[int, int], _VectorMatrixCache] | None = None
        self._unit_cache: tuple[tuple[int, int], _VectorMatrixCache] | None = None

    def upsert(self, points: Sequence[VectorPoint]) -> None:
        chunk_pairs = [(pt.id, pt.vector) for pt in points if pt.layer == "chunk"]
        unit_pairs = [(pt.id, pt.vector) for pt in points if pt.layer != "chunk"]
        if chunk_pairs:
            self.index.update_chunk_embeddings(chunk_pairs)
        if unit_pairs:
            self.index.update_unit_embeddings(unit_pairs)

    def delete(self, layer: Literal["chunk", "unit"], ids: Sequence[str]) -> None:
        return None

    def reset(self) -> None:
        with self._cache_lock:
            self._chunk_cache = None
            self._unit_cache = None
        return None

    def set_units_dirty(self, unit_ids: Sequence[str], dirty: bool = True) -> None:
        return None

    def _build_cache(self, layer: Literal["chunk", "unit"]) -> _VectorMatrixCache:
        rows = self.index.all_chunk_vectors_meta() if layer == "chunk" else self.index.all_unit_vectors_meta()
        if not rows:
            empty_mat = np.empty((0, 0), dtype=np.float32)
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_bool = np.empty(0, dtype=np.bool_)
            return _VectorMatrixCache(
                ids=[],
                matrix=empty_mat,
                dim=0,
                unique_acls=[],
                acl_ids=empty_i32,
                subjects=[],
                is_history=empty_bool,
                topics_single=[] if layer == "chunk" else None,
                buckets=[] if layer == "chunk" else None,
                topics_multi=[] if layer != "chunk" else None,
                kinds=[] if layer != "chunk" else None,
            )

        ids: list[str] = []
        blobs: list[bytes] = []
        acl_index: dict[str, int] = {}
        unique_acls: list[list[str]] = []
        acl_ids_list: list[int] = []
        subjects: list[str] = []
        is_hist_list: list[bool] = []
        topics_single: list[str | None] | None = [] if layer == "chunk" else None
        buckets: list[str] | None = [] if layer == "chunk" else None
        topics_multi: list[frozenset[str]] | None = [] if layer != "chunk" else None
        kinds: list[str] | None = [] if layer != "chunk" else None
        expected_nbytes = 0

        for r in rows:
            blob = r["embedding"]
            if not blob:
                continue
            raw_bytes = bytes(blob)
            if len(raw_bytes) == 0 or (len(raw_bytes) % 4) != 0:
                continue
            if expected_nbytes == 0:
                expected_nbytes = len(raw_bytes)
            elif len(raw_bytes) != expected_nbytes:
                continue

            acl_str = str(r["acl"])
            aid = acl_index.get(acl_str)
            if aid is None:
                aid = len(unique_acls)
                acl_index[acl_str] = aid
                unique_acls.append(json.loads(acl_str))

            ids.append(str(r["id"]))
            blobs.append(raw_bytes)
            acl_ids_list.append(aid)
            subjects.append(str(r["subject"]))
            if layer == "chunk":
                sup = r["superseded_by"]
                doc_st = r["doc_status"]
                is_hist_list.append(bool(sup) or doc_st in ("superseded", "archived"))
                if topics_single is not None and buckets is not None:
                    topics_single.append(str(r["topic"]) if r["topic"] is not None else None)
                    buckets.append(str(r["bucket"]))
            else:
                st = str(r["status"])
                is_hist_list.append(st in ("superseded", "archived"))
                if topics_multi is not None and kinds is not None:
                    topics_multi.append(frozenset(json.loads(r["topics"])))
                    kinds.append(str(r["kind"]))

        if not blobs:
            return _VectorMatrixCache(
                ids=[],
                matrix=np.empty((0, 0), dtype=np.float32),
                dim=0,
                unique_acls=[],
                acl_ids=np.empty(0, dtype=np.int32),
                subjects=[],
                is_history=np.empty(0, dtype=np.bool_),
                topics_single=topics_single,
                buckets=buckets,
                topics_multi=topics_multi,
                kinds=kinds,
            )

        dim = expected_nbytes // 4
        buf = b"".join(blobs)
        matrix = np.frombuffer(buf, dtype=np.float32).reshape(len(blobs), dim).copy()
        return _VectorMatrixCache(
            ids=ids,
            matrix=matrix,
            dim=dim,
            unique_acls=unique_acls,
            acl_ids=np.asarray(acl_ids_list, dtype=np.int32),
            subjects=subjects,
            is_history=np.asarray(is_hist_list, dtype=np.bool_),
            topics_single=topics_single,
            buckets=buckets,
            topics_multi=topics_multi,
            kinds=kinds,
        )

    def _cache_key(self, layer: Literal["chunk", "unit"]) -> tuple[int, int]:
        gen = self.index.chunk_vector_generation if layer == "chunk" else self.index.unit_vector_generation
        return (gen, self.index.db_data_version())

    def _get_cache(self, layer: Literal["chunk", "unit"]) -> _VectorMatrixCache:
        key = self._cache_key(layer)
        cur = self._chunk_cache if layer == "chunk" else self._unit_cache
        if cur is not None and cur[0] == key:
            return cur[1]
        with self._cache_lock:
            key = self._cache_key(layer)
            cur = self._chunk_cache if layer == "chunk" else self._unit_cache
            if cur is not None and cur[0] == key:
                return cur[1]
            built = self._build_cache(layer)
            if layer == "chunk":
                self._chunk_cache = (key, built)
            else:
                self._unit_cache = (key, built)
            return built

    def search(
        self,
        layer: Literal["chunk", "unit"],
        query_vector: Vector,
        groups: Sequence[str],
        *,
        limit: int = 50,
        min_similarity: float = 0.05,
        filters: SearchFilters | None = None,
    ) -> list[VectorHit]:
        flt = filters or SearchFilters()
        cache = self._get_cache(layer)
        total = len(cache.ids)
        if total == 0 or cache.dim != query_vector.shape[0]:
            return []

        allowed_acls = np.asarray([visible(acl, groups) for acl in cache.unique_acls], dtype=np.bool_)
        if not allowed_acls.any():
            return []
        mask = allowed_acls[cache.acl_ids]

        if not flt.include_history:
            mask = mask & (~cache.is_history)
        if flt.subject:
            mask = mask & np.fromiter((s == flt.subject for s in cache.subjects), dtype=np.bool_, count=total)
        if layer == "chunk":
            if flt.topic and cache.topics_single is not None:
                mask = mask & np.fromiter((t == flt.topic for t in cache.topics_single), dtype=np.bool_, count=total)
            if flt.bucket and cache.buckets is not None:
                mask = mask & np.fromiter((b == flt.bucket for b in cache.buckets), dtype=np.bool_, count=total)
        else:
            if flt.layer == "briefs" and cache.kinds is not None:
                mask = mask & np.fromiter((k == "brief" for k in cache.kinds), dtype=np.bool_, count=total)
            if flt.kind and cache.kinds is not None:
                mask = mask & np.fromiter((k == flt.kind for k in cache.kinds), dtype=np.bool_, count=total)
            if flt.topic and cache.topics_multi is not None:
                mask = mask & np.fromiter((flt.topic in ts for ts in cache.topics_multi), dtype=np.bool_, count=total)

        eligible = int(mask.sum())
        if eligible == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        if eligible == total:
            scores = cache.matrix @ q
            idx_map: np.ndarray | None = None
        elif eligible * 2 < total:
            idx_map = np.flatnonzero(mask)
            scores = cache.matrix[idx_map] @ q
        else:
            scores = cache.matrix @ q
            scores = np.where(mask, scores, -np.inf)
            idx_map = None

        n = len(scores)
        k = min(limit, eligible)
        if k < n:
            top_idx = np.argpartition(-scores, k - 1)[:k]
            order = top_idx[np.argsort(-scores[top_idx])]
        else:
            order = np.argsort(-scores)

        hits: list[VectorHit] = []
        best: float | None = None
        for pos in order:
            sim = float(scores[pos])
            if not np.isfinite(sim):
                break
            if best is None:
                best = sim
            if sim < min_similarity or (best > 0 and sim < best * 0.6):
                break
            orig_i = int(idx_map[pos]) if idx_map is not None else int(pos)
            hits.append(VectorHit(id=cache.ids[orig_i], layer=layer, similarity=sim))
            if len(hits) >= limit:
                break
        return hits


class QdrantVectorStore:
    """First-class Qdrant vector backend (single-writer, disposable collection rebuilt via reindex)."""

    def __init__(
        self,
        cfg: VectorStoreConfig,
        *,
        client: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.collection = cfg.collection
        self._ensured_dim: int | None = None
        if client is not None:
            self.client = client
        else:
            try:
                from qdrant_client import QdrantClient  # type: ignore[import-not-found]
            except ImportError as e:
                raise ConfigError(
                    "qdrant-client is not installed; install with `pip install 'alexandria-engine[qdrant]'`"
                ) from e
            api_key = os.environ.get(cfg.qdrant_api_key_env, "").strip() if cfg.qdrant_api_key_env else None
            self.client = QdrantClient(url=cfg.qdrant_url, api_key=api_key or None)

    def _ensure_collection(self, dim: int) -> None:
        if self._ensured_dim == dim:
            return
        if not self.client.collection_exists(self.collection):
            try:
                from qdrant_client.models import Distance, VectorParams  # type: ignore[import-not-found]

                vectors_config: Any = VectorParams(size=dim, distance=Distance.COSINE)
            except ImportError:
                vectors_config = {"size": dim, "distance": "Cosine"}
            self.client.create_collection(collection_name=self.collection, vectors_config=vectors_config)
        self._ensured_dim = dim

    def reset(self) -> None:
        """Delete the disposable collection so reindex recreates it cleanly with the current dimension."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(collection_name=self.collection)
        self._ensured_dim = None

    def upsert(self, points: Sequence[VectorPoint]) -> None:
        if not points:
            return
        dim = int(points[0].vector.shape[0])
        self._ensure_collection(dim)
        batch_size = 512
        for start in range(0, len(points), batch_size):
            batch = [
                {
                    "id": _point_uuid(pt.layer, pt.id),
                    "vector": pt.vector.tolist(),
                    "payload": {"item_id": pt.id, "layer": pt.layer, **pt.payload},
                }
                for pt in points[start : start + batch_size]
            ]
            self.client.upsert(collection_name=self.collection, points=batch)

    def delete(self, layer: Literal["chunk", "unit"], ids: Sequence[str]) -> None:
        if not ids or not self.client.collection_exists(self.collection):
            return
        point_ids = [_point_uuid(layer, i) for i in ids]
        self.client.delete(collection_name=self.collection, points_selector=point_ids)

    def set_units_dirty(self, unit_ids: Sequence[str], dirty: bool = True) -> None:
        if not unit_ids or not self.client.collection_exists(self.collection):
            return
        if hasattr(self.client, "set_payload"):
            point_ids = [_point_uuid("unit", uid) for uid in unit_ids]
            self.client.set_payload(
                collection_name=self.collection,
                payload={"dirty": dirty},
                points=point_ids,
            )

    def search(
        self,
        layer: Literal["chunk", "unit"],
        query_vector: Vector,
        groups: Sequence[str],
        *,
        limit: int = 50,
        min_similarity: float = 0.05,
        filters: SearchFilters | None = None,
    ) -> list[VectorHit]:
        if not self.client.collection_exists(self.collection):
            return []
        flt = filters or SearchFilters()
        held = sorted(
            {clean for g in groups if g and (clean := strip_invisible_and_marks(g, preserve_newlines=False).strip())}
            | {EVERYONE}
        )
        must: list[dict[str, Any]] = [{"key": "layer", "match": {"value": layer}}]
        must_not: list[dict[str, Any]] = []

        if ADMIN not in held:
            must.append({"key": "acl", "match": {"any": held}})
        if not flt.include_history:
            must_not.append({"key": "is_history", "match": {"value": True}})
        if flt.subject:
            must.append({"key": "subject", "match": {"value": flt.subject}})

        if layer == "chunk":
            must_not.append({"key": "connector", "match": {"value": "traces"}})
            if flt.topic:
                must.append({"key": "topic", "match": {"value": flt.topic}})
            if flt.bucket:
                must.append({"key": "bucket", "match": {"value": flt.bucket}})
        else:
            must_not.append({"key": "status", "match": {"value": UnitStatus.DRAFT.value}})
            if flt.layer == "briefs":
                must.append({"key": "kind", "match": {"value": UnitKind.BRIEF.value}})
            elif flt.kind:
                must.append({"key": "kind", "match": {"value": flt.kind}})
            if flt.topic:
                must.append({"key": "topics", "match": {"any": [flt.topic]}})

        qfilter: dict[str, Any] = {"must": must}
        if must_not:
            qfilter["must_not"] = must_not

        raw = self.client.query_points(
            collection_name=self.collection,
            query=query_vector.tolist(),
            query_filter=qfilter,
            limit=limit,
            with_payload=True,
        )
        pts = getattr(raw, "points", raw)
        hits: list[VectorHit] = []
        best: float | None = None
        for pt in pts:
            score = float(pt["score"] if isinstance(pt, dict) else pt.score)
            payload = (pt["payload"] if isinstance(pt, dict) else pt.payload) or {}
            if best is None:
                best = score
            if score < min_similarity or (best > 0 and score < best * 0.6):
                break
            item_id = str(payload.get("item_id", ""))
            if item_id:
                hits.append(VectorHit(id=item_id, layer=layer, similarity=score))
        return hits


def build_vector_store(cfg: VectorStoreConfig, index: Index) -> VectorStore:
    if cfg.backend == "sqlite":
        return SqliteVectorStore(index)
    if cfg.backend == "qdrant":
        return QdrantVectorStore(cfg)
    raise ConfigError(f"unsupported vector store backend: {cfg.backend!r}")
