"""Pluggable VectorStore protocol: zero-dependency SQLite default + Qdrant backend."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from ..config import VectorStoreConfig
from ..errors import ConfigError
from ..model import ADMIN, EVERYONE, Chunk, KnowledgeUnit, UnitKind, UnitStatus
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


class SqliteVectorStore:
    """In-process NumPy cosine similarity over float32 BLOBs stored in SQLite."""

    def __init__(self, index: Index) -> None:
        self.index = index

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
        return None

    def set_units_dirty(self, unit_ids: Sequence[str], dirty: bool = True) -> None:
        return None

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
        if layer == "chunk":
            rows = self.index.chunk_vector_candidates(
                groups,
                subject=flt.subject,
                topic=flt.topic,
                bucket=flt.bucket,
                include_history=flt.include_history,
            )
        else:
            rows = self.index.unit_vector_candidates(
                groups,
                layer=flt.layer,
                subject=flt.subject,
                topic=flt.topic,
                kind=flt.kind,
                include_history=flt.include_history,
            )
        if not rows:
            return []
        mat = np.vstack([v for _, v in rows])
        if mat.shape[1] != query_vector.shape[0]:
            return []
        ids = [item_id for item_id, _ in rows]
        scores = mat @ query_vector
        n = len(scores)
        if limit < n:
            top_idx = np.argpartition(-scores, limit)[:limit]
            order = top_idx[np.argsort(-scores[top_idx])]
        else:
            order = np.argsort(-scores)
        hits: list[VectorHit] = []
        best: float | None = None
        for i in order:
            sim = float(scores[i])
            if best is None:
                best = sim
            if sim < min_similarity or (best > 0 and sim < best * 0.6):
                break
            hits.append(VectorHit(id=ids[i], layer=layer, similarity=sim))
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
