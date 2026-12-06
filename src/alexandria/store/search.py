"""Unified lifecycle-aware hybrid search (BM25 FTS5 + dense vectors fused by RRF)."""

from __future__ import annotations

import datetime
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from ..model import Chunk, KnowledgeUnit, TrustLevel, UnitKind, UnitStatus
from ..security.acl import visible
from .embed import Embedder
from .index import Index
from .vectors import (
    SearchFilters,
    VectorStore,
    chunk_matches_filters,
    unit_matches_filters,
)

RRF_K = 60
_WORD = re.compile(r"\w+", re.UNICODE)


def fts_query(text: str) -> str | None:
    """Turn free text into a safe FTS5 OR-query of quoted tokens (no operator injection)."""
    words = [w for w in _WORD.findall(text.lower()) if len(w) > 1]
    if not words:
        return None
    seen = list(dict.fromkeys(words))
    return " OR ".join(f'"{w}"' for w in seen[:32])


@dataclass
class SearchHit:
    layer: Literal["chunk", "unit"]
    id: str
    title: str
    text: str
    score: float
    similarity: float
    subject: str
    bucket: str
    kind: str
    uri: str | None = None
    doc_id: str | None = None
    section: str | None = None
    status: str = "active"
    superseded_by: str | None = None
    dirty: bool = False
    stale: bool = False
    trust: TrustLevel = TrustLevel.INTERNAL
    effective_date: datetime.datetime | None = None
    topics: list[str] = field(default_factory=list)
    chunk: Chunk | None = None
    unit: KnowledgeUnit | None = None


def _is_chunk_stale(ch: Chunk, review_days: int = 90) -> bool:
    today = datetime.date.today()
    if ch.review_after:
        try:
            return datetime.date.fromisoformat(ch.review_after[:10]) < today
        except ValueError:
            return False
    if ch.bucket == "reference" and ch.effective_date is not None:
        return (today - ch.effective_date.date()).days > review_days
    return False


def _is_unit_stale(u: KnowledgeUnit, default_days: int = 180) -> bool:
    days = u.review_every_days or (90 if u.kind == UnitKind.PROCEDURE else default_days)
    if u.kind == UnitKind.DECISION and u.review_every_days is None:
        return False
    ref_dt = u.last_verified or u.newest_source_date() or u.updated_at
    return (datetime.date.today() - ref_dt.date()).days > days


def _chunk_multiplier(ch: Chunk) -> float:
    if ch.doc_status in ("superseded", "archived") or ch.superseded_by:
        return 0.45
    if ch.bucket == "reference":
        return 1.25
    if ch.bucket in ("plans", "library"):
        return 1.0
    if ch.bucket == "records":
        return 0.85
    if ch.bucket == "inbox":
        return 0.75
    return 0.95


def _unit_multiplier(u: KnowledgeUnit) -> float:
    if u.status in (UnitStatus.SUPERSEDED, UnitStatus.ARCHIVED):
        return 0.45
    if u.dirty:
        return 0.55
    if u.kind == UnitKind.BRIEF:
        return 1.35
    return 1.3


def _rrf_merge(vec_ids: Sequence[str], lex_ids: Sequence[str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in (vec_ids, lex_ids):
        for rank, item_id in enumerate(ranking):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    return scores


def hybrid_search(
    index: Index,
    vectors: VectorStore,
    embedder: Embedder,
    query: str,
    groups: Sequence[str],
    *,
    k: int = 8,
    filters: SearchFilters | None = None,
    min_similarity: float = 0.05,
) -> list[SearchHit]:
    """Search Layer 1 canonical chunks and Layer 2 distilled units with pre-ranking ACL & lifecycle ranking."""
    flt = filters or SearchFilters()
    pool = max(60, k * 8)
    qv = embedder.embed_query(query)
    match = fts_query(query)
    hits: list[SearchHit] = []

    if flt.layer in ("all", "docs"):
        vec_hits = vectors.search(
            "chunk", qv, groups, limit=pool, min_similarity=min_similarity, filters=flt
        )
        sim_map = {h.id: h.similarity for h in vec_hits}
        vec_ids = [h.id for h in vec_hits]
        lex_ids = (
            index.chunk_fts_search(
                match,
                pool,
                groups=groups,
                predicate=lambda ch: chunk_matches_filters(ch, flt),
            )
            if match
            else []
        )
        cand_ids = list(dict.fromkeys([*vec_ids, *lex_ids]))
        chunk_map = index.chunks_by_id(cand_ids)

        # Final defense-in-depth check in case a custom VectorStore returned stale payload entries.
        vis_vec = [
            cid
            for cid in vec_ids
            if (c := chunk_map.get(cid)) is not None
            and visible(c.acl, groups)
            and chunk_matches_filters(c, flt)
        ]
        vis_lex = [cid for cid in lex_ids if cid in chunk_map]
        fused = _rrf_merge(vis_vec, vis_lex)
        for cid, base_score in fused.items():
            ch = chunk_map[cid]
            hits.append(
                SearchHit(
                    layer="chunk",
                    id=ch.id,
                    title=ch.doc_title,
                    text=ch.text,
                    score=base_score * _chunk_multiplier(ch),
                    similarity=sim_map.get(cid, 0.0),
                    subject=ch.subject,
                    bucket=ch.bucket,
                    kind="document",
                    uri=ch.doc_uri,
                    doc_id=ch.doc_id,
                    section=ch.section,
                    status="superseded" if ch.superseded_by else (ch.doc_status or "active"),
                    superseded_by=ch.superseded_by,
                    dirty=False,
                    stale=_is_chunk_stale(ch),
                    trust=ch.trust,
                    effective_date=ch.effective_date,
                    topics=[ch.topic] if ch.topic else [],
                    chunk=ch,
                )
            )

    if flt.layer in ("all", "units", "briefs"):
        vec_hits = vectors.search(
            "unit", qv, groups, limit=pool, min_similarity=min_similarity, filters=flt
        )
        sim_map = {h.id: h.similarity for h in vec_hits}
        vec_ids = [h.id for h in vec_hits]
        lex_ids = (
            index.unit_fts_search(
                match,
                pool,
                groups=groups,
                predicate=lambda u: unit_matches_filters(u, flt),
            )
            if match
            else []
        )
        cand_ids = list(dict.fromkeys([*vec_ids, *lex_ids]))
        unit_map = index.units_by_id(cand_ids)

        vis_vec = [
            uid
            for uid in vec_ids
            if (u := unit_map.get(uid)) is not None
            and visible(u.acl, groups)
            and unit_matches_filters(u, flt)
        ]
        vis_lex = [uid for uid in lex_ids if uid in unit_map]
        fused = _rrf_merge(vis_vec, vis_lex)
        for uid, base_score in fused.items():
            u = unit_map[uid]
            primary_uri = u.sources[0].uri if u.sources else None
            hits.append(
                SearchHit(
                    layer="unit",
                    id=u.id,
                    title=u.title,
                    text=u.body,
                    score=base_score * _unit_multiplier(u),
                    similarity=sim_map.get(uid, 0.0),
                    subject=u.subject,
                    bucket="distilled",
                    kind=u.kind.value,
                    uri=primary_uri,
                    doc_id=u.sources[0].doc_id if u.sources else None,
                    status=u.status.value,
                    superseded_by=u.superseded_by,
                    dirty=u.dirty,
                    stale=_is_unit_stale(u),
                    trust=TrustLevel.INTERNAL,
                    effective_date=u.newest_source_date(),
                    topics=list(u.topics),
                    unit=u,
                )
            )

    hits.sort(key=lambda h: (-h.score, -h.similarity, h.id))
    return hits[:k]
