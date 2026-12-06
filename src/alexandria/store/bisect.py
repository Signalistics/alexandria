"""Retrieval debugger (`alexandria bisect`): explains why a target doc or unit missed top-k.

Adapted from 28naem-del/mnemosyne (`bisect`, MIT), extended across both Layer 1 canonical chunks
and Layer 2 distilled units on both SQLite and Qdrant vector backends.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ..model import ADMIN, Chunk, KnowledgeUnit, RawDocument, UnitStatus
from ..security.acl import visible
from .search import (
    SearchFilters,
    SearchHit,
    _chunk_multiplier,
    _unit_multiplier,
    hybrid_search,
)
from .vectors import chunk_matches_filters, unit_matches_filters

if TYPE_CHECKING:
    from ..app import App

BisectStage = Literal[
    "not_found",
    "trace_blocked",
    "draft_blocked",
    "acl_filtered",
    "history_filtered",
    "filter_mismatch",
    "below_floor",
    "outranked",
    "in_top_k",
]


@dataclass
class BlockerEntry:
    rank: int
    layer: str
    id: str
    doc_id: str | None
    title: str
    bucket: str
    status: str
    dirty: bool
    score: float
    score_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "layer": self.layer,
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "bucket": self.bucket,
            "status": self.status,
            "dirty": self.dirty,
            "score": round(self.score, 6),
            "score_delta": round(self.score_delta, 6),
        }


@dataclass
class BisectReport:
    query: str
    target_id: str
    target_layer: str | None
    target_title: str | None
    stage: BisectStage
    explanation: str
    target_rank: int | None = None
    target_score: float = 0.0
    target_similarity: float = 0.0
    target_multiplier: float = 1.0
    k: int = 8
    blockers: list[BlockerEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "target_id": self.target_id,
            "target_layer": self.target_layer,
            "target_title": self.target_title,
            "stage": self.stage,
            "explanation": self.explanation,
            "target_rank": self.target_rank,
            "target_score": round(self.target_score, 6),
            "target_similarity": round(self.target_similarity, 6),
            "target_multiplier": round(self.target_multiplier, 4),
            "k": self.k,
            "blockers": [b.to_dict() for b in self.blockers],
        }


def _opaque_not_found(query: str, target_id: str, k: int) -> BisectReport:
    return BisectReport(
        query=query,
        target_id=target_id,
        target_layer=None,
        target_title=None,
        stage="not_found",
        explanation=f"Target {target_id!r} was not found or is not accessible.",
        k=k,
    )


def _resolve_target(
    app: App, target_id: str
) -> tuple[str | None, KnowledgeUnit | None, RawDocument | None, list[Chunk]]:
    """Locate a target by unit ID, chunk ID, document ID, or document URI via indexed SQL lookups."""
    u = app.index.get_unit(target_id)
    if u is not None:
        return "unit", u, None, []

    ch_map = app.index.chunks_by_id([target_id])
    if target_id in ch_map:
        ch = ch_map[target_id]
        doc = app.index.get_document(ch.doc_id, include_traces=True)
        return "chunk", None, doc, [ch]

    doc = app.index.get_document(target_id, include_traces=True) or app.index.get_document_by_uri(
        target_id, include_traces=True
    )
    if doc is not None:
        return "doc", None, doc, app.index.chunks_for_document(doc.id)
    return None, None, None, []


def bisect_retrieval(
    app: App,
    query: str,
    target_id: str,
    groups: Sequence[str],
    *,
    k: int = 8,
    filters: SearchFilters | None = None,
    min_similarity: float = 0.05,
    allow_acl_diagnostics: bool = False,
) -> BisectReport:
    """Replay retrieval for `query` and pinpoint why `target_id` missed top-`k`.

    Strict ACL safety: checks `visible(..., groups)` BEFORE revealing draft/trace/lifecycle metadata.
    Non-admin callers (`allow_acl_diagnostics=False`) receive an opaque `not_found` for targets
    outside their ACL rather than titles, ACL group lists, or existence confirmation.
    """
    flt = filters or SearchFilters()
    can_diagnose_acl = allow_acl_diagnostics or (ADMIN in groups)
    t_layer, unit, doc, chunks = _resolve_target(app, target_id)
    if t_layer is None:
        return _opaque_not_found(query, target_id, k)

    if t_layer == "unit" and unit is not None:
        if not visible(unit.acl, groups):
            if not can_diagnose_acl:
                return _opaque_not_found(query, target_id, k)
            return BisectReport(
                query=query,
                target_id=unit.id,
                target_layer="unit",
                target_title=unit.title,
                stage="acl_filtered",
                explanation=f"Caller groups {list(groups)} cannot see unit ACL {unit.acl}.",
                target_multiplier=_unit_multiplier(unit),
                k=k,
            )
        mult = _unit_multiplier(unit)
        if unit.status == UnitStatus.DRAFT:
            return BisectReport(
                query=query,
                target_id=unit.id,
                target_layer="unit",
                target_title=unit.title,
                stage="draft_blocked",
                explanation="Draft units are excluded from search until approved.",
                target_multiplier=mult,
                k=k,
            )
        is_hist = unit.status in (UnitStatus.SUPERSEDED, UnitStatus.ARCHIVED)
        if is_hist and not flt.include_history:
            return BisectReport(
                query=query,
                target_id=unit.id,
                target_layer="unit",
                target_title=unit.title,
                stage="history_filtered",
                explanation=(
                    f"Unit is {unit.status.value} (superseded_by={unit.superseded_by}) and include_history=False."
                ),
                target_multiplier=mult,
                k=k,
            )
        if flt.layer == "docs" or not unit_matches_filters(unit, flt):
            return BisectReport(
                query=query,
                target_id=unit.id,
                target_layer="unit",
                target_title=unit.title,
                stage="filter_mismatch",
                explanation="Unit did not satisfy active search filters (layer/subject/topic/kind).",
                target_multiplier=mult,
                k=k,
            )
        target_ids = {unit.id}
        target_title = unit.title
        target_mult = mult
    else:
        target_acl = doc.acl if doc is not None else (chunks[0].acl if chunks else [])
        target_title_raw = doc.title if doc is not None else (chunks[0].doc_title if chunks else None)
        if not visible(target_acl, groups):
            if not can_diagnose_acl:
                return _opaque_not_found(query, target_id, k)
            return BisectReport(
                query=query,
                target_id=target_id,
                target_layer=t_layer,
                target_title=target_title_raw,
                stage="acl_filtered",
                explanation=f"Caller groups {list(groups)} cannot see document ACL {target_acl}.",
                target_multiplier=_chunk_multiplier(chunks[0]) if chunks else 1.0,
                k=k,
            )
        if (doc is not None and doc.connector == "traces") or (chunks and chunks[0].connector == "traces"):
            return BisectReport(
                query=query,
                target_id=target_id,
                target_layer=t_layer,
                target_title=target_title_raw,
                stage="trace_blocked",
                explanation="Raw trace documents are permanently excluded from search/ask.",
                target_multiplier=_chunk_multiplier(chunks[0]) if chunks else 1.0,
                k=k,
            )
        if not chunks:
            return BisectReport(
                query=query,
                target_id=target_id,
                target_layer="doc",
                target_title=target_title_raw,
                stage="not_found",
                explanation="Document exists but has zero indexed chunks.",
                k=k,
            )
        sample = chunks[0]
        target_mult = _chunk_multiplier(sample)
        is_hist = bool(sample.superseded_by) or sample.doc_status in ("superseded", "archived")
        if is_hist and not flt.include_history:
            return BisectReport(
                query=query,
                target_id=target_id,
                target_layer=t_layer,
                target_title=sample.doc_title,
                stage="history_filtered",
                explanation=(
                    f"Document is {sample.doc_status or 'superseded'} (superseded_by={sample.superseded_by}) "
                    "and include_history=False."
                ),
                target_multiplier=target_mult,
                k=k,
            )
        if flt.layer in ("units", "briefs") or not chunk_matches_filters(sample, flt):
            return BisectReport(
                query=query,
                target_id=target_id,
                target_layer=t_layer,
                target_title=sample.doc_title,
                stage="filter_mismatch",
                explanation="Document did not satisfy active search filters (layer/subject/topic/bucket).",
                target_multiplier=target_mult,
                k=k,
            )
        target_ids = {c.id for c in chunks}
        target_title = sample.doc_title

    wide_hits: list[SearchHit] = hybrid_search(
        app.index,
        app.vectors,
        app.embedder,
        query,
        groups,
        k=max(k * 10, 200),
        filters=flt,
        min_similarity=min_similarity,
        reranker=app.reranker,
    )

    found_idx: int | None = None
    found_hit: SearchHit | None = None
    for idx, h in enumerate(wide_hits):
        if t_layer == "unit":
            matched = h.layer == "unit" and h.id in target_ids
        elif t_layer == "chunk":
            matched = h.layer == "chunk" and h.id in target_ids
        else:
            matched = h.layer == "chunk" and (h.id in target_ids or h.doc_id == chunks[0].doc_id)
        if matched:
            found_idx = idx
            found_hit = h
            break

    # If a specific chunk missed due to per-document dedup (`max_chunks_per_doc=2`), diagnose that accurately.
    per_doc_capped = False
    if found_hit is None and t_layer == "chunk":
        uncapped = hybrid_search(
            app.index,
            app.vectors,
            app.embedder,
            query,
            groups,
            k=max(k * 10, 200),
            filters=flt,
            min_similarity=min_similarity,
            max_chunks_per_doc=0,
            reranker=app.reranker,
        )
        for idx, h in enumerate(uncapped):
            if h.layer == "chunk" and h.id in target_ids:
                found_idx = idx
                found_hit = h
                per_doc_capped = True
                break

    if found_hit is None or found_idx is None:
        top_blockers = [
            BlockerEntry(
                rank=i + 1,
                layer=h.layer,
                id=h.id,
                doc_id=h.doc_id,
                title=h.title,
                bucket=h.bucket,
                status=h.status,
                dirty=h.dirty,
                score=h.score,
                score_delta=h.score,
            )
            for i, h in enumerate(wide_hits[:k])
        ]
        return BisectReport(
            query=query,
            target_id=target_id,
            target_layer=t_layer,
            target_title=target_title,
            stage="below_floor",
            explanation=(
                "Target matched neither lexical FTS5 (exact/fuzzy) nor vector similarity above "
                f"min_similarity={min_similarity} / relative 0.6*best floor."
            ),
            target_multiplier=target_mult,
            k=k,
            blockers=top_blockers,
        )

    rank_1 = found_idx + 1
    if not per_doc_capped and rank_1 <= k:
        return BisectReport(
            query=query,
            target_id=target_id,
            target_layer=t_layer,
            target_title=target_title,
            stage="in_top_k",
            explanation=f"Target ranked #{rank_1} (within top-{k}).",
            target_rank=rank_1,
            target_score=found_hit.score,
            target_similarity=found_hit.similarity,
            target_multiplier=target_mult,
            k=k,
        )

    blockers = [
        BlockerEntry(
            rank=i + 1,
            layer=h.layer,
            id=h.id,
            doc_id=h.doc_id,
            title=h.title,
            bucket=h.bucket,
            status=h.status,
            dirty=h.dirty,
            score=h.score,
            score_delta=h.score - found_hit.score,
        )
        for i, h in enumerate(wide_hits[:k])
    ]
    dirty_note = " (target is dirty-demoted at 0.55x)" if found_hit.dirty else ""
    cap_note = (
        " (dropped by max_chunks_per_doc=2 behind sibling chunks from the same document)" if per_doc_capped else ""
    )
    return BisectReport(
        query=query,
        target_id=target_id,
        target_layer=t_layer,
        target_title=target_title,
        stage="outranked",
        explanation=(
            f"Target ranked #{rank_1} (score={found_hit.score:.4f}, mult={target_mult:.2f}x){dirty_note}{cap_note}; "
            f"pushed out of top-{k} by {len(blockers)} higher-scoring items."
        ),
        target_rank=rank_1,
        target_score=found_hit.score,
        target_similarity=found_hit.similarity,
        target_multiplier=target_mult,
        k=k,
        blockers=blockers,
    )
