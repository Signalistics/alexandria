"""Unified lifecycle-aware hybrid search: BM25 FTS5 (+ guarded 1-edit unstemmed fuzzy fallback),
dense vectors, RRF fusion, optional cross-encoder reranking, native abstention diagnostics, and
lifecycle/dirty multipliers.
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..errors import StoreError
from ..model import ADMIN, Chunk, KnowledgeUnit, TrustLevel, UnitKind, UnitStatus
from ..security.acl import visible
from .embed import Embedder
from .index import Index
from .rerank import Reranker
from .vectors import (
    SearchFilters,
    VectorStore,
    chunk_matches_filters,
    unit_matches_filters,
)

log = logging.getLogger(__name__)
RRF_K = 60
_WORD = re.compile(r"\w+", re.UNICODE)
_DIAG_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "was",
        "were",
        "with",
        "that",
        "this",
        "from",
        "have",
        "has",
        "had",
        "what",
        "when",
        "where",
        "who",
        "why",
        "how",
        "which",
        "about",
        "into",
        "your",
        "our",
        "can",
        "does",
        "did",
        "will",
        "not",
        "but",
        "all",
        "any",
        "use",
        "using",
    }
)

AbstentionReason = Literal["no_candidates", "below_floor", "all_blocked_by_acl", "budget_exceeded"] | None


def osa_distance_is_one(a: str, b: str) -> bool:
    """Exact Optimal String Alignment (1-edit including adjacent transposition) distance == 1.

    Guarded per Mnemosyne (`BENCHMARKS-TRUST.md`): both terms len >= 4, same first 2 chars,
    purely alphabetic (no digits so version/port numbers like `v1`/`v2` or `8080`/`8081` never blur).
    """
    if a == b:
        return False
    if len(a) < 4 or len(b) < 4 or a[:2] != b[:2]:
        return False
    if not (a.isalpha() and b.isalpha()):
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False

    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i, j = diffs
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False

    short, long = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def query_words(text: str) -> list[str]:
    words = [w for w in _WORD.findall(text.lower()) if len(w) > 1]
    return list(dict.fromkeys(words))[:16]


def fts_queries(text: str) -> tuple[str | None, str | None]:
    """Return `(and_query, or_query)` for FTS5: conjunctive AND first, disjunctive OR fallback."""
    seen = query_words(text)
    if not seen:
        return None, None
    or_q = " OR ".join(f'"{w}"' for w in seen)
    and_q = " AND ".join(f'"{w}"' for w in seen) if len(seen) > 1 else None
    return and_q, or_q


def fts_query(text: str) -> str | None:
    """Backward-compatible single FTS5 OR-query helper."""
    _, or_q = fts_queries(text)
    return or_q


def fuzzy_fts_query(
    index: Index,
    layer: Literal["chunk", "unit"],
    words: Sequence[str],
    *,
    groups: Sequence[str],
    predicate: Callable[[Any], bool] | None = None,
) -> str | None:
    """Build a guarded 1-edit fuzzy OR query ONLY for alphabetic >=4-char words with zero caller-visible postings."""
    expanded: list[str] = []
    for w in words:
        if len(w) < 4 or not w.isalpha():
            continue
        exact_hit = (
            index.chunk_fts_search(f'"{w}"', 1, groups=groups, predicate=predicate)
            if layer == "chunk"
            else index.unit_fts_search(f'"{w}"', 1, groups=groups, predicate=predicate)
        )
        if exact_hit:
            continue
        candidates = index.fts_prefix_terms(layer, w[:2], min_len=4, limit=256)
        matches = [t for t in candidates if osa_distance_is_one(w, t)]
        expanded.extend(matches[:4])
    if not expanded:
        return None
    unique = list(dict.fromkeys(expanded))[:16]
    return " OR ".join(f'"{t}"' for t in unique)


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
    dirty_reason: str | None = None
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


def _rrf_merge(rankings: Sequence[tuple[Sequence[str], float]]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking, weight in rankings:
        for rank, item_id in enumerate(ranking):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (RRF_K + rank + 1)
    return scores


def _apply_reranker(
    query: str,
    hits: list[SearchHit],
    reranker: Reranker | None,
) -> list[SearchHit]:
    """Blend optional cross-encoder reranking between RRF fusion and final lifecycle multipliers."""
    if reranker is None or not getattr(reranker, "enabled", False) or len(hits) <= 1:
        return hits
    cfg_top_n = getattr(getattr(reranker, "cfg", None), "top_n", 20)
    top_n = max(2, min(int(cfg_top_n), len(hits)))
    pool = hits[:top_n]
    docs = [f"{h.title}\n{h.text[:1200]}" for h in pool]
    try:
        ranked = reranker.rerank(query, docs, top_n=top_n)
    except StoreError as e:
        log.warning("reranker failed, falling back to RRF order: %s", e)
        return hits
    if not ranked:
        return hits

    score_by_idx = {idx: score for idx, score in ranked}
    raw_scores = list(score_by_idx.values())
    lo, hi = min(raw_scores), max(raw_scores)
    span = hi - lo

    for idx, hit in enumerate(pool):
        raw = score_by_idx.get(idx)
        if raw is None:
            continue
        norm_score = (raw - lo) / span if span > 1e-9 else 1.0
        mult = (
            _chunk_multiplier(hit.chunk)
            if hit.chunk is not None
            else (_unit_multiplier(hit.unit) if hit.unit is not None else 1.0)
        )
        rrf_base = hit.score / mult if mult > 0 else hit.score
        # Cross-encoder relevance leads decisively (weight 3.0 * [0..1]) while lifecycle still demotes dirty/history.
        blended_base = rrf_base + 3.0 * norm_score
        hit.score = blended_base * mult
    return hits


def hybrid_search_with_diagnostics(
    index: Index,
    vectors: VectorStore,
    embedder: Embedder,
    query: str,
    groups: Sequence[str],
    *,
    k: int = 8,
    filters: SearchFilters | None = None,
    min_similarity: float = 0.05,
    max_chunks_per_doc: int = 2,
    reranker: Reranker | None = None,
    expose_acl_abstention: bool = False,
) -> tuple[list[SearchHit], AbstentionReason]:
    """Search Layer 1 canonical chunks and Layer 2 distilled units and return `(hits, abstention_reason)`.

    `expose_acl_abstention` defaults to `False` so unprivileged reader endpoints cannot be used as a
    cross-ACL existence oracle; admin diagnostics (`ADMIN` / explicit opt-in) may enable it.
    """
    flt = filters or SearchFilters()
    pool = max(60, k * 8)
    qv = embedder.embed_query(query)
    vec_weight = 1.0 if getattr(embedder, "is_semantic", True) else 0.35
    words = query_words(query)
    and_match, or_match = fts_queries(query)
    hits: list[SearchHit] = []

    if flt.layer in ("all", "docs"):
        chunk_pred = lambda ch: chunk_matches_filters(ch, flt)  # noqa: E731
        vec_hits = vectors.search("chunk", qv, groups, limit=pool, min_similarity=min_similarity, filters=flt)
        sim_map = {h.id: h.similarity for h in vec_hits}
        vec_ids = [h.id for h in vec_hits]
        lex_and = index.chunk_fts_search(and_match, pool, groups=groups, predicate=chunk_pred) if and_match else []
        lex_or = index.chunk_fts_search(or_match, pool, groups=groups, predicate=chunk_pred) if or_match else []
        fuzzy_chunk_match = fuzzy_fts_query(index, "chunk", words, groups=groups, predicate=chunk_pred)
        lex_fuzzy = (
            index.chunk_fts_search(fuzzy_chunk_match, pool, groups=groups, predicate=chunk_pred)
            if fuzzy_chunk_match
            else []
        )
        cand_ids = list(dict.fromkeys([*vec_ids, *lex_and, *lex_or, *lex_fuzzy]))
        chunk_map = index.chunks_by_id(cand_ids)

        vis_vec = [
            cid
            for cid in vec_ids
            if (c := chunk_map.get(cid)) is not None and visible(c.acl, groups) and chunk_matches_filters(c, flt)
        ]
        vis_and = [cid for cid in lex_and if cid in chunk_map]
        vis_or = [cid for cid in lex_or if cid in chunk_map]
        vis_fuzzy = [cid for cid in lex_fuzzy if cid in chunk_map]
        rankings: list[tuple[Sequence[str], float]] = [(vis_vec, vec_weight), (vis_or, 1.0)]
        if vis_and:
            rankings.append((vis_and, 2.0))
        if vis_fuzzy:
            rankings.append((vis_fuzzy, 0.5))
        fused = _rrf_merge(rankings)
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
        unit_pred = lambda u: unit_matches_filters(u, flt)  # noqa: E731
        vec_hits = vectors.search("unit", qv, groups, limit=pool, min_similarity=min_similarity, filters=flt)
        sim_map = {h.id: h.similarity for h in vec_hits}
        vec_ids = [h.id for h in vec_hits]
        lex_and = index.unit_fts_search(and_match, pool, groups=groups, predicate=unit_pred) if and_match else []
        lex_or = index.unit_fts_search(or_match, pool, groups=groups, predicate=unit_pred) if or_match else []
        fuzzy_unit_match = fuzzy_fts_query(index, "unit", words, groups=groups, predicate=unit_pred)
        lex_fuzzy = (
            index.unit_fts_search(fuzzy_unit_match, pool, groups=groups, predicate=unit_pred)
            if fuzzy_unit_match
            else []
        )
        cand_ids = list(dict.fromkeys([*vec_ids, *lex_and, *lex_or, *lex_fuzzy]))
        unit_map = index.units_by_id(cand_ids)

        vis_vec = [
            uid
            for uid in vec_ids
            if (u := unit_map.get(uid)) is not None and visible(u.acl, groups) and unit_matches_filters(u, flt)
        ]
        vis_and = [uid for uid in lex_and if uid in unit_map]
        vis_or = [uid for uid in lex_or if uid in unit_map]
        vis_fuzzy = [uid for uid in lex_fuzzy if uid in unit_map]
        rankings = [(vis_vec, vec_weight), (vis_or, 1.0)]
        if vis_and:
            rankings.append((vis_and, 2.0))
        if vis_fuzzy:
            rankings.append((vis_fuzzy, 0.5))
        fused = _rrf_merge(rankings)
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
                    dirty_reason=u.dirty_reason,
                    stale=_is_unit_stale(u),
                    trust=TrustLevel.INTERNAL,
                    effective_date=u.newest_source_date(),
                    topics=list(u.topics),
                    unit=u,
                )
            )

    hits.sort(key=lambda h: (-h.score, -h.similarity, h.id))
    hits = _apply_reranker(query, hits, reranker)
    hits.sort(key=lambda h: (-h.score, -h.similarity, h.id))

    if max_chunks_per_doc > 0:
        deduped: list[SearchHit] = []
        per_doc: dict[str, int] = {}
        for h in hits:
            if h.layer == "chunk" and h.doc_id:
                seen_n = per_doc.get(h.doc_id, 0)
                if seen_n >= max_chunks_per_doc:
                    continue
                per_doc[h.doc_id] = seen_n + 1
            deduped.append(h)
            if len(deduped) >= k:
                break
        final_hits = deduped
    else:
        final_hits = hits[:k]

    if final_hits:
        return final_hits, None

    # Native abstention diagnosis.
    reason: AbstentionReason = "no_candidates"
    use_vec_diag = bool(getattr(embedder, "is_semantic", True))

    if expose_acl_abstention and ADMIN not in groups:
        # Require non-stopword conjunctive lexical match or strong semantic vector similarity.
        content_words = [w for w in words if len(w) > 2 and w not in _DIAG_STOPWORDS]
        diag_match = " AND ".join(f'"{w}"' for w in content_words) if content_words else None
        vec_diag_floor = max(min_similarity, 0.35)
        blocked = False
        if flt.layer in ("all", "docs") and (
            (
                diag_match
                and index.chunk_fts_search(
                    diag_match, 1, groups=[ADMIN], predicate=lambda ch: chunk_matches_filters(ch, flt)
                )
            )
            or (
                use_vec_diag
                and vectors.search("chunk", qv, [ADMIN], limit=1, min_similarity=vec_diag_floor, filters=flt)
            )
        ):
            blocked = True
        if (
            not blocked
            and flt.layer in ("all", "units", "briefs")
            and (
                (
                    diag_match
                    and index.unit_fts_search(
                        diag_match, 1, groups=[ADMIN], predicate=lambda u: unit_matches_filters(u, flt)
                    )
                )
                or (
                    use_vec_diag
                    and vectors.search("unit", qv, [ADMIN], limit=1, min_similarity=vec_diag_floor, filters=flt)
                )
            )
        ):
            blocked = True
        if blocked:
            return [], "all_blocked_by_acl"

    # Check if visible items existed with positive similarity strictly below min_similarity.
    if use_vec_diag and min_similarity > 0.0:
        below = False
        if flt.layer in ("all", "docs") and vectors.search(
            "chunk", qv, groups, limit=1, min_similarity=1e-6, filters=flt
        ):
            below = True
        if (
            not below
            and flt.layer in ("all", "units", "briefs")
            and vectors.search("unit", qv, groups, limit=1, min_similarity=1e-6, filters=flt)
        ):
            below = True
        if below:
            reason = "below_floor"

    return [], reason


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
    max_chunks_per_doc: int = 2,
    reranker: Reranker | None = None,
) -> list[SearchHit]:
    """Search Layer 1 canonical chunks and Layer 2 distilled units with pre-ranking ACL & lifecycle ranking."""
    hits, _ = hybrid_search_with_diagnostics(
        index,
        vectors,
        embedder,
        query,
        groups,
        k=k,
        filters=filters,
        min_similarity=min_similarity,
        max_chunks_per_doc=max_chunks_per_doc,
        reranker=reranker,
    )
    return hits
