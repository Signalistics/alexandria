"""Ancestry-disjoint corroboration for trust promotion and echo-chamber resistance.

Adapted from 28naem-del/mnemosyne (`ancestry-disjoint-v1`, MIT), extended with `content_sha256`
exact-copy deduplication so two different URIs/authors carrying verbatim copied text still collide
in the provenance graph.
"""

from __future__ import annotations

import collections
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..model import Candidate, KnowledgeUnit, RawDocument, SourceRef, sha256
from ..text import confusable_skeleton, normalize_uri

if TYPE_CHECKING:
    from ..app import App

MAX_ANCESTRY_NODES = 10_000
_AUTHOR_SPLIT = re.compile(r"[,;、]")


def _norm_text(s: str) -> str:
    return confusable_skeleton(s)


@dataclass(frozen=True)
class AncestryResult:
    nodes: frozenset[str]
    overflow: bool = False


@dataclass(frozen=True)
class CorroborationResult:
    independent_count: int
    min_independent: int = 2
    independent_ids: list[str] = field(default_factory=list)
    shared_ancestors: list[str] = field(default_factory=list)
    overflow: bool = False

    @property
    def ok(self) -> bool:
        return not self.overflow and self.independent_count >= self.min_independent


def normalize_authors(author: str | None) -> list[str]:
    """Split comma/semicolon-separated author lists into individual confusable-folded identifiers."""
    if not author:
        return []
    out: list[str] = []
    for part in _AUTHOR_SPLIT.split(author):
        cleaned = confusable_skeleton(part)
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def _source_nodes(
    app: App,
    src: SourceRef,
    doc_cache: dict[str, RawDocument | None] | None = None,
) -> set[str]:
    nodes: set[str] = set()
    if src.doc_id:
        nodes.add(f"doc:{src.doc_id}")
    if src.uri:
        norm = normalize_uri(src.uri)
        if norm:
            nodes.add(f"uri:{norm}")
    if src.content_sha256:
        nodes.add(f"sha256:{src.content_sha256.lower()}")

    # Always inspect the Layer 1 document (when present) for `source_url` and pre-Phase-2.5 `text` hash fallback.
    if src.doc_id and not src.doc_id.startswith(("unit:", "signal:")):
        if doc_cache is not None and src.doc_id in doc_cache:
            doc = doc_cache[src.doc_id]
        else:
            doc = app.index.get_document(src.doc_id, include_traces=True)
            if doc_cache is not None:
                doc_cache[src.doc_id] = doc
        if doc is not None:
            raw_url = doc.front_matter.get("source_url") or doc.metadata.get("source_url")
            if raw_url:
                url_norm = normalize_uri(str(raw_url))
                if url_norm:
                    nodes.add(f"uri:{url_norm}")
            if not src.content_sha256:
                if doc.text.strip():
                    nodes.add(f"sha256:{sha256(_norm_text(doc.text))}")
                else:
                    meta_sha = str(doc.front_matter.get("sha256") or doc.metadata.get("sha256") or "").strip().lower()
                    if meta_sha:
                        nodes.add(f"sha256:{meta_sha}")

    for author in normalize_authors(src.author):
        nodes.add(f"author:{author}")
    return nodes


def collect_ancestry(
    app: App,
    *,
    unit: KnowledgeUnit | None = None,
    candidate: Candidate | None = None,
    working: Mapping[str, KnowledgeUnit] | None = None,
    max_nodes: int = MAX_ANCESTRY_NODES,
    _doc_cache: dict[str, RawDocument | None] | None = None,
    _unit_cache: dict[str, KnowledgeUnit | None] | None = None,
) -> AncestryResult:
    """Walk provenance ancestry (`unit`, `doc`, `uri`, `sha256`, `author`, `supersedes`, `depends_on`).

    Fails closed (`overflow=True`) if the ancestry graph exceeds `max_nodes`.
    """
    nodes: set[str] = set()
    seen_units: set[str] = set()
    queue: collections.deque[str] = collections.deque()
    doc_cache = _doc_cache if _doc_cache is not None else {}
    unit_cache = _unit_cache if _unit_cache is not None else {}

    def _add(item: str) -> bool:
        if len(nodes) >= max_nodes and item not in nodes:
            return False
        nodes.add(item)
        return True

    if candidate is not None:
        for src in candidate.sources:
            for n in _source_nodes(app, src, doc_cache):
                if not _add(n):
                    return AncestryResult(nodes=frozenset(nodes), overflow=True)
        for dep in candidate.depends_on:
            if dep and dep not in seen_units:
                queue.append(dep)

    if unit is not None:
        if not _add(f"unit:{unit.id}"):
            return AncestryResult(nodes=frozenset(nodes), overflow=True)
        seen_units.add(unit.id)
        for src in unit.sources:
            for n in _source_nodes(app, src, doc_cache):
                if not _add(n):
                    return AncestryResult(nodes=frozenset(nodes), overflow=True)
        for link in (*unit.supersedes, *unit.depends_on):
            if link and link not in seen_units:
                queue.append(link)

    while queue:
        uid = queue.popleft()
        if uid in seen_units:
            continue
        seen_units.add(uid)
        if not _add(f"unit:{uid}"):
            return AncestryResult(nodes=frozenset(nodes), overflow=True)
        linked = working.get(uid) if working else None
        if linked is None:
            if uid in unit_cache:
                linked = unit_cache[uid]
            else:
                linked = app.index.get_unit(uid)
                unit_cache[uid] = linked
        if linked is None:
            continue
        for src in linked.sources:
            for n in _source_nodes(app, src, doc_cache):
                if not _add(n):
                    return AncestryResult(nodes=frozenset(nodes), overflow=True)
        for nxt in (*linked.supersedes, *linked.depends_on):
            if nxt and nxt not in seen_units:
                queue.append(nxt)

    return AncestryResult(nodes=frozenset(nodes), overflow=False)


def shares_ancestry(
    app: App,
    candidate: Candidate,
    target: KnowledgeUnit,
    *,
    working: Mapping[str, KnowledgeUnit] | None = None,
    max_nodes: int = MAX_ANCESTRY_NODES,
) -> tuple[list[str], bool]:
    """Return `(sorted_shared_nodes, overflow)` between a candidate and an existing unit."""
    doc_cache: dict[str, RawDocument | None] = {}
    unit_cache: dict[str, KnowledgeUnit | None] = {}
    c_anc = collect_ancestry(
        app,
        candidate=candidate,
        working=working,
        max_nodes=max_nodes,
        _doc_cache=doc_cache,
        _unit_cache=unit_cache,
    )
    t_anc = collect_ancestry(
        app,
        unit=target,
        working=working,
        max_nodes=max_nodes,
        _doc_cache=doc_cache,
        _unit_cache=unit_cache,
    )
    if c_anc.overflow or t_anc.overflow:
        return ["ancestry_overflow"], True
    shared = sorted(c_anc.nodes & t_anc.nodes)
    return shared, False


def check_independent_corroboration(
    app: App,
    candidate: Candidate,
    corroborators: Sequence[KnowledgeUnit],
    *,
    min_independent: int = 2,
    working: Mapping[str, KnowledgeUnit] | None = None,
    max_nodes: int = MAX_ANCESTRY_NODES,
) -> CorroborationResult:
    """Verify at least `min_independent` pairwise ancestry-disjoint corroborators exist.

    Every accepted corroborator must share ZERO provenance nodes with `candidate` and ZERO
    provenance nodes with every other accepted corroborator. Fails closed on graph overflow.
    """
    doc_cache: dict[str, RawDocument | None] = {}
    unit_cache: dict[str, KnowledgeUnit | None] = {}
    c_anc = collect_ancestry(
        app,
        candidate=candidate,
        working=working,
        max_nodes=max_nodes,
        _doc_cache=doc_cache,
        _unit_cache=unit_cache,
    )
    if c_anc.overflow:
        return CorroborationResult(
            independent_count=0,
            min_independent=min_independent,
            shared_ancestors=["ancestry_overflow"],
            overflow=True,
        )

    shared_all: set[str] = set()
    eligible: list[tuple[str, frozenset[str]]] = []
    for u in corroborators:
        u_anc = collect_ancestry(
            app,
            unit=u,
            working=working,
            max_nodes=max_nodes,
            _doc_cache=doc_cache,
            _unit_cache=unit_cache,
        )
        if u_anc.overflow:
            return CorroborationResult(
                independent_count=0,
                min_independent=min_independent,
                shared_ancestors=["ancestry_overflow"],
                overflow=True,
            )
        overlap = c_anc.nodes & u_anc.nodes
        if overlap:
            shared_all |= overlap
            continue
        eligible.append((u.id, u_anc.nodes))

    best_ids: list[str] = []
    if len(eligible) <= 16:

        def _dfs(idx: int, chosen: list[str], used: set[str]) -> None:
            nonlocal best_ids
            if len(chosen) > len(best_ids):
                best_ids = list(chosen)
            if len(chosen) >= min_independent or idx >= len(eligible):
                return
            if len(chosen) + (len(eligible) - idx) <= len(best_ids):
                return
            uid, unodes = eligible[idx]
            pair_overlap = used & unodes
            if not pair_overlap:
                chosen.append(uid)
                _dfs(idx + 1, chosen, used | unodes)
                chosen.pop()
            else:
                shared_all.update(pair_overlap)
            _dfs(idx + 1, chosen, used)

        _dfs(0, [], set())
    else:
        used_nodes: set[str] = set()
        for uid, unodes in eligible:
            pair_overlap = used_nodes & unodes
            if pair_overlap:
                shared_all.update(pair_overlap)
                continue
            best_ids.append(uid)
            used_nodes |= unodes
            if len(best_ids) >= min_independent:
                break

    return CorroborationResult(
        independent_count=len(best_ids),
        min_independent=min_independent,
        independent_ids=best_ids,
        shared_ancestors=sorted(shared_all),
        overflow=False,
    )
