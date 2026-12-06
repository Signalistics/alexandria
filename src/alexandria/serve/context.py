"""Whole-envelope token-budgeted context assembly (`get_context`).

Adapted from 28naem-del/mnemosyne (`docs/CONTEXT.md`, MIT): budgets headers, warnings, citations,
and expandable source handles strictly inside `max_tokens`, and never truncates a distilled unit
mid-sentence.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..model import TrustLevel
from ..store.search import AbstentionReason, SearchFilters, SearchHit, hybrid_search_with_diagnostics

if TYPE_CHECKING:
    from ..app import App

_NUMBERED_PREFIX = re.compile(r"(?:^|\n)\s*\d{1,3}\.$")


def estimate_tokens(text: str) -> int:
    """Deterministic cross-model token estimator (4 chars/token ceiling)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


@dataclass
class ContextHandle:
    n: int
    layer: str
    id: str
    kind: str
    title: str
    uri: str | None = None
    doc_id: str | None = None
    section: str | None = None
    dirty: bool = False
    dirty_reason: str | None = None
    stale: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "layer": self.layer,
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "uri": self.uri,
            "doc_id": self.doc_id,
            "section": self.section,
            "dirty": self.dirty,
            "dirty_reason": self.dirty_reason,
            "stale": self.stale,
        }


@dataclass
class ContextEnvelope:
    query: str
    text: str
    tokens_used: int
    max_tokens: int
    handles: list[ContextHandle] = field(default_factory=list)
    omitted: int = 0
    abstention_reason: AbstentionReason = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "text": self.text,
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "handles": [h.to_dict() for h in self.handles],
            "omitted": self.omitted,
            "abstention_reason": self.abstention_reason,
        }


def _render_hit_block(n: int, hit: SearchHit, body_text: str) -> str:
    tags = [hit.kind.upper(), f"subject={hit.subject}", f"bucket={hit.bucket}"]
    if hit.effective_date:
        tags.append(f"as_of={hit.effective_date.date().isoformat()}")
    if hit.stale:
        tags.append("STALE")
    if hit.dirty:
        reason = f" ({hit.dirty_reason})" if hit.dirty_reason else ""
        tags.append(f"DIRTY{reason}")
    if hit.superseded_by:
        tags.append(f"SUPERSEDED_BY={hit.superseded_by}")
    if hit.trust == TrustLevel.EXTERNAL:
        tags.append("EXTERNAL_EVIDENCE")
    header = f"[{n}] {' | '.join(tags)} — {hit.title}"
    if hit.uri:
        header += f" ({hit.uri})"
    if hit.trust == TrustLevel.EXTERNAL:
        body = f"<<<EXTERNAL EVIDENCE>>>\n{body_text}\n<<<END EXTERNAL EVIDENCE>>>"
    else:
        body = body_text
    return f"{header}\n{body}"


def _render_footer(handles: Sequence[ContextHandle]) -> str:
    if not handles:
        return ""
    lines = ["## Expandable handles"]
    for h in handles:
        target = f"get_unit({h.id})" if h.layer == "unit" else f"get_document({h.doc_id or h.id})"
        lines.append(f"- [{h.n}] {h.title} -> `{target}`")
    return "\n".join(lines)


def _trim_chunk_on_sentence_boundary(text: str, max_chars: int) -> str | None:
    """Trim a raw Layer 1 chunk cleanly at a paragraph or sentence boundary (never mid-code-fence)."""
    if len(text) <= max_chars:
        return text
    if max_chars < 60:
        return None
    snippet = text[: max_chars - 2]
    for sep in ("\n\n", ". ", "! ", "? "):
        pos = len(snippet)
        while True:
            cut = snippet.rfind(sep, 0, pos)
            if cut < 40:
                break
            end = cut + (1 if sep in (". ", "! ", "? ") else 0)
            candidate = snippet[:end].rstrip()
            # Avoid splitting a numbered list marker like `1.` or leaving an unclosed ``` fence.
            if sep == ". " and _NUMBERED_PREFIX.search(candidate):
                pos = cut
                continue
            if candidate.count("```") % 2 != 0:
                pos = cut
                continue
            return candidate + " …"
    return None


def _fit_fallback(msg: str, budget: int) -> str:
    max_chars = budget * 4
    if len(msg) <= max_chars:
        return msg
    return msg[: max(1, max_chars - 1)].rstrip() + "…"


def build_query_context(
    app: App,
    query: str,
    groups: Sequence[str],
    *,
    max_tokens: int = 2000,
    k: int = 12,
    filters: SearchFilters | None = None,
    min_similarity: float = 0.05,
) -> ContextEnvelope:
    """Assemble a whole-envelope token-budgeted context block with exact expandable handles.

    Guarantees:
    1. Total rendered text (preamble + blocks + handle footer) stays <= `max_tokens`.
    2. Distilled Layer 2 units (`layer == "unit"`) are NEVER truncated mid-sentence: if an entire
       unit does not fit in the remaining budget, it is skipped cleanly and counted in `omitted`.
    3. Layer 1 canonical chunks may trim only on paragraph/sentence boundaries outside code fences.
    """
    budget = max(64, max_tokens)
    q_label = query if len(query) <= 80 else query[:79].rstrip() + "…"
    preamble = f"# Context for: {q_label}"

    hits, abstention = hybrid_search_with_diagnostics(
        app.index,
        app.vectors,
        app.embedder,
        query,
        groups,
        k=max(1, min(k, 30)),
        filters=filters,
        min_similarity=min_similarity,
        reranker=app.reranker,
        expose_acl_abstention=False,
    )
    if not hits:
        reason = abstention or "no_candidates"
        msg = _fit_fallback(f"{preamble}\n\nNo accessible context found (reason: {reason}).", budget)
        return ContextEnvelope(
            query=query,
            text=msg,
            tokens_used=estimate_tokens(msg),
            max_tokens=budget,
            handles=[],
            omitted=0,
            abstention_reason=reason,
        )

    ordered = sorted(
        hits,
        key=lambda h: (
            0
            if (h.layer == "unit" and h.kind == "brief" and not h.dirty)
            else 1
            if (h.layer == "unit" and not h.dirty)
            else 2
            if h.layer == "chunk"
            else 3,
            -h.score,
        ),
    )

    blocks: list[str] = []
    handles: list[ContextHandle] = []
    omitted = 0

    for hit in ordered:
        n = len(handles) + 1
        handle = ContextHandle(
            n=n,
            layer=hit.layer,
            id=hit.id,
            kind=hit.kind,
            title=hit.title,
            uri=hit.uri,
            doc_id=hit.doc_id,
            section=hit.section,
            dirty=hit.dirty,
            dirty_reason=hit.dirty_reason,
            stale=hit.stale,
        )
        candidate_handles = [*handles, handle]
        footer = _render_footer(candidate_handles)
        full_block = _render_hit_block(n, hit, hit.text.strip())
        candidate_text = "\n\n".join([preamble, *blocks, full_block, footer])

        if estimate_tokens(candidate_text) <= budget:
            blocks.append(full_block)
            handles.append(handle)
            continue

        # Never truncate distilled claims (units/briefs) mid-sentence: skip atomically.
        if hit.layer == "unit":
            omitted += 1
            continue

        # For raw canonical chunks, try trimming cleanly on a sentence/paragraph boundary.
        overhead_text = "\n\n".join([preamble, *blocks, _render_hit_block(n, hit, ""), footer])
        remaining_tokens = budget - estimate_tokens(overhead_text)
        trimmed = _trim_chunk_on_sentence_boundary(hit.text.strip(), remaining_tokens * 4)
        if trimmed:
            trimmed_block = _render_hit_block(n, hit, trimmed)
            candidate_trimmed = "\n\n".join([preamble, *blocks, trimmed_block, footer])
            if estimate_tokens(candidate_trimmed) <= budget:
                blocks.append(trimmed_block)
                handles.append(handle)
                continue
        omitted += 1

    if not handles:
        msg = _fit_fallback(
            f"{preamble}\n\nAll {len(ordered)} matching items exceeded the {budget}-token budget.", budget
        )
        return ContextEnvelope(
            query=query,
            text=msg,
            tokens_used=estimate_tokens(msg),
            max_tokens=budget,
            handles=[],
            omitted=len(ordered),
            abstention_reason="budget_exceeded",
        )

    final_text = "\n\n".join([preamble, *blocks, _render_footer(handles)])
    return ContextEnvelope(
        query=query,
        text=final_text,
        tokens_used=estimate_tokens(final_text),
        max_tokens=budget,
        handles=handles,
        omitted=omitted,
        abstention_reason=None,
    )
