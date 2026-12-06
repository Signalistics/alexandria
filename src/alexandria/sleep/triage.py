"""Sleep stage 1 — triage: batch unconsolidated chunks oldest-first, skipping trivial slices."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..model import Chunk, DistillMode

if TYPE_CHECKING:
    from ..app import App


@dataclass
class TriagePlan:
    batches: list[list[Chunk]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def plan_batches(app: App, max_chunks: int | None = None) -> TriagePlan:
    """Batch unconsolidated chunks isolated by (trace, quarantine, trust, distill_mode, acl).

    Strict partitioning guarantees a quarantined/external/restricted chunk never shares an
    extraction prompt with clean internal/everyone chunks.
    """
    cfg = app.cfg.sleep
    limit = max_chunks if max_chunks is not None else cfg.max_chunks_per_run
    raw = app.index.unconsolidated_chunks(limit=limit)
    plan = TriagePlan()
    groups: dict[tuple[bool, bool, str, str, tuple[str, ...]], list[Chunk]] = collections.defaultdict(list)

    for ch in raw:
        if ch.distill_mode == DistillMode.SKIP or len(ch.text.strip()) < cfg.min_chunk_chars:
            plan.skipped.append(ch.id)
            continue
        key = (
            ch.connector == "traces",
            ch.quarantine,
            ch.trust.value,
            ch.distill_mode.value,
            tuple(sorted(ch.acl)),
        )
        groups[key].append(ch)

    step = max(1, cfg.batch_chunks)
    for bucket_chunks in groups.values():
        for i in range(0, len(bucket_chunks), step):
            plan.batches.append(bucket_chunks[i : i + step])
    return plan
