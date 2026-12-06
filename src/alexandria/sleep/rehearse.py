"""Sleep stages 6 & 7 — retention rehearsal probes + dirty-unit reconciliation & orphan pruning.

Adapted from Santhosraj/distill (MIT).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..errors import LLMError
from ..llm.router import is_outage
from ..model import (
    ADMIN,
    Change,
    ChangeStatus,
    KnowledgeUnit,
    Op,
    Probe,
    UnitKind,
    UnitStatus,
    utcnow,
)
from ..serve.answer import ask
from .extract import quote_supported
from .prompts import JUDGE_SYSTEM, PROBE_SYSTEM, JudgeOut, ProbeOut
from .review import REGRESSION_KEY

if TYPE_CHECKING:
    from ..app import App


@dataclass
class RehearsalReport:
    sampled: int = 0
    passed: int = 0
    previously_passing: int = 0
    regressions: list[str] = field(default_factory=list)
    regression_rate: float = 0.0
    regression_opened: bool = False
    skipped: int = 0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.sampled if self.sampled else 0.0


@dataclass
class PruneReport:
    dirty_reconciled: int = 0
    archive_proposals: list[Change] = field(default_factory=list)


def ensure_probes(app: App, units: list[KnowledgeUnit]) -> int:
    made = 0
    for u in units:
        if u.kind == UnitKind.BRIEF or u.status != UnitStatus.ACTIVE:
            continue
        p = app.index.probe_for_unit(u.id)
        if p is not None and p.unit_version == u.version:
            continue
        try:
            out = app.llm.json(
                "fast",
                PROBE_SYSTEM,
                f"Title: {u.title}\n\n{u.body}",
                ProbeOut,
                purpose="probe",
            )
        except LLMError as e:
            if is_outage(e):
                raise
            continue
        app.index.add_probe(Probe(unit_id=u.id, unit_version=u.version, question=out.question, answer=out.answer))
        made += 1
    return made


def judge_answer(app: App, question: str, reference: str, candidate: str) -> JudgeOut:
    return app.llm.json(
        "fast",
        JUDGE_SYSTEM,
        f"Question: {question}\n\nReference answer: {reference}\n\nCandidate answer: {candidate}",
        JudgeOut,
        purpose="judge",
    )


def rehearse(app: App, run_id: str, touched: set[str]) -> RehearsalReport:
    rep = RehearsalReport()
    candidates: list[Probe] = []
    for p in app.index.active_probes():
        if p.unit_id in touched:
            continue
        u = app.index.get_unit(p.unit_id)
        if u is not None and u.status == UnitStatus.ACTIVE and u.version == p.unit_version:
            candidates.append(p)
    rng = random.Random(run_id)  # noqa: S311 -- deterministic sampling, not security
    sample = rng.sample(candidates, min(app.cfg.sleep.probe_sample, len(candidates)))
    for p in sample:
        try:
            ans = ask(app, p.question, [ADMIN], log=False)
            verdict = judge_answer(app, p.question, p.answer, ans.text)
        except LLMError as e:
            if is_outage(e):
                raise
            rep.skipped += 1
            continue
        prev = app.index.last_probe_result(p.id)
        app.index.add_probe_result(run_id, p.id, verdict.correct, verdict.reason)
        rep.sampled += 1
        rep.passed += int(verdict.correct)
        if prev is True:
            rep.previously_passing += 1
            if not verdict.correct:
                rep.regressions.append(p.id)
    if rep.previously_passing:
        rep.regression_rate = len(rep.regressions) / rep.previously_passing
        if rep.regression_rate > app.cfg.sleep.retention_drop_threshold:
            app.index.set_meta(REGRESSION_KEY, run_id)
            rep.regression_opened = True
    return rep


def reconcile_dirty_and_prune(app: App, run_id: str) -> PruneReport:
    """Reconcile dirty units whose sources/premises changed and propose ARCHIVE for orphaned units."""
    rep = PruneReport()
    pending_targets = {
        tid
        for chg in app.index.list_changes(status=ChangeStatus.PENDING)
        if chg.op == Op.ARCHIVE
        for tid in chg.target_ids
    }

    # Pass 1: orphan check (all Layer 1 source docs deleted -> propose ARCHIVE once).
    for u in app.index.list_units(statuses=[UnitStatus.ACTIVE.value]):
        if u.kind == UnitKind.BRIEF or not u.sources:
            continue
        doc_refs = [s for s in u.sources if not s.doc_id.startswith(("signal:", "unit:"))]
        if not doc_refs:
            continue
        live_docs = [d for s in doc_refs if (d := app.index.get_document(s.doc_id, include_traces=True)) is not None]
        if not live_docs and u.id not in pending_targets:
            archived = u.model_copy(
                update={
                    "status": UnitStatus.ARCHIVED,
                    "dirty": False,
                    "dirty_reason": None,
                    "version": u.version + 1,
                    "updated_at": utcnow(),
                }
            )
            chg = Change(
                run_id=run_id,
                op=Op.ARCHIVE,
                needs_review=True,
                unit=archived,
                target_ids=[u.id],
                target_versions={u.id: u.version},
                rationale="all source documents for this unit were deleted",
                confidence=1.0,
            )
            app.index.save_change(chg)
            rep.archive_proposals.append(chg)
            pending_targets.add(u.id)

    # Pass 2: fixed-point dirty reconciliation so premise -> dependent chains clean in one cycle.
    for _pass in range(10):
        progress = 0
        for u in app.index.dirty_units():
            if u.kind == UnitKind.BRIEF:
                continue
            # Check declared Layer 2 premise dependencies first.
            broken_premise: str | None = None
            for dep_id in u.depends_on:
                prem = app.index.get_unit(dep_id)
                if prem is None or prem.status != UnitStatus.ACTIVE or prem.dirty:
                    status_label = "missing" if prem is None else ("dirty" if prem.dirty else prem.status.value)
                    broken_premise = f"premise {dep_id} is {status_label}"
                    break
            if broken_premise is not None:
                if u.dirty_reason != broken_premise:
                    app.index.set_unit_dirty_reason(u.id, broken_premise)
                continue

            doc_refs = [s for s in u.sources if not s.doc_id.startswith(("signal:", "unit:"))]
            if not doc_refs:
                # Signal/premise-only unit whose premises are all active & clean.
                app.index.mark_unit_clean(u.id)
                app.vectors.set_units_dirty([u.id], dirty=False)
                rep.dirty_reconciled += 1
                progress += 1
                continue

            live_pairs = [
                (s, d) for s in doc_refs if (d := app.index.get_document(s.doc_id, include_traces=True)) is not None
            ]
            if not live_pairs:
                continue
            all_supported = all((not s.quote or quote_supported(s.quote, d.text)) for s, d in live_pairs)
            if all_supported and len(live_pairs) == len(doc_refs):
                hash_by_doc = {d.id: d.content_hash for _, d in live_pairs}
                updated_sources = [
                    s.model_copy(update={"doc_hash": hash_by_doc.get(s.doc_id, s.doc_hash)}) for s in u.sources
                ]
                app.save_unit(u.model_copy(update={"sources": updated_sources, "dirty": False, "dirty_reason": None}))
                app.vectors.set_units_dirty([u.id], dirty=False)
                rep.dirty_reconciled += 1
                progress += 1
            elif u.id not in pending_targets:
                archived = u.model_copy(
                    update={
                        "status": UnitStatus.ARCHIVED,
                        "dirty": False,
                        "dirty_reason": None,
                        "version": u.version + 1,
                        "updated_at": utcnow(),
                    }
                )
                chg = Change(
                    run_id=run_id,
                    op=Op.ARCHIVE,
                    needs_review=True,
                    unit=archived,
                    target_ids=[u.id],
                    target_versions={u.id: u.version},
                    rationale="cited passage no longer present after canonical document edit",
                    confidence=0.8,
                )
                app.index.save_change(chg)
                rep.archive_proposals.append(chg)
                pending_targets.add(u.id)
        if progress == 0:
            break
    return rep
