"""Sleep stages 6 & 7 — retention rehearsal probes + dirty-unit reconciliation & orphan pruning.

Adapted from Santhosraj/distill (MIT).
"""

from __future__ import annotations

import collections
import random
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..errors import LLMCancelled, LLMError
from ..jobs import JobAborted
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
    from ..jobs import JobControl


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


def ensure_probes(app: App, units: list[KnowledgeUnit], *, control: JobControl | None = None) -> int:
    todo: list[KnowledgeUnit] = []
    for u in units:
        if u.kind == UnitKind.BRIEF or u.status != UnitStatus.ACTIVE:
            continue
        p = app.index.probe_for_unit(u.id)
        if p is not None and p.unit_version == u.version:
            continue
        todo.append(u)
    if not todo:
        return 0

    cancel_ev = control.abort_event if control is not None else None

    def _gen(u: KnowledgeUnit) -> tuple[KnowledgeUnit, ProbeOut | None, LLMError | None]:
        if cancel_ev is not None and cancel_ev.is_set():
            raise LLMCancelled("probe generation cancelled")
        llm_kw: dict[str, Any] = {}
        if cancel_ev is not None:
            llm_kw["cancel_event"] = cancel_ev
        try:
            out = app.llm.json(
                "fast",
                PROBE_SYSTEM,
                f"Title: {u.title}\n\n{u.body}",
                ProbeOut,
                purpose="probe",
                **llm_kw,
            )
            return u, out, None
        except LLMCancelled:
            raise
        except LLMError as e:
            return u, None, e

    total = len(todo)
    if control is not None:
        control.report(
            stage="probes",
            stage_done=0,
            stage_total=total,
            stage_unit="probes",
            message=f"Generating retention probes (0/{total})…",
        )

    made = 0
    done = 0

    def _finish_probe(u: KnowledgeUnit, out: ProbeOut | None, err: LLMError | None) -> None:
        nonlocal made, done
        if err is not None:
            if is_outage(err):
                raise err
        elif out is not None:
            with app.lock():
                app.index.add_probe(
                    Probe(unit_id=u.id, unit_version=u.version, question=out.question, answer=out.answer)
                )
            made += 1
        done += 1
        if control is not None:
            control.report(
                stage="probes",
                stage_done=done,
                stage_total=total,
                stage_unit="probes",
                message=f"Generating probes: {done}/{total} ({made} created)",
            )

    workers = max(1, int(app.cfg.sleep.concurrency))
    if workers > 1 and total > 1:
        in_flight: collections.deque[Future[tuple[KnowledgeUnit, ProbeOut | None, LLMError | None]]] = (
            collections.deque()
        )
        next_submit = 0
        pool = ThreadPoolExecutor(max_workers=min(workers, total))
        try:
            while next_submit < total or in_flight:
                if control is not None:
                    control.check_pause_or_abort()
                while next_submit < total and len(in_flight) < workers:
                    if control is not None and (control.is_paused or control.is_aborted):
                        break
                    in_flight.append(pool.submit(_gen, todo[next_submit]))
                    next_submit += 1
                if not in_flight:
                    continue
                fut = in_flight.popleft()
                u, out, err = fut.result()
                _finish_probe(u, out, err)
        except BaseException:
            for fut in in_flight:
                fut.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    else:
        for u in todo:
            if control is not None:
                control.check_pause_or_abort()
            u_res, out, err = _gen(u)
            _finish_probe(u_res, out, err)
    return made


def judge_answer(
    app: App,
    question: str,
    reference: str,
    candidate: str,
    *,
    cancel_event: threading.Event | None = None,
) -> JudgeOut:
    llm_kw: dict[str, Any] = {}
    if cancel_event is not None:
        llm_kw["cancel_event"] = cancel_event
    return app.llm.json(
        "fast",
        JUDGE_SYSTEM,
        f"Question: {question}\n\nReference answer: {reference}\n\nCandidate answer: {candidate}",
        JudgeOut,
        purpose="judge",
        **llm_kw,
    )


def rehearse(app: App, run_id: str, touched: set[str], *, control: JobControl | None = None) -> RehearsalReport:
    rep = RehearsalReport()
    cancel_ev = control.abort_event if control is not None else None
    probes = [p for p in app.index.active_probes() if p.unit_id not in touched]
    units = app.index.units_by_id([p.unit_id for p in probes]) if probes else {}
    candidates = [
        p
        for p in probes
        if (u := units.get(p.unit_id)) is not None and u.status == UnitStatus.ACTIVE and u.version == p.unit_version
    ]
    rng = random.Random(run_id)  # noqa: S311 -- deterministic sampling, not security
    sample = rng.sample(candidates, min(app.cfg.sleep.probe_sample, len(candidates)))
    total_sample = len(sample)
    if control is not None and total_sample > 0:
        control.report(
            stage="rehearse",
            stage_done=0,
            stage_total=total_sample,
            stage_unit="probes",
            message=f"Rehearsing retention probes (0/{total_sample})…",
        )
    for idx, p in enumerate(sample, 1):
        if control is not None:
            control.check_pause_or_abort()
        try:
            ans = ask(app, p.question, [ADMIN], log=False, cancel_event=cancel_ev)
            verdict = judge_answer(app, p.question, p.answer, ans.text, cancel_event=cancel_ev)
        except LLMCancelled:
            raise
        except LLMError as e:
            if is_outage(e):
                raise
            rep.skipped += 1
            if control is not None:
                control.report(
                    stage="rehearse",
                    stage_done=idx,
                    stage_total=total_sample,
                    stage_unit="probes",
                    message=f"Rehearsing retention: {idx}/{total_sample} ({rep.passed} passed, {rep.skipped} skipped)",
                )
            continue
        prev = app.index.last_probe_result(p.id)
        app.index.add_probe_result(run_id, p.id, verdict.correct, verdict.reason)
        rep.sampled += 1
        rep.passed += int(verdict.correct)
        if prev is True:
            rep.previously_passing += 1
            if not verdict.correct:
                rep.regressions.append(p.id)
        if control is not None:
            control.report(
                stage="rehearse",
                stage_done=idx,
                stage_total=total_sample,
                stage_unit="probes",
                message=(
                    f"Rehearsing retention: {idx}/{total_sample} "
                    f"({rep.passed} passed, {len(rep.regressions)} regressions)"
                ),
            )
    if rep.previously_passing:
        rep.regression_rate = len(rep.regressions) / rep.previously_passing
        if rep.regression_rate > app.cfg.sleep.retention_drop_threshold:
            app.index.set_meta(REGRESSION_KEY, run_id)
            rep.regression_opened = True
    return rep


def _propose_archive(
    app: App,
    u: KnowledgeUnit,
    run_id: str,
    rationale: str,
    confidence: float,
    rep: PruneReport,
    pending_targets: set[str],
) -> None:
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
        rationale=rationale,
        confidence=confidence,
    )
    app.index.save_change(chg)
    rep.archive_proposals.append(chg)
    pending_targets.add(u.id)


def reconcile_dirty_and_prune(app: App, run_id: str, *, control: JobControl | None = None) -> PruneReport:
    """Reconcile dirty units whose sources/premises changed and propose ARCHIVE for orphaned units."""
    rep = PruneReport()
    pending_targets = {
        tid
        for chg in app.index.list_changes(status=ChangeStatus.PENDING)
        if chg.op == Op.ARCHIVE
        for tid in chg.target_ids
    }

    # Pass 1: orphan check (all Layer 1 source docs deleted -> propose ARCHIVE once), batched.
    active_units = app.index.list_units(statuses=[UnitStatus.ACTIVE.value])
    all_referenced_doc_ids = {
        s.doc_id
        for u in active_units
        if u.kind != UnitKind.BRIEF
        for s in u.sources
        if s.doc_id and not s.doc_id.startswith(("signal:", "unit:"))
    }
    live_doc_ids = app.index.live_document_ids(all_referenced_doc_ids) if all_referenced_doc_ids else set()
    for u in active_units:
        if u.kind == UnitKind.BRIEF or not u.sources:
            continue
        doc_refs = [s for s in u.sources if not s.doc_id.startswith(("signal:", "unit:"))]
        if not doc_refs:
            continue
        if not any(s.doc_id in live_doc_ids for s in doc_refs) and u.id not in pending_targets:
            _propose_archive(
                app,
                u,
                run_id,
                "all source documents for this unit were deleted",
                1.0,
                rep,
                pending_targets,
            )

    # Pass 2: fixed-point dirty reconciliation so premise -> dependent chains clean in one cycle.
    doc_cache: dict[str, object] = {}

    def _get_doc(doc_id: str):
        if doc_id not in doc_cache:
            doc_cache[doc_id] = app.index.get_document(doc_id, include_traces=True)
        return doc_cache[doc_id]

    initial_dirty_total = len([u for u in app.index.dirty_units() if u.kind != UnitKind.BRIEF])
    if control is not None and initial_dirty_total > 0:
        control.report(
            stage="reconcile",
            stage_done=0,
            stage_total=initial_dirty_total,
            stage_unit="units",
            message=f"Reconciling dirty units (0/{initial_dirty_total})…",
        )
    seen_dirty_ids: set[str] = set()

    for _pass in range(10):
        progress = 0
        dirty_list = [u for u in app.index.dirty_units() if u.kind != UnitKind.BRIEF]
        if not dirty_list:
            break
        dep_ids = {dep_id for u in dirty_list for dep_id in u.depends_on}
        dep_units = app.index.units_by_id(dep_ids) if dep_ids else {}
        for u in dirty_list:
            if control is not None and control.is_aborted:
                raise JobAborted("job abandoned by user")
            seen_dirty_ids.add(u.id)
            # Check declared Layer 2 premise dependencies first.
            broken_premise: str | None = None
            for dep_id in u.depends_on:
                prem = dep_units.get(dep_id)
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
                if control is not None and initial_dirty_total > 0:
                    done_n = min(initial_dirty_total, len(seen_dirty_ids))
                    control.report(
                        stage="reconcile",
                        stage_done=done_n,
                        stage_total=initial_dirty_total,
                        stage_unit="units",
                        message=(
                            f"Reconciling dirty units: {done_n}/{initial_dirty_total} "
                            f"({rep.dirty_reconciled} cleaned)"
                        ),
                    )
                continue

            live_pairs = [(s, d) for s in doc_refs if (d := _get_doc(s.doc_id)) is not None]
            if not live_pairs:
                continue
            all_supported = all((not s.quote or quote_supported(s.quote, d.text)) for s, d in live_pairs)
            if all_supported and len(live_pairs) == len(doc_refs):
                hash_by_doc = {d.id: d.content_hash for _, d in live_pairs}
                updated_sources = [
                    s.model_copy(update={"doc_hash": hash_by_doc.get(s.doc_id, s.doc_hash)}) for s in u.sources
                ]
                app.save_unit(u.model_copy(update={"sources": updated_sources, "dirty": False, "dirty_reason": None}))
                rep.dirty_reconciled += 1
                progress += 1
            elif u.id not in pending_targets:
                _propose_archive(
                    app,
                    u,
                    run_id,
                    "cited passage no longer present after canonical document edit",
                    0.8,
                    rep,
                    pending_targets,
                )
            if control is not None and initial_dirty_total > 0 and (
                len(seen_dirty_ids) % 10 == 0 or len(seen_dirty_ids) >= initial_dirty_total
            ):
                done_n = min(initial_dirty_total, len(seen_dirty_ids))
                control.report(
                    stage="reconcile",
                    stage_done=done_n,
                    stage_total=initial_dirty_total,
                    stage_unit="units",
                    message=f"Reconciling dirty units: {done_n}/{initial_dirty_total} ({rep.dirty_reconciled} cleaned)",
                )
        if progress == 0:
            break
    return rep
