"""Sleep cycle: triage, extract, consolidate, review, reconcile/prune, briefs, promote, rehearse."""

from __future__ import annotations

import collections
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..errors import LLMCancelled, LLMError, LLMTimeout, ReviewError
from ..jobs import JobAborted, JobControl
from ..llm.router import is_outage
from ..model import Candidate, Change, ChangeStatus, Op, SignalStatus, UnitStatus, new_id
from .anticipate import promote, refresh_briefs
from .consolidate import Consolidator
from .extract import candidates_from_signals, extract_adaptive
from .rehearse import RehearsalReport, ensure_probes, reconcile_dirty_and_prune, rehearse
from .review import REGRESSION_KEY, apply_change, needs_review
from .triage import TriagePlan, plan_batches

if TYPE_CHECKING:
    from ..app import App

Progress = Callable[[str], None]


@dataclass
class SleepReport:
    run_id: str
    batches: int = 0
    chunks_read: int = 0
    chunks_skipped: int = 0
    candidates: int = 0
    ungrounded_dropped: int = 0
    signals_used: int = 0
    ops: dict[str, int] = field(default_factory=dict)
    applied: int = 0
    pending: int = 0
    dirty_reconciled: int = 0
    archive_proposals: int = 0
    briefs: int = 0
    promoted: int = 0
    probes_created: int = 0
    rehearsal: RehearsalReport | None = None
    commit: str | None = None
    errors: list[str] = field(default_factory=list)
    failed_chunks: list[str] = field(default_factory=list)
    touched_subjects: set[str] = field(default_factory=set)
    touched_units: set[str] = field(default_factory=set)

    def stats(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k not in ("rehearsal", "touched_subjects", "touched_units")}
        if self.rehearsal is not None:
            d["rehearsal"] = {**self.rehearsal.__dict__, "pass_rate": self.rehearsal.pass_rate}
        return d


def run_sleep(
    app: App,
    *,
    max_chunks: int | None = None,
    briefs: bool = True,
    rehearsal: bool = True,
    progress: Progress | None = None,
    control: JobControl | None = None,
    cumulative_progress: bool = False,
    exclude_chunk_ids: set[str] | None = None,
    extra_touched_subjects: set[str] | None = None,
    extra_touched_units: set[str] | None = None,
    max_briefs: int | None = None,
) -> SleepReport:
    """Run one complete sleep curation pass under the App OS file lock."""
    say = progress or (lambda _m: None)
    run_id = new_id("run")
    rep = SleepReport(run_id=run_id)
    ops_counter: collections.Counter[str] = collections.Counter()

    with app.sleep_lock():
        with app.lock():
            app.index.start_sleep_run(run_id)
            regression_open = app.index.get_meta(REGRESSION_KEY) is not None
        cons = Consolidator(app, run_id)
        touched_subjects: set[str] = set(extra_touched_subjects or ())
        touched_units: set[str] = set(extra_touched_units or ())

        cancel_ev = control.abort_event if control is not None else None
        handle_lock = threading.Lock()

        def _commit_change(change: Change) -> tuple[int, int]:
            with handle_lock, app.lock():
                reg_open = regression_open or (app.index.get_meta(REGRESSION_KEY) is not None)
                change.needs_review = needs_review(app, change, reg_open)
                ops_counter[change.op.value] += 1
                applied_d = 0
                pending_d = 0
                if change.op == Op.NOOP:
                    change.status = ChangeStatus.APPLIED
                    app.index.save_change(change)
                elif change.needs_review:
                    app.index.save_change(change)
                    rep.pending += 1
                    pending_d = 1
                else:
                    app.index.save_change(change)
                    try:
                        apply_change(app, change)
                    except ReviewError as e:
                        change.status = ChangeStatus.STALE
                        change.note = str(e)
                        app.index.save_change(change)
                        rep.errors.append(str(e))
                        return 0, 0
                    rep.applied += 1
                    applied_d = 1
                    if change.unit is not None:
                        touched_units.add(change.unit.id)
                        touched_subjects.add(change.unit.subject)
                cons.record(change)
                return applied_d, pending_d

        def handle(cand: Candidate) -> tuple[int, int]:
            if control is not None:
                control.check_pause_or_abort()
            change: Change = cons.decide(cand, cancel_event=cancel_ev)
            return _commit_change(change)

        try:
            if control is not None:
                control.check_pause_or_abort()
                if max_chunks != 0:
                    control.report(stage="triage", message="Triaging unconsolidated chunks…")
            plan = (
                TriagePlan() if max_chunks == 0 else plan_batches(app, max_chunks, exclude_chunk_ids=exclude_chunk_ids)
            )
            if plan.skipped:
                with app.lock():
                    app.index.mark_chunks_consolidated(plan.skipped)
            rep.chunks_skipped = len(plan.skipped)
            total_batch_chunks = sum(len(b) for b in plan.batches)
            say(f"triage: {total_batch_chunks} chunks in {len(plan.batches)} batches")
            if control is not None:
                if not cumulative_progress:
                    control.report(
                        stage="extract",
                        chunks_done=len(plan.skipped),
                        chunks_total=total_batch_chunks + len(plan.skipped),
                        batches_done=0,
                        batches_total=len(plan.batches),
                    )
                else:
                    if plan.skipped:
                        control.add_chunks_done(len(plan.skipped))
                    control.report(
                        stage="extract",
                        batches_done=0,
                        batches_total=len(plan.batches),
                    )

            workers = max(1, int(app.cfg.sleep.concurrency))

            def _extract_one(idx: int, batch: list[Any]) -> tuple[list[Candidate], int, LLMError | None]:
                if cancel_ev is not None and cancel_ev.is_set():
                    raise LLMCancelled("extraction cancelled")
                say(f"extract: batch {idx}/{len(plan.batches)} ({len(batch)} chunks)")
                try:
                    cands, dropped = extract_adaptive(app, batch, say, cancel_event=cancel_ev)
                    return cands, dropped, None
                except LLMCancelled:
                    raise
                except LLMError as e:
                    return [], 0, e

            def _handle_subject_group(subj_cands: list[Candidate]) -> tuple[int, int, list[str]]:
                g_applied = 0
                g_pending = 0
                g_errors: list[str] = []
                for cand in subj_cands:
                    try:
                        a_d, p_d = handle(cand)
                    except LLMError as e:
                        if is_outage(e):
                            raise
                        g_errors.append(f"consolidate {cand.title[:40]}: {e}")
                        continue
                    g_applied += a_d
                    g_pending += p_d
                return g_applied, g_pending, g_errors

            def _decide_safe(
                cand: Candidate,
                rel: list[Any],
            ) -> tuple[Change | None, LLMError | None]:
                if control is not None:
                    control.check_pause_or_abort()
                try:
                    return cons.decide(cand, cancel_event=cancel_ev, related=rel), None
                except LLMCancelled:
                    raise
                except LLMError as e:
                    return None, e

            def _consolidate_parallel_waves(batch_cands: list[Candidate]) -> tuple[int, int, list[str]]:
                g_applied = 0
                g_pending = 0
                g_errors: list[str] = []
                vecs = app.embedder.embed([f"{c.title}\n{c.body}" for c in batch_cands])
                pending = list(zip(batch_cands, vecs, strict=True))
                with ThreadPoolExecutor(max_workers=min(workers, len(batch_cands))) as cpool:
                    while pending:
                        if control is not None:
                            control.check_pause_or_abort()
                        wave, pending = cons.pick_independent_wave(pending, workers)
                        snaps = [cons.snapshot_versions(rel) for _c, _v, rel in wave]
                        if len(wave) == 1:
                            cand0, _qv0, rel0 = wave[0]
                            results = [_decide_safe(cand0, rel0)]
                        else:
                            futs = [cpool.submit(_decide_safe, cand, rel) for cand, _qv, rel in wave]
                            results = []
                            try:
                                for fut in futs:
                                    results.append(fut.result())
                            except BaseException:
                                for fut in futs:
                                    fut.cancel()
                                raise

                        wave_recorded: list[tuple[Any, Any]] = []
                        for idx, ((cand, qv, rel), snap_ver, (change, err)) in enumerate(
                            zip(wave, snaps, results, strict=True)
                        ):
                            if err is not None:
                                if is_outage(err):
                                    raise err
                                g_errors.append(f"consolidate {cand.title[:40]}: {err}")
                                continue
                            if idx > 0 and cons.has_wave_conflict(cand, qv, rel, snap_ver, wave_recorded):
                                try:
                                    change = cons.decide(cand, cancel_event=cancel_ev)
                                except LLMError as re_err:
                                    if is_outage(re_err):
                                        raise
                                    g_errors.append(f"consolidate {cand.title[:40]}: {re_err}")
                                    continue
                            if change is None:
                                continue
                            a_d, p_d = _commit_change(change)
                            g_applied += a_d
                            g_pending += p_d
                            if change.op in (Op.ADD, Op.MERGE, Op.UPDATE, Op.SUPERSEDE) and change.unit is not None:
                                rec_vec = cons.vectors.get(change.unit.id)
                                if rec_vec is not None:
                                    wave_recorded.append((change.unit, rec_vec))
                return g_applied, g_pending, g_errors

            def _finish_batch(batch_idx: int, batch: list[Any], cands: list[Candidate], dropped: int) -> None:
                rep.ungrounded_dropped += dropped
                rep.candidates += len(cands)
                batch_applied = 0
                batch_pending = 0
                if control is not None and cands:
                    control.report(
                        stage="consolidate",
                        message=f"Consolidating {len(cands)} candidates from batch {batch_idx}/{len(plan.batches)}",
                    )
                if workers > 1 and len(cands) > 1:
                    g_a, g_p, g_errs = _consolidate_parallel_waves(cands)
                else:
                    g_a, g_p, g_errs = _handle_subject_group(cands)
                batch_applied += g_a
                batch_pending += g_p
                rep.errors.extend(g_errs)
                with app.lock():
                    app.index.mark_chunks_consolidated([c.id for c in batch])
                rep.batches += 1
                rep.chunks_read += len(batch)
                if control is not None:
                    control.add_chunks_done(len(batch), applied_delta=batch_applied, pending_delta=batch_pending)
                    control.report(
                        stage="extract",
                        batches_done=rep.batches,
                        batches_total=len(plan.batches),
                    )

            consecutive_timeouts = 0

            def _handle_batch_error(batch_idx: int, batch: list[Any], err: LLMError) -> None:
                nonlocal consecutive_timeouts
                if is_outage(err):
                    raise err
                if isinstance(err, LLMTimeout):
                    consecutive_timeouts += 1
                    if consecutive_timeouts >= 3:
                        raise err
                else:
                    consecutive_timeouts = 0
                rep.errors.append(f"batch {batch_idx}: {err}")
                rep.failed_chunks.extend(c.id for c in batch)

            if workers > 1 and len(plan.batches) > 1:
                # Sliding-window producer-consumer pipeline: prefetch up to `workers` extract batches so
                # extraction overlaps with deterministic sequential consolidation without oversubscribing GPU slots.
                in_flight: collections.deque[
                    tuple[int, list[Any], Future[tuple[list[Candidate], int, LLMError | None]]]
                ] = collections.deque()
                next_submit = 0
                total_batches = len(plan.batches)
                pool = ThreadPoolExecutor(max_workers=min(workers, total_batches))
                try:
                    while next_submit < total_batches or in_flight:
                        if control is not None:
                            control.check_pause_or_abort()
                        while next_submit < total_batches and len(in_flight) < workers:
                            if control is not None and (control.is_paused or control.is_aborted):
                                break
                            b_idx = next_submit + 1
                            batch_ref = plan.batches[next_submit]
                            fut = pool.submit(_extract_one, b_idx, batch_ref)
                            in_flight.append((b_idx, batch_ref, fut))
                            next_submit += 1
                        if not in_flight:
                            continue
                        b_idx, batch_ref, fut = in_flight.popleft()
                        if control is not None:
                            active_span = f"{b_idx}–{next_submit}" if next_submit > b_idx else str(b_idx)
                            control.report(
                                stage="extract",
                                message=f"Pipelining batches {active_span}/{total_batches} (×{workers})",
                            )
                        cands, dropped, err = fut.result()
                        if err is not None:
                            _handle_batch_error(b_idx, batch_ref, err)
                            continue
                        consecutive_timeouts = 0
                        _finish_batch(b_idx, batch_ref, cands, dropped)
                except BaseException:
                    for _idx, _b, fut in in_flight:
                        fut.cancel()
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True)
            else:
                for i, batch in enumerate(plan.batches, 1):
                    if control is not None:
                        control.check_pause_or_abort()
                    cands, dropped, err = _extract_one(i, batch)
                    if err is not None:
                        _handle_batch_error(i, batch, err)
                        continue
                    consecutive_timeouts = 0
                    _finish_batch(i, batch, cands, dropped)

            if control is not None:
                control.check_pause_or_abort()
            signal_cands = candidates_from_signals(app, app.index.list_signals(status=SignalStatus.OPEN))
            if signal_cands:
                total_sigs = len(signal_cands)
                if control is not None:
                    control.report(
                        stage="signals",
                        stage_done=0,
                        stage_total=total_sigs,
                        stage_unit="signals",
                        message=f"Processing open signals (0/{total_sigs})…",
                    )
                for idx, (cand, sig) in enumerate(signal_cands, 1):
                    if control is not None:
                        control.check_pause_or_abort()
                    a_d, p_d = handle(cand)
                    with app.lock():
                        app.index.set_signal_status(sig.id, SignalStatus.CONSUMED)
                    rep.signals_used += 1
                    if control is not None:
                        if a_d or p_d:
                            control.add_chunks_done(0, applied_delta=a_d, pending_delta=p_d)
                        control.report(
                            stage="signals",
                            stage_done=idx,
                            stage_total=total_sigs,
                            stage_unit="signals",
                            message=f"Processed signal {idx}/{total_sigs}: {cand.title[:50]}",
                        )

            # Reconcile dirty units & propose ARCHIVE for orphaned units.
            if control is not None:
                control.check_pause_or_abort()
                control.report(stage="reconcile", message="Reconciling dirty units…")
            with app.lock():
                dirty_subjects = {u.subject for u in app.index.dirty_units()}
                pr = reconcile_dirty_and_prune(app, run_id, control=control)
                rep.dirty_reconciled = pr.dirty_reconciled
                rep.archive_proposals = len(pr.archive_proposals)
                rep.pending += rep.archive_proposals
                touched_subjects |= dirty_subjects

                rep.touched_subjects = set(touched_subjects)
                rep.touched_units = set(touched_units)
                rep.ops = dict(ops_counter)
                rep.commit = app.git_store.commit(
                    f"Sleep {run_id}: {rep.applied} applied, {rep.pending} for review\n\n"
                    + ", ".join(f"{k} {v}" for k, v in sorted(ops_counter.items()))
                )

            if briefs and touched_subjects:
                if control is not None:
                    control.check_pause_or_abort()
                    control.report(
                        stage="briefs", message=f"Refreshing topic briefs ({len(touched_subjects)} subjects)…"
                    )
                say(f"anticipate: refreshing briefs for {len(touched_subjects)} subject(s)")
                written_briefs, archived_briefs = refresh_briefs(
                    app, touched_subjects, max_briefs=max_briefs, control=control
                )
                rep.briefs = len(written_briefs)
                if written_briefs or archived_briefs:
                    with app.lock():
                        app.git_store.commit(
                            f"Sleep {run_id}: refresh {rep.briefs} topic briefs ({archived_briefs} archived)"
                        )

            rep.promoted = len(promote(app))

            if rehearsal:
                if control is not None:
                    control.check_pause_or_abort()
                    control.report(stage="rehearse", message="Generating probes and checking retention…")
                say("rehearse: generating probes and checking retention")
                fetched_touched = app.index.units_by_id(touched_units) if touched_units else {}
                new_units = [u for u in fetched_touched.values() if u.status == UnitStatus.ACTIVE]
                rep.probes_created = ensure_probes(app, new_units, control=control)
                rep.rehearsal = rehearse(app, run_id, touched_units, control=control)
        except (JobAborted, LLMCancelled):
            rep.ops = dict(ops_counter)
            with app.lock():
                app.index.finish_sleep_run(run_id, "abandoned", rep.stats())
                app.git_store.commit(f"Sleep {run_id} (abandoned: {rep.applied} applied, {rep.pending} for review)")
            raise JobAborted("job abandoned by user") from None
        except Exception as e:
            rep.ops = dict(ops_counter)
            rep.errors.append(f"{type(e).__name__}: {e}")
            with app.lock():
                app.index.finish_sleep_run(run_id, "failed", rep.stats())
                app.git_store.commit(f"Sleep {run_id} (partial, failed)")
            raise

        with app.lock():
            app.index.finish_sleep_run(run_id, "ok" if not rep.errors else "ok_with_errors", rep.stats())
        app.webhooks.enqueue("sleep.completed", {"run_id": run_id, **rep.stats()})
        return rep
