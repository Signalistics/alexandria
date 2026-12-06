"""Sleep cycle: triage, extract, consolidate, review, reconcile/prune, briefs, promote, rehearse."""

from __future__ import annotations

import collections
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..errors import LLMError, ReviewError
from ..llm.router import is_outage
from ..model import Candidate, Change, ChangeStatus, Op, SignalStatus, UnitStatus, new_id
from .anticipate import promote, refresh_briefs
from .consolidate import Consolidator
from .extract import candidates_from_signals, extract_adaptive
from .rehearse import RehearsalReport, ensure_probes, reconcile_dirty_and_prune, rehearse
from .review import REGRESSION_KEY, apply_change, needs_review
from .triage import plan_batches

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

    def stats(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "rehearsal"}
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
) -> SleepReport:
    """Run one complete sleep curation pass under the App OS file lock."""
    say = progress or (lambda _m: None)
    run_id = new_id("run")
    rep = SleepReport(run_id=run_id)
    ops_counter: collections.Counter[str] = collections.Counter()

    with app.lock():
        app.index.start_sleep_run(run_id)
        regression_open = app.index.get_meta(REGRESSION_KEY) is not None
        cons = Consolidator(app, run_id)
        touched_subjects: set[str] = set()
        touched_units: set[str] = set()

        def handle(cand: Candidate) -> None:
            change: Change = cons.decide(cand)
            change.needs_review = needs_review(app, change, regression_open)
            ops_counter[change.op.value] += 1
            if change.op == Op.NOOP:
                change.status = ChangeStatus.APPLIED
                app.index.save_change(change)
            elif change.needs_review:
                app.index.save_change(change)
                rep.pending += 1
            else:
                app.index.save_change(change)
                try:
                    apply_change(app, change)
                except ReviewError as e:
                    change.status = ChangeStatus.STALE
                    change.note = str(e)
                    app.index.save_change(change)
                    rep.errors.append(str(e))
                    return
                rep.applied += 1
                if change.unit is not None:
                    touched_units.add(change.unit.id)
                    touched_subjects.add(change.unit.subject)
            cons.record(change)

        try:
            plan = plan_batches(app, max_chunks)
            app.index.mark_chunks_consolidated(plan.skipped)
            rep.chunks_skipped = len(plan.skipped)
            say(f"triage: {sum(len(b) for b in plan.batches)} chunks in {len(plan.batches)} batches")

            workers = max(1, int(app.cfg.sleep.concurrency))

            def _extract_one(idx: int, batch: list[Any]) -> tuple[list[Candidate], int, LLMError | None]:
                say(f"extract: batch {idx}/{len(plan.batches)} ({len(batch)} chunks)")
                try:
                    cands, dropped = extract_adaptive(app, batch, say)
                    return cands, dropped, None
                except LLMError as e:
                    return [], 0, e

            if workers > 1 and len(plan.batches) > 1:
                # Extract in parallel windows while consolidating strictly in deterministic batch order.
                for start in range(0, len(plan.batches), workers):
                    window = plan.batches[start : start + workers]
                    with ThreadPoolExecutor(max_workers=min(workers, len(window))) as pool:
                        futures = [pool.submit(_extract_one, start + offset + 1, b) for offset, b in enumerate(window)]
                        results = [f.result() for f in futures]
                    for offset, (batch, (cands, dropped, err)) in enumerate(zip(window, results, strict=True)):
                        if err is not None:
                            if is_outage(err):
                                raise err
                            rep.errors.append(f"batch {start + offset + 1}: {err}")
                            continue
                        rep.ungrounded_dropped += dropped
                        rep.candidates += len(cands)
                        for cand in cands:
                            handle(cand)
                        app.index.mark_chunks_consolidated([c.id for c in batch])
                        rep.batches += 1
                        rep.chunks_read += len(batch)
            else:
                for i, batch in enumerate(plan.batches, 1):
                    cands, dropped, err = _extract_one(i, batch)
                    if err is not None:
                        if is_outage(err):
                            raise err
                        rep.errors.append(f"batch {i}: {err}")
                        continue
                    rep.ungrounded_dropped += dropped
                    rep.candidates += len(cands)
                    for cand in cands:
                        handle(cand)
                    app.index.mark_chunks_consolidated([c.id for c in batch])
                    rep.batches += 1
                    rep.chunks_read += len(batch)

            signal_cands = candidates_from_signals(app, app.index.list_signals(status=SignalStatus.OPEN))
            for cand, sig in signal_cands:
                handle(cand)
                app.index.set_signal_status(sig.id, SignalStatus.CONSUMED)
                rep.signals_used += 1

            # Reconcile dirty units & propose ARCHIVE for orphaned units.
            dirty_subjects = {u.subject for u in app.index.dirty_units()}
            pr = reconcile_dirty_and_prune(app, run_id)
            rep.dirty_reconciled = pr.dirty_reconciled
            rep.archive_proposals = len(pr.archive_proposals)
            rep.pending += rep.archive_proposals
            touched_subjects |= dirty_subjects

            rep.ops = dict(ops_counter)
            rep.commit = app.git_store.commit(
                f"Sleep {run_id}: {rep.applied} applied, {rep.pending} for review\n\n"
                + ", ".join(f"{k} {v}" for k, v in sorted(ops_counter.items()))
            )

            if briefs and touched_subjects:
                say(f"anticipate: refreshing briefs for {len(touched_subjects)} subject(s)")
                written_briefs, archived_briefs = refresh_briefs(app, touched_subjects)
                rep.briefs = len(written_briefs)
                if written_briefs or archived_briefs:
                    app.git_store.commit(
                        f"Sleep {run_id}: refresh {rep.briefs} topic briefs ({archived_briefs} archived)"
                    )

            rep.promoted = len(promote(app))

            if rehearsal:
                say("rehearse: generating probes and checking retention")
                fetched_touched = app.index.units_by_id(touched_units) if touched_units else {}
                new_units = [u for u in fetched_touched.values() if u.status == UnitStatus.ACTIVE]
                rep.probes_created = ensure_probes(app, new_units)
                rep.rehearsal = rehearse(app, run_id, touched_units)
        except Exception as e:
            rep.ops = dict(ops_counter)
            rep.errors.append(f"{type(e).__name__}: {e}")
            app.index.finish_sleep_run(run_id, "failed", rep.stats())
            app.git_store.commit(f"Sleep {run_id} (partial, failed)")
            raise

        app.index.finish_sleep_run(run_id, "ok" if not rep.errors else "ok_with_errors", rep.stats())
        return rep
