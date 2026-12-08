"""Controllable background job runner with live progress, Pause/Resume, Abandon, and Catch-Up."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .errors import LLMCancelled, LLMError, LLMTimeout
from .llm.router import is_outage
from .model import utcnow

if TYPE_CHECKING:
    from .app import App

log = logging.getLogger(__name__)

JobMode = Literal["catchup", "sleep", "wake"]
JobState = Literal["idle", "running", "paused", "abandoning"]


class JobAborted(Exception):
    """Raised cooperatively when a running or paused job is abandoned by the operator."""


class JobControl:
    """Cooperative pause, resume, abandon, and progress-reporting hook passed to sleep/wake."""

    def __init__(self, manager: JobManager) -> None:
        self._manager = manager
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._abort_event = threading.Event()

    @property
    def is_paused(self) -> bool:
        return not self._resume_event.is_set()

    @property
    def is_aborted(self) -> bool:
        return self._abort_event.is_set()

    @property
    def abort_event(self) -> threading.Event:
        return self._abort_event

    def pause(self) -> None:
        self._resume_event.clear()

    def resume(self) -> None:
        self._resume_event.set()

    def abort(self) -> None:
        self._abort_event.set()
        self._resume_event.set()

    def check_pause_or_abort(self) -> None:
        """Pause cleanly at a safe boundary or raise JobAborted if abandoned."""
        if self._abort_event.is_set():
            raise JobAborted("job abandoned by user")
        if not self._resume_event.is_set():
            self._manager._set_state(
                "paused", stage="paused", message="Paused — click Start to resume or Abandon to stop"
            )
            while not self._resume_event.is_set():
                if self._abort_event.is_set():
                    raise JobAborted("job abandoned while paused")
                self._resume_event.wait(timeout=0.25)
            if self._abort_event.is_set():
                raise JobAborted("job abandoned while paused")
            self._manager._set_state("running", message="Resuming…")

    def report(
        self,
        *,
        stage: str | None = None,
        message: str | None = None,
        chunks_done: int | None = None,
        chunks_total: int | None = None,
        batches_done: int | None = None,
        batches_total: int | None = None,
        applied: int | None = None,
        pending: int | None = None,
        wave: int | None = None,
        deferred_chunks: int | None = None,
    ) -> None:
        self._manager._update_progress(
            stage=stage,
            message=message,
            chunks_done=chunks_done,
            chunks_total=chunks_total,
            batches_done=batches_done,
            batches_total=batches_total,
            applied=applied,
            pending=pending,
            wave=wave,
            deferred_chunks=deferred_chunks,
        )

    def add_chunks_done(self, delta: int, *, applied_delta: int = 0, pending_delta: int = 0) -> None:
        self._manager._add_progress(delta, applied_delta=applied_delta, pending_delta=pending_delta)


@dataclass
class _JobRecord:
    state: JobState = "idle"
    kind: JobMode | None = None
    stage: str = "idle"
    message: str = "Idle"
    wave: int = 0
    chunks_done: int = 0
    chunks_total: int = 0
    batches_done: int = 0
    batches_total: int = 0
    applied: int = 0
    pending: int = 0
    deferred_chunks: int = 0
    started_mono: float | None = None
    started_at: str | None = None
    updated_at: str | None = None
    finished_at: str | None = None
    last_status: str | None = None
    last_error: str | None = None
    last_summary: dict[str, Any] | None = None


def _sleep_interruptible(ctrl: JobControl, seconds: float) -> None:
    """Sleep while remaining immediately responsive to Pause and Abandon requests."""
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        ctrl.check_pause_or_abort()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.25, remaining))


class JobManager:
    """Single-worker background runner for Wake, Sleep, and multi-wave Catch-Up jobs."""

    def __init__(self, app: App) -> None:
        self.app = app
        self._lock = threading.Lock()
        self._rec = _JobRecord()
        self._control: JobControl | None = None
        self._thread: threading.Thread | None = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._rec.state in ("running", "paused", "abandoning")

    def _set_state(self, state: JobState, *, stage: str | None = None, message: str | None = None) -> None:
        with self._lock:
            self._rec.state = state
            if stage is not None:
                self._rec.stage = stage
            if message is not None:
                self._rec.message = message
            self._rec.updated_at = utcnow().isoformat()

    def _update_progress(
        self,
        *,
        stage: str | None = None,
        message: str | None = None,
        chunks_done: int | None = None,
        chunks_total: int | None = None,
        batches_done: int | None = None,
        batches_total: int | None = None,
        applied: int | None = None,
        pending: int | None = None,
        wave: int | None = None,
        deferred_chunks: int | None = None,
    ) -> None:
        with self._lock:
            if stage is not None:
                self._rec.stage = stage
            if message is not None:
                self._rec.message = message
            if chunks_done is not None:
                self._rec.chunks_done = chunks_done
            if chunks_total is not None:
                self._rec.chunks_total = chunks_total
            if batches_done is not None:
                self._rec.batches_done = batches_done
            if batches_total is not None:
                self._rec.batches_total = batches_total
            if applied is not None:
                self._rec.applied = applied
            if pending is not None:
                self._rec.pending = pending
            if wave is not None:
                self._rec.wave = wave
            if deferred_chunks is not None:
                self._rec.deferred_chunks = deferred_chunks
            self._rec.updated_at = utcnow().isoformat()

    def _add_progress(self, chunks_delta: int, *, applied_delta: int = 0, pending_delta: int = 0) -> None:
        with self._lock:
            self._rec.chunks_done += chunks_delta
            self._rec.applied += applied_delta
            self._rec.pending += pending_delta
            self._rec.updated_at = utcnow().isoformat()

    def _build_snapshot_unlocked(self, remaining: int) -> dict[str, Any]:
        r = self._rec
        pct = 0.0
        if r.chunks_total > 0:
            pct = min(100.0, round((r.chunks_done / r.chunks_total) * 100.0, 1))
        elif r.state == "idle" and r.last_status == "ok":
            pct = 100.0
        elapsed_s: float | None = None
        chunks_per_min: float | None = None
        eta_seconds: int | None = None
        if r.started_mono is not None and r.state in ("running", "paused", "abandoning"):
            elapsed_s = max(0.0, time.monotonic() - r.started_mono)
            if r.chunks_done > 0 and elapsed_s >= 2.0:
                rate_per_s = r.chunks_done / elapsed_s
                chunks_per_min = round(rate_per_s * 60.0, 1)
                rem_target = max(0, r.chunks_total - r.chunks_done)
                if rem_target > 0 and rate_per_s > 0:
                    eta_seconds = int(round(rem_target / rate_per_s))
        return {
            "state": r.state,
            "kind": r.kind,
            "stage": r.stage,
            "message": r.message,
            "wave": r.wave,
            "chunks_done": r.chunks_done,
            "chunks_total": r.chunks_total,
            "batches_done": r.batches_done,
            "batches_total": r.batches_total,
            "applied": r.applied,
            "pending": r.pending,
            "deferred_chunks": r.deferred_chunks,
            "remaining_unconsolidated": remaining,
            "percent": pct,
            "elapsed_seconds": int(round(elapsed_s)) if elapsed_s is not None else None,
            "chunks_per_min": chunks_per_min,
            "eta_seconds": eta_seconds,
            "started_at": r.started_at,
            "updated_at": r.updated_at,
            "finished_at": r.finished_at,
            "last_status": r.last_status,
            "last_error": r.last_error,
            "last_summary": r.last_summary,
            "pause_requested": bool(self._control and self._control.is_paused),
        }

    def snapshot(self) -> dict[str, Any]:
        remaining = self.app.index.count_unconsolidated_chunks()
        with self._lock:
            return self._build_snapshot_unlocked(remaining)

    def start_or_resume(
        self,
        mode: JobMode = "catchup",
        *,
        max_chunks: int | None = None,
        wave_size: int | None = None,
        briefs_at_end: bool | None = None,
        rehearsal_at_end: bool | None = None,
    ) -> dict[str, Any]:
        """Resume a paused job, return current state if already running, or start a new job."""
        with self._lock:
            if self._rec.state == "paused" and self._control is not None:
                self._control.resume()
                self._rec.state = "running"
                self._rec.message = "Resuming…"
                self._rec.updated_at = utcnow().isoformat()
                return self._build_snapshot_unlocked(self.app.index.count_unconsolidated_chunks())
            if self._rec.state in ("running", "abandoning"):
                return self._build_snapshot_unlocked(self.app.index.count_unconsolidated_chunks())

            now = utcnow().isoformat()
            ctrl = JobControl(self)
            self._control = ctrl
            uncons = self.app.index.count_unconsolidated_chunks()
            initial_total = 0
            if mode == "catchup":
                initial_total = uncons
            elif mode == "sleep":
                cap = max_chunks or self.app.cfg.sleep.max_chunks_per_run
                initial_total = min(uncons, cap) if uncons else 0

            self._rec = _JobRecord(
                state="running",
                kind=mode,
                stage="starting",
                message=f"Starting {mode}…",
                wave=1 if mode in ("catchup", "sleep") else 0,
                chunks_done=0,
                chunks_total=initial_total,
                started_mono=time.monotonic(),
                started_at=now,
                updated_at=now,
            )

            t = threading.Thread(
                target=self._run_worker,
                args=(mode, ctrl, max_chunks, wave_size, briefs_at_end, rehearsal_at_end),
                name=f"alexandria-job-{mode}",
                daemon=True,
            )
            self._thread = t
            t.start()
            return self._build_snapshot_unlocked(uncons)

    def pause(self) -> dict[str, Any]:
        """Request a clean pause at the next batch boundary (resumable with Start)."""
        with self._lock:
            if self._rec.state == "running" and self._control is not None:
                self._control.pause()
                self._rec.state = "paused"
                self._rec.message = "Pausing after current batch… (click Start to resume)"
                self._rec.updated_at = utcnow().isoformat()
        return self.snapshot()

    def abandon(self) -> dict[str, Any]:
        """Abandon a running or paused job cleanly at the next safe boundary."""
        with self._lock:
            if self._rec.state in ("running", "paused") and self._control is not None:
                self._control.abort()
                self._rec.state = "abandoning"
                self._rec.stage = "abandoning"
                self._rec.message = "Abandoning run (committing completed batches)…"
                self._rec.updated_at = utcnow().isoformat()
        return self.snapshot()

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            ctrl = self._control
            t = self._thread
        if ctrl is not None:
            ctrl.abort()
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _run_worker(
        self,
        mode: JobMode,
        ctrl: JobControl,
        max_chunks: int | None,
        wave_size: int | None,
        briefs_at_end: bool | None,
        rehearsal_at_end: bool | None,
    ) -> None:
        from .ingest.wake import run_wake
        from .sleep.cycle import run_sleep

        summary: dict[str, Any] = {"mode": mode}
        try:
            if mode == "wake":
                ctrl.report(stage="wake", message="Scanning sources and indexing changes…")
                rep = run_wake(self.app, control=ctrl)
                summary = {**rep.__dict__, "mode": "wake"}
            elif mode == "sleep":
                rep = run_sleep(
                    self.app,
                    max_chunks=max_chunks,
                    control=ctrl,
                    progress=lambda msg: ctrl.report(message=msg),
                )
                summary = {**rep.stats(), "mode": "sleep"}
            else:
                # Multi-wave catch-up: drain backlog cleanly without rebuilding briefs/probes every wave.
                w_size = max(1, wave_size or self.app.cfg.sleep.catchup_wave_size)
                do_briefs = self.app.cfg.sleep.catchup_briefs_at_end if briefs_at_end is None else briefs_at_end
                do_rehearsal = (
                    self.app.cfg.sleep.catchup_rehearsal_at_end if rehearsal_at_end is None else rehearsal_at_end
                )
                max_outage_retries = max(0, int(self.app.cfg.sleep.catchup_outage_retries))
                outage_backoff = max(0.0, float(self.app.cfg.sleep.catchup_outage_backoff_s))
                outage_streak = 0
                wave = 0
                total_read = 0
                total_applied = 0
                total_pending = 0
                total_errors: list[str] = []
                deferred_chunks: set[str] = set()
                accum_subjects: set[str] = set()
                accum_units: set[str] = set()

                while True:
                    ctrl.check_pause_or_abort()
                    remaining = self.app.index.count_unconsolidated_chunks()
                    eligible = remaining - len(deferred_chunks)
                    if eligible <= 0:
                        break
                    wave += 1
                    ctrl.report(
                        wave=wave,
                        stage="extract",
                        message=f"Wave {wave} · {eligible} chunks left in queue",
                    )
                    try:
                        rep = run_sleep(
                            self.app,
                            max_chunks=w_size,
                            briefs=False,
                            rehearsal=False,
                            control=ctrl,
                            cumulative_progress=True,
                            exclude_chunk_ids=deferred_chunks,
                            progress=lambda msg, w=wave: ctrl.report(message=f"Wave {w} · {msg}"),
                        )
                    except LLMError as exc:
                        if not (is_outage(exc) or isinstance(exc, LLMTimeout)) or outage_streak >= max_outage_retries:
                            raise
                        outage_streak += 1
                        delay = min(60.0, outage_backoff * (2 ** (outage_streak - 1)))
                        log.warning(
                            "Catchup wave %d paused on transient LLM failure (%s); retrying in %.1fs (%d/%d)",
                            wave,
                            exc,
                            delay,
                            outage_streak,
                            max_outage_retries,
                        )
                        ctrl.report(
                            stage="waiting_llm",
                            message=(
                                f"LLM slow/unreachable — retrying wave {wave} in {int(round(delay))}s "
                                f"({outage_streak}/{max_outage_retries})…"
                            ),
                        )
                        wave -= 1
                        _sleep_interruptible(ctrl, delay)
                        continue
                    outage_streak = 0
                    total_read += rep.chunks_read + rep.chunks_skipped
                    total_applied += rep.applied
                    total_pending += rep.pending
                    total_errors.extend(rep.errors)
                    accum_subjects.update(rep.touched_subjects)
                    accum_units.update(rep.touched_units)
                    if rep.failed_chunks:
                        deferred_chunks.update(rep.failed_chunks)
                        ctrl.report(deferred_chunks=len(deferred_chunks))
                    if rep.chunks_read == 0 and rep.chunks_skipped == 0 and not rep.failed_chunks:
                        break
                    # Brief yield so HTTP readers/writers & lock waiters stay responsive between waves.
                    time.sleep(0.05)

                ctrl.check_pause_or_abort()
                if do_briefs or do_rehearsal:
                    # Include subjects missing clean briefs and a bounded batch of units missing probes
                    # so resumed catch-ups after a restart still build all briefs and probes.
                    final_subjects = set(accum_subjects)
                    if do_briefs:
                        final_subjects.update(
                            self.app.index.subjects_needing_briefs(self.app.cfg.sleep.brief_min_units)
                        )
                    final_units = set(accum_units)
                    if do_rehearsal:
                        # Cap probe creation on large backlogs so finalize doesn't stall for hours.
                        if len(final_units) > 100:
                            final_units = set(sorted(final_units)[:100])
                        if len(final_units) < 100:
                            missing = self.app.index.units_missing_probes(limit=100 - len(final_units))
                            final_units.update(missing)
                    final_max_briefs = max(self.app.cfg.sleep.max_briefs_per_run, len(final_subjects) * 4)
                    final_streak = 0
                    while True:
                        ctrl.check_pause_or_abort()
                        ctrl.report(
                            stage="briefs",
                            message=f"Final pass: refreshing briefs ({len(final_subjects)} subjects) & probes…",
                        )
                        try:
                            final_rep = run_sleep(
                                self.app,
                                max_chunks=0,
                                briefs=do_briefs,
                                rehearsal=do_rehearsal,
                                control=ctrl,
                                cumulative_progress=True,
                                exclude_chunk_ids=deferred_chunks,
                                extra_touched_subjects=final_subjects,
                                extra_touched_units=final_units,
                                max_briefs=final_max_briefs,
                                progress=lambda msg: ctrl.report(message=f"Final pass · {msg}"),
                            )
                            break
                        except LLMError as exc:
                            if (
                                not (is_outage(exc) or isinstance(exc, LLMTimeout))
                                or final_streak >= max_outage_retries
                            ):
                                raise
                            final_streak += 1
                            delay = min(60.0, outage_backoff * (2 ** (final_streak - 1)))
                            log.warning(
                                "Catchup final pass paused on transient LLM failure (%s); retrying in %.1fs (%d/%d)",
                                exc,
                                delay,
                                final_streak,
                                max_outage_retries,
                            )
                            ctrl.report(
                                stage="waiting_llm",
                                message=(
                                    f"LLM slow/unreachable — retrying final pass in {int(round(delay))}s "
                                    f"({final_streak}/{max_outage_retries})…"
                                ),
                            )
                            _sleep_interruptible(ctrl, delay)
                    total_applied += final_rep.applied
                    total_pending += final_rep.pending
                    total_errors.extend(final_rep.errors)

                summary = {
                    "mode": "catchup",
                    "waves": wave,
                    "chunks_processed": total_read,
                    "applied": total_applied,
                    "pending": total_pending,
                    "deferred_chunks": len(deferred_chunks),
                    "errors": total_errors[:20],
                }

            now = utcnow().isoformat()
            with self._lock:
                self._rec.state = "idle"
                self._rec.stage = "done"
                self._rec.message = f"Completed {mode}"
                self._rec.finished_at = now
                self._rec.updated_at = now
                self._rec.last_status = "ok"
                self._rec.last_error = None
                self._rec.last_summary = summary
                self._control = None
        except (JobAborted, LLMCancelled):
            now = utcnow().isoformat()
            with self._lock:
                self._rec.state = "idle"
                self._rec.stage = "abandoned"
                self._rec.message = f"Abandoned {mode} (completed batches saved)"
                self._rec.finished_at = now
                self._rec.updated_at = now
                self._rec.last_status = "abandoned"
                self._rec.last_error = None
                self._control = None
        except Exception as exc:
            log.warning("Background job %s failed: %s", mode, exc)
            now = utcnow().isoformat()
            with self._lock:
                self._rec.state = "idle"
                self._rec.stage = "error"
                self._rec.message = f"Failed: {exc}"
                self._rec.finished_at = now
                self._rec.updated_at = now
                self._rec.last_status = "error"
                self._rec.last_error = str(exc)
                self._control = None
