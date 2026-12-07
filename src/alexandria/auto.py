"""Background wake/sleep scheduler for single-process `alexandria serve`."""

from __future__ import annotations

import contextlib
import datetime
import logging
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import App
    from .jobs import JobMode

log = logging.getLogger(__name__)


def _parse_hhmm(val: str | None) -> tuple[int, int] | None:
    if not val:
        return None
    parts = val.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        h, m = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    return (h, m) if (0 <= h <= 23 and 0 <= m <= 59) else None


class Scheduler:
    """Runs periodic wake syncs and scheduled/threshold-triggered sleeps in one background thread."""

    def __init__(self, app: App, *, poll_seconds: float = 30.0) -> None:
        self.app = app
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_wake: datetime.datetime | None = None
        self._last_sleep: datetime.datetime | None = self._load_last_sleep()

    def _load_last_sleep(self) -> datetime.datetime | None:
        last = self.app.index.last_sleep_run()
        if not last:
            return None
        ts = last.get("finished_at") or last.get("started_at")
        if not ts:
            return None
        with contextlib.suppress(ValueError):
            dt = datetime.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            return dt.astimezone() if dt.tzinfo else dt
        return None

    def should_wake(self, now: datetime.datetime) -> bool:
        interval = max(1, self.app.cfg.auto.ingest_every_minutes)
        if self._last_wake is None:
            return True
        return (now - self._last_wake) >= datetime.timedelta(minutes=interval)

    def should_sleep(self, now: datetime.datetime) -> str | None:
        cfg = self.app.cfg.auto
        min_gap = datetime.timedelta(minutes=max(1, cfg.min_minutes_between_sleeps))
        if self._last_sleep is not None and (now - self._last_sleep) < min_gap:
            return None
        uncons = self.app.index.count_unconsolidated_chunks()
        if uncons >= cfg.sleep_when_buffer and cfg.sleep_when_buffer > 0:
            return f"buffer ({uncons} chunks)"
        # Only count actionable flags (those with a suggested_update that sleep will consume).
        actionable_flags = self.app.index.count_actionable_flags()
        if actionable_flags >= cfg.sleep_when_flags and cfg.sleep_when_flags > 0:
            return f"flags ({actionable_flags} open)"
        has_dirty = self.app.index.has_dirty_units()
        hhmm = _parse_hhmm(cfg.sleep_at)
        if hhmm is not None and (uncons > 0 or actionable_flags > 0 or has_dirty):
            target_today = now.replace(hour=hhmm[0], minute=hhmm[1], second=0, microsecond=0)
            if now >= target_today and (self._last_sleep is None or self._last_sleep < target_today):
                return f"scheduled ({cfg.sleep_at})"
        return None

    def _run_via_jobs(self, mode: JobMode) -> bool:
        """Start `mode` via JobManager (visible & controllable in UI) and wait until idle or stopped."""
        snap = self.app.jobs.start_or_resume(mode=mode)
        if snap.get("kind") != mode:
            return False
        while self.app.jobs.is_active and not self._stop.is_set():
            self._stop.wait(0.25)
        final = self.app.jobs.snapshot()
        if final.get("last_status") == "error":
            log.warning("Scheduled %s failed: %s", mode, final.get("last_error"))
        return True

    def tick(self, now: datetime.datetime | None = None) -> dict[str, str | bool]:
        now = now or datetime.datetime.now().astimezone()
        ran: dict[str, str | bool] = {"wake": False, "sleep": False}
        if self.app.jobs.is_active:
            return ran
        if self.should_wake(now):
            try:
                if self._run_via_jobs("wake"):
                    self._last_wake = now
                    ran["wake"] = True
            except Exception as exc:
                self._last_wake = now  # Back off until next wake interval.
                log.warning("Scheduled wake failed: %s", exc)
        if self._stop.is_set() or self.app.jobs.is_active:
            return ran
        reason = self.should_sleep(now)
        if reason is not None:
            try:
                if self._run_via_jobs("sleep"):
                    self._last_sleep = now
                    ran["sleep"] = reason
            except Exception as exc:
                self._last_sleep = now  # Back off for min_minutes_between_sleeps on failure.
                log.warning("Scheduled sleep (%s) failed: %s", reason, exc)
        return ran

    def start(self) -> None:
        if not self.app.cfg.auto.enabled or self._thread is not None:
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                self.tick()
                self._stop.wait(self.poll_seconds)

        self._thread = threading.Thread(target=_loop, name="alexandria-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
