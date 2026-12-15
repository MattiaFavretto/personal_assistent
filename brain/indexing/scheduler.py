"""Daily scheduler for incremental `brain update` runs (plus manual trigger)."""
from __future__ import annotations

import logging
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from brain.config.schema import BrainConfig
from brain.index import open_db
from brain.models import ModelRouter

from .pipeline import IndexingPipeline, RunReport

log = logging.getLogger("brain.scheduler")


def next_run_time(now: datetime, daily_time: str) -> datetime:
    """Compute the next wall-clock datetime matching ``daily_time`` (HH:MM) strictly after ``now``."""
    hh, mm = (int(x) for x in daily_time.split(":", 1))
    candidate = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate


def default_update_runner(cfg: BrainConfig) -> RunReport:
    """Open a fresh DB connection and run incremental update."""
    conn = open_db(cfg.db_path)  # type: ignore[arg-type]
    try:
        router = ModelRouter(cfg, conn)
        return IndexingPipeline(cfg, conn, router).update()
    finally:
        conn.close()


class DailyScheduler:
    """In-process daily scheduler using a wakeup Event + manual trigger."""

    def __init__(
        self,
        cfg: BrainConfig,
        *,
        run_fn: Callable[[], RunReport] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ):
        self.cfg = cfg
        self._run_fn = run_fn or (lambda: default_update_runner(cfg))
        self._now_fn = now_fn or datetime.now
        self._stop_event = threading.Event()
        self._run_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_run_at: datetime | None = None
        self.last_report: RunReport | None = None
        self.last_error: str | None = None
        self.next_run_at: datetime | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """Start the background scheduler if enabled in config."""
        if not self.cfg.scheduler.enabled:
            return False
        if self.is_running:
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="brain-scheduler", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
        self.next_run_at = None

    def trigger_now(self) -> RunReport:
        """Run an incremental update immediately (serialized against scheduled runs)."""
        with self._run_lock:
            try:
                rep = self._run_fn()
                self.last_run_at = self._now_fn()
                self.last_report = rep
                self.last_error = None
                return rep
            except Exception as e:
                self.last_run_at = self._now_fn()
                self.last_error = str(e)
                raise

    def status(self) -> dict:
        now = self._now_fn()
        nxt = self.next_run_at or (
            next_run_time(now, self.cfg.scheduler.daily_time) if self.cfg.scheduler.enabled else None
        )
        return {
            "enabled": self.cfg.scheduler.enabled,
            "daily_time": self.cfg.scheduler.daily_time,
            "running": self.is_running,
            "next_run_at": nxt.isoformat(timespec="seconds") if nxt else None,
            "last_run_at": self.last_run_at.isoformat(timespec="seconds") if self.last_run_at else None,
            "last_error": self.last_error,
        }

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            now = self._now_fn()
            target = next_run_time(now, self.cfg.scheduler.daily_time)
            self.next_run_at = target
            wait_s = max(0.0, (target - now).total_seconds())
            if self._stop_event.wait(timeout=wait_s):
                break
            try:
                self.trigger_now()
            except Exception as e:
                log.exception("Scheduled update failed: %s", e)


def cron_snippet(cfg: BrainConfig, config_path: Path | None = None) -> str:
    """Return an OS crontab line matching scheduler.daily_time."""
    hh, mm = (int(x) for x in cfg.scheduler.daily_time.split(":", 1))
    exe = sys.executable
    cfg_flag = f" -c {config_path}" if config_path else ""
    return f"{mm} {hh} * * * {exe} -m brain.cli{cfg_flag} update"
