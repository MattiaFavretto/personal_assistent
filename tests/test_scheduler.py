import threading
from datetime import datetime, timedelta

import pytest
import yaml

from brain.cli import main
from brain.config import BrainConfig
from brain.indexing import DailyScheduler, RunReport, next_run_time


def test_scheduler_config_validation(tmp_path):
    cfg = BrainConfig(drive_root=tmp_path, scheduler={"enabled": True, "daily_time": "06:30"})
    assert cfg.scheduler.enabled is True
    assert cfg.scheduler.daily_time == "06:30"

    with pytest.raises(ValueError):
        BrainConfig(drive_root=tmp_path, scheduler={"daily_time": "25:00"})
    with pytest.raises(ValueError):
        BrainConfig(drive_root=tmp_path, scheduler={"daily_time": "3:00"})
    with pytest.raises(ValueError):
        BrainConfig(drive_root=tmp_path, scheduler={"daily_time": "noon"})


def test_next_run_time():
    now = datetime(2026, 11, 12, 10, 0, 0)
    assert next_run_time(now, "14:30") == datetime(2026, 11, 12, 14, 30, 0)
    assert next_run_time(now, "10:00") == datetime(2026, 11, 13, 10, 0, 0)
    assert next_run_time(now, "03:00") == datetime(2026, 11, 13, 3, 0, 0)


def test_daily_scheduler_trigger_and_lifecycle(tmp_path):
    cfg_disabled = BrainConfig(drive_root=tmp_path, scheduler={"enabled": False, "daily_time": "03:00"})
    sched_off = DailyScheduler(cfg_disabled, run_fn=lambda: RunReport(kind="update"))
    assert sched_off.start() is False
    assert sched_off.is_running is False
    assert sched_off.status()["next_run_at"] is None

    # Trigger manually works even when automatic schedule is disabled
    rep = sched_off.trigger_now()
    assert rep.kind == "update"
    assert sched_off.last_run_at is not None

    # Enabled scheduler fires when target time is reached
    ran = threading.Event()
    calls = 0

    def fake_run():
        nonlocal calls
        calls += 1
        ran.set()
        return RunReport(kind="update", folders_indexed=1)

    # Set daily_time 1 second ahead using a controlled clock for first check, then future
    base_now = datetime(2026, 11, 12, 2, 59, 59, 950_000)
    tick = 0

    def fake_now():
        nonlocal tick
        tick += 1
        if tick == 1:
            return base_now
        return base_now + timedelta(seconds=10)

    cfg_on = BrainConfig(drive_root=tmp_path, scheduler={"enabled": True, "daily_time": "03:00"})
    sched = DailyScheduler(cfg_on, run_fn=fake_run, now_fn=fake_now)
    assert sched.start() is True
    assert sched.is_running is True
    assert ran.wait(timeout=2.0)
    sched.stop()
    assert sched.is_running is False
    assert calls >= 1


def test_cli_schedule_status_and_cron(tmp_path, capsys):
    cfg_path = tmp_path / "brain.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "drive_root": str(tmp_path),
            "scheduler": {"enabled": True, "daily_time": "04:15"},
        })
    )
    assert main(["-c", str(cfg_path), "schedule", "status"]) == 0
    out = capsys.readouterr().out
    assert "enabled   : True" in out
    assert "daily_time: 04:15" in out

    assert main(["-c", str(cfg_path), "schedule", "cron"]) == 0
    cron_out = capsys.readouterr().out
    assert "15 4 * * *" in cron_out
    assert "update" in cron_out
