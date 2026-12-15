from pathlib import Path

import pytest

from brain.config import ConfigError, load_config


def test_load_and_defaults(config_file, drive):
    c = load_config(config_file)
    assert c.service_dir == drive / "_brain"
    assert c.sources == ["drive", "obsidian", "tablet"]
    assert c.db_path.name == "brain.db"
    assert drive not in c.db_path.parents  # db outside Drive


def test_default_db_path_outside_drive(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(f"drive_root: {tmp_path}/D\n")
    c = load_config(p)
    assert tmp_path / "D" not in c.db_path.parents


def test_env_var(config_file, monkeypatch):
    monkeypatch.setenv("BRAIN_CONFIG", str(config_file))
    assert load_config().drive_root.name == "Drive"


def test_errors(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("sources: [a]\n")  # no drive_root
    with pytest.raises(ConfigError):
        load_config(bad)
    bad.write_text("drive_root: [unclosed")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_duplicate_sources(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("drive_root: /x\nsources: [a, a]\n")
    with pytest.raises(ConfigError):
        load_config(p)
