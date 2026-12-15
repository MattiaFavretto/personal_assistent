import json
from pathlib import Path

import pytest
import yaml

from brain.cli import main
from brain.config import BrainConfig
from brain.config.schema import PriceSettings, ProfileConfig
from brain.index import connect, search
from brain.indexing import IndexingPipeline, parse_frontmatter
from brain.models import FakeAdapter, ModelRouter
from brain.models.types import AdapterError


def _make_indexer_fake(calls_log: list[str] | None = None, fail_on: str | None = None):
    """Dynamic FakeAdapter returning valid JSON keyed by files mentioned in the prompt."""
    import re

    def responder(messages):
        user_msg = messages[-1].content
        first_line = user_msg.splitlines()[0] if user_msg else ""
        if calls_log is not None:
            calls_log.append(first_line)
        if fail_on and fail_on in user_msg:
            raise AdapterError(f"simulated model failure for {fail_on}")
        # Extract filenames from "### File to describe: <name> (<kind>)"
        files = {}
        for m in re.finditer(r"^### File to describe: (\S+) \(([^)]+)\)", user_msg, re.MULTILINE):
            fname, kind = m.group(1), m.group(2)
            if "Detail level: high" in user_msg:
                files[fname] = (
                    f"Detailed summary of {fname} ({kind}). Covers core concepts and methods. "
                    f"Key concepts: indexing, {fname.split('.')[0]}."
                )
            else:
                files[fname] = f"One-line summary of {fname}."
        return json.dumps({
            "purpose": f"Purpose for {first_line}. Contains organized study and project materials.",
            "keywords": ["notes", "index", "test"],
            "files": files,
        })

    # Pre-seed plenty of callable items
    return FakeAdapter([responder] * 100)


def _setup_pipeline(tree: Path, tmp_path: Path, folder_rules: dict | None = None, fake=None):
    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db" / "brain.db",
        folder_rules=folder_rules or {},
        models={
            "profiles": {
                "idx": ProfileConfig(
                    adapter="fake",
                    model="fake-idx",
                    price=PriceSettings(input=1.0, output=2.0),
                ),
            },
            "roles": {"indexer": "idx"},
        },
    )
    conn = connect(cfg.db_path)
    router = ModelRouter(cfg, conn)
    if fake is None:
        fake = _make_indexer_fake()
    router.register_adapter("idx", fake)
    return cfg, conn, router, fake, IndexingPipeline(cfg, conn, router)


def test_init_detail_levels_inheritance_and_overrides(tree, tmp_path):
    rules = {
        ".": {"index": {"detail": "low"}},
        "scuola": {"index": {"detail": "mid"}},
        "scuola/ml/deep": {"index": {"detail": "high"}},
        "lavoro": {"index": {"enabled": False}},
    }
    cfg, conn, router, fake, pipe = _setup_pipeline(tree, tmp_path, rules)
    rep = pipe.init(run_ocr_step=False)

    assert rep.errors == []
    assert rep.folders_indexed > 0

    # drive/scuola/ml -> inherited 'mid' from 'scuola'
    ml_idx = cfg.service_dir / "index/obsidian/scuola/ml/INDEX.md"
    assert ml_idx.is_file()
    fm_ml, body_ml = parse_frontmatter(ml_idx.read_text())
    assert fm_ml["detail"] == "mid"
    assert fm_ml["source"] == "obsidian"
    assert fm_ml["path"] == "scuola/ml"
    assert fm_ml["content_hash"]
    assert "## Files" in body_ml
    assert "`reti.md`" in body_ml
    assert "## Subfolders" in body_ml and "`deep/`" in body_ml

    # obsidian/scuola/ml/deep -> overridden to 'high'
    deep_idx = cfg.service_dir / "index/obsidian/scuola/ml/deep/INDEX.md"
    fm_deep, body_deep = parse_frontmatter(deep_idx.read_text())
    assert fm_deep["detail"] == "high"
    assert "### `cnn.md`" in body_deep
    assert "Detailed summary of cnn.md" in body_deep

    # drive/scuola -> 'mid' with no direct files, but references subfolder ml/
    scuola_idx = cfg.service_dir / "index/obsidian/scuola/INDEX.md"
    fm_sc, body_sc = parse_frontmatter(scuola_idx.read_text())
    assert fm_sc["detail"] == "mid"
    assert "`ml/`" in body_sc

    # low detail example: add a file in personale (inherits '.' -> low)
    (tree / "drive/personale").mkdir(parents=True, exist_ok=True)
    (tree / "drive/personale/todo.md").write_text("buy milk")
    rep2 = pipe.update()
    assert rep2.errors == []
    pers_idx = cfg.service_dir / "index/drive/personale/INDEX.md"
    fm_p, body_p = parse_frontmatter(pers_idx.read_text())
    assert fm_p["detail"] == "low"
    assert "## Files" not in body_p

    # lavoro disabled -> no INDEX.md generated
    assert not (cfg.service_dir / "index/drive/lavoro").exists()

    # short_description written to SQLite and searchable
    row = conn.execute(
        "SELECT short_description, status FROM files WHERE source='obsidian' AND rel_path='scuola/ml/deep/cnn.md'"
    ).fetchone()
    assert row["status"] == "ok"
    assert "Detailed summary of cnn.md" in row["short_description"]
    assert search(conn, "indexing")  # from short_description in FTS

    # runs table recorded with stats
    run_row = conn.execute("SELECT * FROM runs WHERE kind='init' ORDER BY id DESC LIMIT 1").fetchone()
    stats = json.loads(run_row["stats_json"])
    assert stats["folders_indexed"] == rep.folders_indexed
    assert stats["tokens_in"] > 0 and stats["tokens_out"] > 0
    assert stats["estimated_cost_usd"] is not None
    assert stats["errors"] == 0


def test_bottom_up_order_and_child_description_reuse(tree, tmp_path):
    calls: list[str] = []
    fake = _make_indexer_fake(calls_log=calls)
    cfg, conn, router, _, pipe = _setup_pipeline(tree, tmp_path, fake=fake)
    pipe.init(run_ocr_step=False)

    # obsidian/scuola/ml/deep MUST be indexed before obsidian/scuola/ml, which MUST be before obsidian/scuola
    pos_deep = calls.index("Folder: obsidian/scuola/ml/deep")
    pos_ml = calls.index("Folder: obsidian/scuola/ml")
    pos_scuola = calls.index("Folder: obsidian/scuola")
    assert pos_deep < pos_ml < pos_scuola


def test_incremental_update_regenerates_only_folder_and_ancestors(tree, tmp_path):
    calls: list[str] = []
    fake = _make_indexer_fake(calls_log=calls)
    cfg, conn, router, _, pipe = _setup_pipeline(tree, tmp_path, fake=fake)
    pipe.init(run_ocr_step=False)

    # Second update with no changes is a complete no-op (0 model calls)
    calls.clear()
    rep_noop = pipe.update()
    assert rep_noop.folders_indexed == 0
    assert calls == []

    # Modify ONE file in obsidian/scuola/ml/deep/cnn.md
    (tree / "obsidian/scuola/ml/deep/cnn.md").write_text("Updated CNN architecture notes.")
    calls.clear()
    rep = pipe.update()
    assert rep.errors == []
    assert set(calls) == {
        "Folder: obsidian/scuola/ml/deep",
        "Folder: obsidian/scuola/ml",
        "Folder: obsidian/scuola",
    }
    # Ancestor order preserved (deepest first)
    assert calls == [
        "Folder: obsidian/scuola/ml/deep",
        "Folder: obsidian/scuola/ml",
        "Folder: obsidian/scuola",
    ]
    # Drive, tablet, and lavoro were untouched
    assert rep.folders_indexed == 3


def test_index_single_folder_explicit_detail(tree, tmp_path):
    cfg, conn, router, fake, pipe = _setup_pipeline(tree, tmp_path)
    pipe.init(run_ocr_step=False)

    # Default is mid
    ml_idx = cfg.service_dir / "index/obsidian/scuola/ml/INDEX.md"
    assert parse_frontmatter(ml_idx.read_text())[0]["detail"] == "mid"

    rep = pipe.index_folder("obsidian/scuola/ml", detail="high")
    assert rep.errors == []
    assert rep.folders_indexed == 1
    fm, body = parse_frontmatter(ml_idx.read_text())
    assert fm["detail"] == "high"
    assert "### `reti.md`" in body


def test_failure_on_one_folder_does_not_abort_run(tree, tmp_path):
    fake = _make_indexer_fake(fail_on="lavoro/acme")
    cfg, conn, router, _, pipe = _setup_pipeline(tree, tmp_path, fake=fake)
    rep = pipe.init(run_ocr_step=False)

    assert len(rep.errors) == 1
    assert "lavoro/acme" in rep.errors[0]
    # Other folders still succeeded
    assert (cfg.service_dir / "index/obsidian/scuola/ml/INDEX.md").is_file()
    assert (cfg.service_dir / "index/drive/scuola/ml/INDEX.md").is_file()
    assert not (cfg.service_dir / "index/drive/lavoro/acme/INDEX.md").exists()


def test_cli_init_update_and_index(tree, tmp_path, capsys):
    cfg_path = tmp_path / "brain.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "drive_root": str(tree),
            "db_path": str(tmp_path / "db/b.db"),
            "models": {
                "profiles": {
                    "idx": {
                        "adapter": "fake",
                        "script": ["Folder summary."] * 30,
                    }
                },
                "roles": {"indexer": "idx"},
            },
        })
    )
    base = ["-c", str(cfg_path)]
    assert main(base + ["init", "--no-ocr"]) == 0
    out = capsys.readouterr().out
    assert "init: folders=" in out
    assert (tree / "_brain/index/obsidian/scuola/ml/INDEX.md").is_file()

    assert main(base + ["update"]) == 0
    assert "folders=0" in capsys.readouterr().out

    assert main(base + ["index", "--folder", "obsidian/scuola/ml", "--detail", "high"]) == 0
    fm, _ = parse_frontmatter((tree / "_brain/index/obsidian/scuola/ml/INDEX.md").read_text())
    assert fm["detail"] == "high"


def test_update_cleans_deleted_files_and_removed_folders(tree, tmp_path):
    cfg, conn, router, fake, pipe = _setup_pipeline(tree, tmp_path)
    pipe.init(run_ocr_step=False)
    assert (cfg.service_dir / "index/obsidian/scuola/ml/deep/INDEX.md").is_file()

    # Delete a file and an entire subfolder
    (tree / "drive/scuola/ml/readme.txt").unlink()
    import shutil
    shutil.rmtree(tree / "obsidian/scuola/ml/deep")

    rep = pipe.update()
    assert rep.errors == []
    # Stale INDEX.md removed, deleted file purged from pending status
    assert not (cfg.service_dir / "index/obsidian/scuola/ml/deep/INDEX.md").exists()
    from brain.index import status_counts
    assert status_counts(conn) == {}
    # Parent INDEX.md updated without deep/
    _, body_ml = parse_frontmatter((cfg.service_dir / "index/obsidian/scuola/ml/INDEX.md").read_text())
    assert "`deep/`" not in body_ml


def test_init_with_ocr_yes_and_non_vision_ocr_error_resilience(tree, tmp_path, capsys):
    cfg_path = tmp_path / "brain.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "drive_root": str(tree),
            "db_path": str(tmp_path / "db/b.db"),
            "folder_rules": {"tablet:.": {"ocr": {"enabled": True}}},
            "models": {
                "profiles": {
                    "idx": {"adapter": "fake", "script": ["Folder summary."] * 30},
                    # No vision capability -> OCR should report an error but init still generates INDEX.md
                    "bad_ocr": {"adapter": "fake", "vision": False, "script": ["nope"]},
                },
                "roles": {"indexer": "idx", "ocr": "bad_ocr"},
            },
        })
    )
    rc = main(["-c", str(cfg_path), "init", "--yes"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "vision" in out.lower()
    assert (tree / "_brain/index/obsidian/scuola/ml/INDEX.md").is_file()

