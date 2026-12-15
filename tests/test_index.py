import os
import pymupdf
import pytest

from brain.config import BrainConfig
from brain.index import Scanner, connect, search, status_counts
from brain.index.migrations import MIGRATIONS, schema_version


def rows(conn, source=None):
    return {(r["source"], r["rel_path"]): r for r in conn.execute("SELECT * FROM files")}


def test_migrations_idempotent(tmp_path):
    p = tmp_path / "m.db"
    c = connect(p); assert schema_version(c) == len(MIGRATIONS); c.close()
    c = connect(p); assert schema_version(c) == len(MIGRATIONS)
    names = {r[0] for r in c.execute("SELECT name FROM sqlite_master")}
    for t in ["folders", "files", "files_fts", "repos", "summaries", "runs", "sessions",
              "messages", "created_files", "approvals"]:
        assert t in names


def test_first_scan_classification_and_ignores(cfg, conn):
    rep = Scanner(cfg, conn).scan()
    r = rows(conn)
    assert ("obsidian", "scuola/ml/.obsidian/workspace.json") not in r
    assert ("obsidian", "scuola/ml/x.tmp") not in r
    assert r[("obsidian", "scuola/ml/reti.md")]["kind"] == "note"
    assert r[("drive", "lavoro/acme/main.py")]["kind"] == "code"
    assert r[("drive", "scuola/ml/paper.pdf")]["kind"] == "pdf_text"
    assert r[("tablet", "scuola/ml/lezione1.pdf")]["kind"] == "pdf_handwritten"
    assert r[("drive", "scuola/ml/blob.bin")]["kind"] == "other"
    assert r[("drive", "scuola/ml/blob.bin")]["status"] == "skipped"
    assert r[("obsidian", "scuola/ml/reti.md")]["status"] == "new"
    assert r[("obsidian", "scuola/ml/deep/cnn.md")]["topic"] == "scuola/ml/deep"
    assert rep.new == len(r) == 7 and rep.changed == rep.deleted == 0


def test_second_scan_is_noop(cfg, conn):
    s = Scanner(cfg, conn)
    s.scan()
    rep = s.scan()
    assert rep.total_changes == 0 and rep.folders_changed == [] and rep.unchanged == 7
    assert rep.duration_s < 1.0


def test_modify_add_delete(cfg, conn, tree):
    s = Scanner(cfg, conn)
    s.scan()
    (tree / "obsidian/scuola/ml/reti.md").write_text("contenuto completamente nuovo")
    (tree / "drive/scuola/ml/new.md").write_text("new file")
    (tree / "drive/scuola/ml/readme.txt").unlink()
    rep = s.scan()
    got = {(c.change, c.source, c.rel_path) for c in rep.changes}
    assert got == {
        ("changed", "obsidian", "scuola/ml/reti.md"),
        ("new", "drive", "scuola/ml/new.md"),
        ("deleted", "drive", "scuola/ml/readme.txt"),
    }
    assert rows(conn)[("drive", "scuola/ml/readme.txt")]["status"] == "deleted"
    assert s.scan().total_changes == 0
    assert search(conn, "gradient") == []  # deleted file left the FTS


def test_touch_without_content_change(cfg, conn, tree):
    s = Scanner(cfg, conn)
    s.scan()
    f = tree / "obsidian/scuola/ml/reti.md"
    os.utime(f, (1_000_000_000, 1_000_000_000))
    assert s.scan().total_changes == 0
    assert s.scan().unchanged == 7


def test_reappearing_file_is_new(cfg, conn, tree):
    s = Scanner(cfg, conn)
    f = tree / "drive/scuola/ml/readme.txt"
    s.scan(); f.rename(f.with_name("r2.txt")); s.scan(); f.with_name("r2.txt").rename(f)
    rep = s.scan()
    assert ("new", "drive", "scuola/ml/readme.txt") in {(c.change, c.source, c.rel_path) for c in rep.changes}


def folder_hashes(conn, source):
    return {r["rel_path"]: r["content_hash"] for r in conn.execute("SELECT * FROM folders WHERE source=?", (source,))}


def test_folder_hash_propagates_to_ancestors_only(cfg, conn, tree):
    s = Scanner(cfg, conn)
    s.scan()
    before = folder_hashes(conn, "obsidian")
    (tree / "obsidian/scuola/ml/deep/cnn.md").write_text("changed text")
    rep = s.scan()
    after = folder_hashes(conn, "obsidian")
    for d in ["scuola/ml/deep", "scuola/ml", "scuola"]:
        assert before[d] != after[d]
    assert {d for d in before if before[d] != after[d]} == {"scuola/ml/deep", "scuola/ml", "scuola"}
    assert set(rep.folders_changed) == {("obsidian", d) for d in ["scuola/ml/deep", "scuola/ml", "scuola"]}
    assert folder_hashes(conn, "drive")  # other source untouched
    assert before.get("lavoro") == after.get("lavoro")


def test_folder_hash_order_independent_and_deterministic(cfg, conn, tmp_path):
    Scanner(cfg, conn).scan()
    c2 = connect(tmp_path / "other.db")
    Scanner(cfg, c2).scan()
    assert folder_hashes(conn, "drive") == folder_hashes(c2, "drive")


def test_scoped_scan(cfg, conn, tree):
    s = Scanner(cfg, conn)
    s.scan(topic="lavoro/acme")
    assert {k[1] for k in rows(conn)} == {"lavoro/acme/main.py"}
    s.scan()
    (tree / "drive/lavoro/acme/main.py").write_text("changed")
    (tree / "drive/scuola/ml/new.md").write_text("n")
    rep = s.scan(topic="lavoro")
    assert [(c.change, c.rel_path) for c in rep.changes] == [("changed", "lavoro/acme/main.py")]
    assert any(d == "lavoro" for _, d in rep.folders_changed)  # ancestor updated
    # scoped scan of a vanished topic deletes only inside it
    import shutil; shutil.rmtree(tree / "drive/lavoro")
    rep = s.scan(topic="lavoro/acme")
    assert [c.change for c in rep.changes] == ["deleted"]
    assert "lavoro/acme" not in folder_hashes(conn, "drive")
    with pytest.raises(ValueError):
        s.scan(topic="bogus/x")


def test_index_disabled_and_ignore_rules(tree, tmp_path):
    cfg = BrainConfig(drive_root=tree, db_path=tmp_path / "x.db", folder_rules={
        "scuola/ml/deep": {"index": {"enabled": False}},
        "lavoro": {"ignore": ["*.py"]},
    })
    c = connect(cfg.db_path)
    Scanner(cfg, c).scan()
    paths = {k[1] for k in rows(c)}
    assert "scuola/ml/deep/cnn.md" not in paths and "lavoro/acme/main.py" not in paths
    assert "scuola/ml/reti.md" in paths
    # enabling later picks the files up; disabling removes them
    cfg.folder_rules.clear()
    assert Scanner(cfg, c).scan().new == 2


def test_status_counts(cfg, conn, tree):
    s = Scanner(cfg, conn)
    s.scan()
    st = status_counts(conn)
    assert st["scuola/ml"]["new"] == 5 and st["lavoro/acme"]["new"] == 1  # 'other' is skipped
    assert status_counts(conn, depth=1)["scuola"]["new"] == 5
    from brain.index.queries import mark_ok
    for r in conn.execute("SELECT id FROM files").fetchall():
        mark_ok(conn, r["id"])
    assert status_counts(conn) == {}
    (tree / "drive/scuola/ml/readme.txt").unlink()
    s.scan()
    assert status_counts(conn)["scuola/ml"]["deleted"] == 1


def test_corrupt_pdf(cfg, conn, tree):
    (tree / "drive/scuola/ml/bad.pdf").write_bytes(b"not a pdf")
    rep = Scanner(cfg, conn).scan()
    assert any("bad.pdf" in e for e in rep.errors)
    assert rows(conn)[("drive", "scuola/ml/bad.pdf")]["status"] == "skipped"


def test_excerpt_bounded(tree, tmp_path):
    cfg = BrainConfig(drive_root=tree, db_path=tmp_path / "y.db", scan={"max_excerpt_chars": 100})
    c = connect(cfg.db_path)
    (tree / "drive/scuola/ml/big.txt").write_text("alpha " * 5000 + "zzzunique")
    Scanner(cfg, c).scan()
    n = c.execute("SELECT length(text) FROM files_fts WHERE path LIKE '%big.txt'").fetchone()[0]
    assert n <= 100
    assert search(c, "zzzunique") == []


def test_search_italian_english(cfg, conn):
    Scanner(cfg, conn).scan()
    hits = search(conn, "retropropagazione")
    assert [h.rel_path for h in hits] == ["scuola/ml/reti.md"]
    assert "[retropropagazione]" in hits[0].snippet
    # diacritics folded, prefix match
    assert [h.rel_path for h in search(conn, "perche")] == ["scuola/ml/reti.md"]
    assert [h.rel_path for h in search(conn, "neural")] == ["scuola/ml/reti.md"]  # prefix of "neurali"
    assert search(conn, "neuralx") == []
    assert [h.rel_path for h in search(conn, "reti neur")] == ["scuola/ml/reti.md"]
    h = search(conn, "image classification")
    assert h[0].rel_path == "scuola/ml/deep/cnn.md" and "[image]" in h[0].snippet
    # path search, PDF text layer, code
    assert search(conn, "lezione1")[0].kind == "pdf_handwritten"
    assert search(conn, "backpropagation")[0].kind == "pdf_text"
    assert search(conn, "fatturazione")[0].kind == "code"


def test_search_filters_and_safety(cfg, conn):
    Scanner(cfg, conn).scan()
    assert search(conn, "gradient", topic="scuola")
    assert search(conn, "gradient", topic="lavoro") == []
    assert search(conn, "gradient", topic="scuola/ml")
    assert search(conn, "gradient", topic="scuola/m") == []  # no partial component match
    assert search(conn, "gradient", source="obsidian") == []
    assert search(conn, "gradient", kind="note")[0].source == "drive"
    assert search(conn, 'networks* AND "(', limit=1) == [] and search(conn, "networks NOT", limit=1) == []
    assert search(conn, "networks!", limit=1)  # FTS syntax chars don't blow up
    assert search(conn, '"') == [] and search(conn, "   ") == []
    assert len(search(conn, "ml", limit=2)) == 2
    assert len(search(conn, "gradient networks", mode="any")) == 2


def test_description_survives_change_and_is_searchable(cfg, conn, tree):
    from brain.index.queries import set_short_description
    s = Scanner(cfg, conn)
    s.scan()
    fid = rows(conn)[("drive", "lavoro/acme/main.py")]["id"]
    set_short_description(conn, fid, "script contabilità")
    assert search(conn, "contabilita")[0].file_id == fid
    (tree / "drive/lavoro/acme/main.py").write_text("print('x')")
    s.scan()
    assert search(conn, "contabilita")[0].file_id == fid
