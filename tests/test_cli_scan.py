from pathlib import Path
import yaml
from brain.cli import main


def test_scan_status_search(tmp_path, capsys):
    root = tmp_path / "D"
    (root / "obsidian/scuola/ml").mkdir(parents=True)
    (root / "obsidian/scuola/ml/a.md").write_text("ciao mondo reti")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"drive_root": str(root), "db_path": str(tmp_path / "x/b.db")}))
    base = ["-c", str(cfg)]
    assert main(base + ["scan"]) == 0
    assert "new=1" in capsys.readouterr().out
    assert main(base + ["scan"]) == 0
    assert "new=0 changed=0 deleted=0" in capsys.readouterr().out
    assert main(base + ["status"]) == 0
    assert "scuola/ml" in capsys.readouterr().out
    assert main(base + ["search", "reti"]) == 0
    assert "obsidian/scuola/ml/a.md" in capsys.readouterr().out
    assert main(base + ["scan", "--topic", "nope/x"]) == 2
