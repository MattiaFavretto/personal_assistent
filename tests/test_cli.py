import io

from brain.cli import build_parser, main


def run(config_file):
    from brain.cli import cmd_config_check
    args = build_parser().parse_args(["-c", str(config_file), "config", "check"])
    buf = io.StringIO()
    rc = cmd_config_check(args, out=buf)
    return rc, buf.getvalue()


def test_config_check(config_file):
    rc, out = run(config_file)
    assert rc == 0
    for word in ["drive", "obsidian", "tablet", "personale", "conoscenza", "lavoro", "scuola"]:
        assert word in out
    assert "machine-learning  [drive, obsidian, tablet]" in out
    assert "solo-obsidian  [obsidian]" in out
    assert "repos.yaml files:" in out and "drive:lavoro/acme" in out
    assert "local-one [local]" in out and "remote-one [remote-read (read-only)]" in out


def test_config_check_missing(tmp_path, capsys):
    assert main(["-c", str(tmp_path / "nope.yaml"), "config", "check"]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_invalid_repos_reported(config_file, drive):
    (drive / "drive/lavoro/acme/repos.yaml").write_text("repos: nope")
    rc, out = run(config_file)
    assert rc == 1 and "INVALID" in out
