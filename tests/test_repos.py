import pytest

from brain.fs import RepoError, find_repo_files, load_repos_file


def write(p, text):
    p.write_text(text)
    return p


def test_parse_and_local_vs_remote(tmp_path):
    f = write(tmp_path / "repos.yaml", f"""
repos:
  - name: a
    local_path: {tmp_path}
    remote: https://github.com/me/a
  - name: b
    local_path: {tmp_path}/missing
    remote: https://github.com/me/b
    mode: remote-read
  - name: c
    remote: https://github.com/me/c
""")
    a, b, c = load_repos_file(f)
    assert a.use_local and not a.read_only and a.mode == "local"
    assert not b.use_local and b.read_only
    assert c.read_only


@pytest.mark.parametrize("body", [
    "repos:\n  - name: x\n",                                   # no location
    "repos:\n  - remote: https://x\n",                         # no name
    "repos:\n  - {name: x, remote: r, mode: write}\n",         # bad mode
    "repos:\n  - {name: x, remote: r, extra: 1}\n",            # unknown key
    "repos:\n  - {name: x, remote: r}\n  - {name: x, remote: r}\n",  # dup
    "repos: nope\n",
    "- just a list\n",
    "repos: [unclosed",
])
def test_invalid(tmp_path, body):
    with pytest.raises(RepoError):
        load_repos_file(write(tmp_path / "repos.yaml", body))


def test_empty_file(tmp_path):
    assert load_repos_file(write(tmp_path / "repos.yaml", "")) == []


def test_find_skips_ignored(tmp_path):
    for d in ["a", "node_modules/x", "b/.git"]:
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "repos.yaml").write_text("repos: []")
    found = find_repo_files(tmp_path, [".git/", "node_modules/"])
    assert [p.parent.name for p in found] == ["a"]
    assert find_repo_files(tmp_path / "missing") == []
