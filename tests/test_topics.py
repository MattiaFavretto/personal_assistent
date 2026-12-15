import pytest

from brain.config import load_config
from brain.fs import TopicResolver


@pytest.fixture
def res(config_file):
    return TopicResolver(load_config(config_file))


def test_all_sources(res, drive):
    r = res.resolve_topic("scuola/machine-learning")
    assert set(r.sources) == {"drive", "obsidian", "tablet"}
    assert r.sources["obsidian"] == drive / "obsidian/scuola/machine-learning"
    assert r.brain == {}  # nothing generated yet
    assert r.brain_targets["summaries"] == drive / "_brain/summaries/scuola/machine-learning"


def test_topic_in_one_source_only(res):
    r = res.resolve_topic("scuola/solo-obsidian")
    assert list(r.sources) == ["obsidian"]
    assert r.exists


def test_missing_topic(res):
    r = res.resolve_topic("scuola/nothing")
    assert r.sources == {} and not r.exists


def test_brain_mirror_detected(res, drive):
    (drive / "_brain/index/obsidian/scuola/machine-learning").mkdir(parents=True)
    r = res.resolve_topic("scuola/machine-learning")
    assert list(r.brain) == ["index/obsidian"]


def test_invalid_topic(res):
    with pytest.raises(ValueError):
        res.resolve_topic("bogus/x")
    with pytest.raises(ValueError):
        res.resolve_topic("scuola/../../etc")


def test_reverse(res, drive):
    assert res.path_to_topic(drive / "tablet/scuola/machine-learning/a.pdf") == (
        "tablet", "scuola/machine-learning/a.pdf")
    assert res.path_to_topic(drive / "obsidian/scuola/x") == ("obsidian", "scuola/x")
    assert res.path_to_topic(drive / "obsidian") is None
    assert res.path_to_topic(drive / "other/scuola") is None
    assert res.path_to_topic(drive.parent) is None
    sd = drive / "_brain"
    assert res.brain_path_to_topic(sd / "index/drive/lavoro/acme/INDEX.md") == "lavoro/acme/INDEX.md"
    assert res.brain_path_to_topic(sd / "transcripts/tablet/scuola/ml/a.md") == "scuola/ml/a.md"
    assert res.brain_path_to_topic(sd / "summaries/scuola/ml/s.md") == "scuola/ml/s.md"
    assert res.brain_path_to_topic(sd / "logs/x.log") is None


def test_subtopics(res):
    assert res.list_subtopics() == ["personale", "conoscenza", "lavoro", "scuola"]
    assert res.list_subtopics("scuola") == ["scuola/machine-learning", "scuola/solo-obsidian"]
    # .obsidian ignored via default ignore globs
    assert res.list_subtopics("scuola/machine-learning") == [
        "scuola/machine-learning/notes", "scuola/machine-learning/slides"]
    assert res.list_subtopics("lavoro/acme") == []
    assert "scuola/machine-learning/notes" in res.walk_topics("scuola")
