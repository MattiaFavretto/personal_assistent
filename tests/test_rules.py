import pytest
from pydantic import ValidationError

from brain.config import BrainConfig


def cfg(rules, **kw):
    return BrainConfig(drive_root="/x", folder_rules=rules, **kw)


def test_defaults():
    r = cfg({}).rule_for("scuola/ml")
    assert (r.index_enabled, r.index_detail, r.ocr_enabled) == (True, "mid", False)
    assert ".git/" in r.ignore
    assert r.git_edit_with_unpushed_commits and not r.git_edit_with_dirty_tree


def test_parent_default_inherited():
    c = cfg({".": {"index": {"detail": "low"}}})
    assert c.rule_for("scuola/a/b").index_detail == "low"


def test_child_override():
    c = cfg({".": {"index": {"detail": "low"}}, "scuola": {"index": {"detail": "high"}}})
    assert c.rule_for("lavoro").index_detail == "low"
    assert c.rule_for("scuola").index_detail == "high"
    assert c.rule_for("scuola/x").index_detail == "high"


def test_deep_override_and_partial_merge():
    c = cfg(
        {
            "scuola": {"index": {"detail": "high"}, "ocr": {"enabled": True}},
            "scuola/ml/deep": {"index": {"enabled": False}},
        }
    )
    r = c.rule_for("scuola/ml/deep/deeper")
    assert r.index_enabled is False
    assert r.index_detail == "high"  # still inherited from scuola
    assert r.ocr_enabled is True
    assert c.rule_for("scuola/ml").index_enabled is True


def test_source_specific_rule():
    c = cfg({"tablet:.": {"ocr": {"enabled": True}}, "scuola/ml": {"ocr": {"enabled": False}}})
    assert c.rule_for("scuola/x", "tablet").ocr_enabled is True
    assert c.rule_for("scuola/x", "obsidian").ocr_enabled is False
    assert c.rule_for("scuola/ml", "tablet").ocr_enabled is False  # deeper wins


def test_ignore_replaced_and_git():
    c = cfg({"lavoro": {"ignore": ["*.bak"], "git": {"edit_with_dirty_tree": True}}})
    r = c.rule_for("lavoro/a")
    assert r.ignore == ["*.bak"] and r.git_edit_with_dirty_tree is True
    assert ".git/" in c.rule_for("scuola").ignore


def test_key_normalization_and_validation():
    c = cfg({"/scuola/ml/": {"index": {"detail": "high"}}})
    assert c.rule_for("scuola/ml").index_detail == "high"
    with pytest.raises(ValidationError):
        cfg({"nosuch:scuola": {}})
    with pytest.raises(ValidationError):
        cfg({".": {"index": {"detail": "ultra"}}})
    with pytest.raises(ValidationError):
        cfg({".": {"bogus": 1}})
