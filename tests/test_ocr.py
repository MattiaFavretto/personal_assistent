import pymupdf
import yaml

from brain.cli import main
from brain.config import BrainConfig
from brain.config.schema import PriceSettings, ProfileConfig
from brain.index import connect, search
from brain.indexing import IndexingPipeline, parse_frontmatter, transcript_path_for
from brain.models import FakeAdapter, ModelRouter
from brain.models.types import AdapterError


def _make_multipage_ink_pdf(path, page_texts_as_strokes: list[int]):
    """Create a multi-page handwritten-like PDF (vector strokes, no text layer)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for n_strokes in page_texts_as_strokes:
        page = doc.new_page()
        for i in range(n_strokes):
            page.draw_line((40, 40 + i * 15), (400, 50 + i * 15))
    doc.save(path)


def test_ocr_dry_run_no_model_calls(tree, tmp_path, capsys):
    _make_multipage_ink_pdf(tree / "tablet/scuola/ml/lezione2.pdf", [10, 12])
    # Handwritten PDF in drive/ where ocr.enabled is false -> should NOT be included
    _make_multipage_ink_pdf(tree / "drive/scuola/ml/scan_disabled.pdf", [8])

    cfg_path = tmp_path / "brain.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "drive_root": str(tree),
            "db_path": str(tmp_path / "db/b.db"),
            "folder_rules": {"tablet:.": {"ocr": {"enabled": True}}},
            "models": {
                "profiles": {
                    "ocr_prof": {
                        "adapter": "fake",
                        "vision": True,
                        "price": {"input": 1.0, "output": 5.0},
                        # empty script: any model call would raise AdapterError!
                        "script": [],
                    }
                },
                "roles": {"ocr": "ocr_prof"},
            },
        })
    )

    rc = main(["-c", str(cfg_path), "ocr", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "lezione1.pdf: 1/1 page(s)" in out
    assert "lezione2.pdf: 2/2 page(s)" in out
    assert "scan_disabled.pdf" not in out
    assert "Total: 2 file(s), 3 page(s) to transcribe" in out
    assert "est. cost $" in out


def test_ocr_transcribes_indexes_fts_and_is_incremental_per_page(tree, tmp_path):
    pdf2 = tree / "tablet/scuola/ml/lezione2.pdf"
    _make_multipage_ink_pdf(pdf2, [5, 10])

    def ocr_responder(messages):
        prompt = messages[-1].content
        if "lezione1.pdf" in prompt:
            return "# Page One lezione1\n\nDiscesa stocastica."
        if "page 1 of 2" in prompt:
            return "# Page One\n\nGradient formula: $w_{t+1} = w_t - \\eta \\nabla L$\n\n[diagram: loss curve]"
        return "# Page Two\n\nBackpropagation chain rule [illegible]."

    ocr_fake = FakeAdapter([ocr_responder] * 10)
    idx_fake = FakeAdapter(['{"purpose": "Folder summary.", "keywords": ["ml"], "files": {}}'] * 20)

    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db/b.db",
        folder_rules={"tablet:.": {"ocr": {"enabled": True}}},
        models={
            "profiles": {
                "ocr_p": ProfileConfig(adapter="fake", vision=True, price=PriceSettings(input=1.0, output=2.0)),
                "idx_p": ProfileConfig(adapter="fake"),
            },
            "roles": {"ocr": "ocr_p", "indexer": "idx_p"},
        },
    )
    conn = connect(cfg.db_path)
    router = ModelRouter(cfg, conn)
    router.register_adapter("ocr_p", ocr_fake)
    router.register_adapter("idx_p", idx_fake)
    pipe = IndexingPipeline(cfg, conn, router)

    plan, rep = pipe.ocr()
    assert rep is not None
    assert rep.errors == []
    assert rep.pages_ocr == 3
    assert len(ocr_fake.calls) == 3
    assert all(c["images"] and len(c["images"]) == 1 for c in ocr_fake.calls)

    tpath = transcript_path_for(cfg, "tablet", "scuola/ml/lezione2.pdf")
    assert tpath.is_file()
    fm, body = parse_frontmatter(tpath.read_text())
    assert fm["page_count"] == 2
    assert len(fm["page_hashes"]) == 2
    assert fm["source_hash"]
    assert "$w_{t+1}" in body
    assert "[diagram: loss curve]" in body
    assert "[illegible]" in body

    # FTS search finds words from the transcribed handwritten PDF
    hits = search(conn, "stocastica")
    assert len(hits) == 1
    assert hits[0].rel_path == "scuola/ml/lezione1.pdf"

    # Re-running OCR with no changes does 0 model calls
    ocr_fake.calls.clear()
    _, rep2 = pipe.ocr()
    assert rep2.pages_ocr == 0
    assert len(ocr_fake.calls) == 0

    # Modify ONLY page 2 of lezione2.pdf -> only 1 page should be re-transcribed!
    _make_multipage_ink_pdf(pdf2, [5, 25])
    ocr_fake.script = ["# Page Two Updated\n\nAdam optimizer notes."]
    ocr_fake.calls.clear()
    _, rep3 = pipe.ocr()
    assert rep3.errors == []
    assert rep3.pages_ocr == 1
    assert rep3.ocr.pages_reused == 1
    assert len(ocr_fake.calls) == 1
    assert "page 2 of 2" in ocr_fake.calls[0]["messages"][-1].content

    updated_body = tpath.read_text()
    assert "Gradient formula" in updated_body  # preserved from page 1
    assert "Adam optimizer notes" in updated_body  # updated page 2
    assert search(conn, "optimizer")[0].rel_path == "scuola/ml/lezione2.pdf"


def test_ocr_failure_on_one_pdf_does_not_abort_others(tree, tmp_path):
    pdf_a = tree / "tablet/scuola/ml/a_bad.pdf"
    _make_multipage_ink_pdf(pdf_a, [5])

    def fail_on_a(messages):
        if "a_bad.pdf" in messages[-1].content:
            raise AdapterError("vision service error")
        return "Transcribed lezione1."

    ocr_fake = FakeAdapter([fail_on_a, fail_on_a])
    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db/b.db",
        folder_rules={"tablet:.": {"ocr": {"enabled": True}}},
        models={
            "profiles": {"ocr_p": ProfileConfig(adapter="fake", vision=True)},
            "roles": {"ocr": "ocr_p"},
        },
    )
    conn = connect(cfg.db_path)
    router = ModelRouter(cfg, conn)
    router.register_adapter("ocr_p", ocr_fake)
    pipe = IndexingPipeline(cfg, conn, router)

    _, rep = pipe.ocr()
    assert len(rep.errors) == 1
    assert "a_bad.pdf" in rep.errors[0]
    assert not transcript_path_for(cfg, "tablet", "scuola/ml/a_bad.pdf").exists()
    # lezione1.pdf still succeeded
    assert transcript_path_for(cfg, "tablet", "scuola/ml/lezione1.pdf").is_file()
