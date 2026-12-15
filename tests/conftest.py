import pymupdf
import pytest
import yaml

from brain.config import BrainConfig
from brain.index import connect


@pytest.fixture
def drive(tmp_path):
    """Fake Drive tree: ml exists in all sources, others only partially."""
    root = tmp_path / "Drive"
    for d in [
        "drive/scuola/machine-learning/slides",
        "obsidian/scuola/machine-learning/notes",
        "obsidian/scuola/machine-learning/.obsidian",
        "tablet/scuola/machine-learning",
        "obsidian/scuola/solo-obsidian",
        "drive/lavoro/acme",
        "tablet/personale",
    ]:
        (root / d).mkdir(parents=True)
    (root / "drive/lavoro/acme/repos.yaml").write_text(
        yaml.safe_dump(
            {
                "repos": [
                    {"name": "local-one", "local_path": str(tmp_path), "mode": "local"},
                    {
                        "name": "remote-one",
                        "local_path": str(tmp_path / "nope"),
                        "remote": "https://github.com/me/remote-one",
                        "mode": "remote-read",
                    },
                ]
            }
        )
    )
    return root


@pytest.fixture
def config_file(tmp_path, drive):
    p = tmp_path / "brain.config.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "drive_root": str(drive),
                "db_path": str(tmp_path / "db" / "brain.db"),
                "folder_rules": {
                    ".": {"index": {"detail": "low"}},
                    "scuola": {"index": {"detail": "mid"}},
                    "scuola/machine-learning": {"index": {"detail": "high"}},
                    "tablet:.": {"ocr": {"enabled": True}},
                },
            }
        )
    )
    return p


def make_text_pdf(path, text):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(path)


def make_ink_pdf(path):
    doc = pymupdf.open()
    page = doc.new_page()
    for i in range(30):
        page.draw_line((50, 50 + i * 10), (500, 60 + i * 12))
    doc.save(path)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "D"
    w = lambda p, t: ((root / p).parent.mkdir(parents=True, exist_ok=True), (root / p).write_text(t))
    w("obsidian/scuola/ml/reti.md", "Le reti neurali apprendono tramite retropropagazione. Perché funziona?")
    w("obsidian/scuola/ml/deep/cnn.md", "Convolutional networks are used for image classification.")
    w("drive/scuola/ml/readme.txt", "gradient descent notes")
    w("drive/lavoro/acme/main.py", "def fatturazione():\n    return 'invoice'\n")
    w("obsidian/scuola/ml/.obsidian/workspace.json", "{}")
    w("obsidian/scuola/ml/x.tmp", "tmp")
    w("drive/scuola/ml/blob.bin", "binary-ish")
    make_text_pdf(root / "drive/scuola/ml/paper.pdf", "Backpropagation paper abstract " * 10)
    (root / "tablet/scuola/ml").mkdir(parents=True)
    make_ink_pdf(root / "tablet/scuola/ml/lezione1.pdf")
    return root


@pytest.fixture
def cfg(tree, tmp_path):
    return BrainConfig(drive_root=tree, db_path=tmp_path / "db" / "b.db")


@pytest.fixture
def conn(cfg):
    return connect(cfg.db_path)


