"""Topic resolution: topic path <-> directories across sources and _brain."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from brain.config.schema import BrainConfig, normalize_topic

from .storage import LocalStorage, Storage

# Subfolders of service_dir that mirror <category>/... below a first level.
INDEX_DIR = "index"          # index/<source>/<topic>
TRANSCRIPTS_DIR = "transcripts"  # transcripts/tablet/<topic>
SUMMARIES_DIR = "summaries"  # summaries/<topic>
LOGS_DIR = "logs"


@dataclass
class ResolvedTopic:
    topic: str
    sources: dict[str, Path] = field(default_factory=dict)      # existing dirs only
    brain: dict[str, Path] = field(default_factory=dict)        # existing mirrors only
    brain_targets: dict[str, Path] = field(default_factory=dict)  # where files would go

    @property
    def exists(self) -> bool:
        return bool(self.sources)


class TopicResolver:
    def __init__(self, config: BrainConfig, storage: Storage | None = None):
        self.cfg = config
        self.st = storage or LocalStorage()

    # ---- forward ------------------------------------------------------
    def validate(self, topic: str) -> str:
        t = normalize_topic(topic)
        if not t:
            raise ValueError("empty topic")
        if t.split("/")[0] not in self.cfg.categories:
            raise ValueError(f"unknown category in topic {topic!r}")
        return t

    def source_dir(self, source: str, topic: str) -> Path:
        return self.cfg.drive_root / source / self.validate(topic)

    def brain_dirs(self, topic: str) -> dict[str, Path]:
        """Mirror directories in _brain (whether or not they exist yet)."""
        t = self.validate(topic)
        sd = self.cfg.service_dir
        assert sd is not None
        out = {
            "index/" + s: sd / INDEX_DIR / s / t for s in self.cfg.sources
        }
        out["summaries"] = sd / SUMMARIES_DIR / t
        out["transcripts"] = sd / TRANSCRIPTS_DIR / "tablet" / t
        return out

    def resolve_topic(self, topic: str) -> ResolvedTopic:
        t = self.validate(topic)
        res = ResolvedTopic(topic=t)
        for s in self.cfg.sources:
            d = self.source_dir(s, t)
            if self.st.is_dir(d):
                res.sources[s] = d
        res.brain_targets = self.brain_dirs(t)
        res.brain = {k: p for k, p in res.brain_targets.items() if self.st.is_dir(p)}
        return res

    # ---- reverse ------------------------------------------------------
    def path_to_topic(self, path: Path) -> tuple[str, str] | None:
        """Return (source, topic) for a path inside a source folder, else None.

        Also accepts files; the topic is that of the containing directory chain.
        """
        try:
            rel = Path(path).relative_to(self.cfg.drive_root)
        except ValueError:
            return None
        parts = rel.parts
        if len(parts) < 2 or parts[0] not in self.cfg.sources:
            return None
        if parts[1] not in self.cfg.categories:
            return None
        return parts[0], "/".join(parts[1:])

    def brain_path_to_topic(self, path: Path) -> str | None:
        """Reverse mapping for files under _brain (index/transcripts/summaries)."""
        sd = self.cfg.service_dir
        assert sd is not None
        try:
            parts = Path(path).relative_to(sd).parts
        except ValueError:
            return None
        if not parts:
            return None
        kind, rest = parts[0], parts[1:]
        if kind == INDEX_DIR:
            rest = rest[1:]  # drop <source>
        elif kind == TRANSCRIPTS_DIR:
            rest = rest[1:]  # drop 'tablet'
        elif kind != SUMMARIES_DIR:
            return None
        if not rest or rest[0] not in self.cfg.categories:
            return None
        return "/".join(rest)

    # ---- listing ------------------------------------------------------
    def categories(self) -> list[str]:
        return list(self.cfg.categories)

    def list_subtopics(self, topic: str | None = None) -> list[str]:
        """Immediate subtopics (union over sources). No arg: the categories."""
        if not topic or not normalize_topic(topic):
            return list(self.cfg.categories)
        t = self.validate(topic)
        names: set[str] = set()
        for s in self.cfg.sources:
            for d in self.st.list_dirs(self.source_dir(s, t)):
                if not self._ignored(d.name, t, s):
                    names.add(d.name)
        return [f"{t}/{n}" for n in sorted(names)]

    def walk_topics(self, topic: str | None = None) -> list[str]:
        """All topics below (and excluding) ``topic``, depth-first, sorted."""
        out: list[str] = []
        for sub in self.list_subtopics(topic):
            out.append(sub)
            out.extend(self.walk_topics(sub))
        return out

    def _ignored(self, dirname: str, topic: str, source: str) -> bool:
        import fnmatch

        rule = self.cfg.rule_for(topic, source)
        for g in rule.ignore:
            g = g.rstrip("/")
            if fnmatch.fnmatch(dirname, g):
                return True
        return False
