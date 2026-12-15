"""High-level indexing pipeline: init, incremental update, single-folder index, and OCR."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from brain.config.schema import BrainConfig, Detail
from brain.fs.storage import LocalStorage, Storage
from brain.fs.topics import TopicResolver
from brain.index.scanner import ScanReport, Scanner
from brain.models import ModelRouter

from .folders import FolderIndexResult, index_folders, index_one_folder, resolve_folder_targets
from .ocr import OcrPlan, OcrResult, plan_ocr, run_ocr
from .repos import RepoIndexResult, index_repos


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RunReport:
    kind: str  # "init" | "update" | "index" | "ocr"
    scan: ScanReport | None = None
    ocr: OcrResult | None = None
    repos: RepoIndexResult | None = None
    folders: FolderIndexResult | None = None
    files_processed: int = 0
    folders_indexed: int = 0
    pages_ocr: int = 0
    repos_indexed: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    estimated_cost_usd: float | None = None
    errors: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    def stats(self) -> dict:
        return {
            "files_processed": self.files_processed,
            "folders_indexed": self.folders_indexed,
            "pages_ocr": self.pages_ocr,
            "repos_indexed": self.repos_indexed,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "estimated_cost_usd": self.estimated_cost_usd,
            "errors": len(self.errors),
            "error_messages": self.errors[:50],
            "duration_s": round(self.duration_s, 3),
        }


class IndexingPipeline:
    """Orchestrates scan, OCR, repository summaries, and bottom-up INDEX.md generation."""

    def __init__(
        self,
        cfg: BrainConfig,
        conn: sqlite3.Connection,
        router: ModelRouter,
        storage: Storage | None = None,
    ):
        self.cfg = cfg
        self.conn = conn
        self.router = router
        self.st = storage or LocalStorage()
        self.scanner = Scanner(cfg, conn, self.st)

    def _begin_call_tracking(self) -> int:
        row = self.conn.execute("SELECT COALESCE(MAX(id), 0) FROM model_calls").fetchone()
        return int(row[0]) if row else 0

    def _finish_run(self, kind: str, started: str, t0: float, call_id_after: int,
                    report: RunReport, topic: str | None = None) -> RunReport:
        report.duration_s = time.monotonic() - t0
        row = self.conn.execute(
            "SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), "
            "SUM(cost_usd), COUNT(cost_usd) "
            "FROM model_calls WHERE id > ?",
            (call_id_after,),
        ).fetchone()
        if row:
            report.tokens_in = int(row[0] or 0)
            report.tokens_out = int(row[1] or 0)
            if int(row[3] or 0) > 0:
                report.estimated_cost_usd = round(float(row[2] or 0.0), 6)

        stats = report.stats()
        if topic is not None:
            stats["topic"] = topic
        self.conn.execute(
            "INSERT INTO runs(kind, started_at, finished_at, stats_json) VALUES (?,?,?,?)",
            (kind, started, _now(), json.dumps(stats)),
        )
        self.conn.commit()
        return report

    def init(
        self,
        *,
        topic: str | None = None,
        run_ocr_step: bool = True,
        confirm_ocr: Callable[[OcrPlan], bool] | None = None,
        force: bool = False,
    ) -> RunReport:
        """Full initial run: scan -> OCR (if enabled & confirmed) -> repos -> INDEX.md."""
        return self._run_full(
            "init",
            topic=topic,
            run_ocr_step=run_ocr_step,
            confirm_ocr=confirm_ocr,
            force=force,
        )

    def update(self, *, topic: str | None = None, force: bool = False) -> RunReport:
        """Incremental run: scan -> OCR (if enabled) -> repos -> affected INDEX.md + ancestors."""
        return self._run_full(
            "update",
            topic=topic,
            run_ocr_step=True,
            confirm_ocr=None,
            force=force,
        )

    def _run_full(
        self,
        kind: str,
        *,
        topic: str | None,
        run_ocr_step: bool,
        confirm_ocr: Callable[[OcrPlan], bool] | None,
        force: bool,
    ) -> RunReport:
        t0 = time.monotonic()
        started = _now()
        call_id = self._begin_call_tracking()
        report = RunReport(kind=kind)

        # Validate topic early if provided
        prefix = TopicResolver(self.cfg, self.st).validate(topic) if topic else None

        # 1. Scan
        scan_rep = self.scanner.scan(topic=prefix)
        report.scan = scan_rep
        report.errors.extend(scan_rep.errors)

        # 2. OCR
        if run_ocr_step:
            plan = plan_ocr(self.cfg, self.conn, self.st, topic=prefix, force=force)
            should_run = True
            if plan.items and confirm_ocr is not None:
                should_run = bool(confirm_ocr(plan))
            if should_run:
                ocr_res = run_ocr(
                    self.cfg, self.conn, self.router, self.st,
                    topic=prefix, force=force, plan=plan,
                )
                report.ocr = ocr_res
                report.pages_ocr = ocr_res.pages_transcribed
                report.errors.extend(ocr_res.errors)
            else:
                report.errors.extend(plan.errors)

        # 3. Repo summaries
        repo_res = index_repos(
            self.cfg, self.conn, self.router, self.st, topic=prefix, force=force
        )
        report.repos = repo_res
        report.repos_indexed = repo_res.repos_indexed
        report.errors.extend(repo_res.errors)

        # 4. Bottom-up INDEX.md
        folder_res = index_folders(
            self.cfg, self.conn, self.router, self.st, topic=prefix, force=force
        )
        report.folders = folder_res
        report.folders_indexed = folder_res.folders_indexed
        report.files_processed = folder_res.files_processed
        report.errors.extend(folder_res.errors)

        return self._finish_run(kind, started, t0, call_id, report, topic=prefix)

    def index_folder(self, folder: str, *, detail: Detail | None = None) -> RunReport:
        """Scan and regenerate INDEX.md for a single folder with an optional detail override."""
        t0 = time.monotonic()
        started = _now()
        call_id = self._begin_call_tracking()
        report = RunReport(kind="index")

        targets = resolve_folder_targets(self.cfg, self.conn, folder)
        # Ensure DB reflects current files in those topics
        scanned_topics: set[str] = set()
        for _src, rel in targets:
            if rel not in scanned_topics:
                scan_rep = self.scanner.scan(topic=rel)
                report.errors.extend(scan_rep.errors)
                scanned_topics.add(rel)

        folder_res = index_one_folder(
            self.cfg, self.conn, self.router, folder, detail=detail, storage=self.st
        )
        report.folders = folder_res
        report.folders_indexed = folder_res.folders_indexed
        report.files_processed = folder_res.files_processed
        report.errors.extend(folder_res.errors)

        return self._finish_run("index", started, t0, call_id, report, topic=folder)

    def ocr(
        self,
        *,
        topic: str | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> tuple[OcrPlan, RunReport | None]:
        """Run OCR (or dry-run plan only). Returns (plan, report_or_None)."""
        prefix = TopicResolver(self.cfg, self.st).validate(topic) if topic else None
        if dry_run:
            # Scan first so newly dropped handwritten PDFs are discovered without calling any model
            self.scanner.scan(topic=prefix)
            plan = plan_ocr(self.cfg, self.conn, self.st, topic=prefix, force=force)
            return plan, None

        t0 = time.monotonic()
        started = _now()
        call_id = self._begin_call_tracking()
        report = RunReport(kind="ocr")

        scan_rep = self.scanner.scan(topic=prefix)
        report.scan = scan_rep
        report.errors.extend(scan_rep.errors)

        plan = plan_ocr(self.cfg, self.conn, self.st, topic=prefix, force=force)
        ocr_res = run_ocr(
            self.cfg, self.conn, self.router, self.st, topic=prefix, force=force, plan=plan
        )
        report.ocr = ocr_res
        report.files_processed = ocr_res.files_transcribed
        report.pages_ocr = ocr_res.pages_transcribed
        report.errors.extend(ocr_res.errors)

        return plan, self._finish_run("ocr", started, t0, call_id, report, topic=prefix)
