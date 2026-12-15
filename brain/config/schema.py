"""Pydantic schema for brain.config.yaml and folder_rules inheritance."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Literal

from platformdirs import user_cache_dir, user_data_dir
from pydantic import BaseModel, ConfigDict, Field, model_validator

Detail = Literal["low", "mid", "high"]

DEFAULT_IGNORE = [".obsidian/", ".git/", "node_modules/", "*.tmp"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- partial rules (as written in the config file) -------------------------
class IndexRule(_Strict):
    enabled: bool | None = None
    detail: Detail | None = None


class OcrRule(_Strict):
    enabled: bool | None = None


class GitRule(_Strict):
    edit_with_unpushed_commits: bool | None = None
    edit_with_dirty_tree: bool | None = None


class FolderRule(_Strict):
    """Partial rule: unset fields (None) are inherited from the parent."""

    index: IndexRule = Field(default_factory=IndexRule)
    ocr: OcrRule = Field(default_factory=OcrRule)
    ignore: list[str] | None = None  # when set, REPLACES the inherited list
    git: GitRule = Field(default_factory=GitRule)


# ---- resolved rule ---------------------------------------------------------
class ResolvedRule(_Strict):
    index_enabled: bool = True
    index_detail: Detail = "mid"
    ocr_enabled: bool = False
    ignore: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORE))
    git_edit_with_unpushed_commits: bool = True
    git_edit_with_dirty_tree: bool = False

    def merged(self, rule: FolderRule) -> "ResolvedRule":
        data = self.model_copy(deep=True)
        if rule.index.enabled is not None:
            data.index_enabled = rule.index.enabled
        if rule.index.detail is not None:
            data.index_detail = rule.index.detail
        if rule.ocr.enabled is not None:
            data.ocr_enabled = rule.ocr.enabled
        if rule.ignore is not None:
            data.ignore = list(rule.ignore)
        if rule.git.edit_with_unpushed_commits is not None:
            data.git_edit_with_unpushed_commits = rule.git.edit_with_unpushed_commits
        if rule.git.edit_with_dirty_tree is not None:
            data.git_edit_with_dirty_tree = rule.git.edit_with_dirty_tree
        return data


def normalize_topic(topic: str) -> str:
    """Normalize to posix, no leading/trailing slash; '' is the root."""
    p = PurePosixPath(topic.replace("\\", "/").strip("/"))
    parts = [x for x in p.parts if x not in (".", "")]
    if ".." in parts:
        raise ValueError(f"'..' not allowed in topic: {topic!r}")
    return "/".join(parts)


class ScanSettings(_Strict):
    max_excerpt_chars: int = Field(20000, gt=0)   # stored in FTS per file
    pdf_min_chars_per_page: int = Field(40, ge=0)  # below this => handwritten
    pdf_sample_pages: int = Field(8, gt=0)         # pages sampled by the heuristic


class HelperSettings(_Strict):
    max_chars_cap: int = Field(20000, gt=0)   # hard cap for any max_chars argument
    grep_timeout_s: float = Field(5.0, gt=0)
    grep_max_file_bytes: int = Field(2_000_000, gt=0)
    git_timeout_s: float = Field(30.0, gt=0)
    repo_cache_dir: Path | None = None        # default: OS cache dir (outside Drive)
    repo_fetch_ttl_s: int = Field(600, ge=0)  # min seconds between remote fetches
    github_token_env: str = "GITHUB_TOKEN"    # env var (or keyring entry) holding the token


class SandboxSettings(_Strict):
    kind: Literal["subprocess", "docker"] = "subprocess"
    wall_time_s: float = Field(30.0, gt=0)
    cpu_time_s: int = Field(30, gt=0)
    memory_mb: int = Field(512, ge=64)
    stdout_cap_chars: int = Field(6000, ge=100)
    stderr_cap_chars: int = Field(2000, ge=100)
    max_rpc_calls: int = Field(100, gt=0)
    max_code_chars: int = Field(50_000, gt=0)
    docker_image: str = "python:3.12-slim"


class PriceSettings(_Strict):
    """USD per million tokens (used for the estimated cost in the call log)."""
    input: float = Field(0.0, ge=0)
    output: float = Field(0.0, ge=0)
    cached: float | None = Field(None, ge=0)  # price of cached input tokens; default: input price


class ProfileConfig(_Strict):
    adapter: Literal["anthropic", "openai", "openai_compat", "antigravity_cli", "fake"]
    model: str = "default"
    max_tokens: int = Field(2000, gt=0)
    temperature: float | None = None
    base_url: str | None = None
    api_key_env: str | None = None      # env var / keyring entry holding the key (never the key itself)
    stream: bool = False
    timeout_s: float | None = Field(None, gt=0)
    vision: bool | None = None          # override the adapter's default capability
    price: PriceSettings | None = None
    # antigravity_cli only
    command: list[str] | str | None = None
    output_format: Literal["json", "text"] = "json"
    extra_args: list[str] = Field(default_factory=list)
    prompt_via: Literal["stdin", "arg"] = "stdin"
    # fake adapter only (tests / dry runs)
    script: list[str] | None = None


class ModelsConfig(_Strict):
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)
    roles: dict[str, str] = Field(default_factory=dict)  # role -> profile name

    @model_validator(mode="after")
    def _roles_exist(self) -> "ModelsConfig":
        for role, prof in self.roles.items():
            if prof not in self.profiles:
                raise ValueError(f"models.roles.{role}: unknown profile {prof!r}")
        return self


class AgentSettings(_Strict):
    max_iterations: int = Field(8, gt=0)
    max_total_tokens: int = Field(80_000, gt=0)       # input+output summed over all calls of one run
    max_wall_s: float = Field(180.0, gt=0)
    max_consecutive_errors: int = Field(3, gt=0)
    max_error_chars: int = Field(1500, gt=0)          # error text fed back to the model
    two_phase: bool = False                           # retriever gathers, reasoner answers
    evidence_max_chars: int = Field(12_000, gt=0)
    # context management
    tool_output_recent_chars: int = Field(6000, gt=0)  # budget for the latest tool outputs
    tool_output_old_chars: int = Field(800, gt=0)      # budget for older ones (head+tail kept)
    keep_recent_tool_outputs: int = Field(2, ge=1)
    keep_recent_turns: int = Field(4, ge=1)            # exchanges kept verbatim when compressing
    compress_threshold_tokens: int = Field(12_000, gt=0)
    summary_max_chars: int = Field(2500, gt=0)         # running-summary size
    index_context_chars: int = Field(4000, gt=0)
    past_summaries_chars: int = Field(3000, gt=0)


class IndexingSettings(_Strict):
    ocr_dpi: int = Field(175, ge=72, le=400)
    index_file_chars: int = Field(3000, gt=0)
    ocr_est_input_tokens_per_page: int = Field(1500, gt=0)
    ocr_est_output_tokens_per_page: int = Field(500, gt=0)


class SchedulerSettings(_Strict):
    enabled: bool = True
    daily_time: str = "03:00"

    @model_validator(mode="after")
    def _validate_time(self) -> "SchedulerSettings":
        parts = self.daily_time.split(":")
        if len(parts) != 2:
            raise ValueError(f"scheduler.daily_time must be HH:MM, got {self.daily_time!r}")
        try:
            hh, mm = int(parts[0]), int(parts[1])
        except ValueError:
            raise ValueError(f"scheduler.daily_time must be HH:MM, got {self.daily_time!r}") from None
        if not (0 <= hh <= 23 and 0 <= mm <= 59) or len(parts[0]) != 2 or len(parts[1]) != 2:
            raise ValueError(f"scheduler.daily_time must be HH:MM (00:00-23:59), got {self.daily_time!r}")
        self.daily_time = f"{hh:02d}:{mm:02d}"
        return self


class WriteSettings(_Strict):
    allowed_dirs: list[Path] = Field(default_factory=list)
    max_file_bytes: int = Field(1_000_000, gt=0)
    approval_timeout_s: float = Field(300.0, gt=0)


class SessionSettings(_Strict):
    inactivity_timeout_s: float = Field(1800.0, gt=0)
    summary_budget_tokens: int = Field(800, gt=0)
    topic_content_chars: int = Field(8000, gt=0)
    topic_per_file_chars: int = Field(1500, gt=0)


class BrainConfig(_Strict):
    drive_root: Path
    sources: list[str] = Field(default_factory=lambda: ["drive", "obsidian", "tablet"])
    categories: list[str] = Field(
        default_factory=lambda: ["personale", "conoscenza", "lavoro", "scuola"]
    )
    service_dir: Path | None = None
    db_path: Path | None = None
    actions_dir: Path | None = None
    folder_rules: dict[str, FolderRule] = Field(default_factory=dict)
    # Filled by later prompts; kept free-form until then.
    scan: ScanSettings = Field(default_factory=ScanSettings)
    helpers: HelperSettings = Field(default_factory=HelperSettings)
    sandbox: SandboxSettings = Field(default_factory=SandboxSettings)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    indexing: IndexingSettings = Field(default_factory=IndexingSettings)
    scheduler: SchedulerSettings = Field(default_factory=SchedulerSettings)
    writes: WriteSettings = Field(default_factory=WriteSettings)
    sessions: SessionSettings = Field(default_factory=SessionSettings)
    debug: bool = False

    @model_validator(mode="after")
    def _defaults(self) -> "BrainConfig":
        self.drive_root = self.drive_root.expanduser()
        self.service_dir = (
            self.service_dir.expanduser() if self.service_dir else self.drive_root / "_brain"
        )
        self.db_path = (
            self.db_path.expanduser()
            if self.db_path
            else Path(user_data_dir("brain", appauthor=False)) / "brain.db"
        )
        if self.actions_dir is not None:
            self.actions_dir = self.actions_dir.expanduser()
        self.writes.allowed_dirs = [p.expanduser() for p in self.writes.allowed_dirs]
        h = self.helpers
        h.repo_cache_dir = (
            h.repo_cache_dir.expanduser()
            if h.repo_cache_dir
            else Path(user_cache_dir("brain", appauthor=False)) / "repos"
        )
        if not self.sources or not self.categories:
            raise ValueError("sources and categories must not be empty")
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("duplicate source names")
        # normalize rule keys and validate their source prefix
        norm: dict[str, FolderRule] = {}
        for key, rule in self.folder_rules.items():
            src, topic = split_rule_key(key)
            if src is not None and src not in self.sources:
                raise ValueError(f"folder_rules key {key!r}: unknown source {src!r}")
            nkey = f"{src}:{topic}" if src else topic
            if nkey in norm:
                raise ValueError(f"duplicate folder_rules key after normalization: {key!r}")
            norm[nkey] = rule
        self.folder_rules = norm
        return self

    @property
    def service_dir_name(self) -> str:
        return self.service_dir.name  # type: ignore[union-attr]

    def rule_for(self, topic: str, source: str | None = None) -> ResolvedRule:
        """Resolve the effective rule for a topic (optionally within a source).

        Walks from the root down to ``topic``; at each level applies the generic
        rule, then the source-specific one ("<source>:<topic>"). Deeper wins.
        """
        topic = normalize_topic(topic)
        parts = topic.split("/") if topic else []
        result = ResolvedRule()
        for depth in range(len(parts) + 1):
            level = "/".join(parts[:depth])
            keys = [level]
            if source:
                keys.append(f"{source}:{level}")
            for key in keys:
                if key in self.folder_rules:
                    result = result.merged(self.folder_rules[key])
        return result


def split_rule_key(key: str) -> tuple[str | None, str]:
    """'tablet:scuola/ml' -> ('tablet', 'scuola/ml'); 'scuola' -> (None, 'scuola')."""
    src: str | None = None
    rest = key
    if ":" in key and not key[1:2] == ":":  # ignore Windows drive letters
        src, rest = key.split(":", 1)
        src = src.strip() or None
    return src, normalize_topic(rest)
