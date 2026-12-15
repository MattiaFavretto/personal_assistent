"""Directory-based action discovery and task compilation."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import yaml
from pydantic import ValidationError

from brain.config.schema import BrainConfig
from brain.helpers import resolve_allowed_helpers

from .schema import ActionDefinition, ActionError

BUILTIN_ACTIONS_DIR = Path(__file__).resolve().parent / "definitions"

KNOWLEDGE_BOUND_RULE = (
    "Knowledge-bound rule: Answer ONLY from the user's knowledge base (notes, documents, transcripts, and repositories). "
    "Do NOT present outside knowledge as fact. Distinguish clearly between what is found in the notes and what is silent or ambiguous."
)


def load_action_file(path: Path) -> ActionDefinition:
    """Load and validate one YAML action definition (resolving optional prompt_file)."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ActionError(f"{path}: failed to read action YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ActionError(f"{path}: action YAML must be a mapping")
    try:
        action = ActionDefinition.model_validate(raw)
    except ValidationError as e:
        raise ActionError(f"{path}: invalid action definition: {e}") from e
    if action.prompt_file:
        pfile = (path.parent / action.prompt_file).resolve()
        if not pfile.is_file():
            raise ActionError(f"{path}: prompt_file not found: {action.prompt_file}")
        action = action.model_copy(update={"system_prompt": pfile.read_text(encoding="utf-8")})
    # Validate helper names early when explicit list is given
    try:
        resolve_allowed_helpers(action.effective_allowed_helpers, include_writes=action.include_writes)
    except ValueError as e:
        raise ActionError(f"{path}: {e}") from e
    return action


def render_action_instructions(action: ActionDefinition, *, topic: str | None = None) -> str:
    """Build the system instruction block from the action template, KB rule, and output format."""
    parts: list[str] = []
    if action.system_prompt.strip():
        text = action.system_prompt.strip()
        if "{topic}" in text:
            text = text.replace("{topic}", topic or "(all topics)")
        parts.append(text)
    if action.knowledge_bound:
        parts.append(KNOWLEDGE_BOUND_RULE)
    if action.output_format.strip():
        parts.append("## Output Format\n" + action.output_format.strip())
    return "\n\n".join(parts)


class ActionRegistry:
    """Discovers actions from one or more directories without core code changes."""

    def __init__(self, dirs: Iterable[Path] | None = None):
        self.dirs: list[Path] = [Path(d) for d in dirs] if dirs is not None else [BUILTIN_ACTIONS_DIR]

    @classmethod
    def from_config(cls, cfg: BrainConfig) -> "ActionRegistry":
        dirs: list[Path] = [BUILTIN_ACTIONS_DIR]
        if cfg.service_dir is not None:
            dirs.append(cfg.service_dir / "actions")
        if cfg.actions_dir is not None:
            dirs.append(cfg.actions_dir)
        return cls(dirs)

    def discover(self) -> dict[str, ActionDefinition]:
        """Scan configured directories and return {action_id: ActionDefinition}."""
        found: dict[str, ActionDefinition] = {}
        for d in self.dirs:
            if not d.is_dir():
                continue
            files = sorted(
                [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".yaml", ".yml")],
                key=lambda p: p.name,
            )
            for f in files:
                action = load_action_file(f)
                found[action.id] = action
        return found

    def list(self, *, include_disabled: bool = False) -> list[ActionDefinition]:
        actions = self.discover().values()
        if not include_disabled:
            actions = [a for a in actions if a.enabled]
        return sorted(actions, key=lambda a: a.id)

    def get(self, action_id: str, *, allow_disabled: bool = False) -> ActionDefinition:
        actions = self.discover()
        act = actions.get(action_id)
        if act is None:
            known = ", ".join(sorted(actions)) or "none"
            raise ActionError(f"unknown action {action_id!r} (available: {known})")
        if not allow_disabled and not act.enabled:
            raise ActionError(f"action {action_id!r} is disabled (not yet implemented)")
        return act
