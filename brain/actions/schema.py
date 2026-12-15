"""Pydantic schema for action definitions (YAML + prompt template)."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from brain.config.schema import AgentSettings

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class ActionError(ValueError):
    """Invalid, unknown, or disabled action."""


class LoopLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_iterations: int | None = Field(None, gt=0)
    max_total_tokens: int | None = Field(None, gt=0)
    max_wall_s: float | None = Field(None, gt=0)
    max_consecutive_errors: int | None = Field(None, gt=0)
    evidence_max_chars: int | None = Field(None, gt=0)

    def apply(self, base: AgentSettings) -> AgentSettings:
        """Return a copy of ``base`` with any non-None limits applied."""
        updates = {k: v for k, v in self.model_dump().items() if v is not None}
        return base.model_copy(update=updates) if updates else base


class ActionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str
    enabled: bool = True
    system_prompt: str = ""
    prompt_file: str | None = None
    model_roles: dict[str, str] = Field(default_factory=dict)
    default_role: Literal["reasoner", "retriever"] = "reasoner"
    loop_mode: Literal["single", "two_phase"] = "single"
    loop_limits: LoopLimits = Field(default_factory=LoopLimits)
    knowledge_bound: bool = True
    allowed_helpers: list[str] | Literal["all", "read", "none"] = "read"
    include_writes: bool = False
    output_format: str = ""
    requires_topic: bool = False

    @field_validator("id")
    @classmethod
    def _validate_id(cls, v: str) -> str:
        s = v.strip()
        if not _ID_RE.match(s):
            raise ValueError(f"action id must match ^[a-z0-9][a-z0-9_-]*$, got {v!r}")
        return s

    @field_validator("name", "description")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("must not be empty")
        return s

    @property
    def effective_allowed_helpers(self) -> list[str] | str:
        if self.include_writes and self.allowed_helpers == "read":
            return "all"
        return self.allowed_helpers
