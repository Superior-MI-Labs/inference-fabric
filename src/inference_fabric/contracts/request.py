from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .base import Contract

ScopeKind = Literal["local", "tenant", "user", "conversation", "ephemeral"]
InputType = Literal["text", "artifact"]


@dataclass(frozen=True, slots=True)
class Scope(Contract):
    tenant: str = "local"
    user: str = "default"
    agent: str | None = None
    project: str | None = None
    task: str | None = None
    conversation: str | None = None
    reuse_scope: ScopeKind = "user"


@dataclass(frozen=True, slots=True)
class InputPart(Contract):
    type: InputType
    text: str | None = None
    artifact_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type == "text" and self.text is None:
            raise ValueError("text input requires text")
        if self.type == "artifact" and self.artifact_id is None:
            raise ValueError("artifact input requires artifact_id")


@dataclass(frozen=True, slots=True)
class FabricRequest(Contract):
    request_id: str
    model: str
    input: tuple[InputPart, ...]
    scope: Scope = field(default_factory=Scope)
    parameters: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id cannot be empty")
        if not self.model.strip():
            raise ValueError("model cannot be empty")
        if not self.input:
            raise ValueError("request must contain at least one input part")
