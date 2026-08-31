from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .base import Contract

RecordKind = Literal["project", "task", "episode", "memory", "checkpoint"]


@dataclass(frozen=True, slots=True)
class ContinuityEvent(Contract):
    event_id: str
    event_type: str
    scope_key: str
    payload: dict[str, Any]
    source: str | None
    created_at: str


@dataclass(frozen=True, slots=True)
class ContinuityRecord(Contract):
    record_id: str
    kind: RecordKind
    scope_key: str
    title: str
    content: str = ""
    project_id: str | None = None
    task_id: str | None = None
    parent_id: str | None = None
    status: str = "active"
    salience: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)
    source_event_id: str | None = None
    created_at: str | None = None
    updated_at: str | None = None

    def __post_init__(self) -> None:
        if not self.record_id.strip():
            raise ValueError("record_id cannot be empty")
        if not self.scope_key.strip():
            raise ValueError("scope_key cannot be empty")
        if not self.title.strip():
            raise ValueError("title cannot be empty")
        if not 0.0 <= self.salience <= 1.0:
            raise ValueError("salience must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class ContinuityMatch(Contract):
    record: ContinuityRecord
    lexical_score: float
    score: float
    reasons: tuple[str, ...] = ()
