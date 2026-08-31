from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .base import Contract


@dataclass(frozen=True, slots=True)
class CompiledContext(Contract):
    model: str
    messages: tuple[dict[str, Any], ...]
    artifact_ids: tuple[str, ...] = ()
    estimated_tokens: int | None = None
    sources: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
