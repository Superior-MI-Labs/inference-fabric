from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .base import Contract


@dataclass(frozen=True, slots=True)
class TraceEvent(Contract):
    name: str
    at_ns: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RequestTrace(Contract):
    request_id: str
    events: tuple[TraceEvent, ...] = ()
    counters: dict[str, int | float] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
