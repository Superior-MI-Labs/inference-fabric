from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .base import Contract

EvidenceKind = Literal[
    "explicit",
    "live_probe",
    "backend_introspection",
    "qualification_test",
    "profile",
    "default",
]


@dataclass(frozen=True, slots=True)
class CapabilityEvidence(Contract):
    kind: EvidenceKind
    source: str
    confidence: float
    detail: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class CapabilityProfile(Contract):
    backend_family: str
    backend_version: str | None = None
    endpoint: str | None = None
    model_id: str | None = None
    capabilities: dict[str, bool | int | float | str | None] = field(default_factory=dict)
    evidence: dict[str, CapabilityEvidence] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
