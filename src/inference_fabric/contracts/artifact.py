from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .base import Contract

ArtifactType = Literal["image", "audio", "video", "document", "file", "other"]
ArtifactScope = Literal["global", "tenant", "user", "conversation", "ephemeral"]


@dataclass(frozen=True, slots=True)
class ArtifactRef(Contract):
    artifact_id: str
    type: ArtifactType
    media_type: str
    size_bytes: int
    scope: ArtifactScope = "user"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.artifact_id.startswith("sha256:"):
            raise ValueError("artifact_id must be content-addressed as sha256:<digest>")
        if self.size_bytes < 0:
            raise ValueError("size_bytes cannot be negative")
