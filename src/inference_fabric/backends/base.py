from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..contracts import CapabilityProfile


class BackendProbeError(RuntimeError):
    """Raised when an inference backend cannot be qualified safely."""


@dataclass(frozen=True, slots=True)
class EndpointObservation:
    path: str
    status: int | None
    elapsed_ms: float | None
    supported: bool | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class QualificationResult:
    attempted: bool
    passed: bool | None
    status: int | None = None
    ttft_ms: float | None = None
    total_ms: float | None = None
    prompt_ms: float | None = None
    prompt_tokens: int | None = None
    cache_tokens: int | None = None
    predicted_ms: float | None = None
    predicted_tokens: int | None = None
    content: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ProbeResult:
    profile: CapabilityProfile
    observations: tuple[EndpointObservation, ...] = ()
    qualification: QualificationResult = field(
        default_factory=lambda: QualificationResult(attempted=False, passed=None)
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "observations": [
                {
                    "path": item.path,
                    "status": item.status,
                    "elapsed_ms": item.elapsed_ms,
                    "supported": item.supported,
                    "error": item.error,
                }
                for item in self.observations
            ],
            "qualification": {
                "attempted": self.qualification.attempted,
                "passed": self.qualification.passed,
                "status": self.qualification.status,
                "ttft_ms": self.qualification.ttft_ms,
                "total_ms": self.qualification.total_ms,
                "prompt_ms": self.qualification.prompt_ms,
                "prompt_tokens": self.qualification.prompt_tokens,
                "cache_tokens": self.qualification.cache_tokens,
                "predicted_ms": self.qualification.predicted_ms,
                "predicted_tokens": self.qualification.predicted_tokens,
                "content": self.qualification.content,
                "error": self.qualification.error,
            },
        }


@runtime_checkable
class BackendAdapter(Protocol):
    """Minimal contract between the Fabric core and any inference server.

    Adapters describe server capabilities. They do not own reuse, continuity,
    context compilation, or model-specific policy.
    """

    family: str

    def probe(self, *, qualify: bool = False) -> ProbeResult: ...
