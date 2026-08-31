from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Contract:
    """Small immutable contract base with deterministic dictionary export."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
