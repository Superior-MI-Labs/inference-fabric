from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class FabricConfig:
    backend_url: str | None = None
    backend_model: str | None = None
    backend_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_url": self.backend_url,
            "backend_model": self.backend_model,
            "backend_hint": self.backend_hint,
        }


def load_config(path: Path) -> FabricConfig:
    if not path.exists():
        return FabricConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config root must be an object")
    return FabricConfig(
        backend_url=_optional_str(data.get("backend_url")),
        backend_model=_optional_str(data.get("backend_model")),
        backend_hint=_optional_str(data.get("backend_hint")),
    )


def save_config(path: Path, config: FabricConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("config string fields must be strings or null")
    value = value.strip()
    return value or None
