from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

APP_DIRNAME = "inference-fabric"


@dataclass(frozen=True, slots=True)
class FabricPaths:
    config_dir: Path
    data_dir: Path
    cache_dir: Path

    @property
    def database(self) -> Path:
        return self.data_dir / "fabric.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def benchmarks_dir(self) -> Path:
        return self.data_dir / "benchmarks"

    @property
    def config_file(self) -> Path:
        return self.config_dir / "config.json"

    def ensure(self) -> None:
        for path in (
            self.config_dir,
            self.data_dir,
            self.cache_dir,
            self.artifacts_dir,
            self.traces_dir,
            self.benchmarks_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_paths() -> FabricPaths:
    home = Path.home()
    config_home = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
    data_home = Path(os.environ.get("XDG_DATA_HOME", home / ".local" / "share"))
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache"))
    return FabricPaths(
        config_dir=config_home / APP_DIRNAME,
        data_dir=data_home / APP_DIRNAME,
        cache_dir=cache_home / APP_DIRNAME,
    )
