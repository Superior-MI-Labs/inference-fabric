from __future__ import annotations

import platform
import sqlite3
import sys
from dataclasses import dataclass

from .config import load_config
from .paths import get_paths
from .storage import Database, SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str


def run_checks() -> list[Check]:
    paths = get_paths()
    checks: list[Check] = []

    checks.append(
        Check(
            "python",
            sys.version_info >= (3, 11),
            f"{platform.python_version()} (requires >= 3.11)",
        )
    )
    checks.append(Check("sqlite", True, sqlite3.sqlite_version))

    try:
        paths.ensure()
        checks.append(Check("state paths", True, str(paths.data_dir)))
    except OSError as exc:
        checks.append(Check("state paths", False, str(exc)))
        return checks

    try:
        db = Database(paths.database)
        db.initialize()
        checks.append(
            Check(
                "database",
                db.schema_version() == SCHEMA_VERSION,
                f"schema {db.schema_version()}",
            )
        )
    except Exception as exc:
        checks.append(Check("database", False, str(exc)))

    try:
        config = load_config(paths.config_file)
        detail = config.backend_url or "not selected; run `fabric probe --save`"
        checks.append(Check("backend config", True, detail))
    except Exception as exc:
        checks.append(Check("backend config", False, str(exc)))
    return checks
