from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 8

_SCHEMA_V1 = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    scope_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    source TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_type_time ON events(event_type, created_at);

CREATE TABLE IF NOT EXISTS computations (
    computation_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    identity_hash TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    result_json TEXT,
    status TEXT NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    failures INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(namespace, identity_hash, scope_key, config_hash)
);
CREATE INDEX IF NOT EXISTS idx_computations_lookup
    ON computations(namespace, identity_hash, scope_key, config_hash);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    artifact_type TEXT NOT NULL,
    media_type TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    request_id TEXT PRIMARY KEY,
    trace_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_MIGRATION_1_TO_2 = """
CREATE TABLE IF NOT EXISTS backend_receipts (
    receipt_id TEXT PRIMARY KEY,
    endpoint TEXT NOT NULL,
    model_id TEXT,
    backend_family TEXT NOT NULL,
    backend_variant TEXT,
    profile_json TEXT NOT NULL,
    observed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_backend_receipts_endpoint_time
    ON backend_receipts(endpoint, observed_at DESC);
"""

_MIGRATION_2_TO_3 = """
ALTER TABLE computations ADD COLUMN expires_at TEXT;
ALTER TABLE computations ADD COLUMN last_hit_at TEXT;
ALTER TABLE computations ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}';
CREATE INDEX IF NOT EXISTS idx_computations_namespace_status
    ON computations(namespace, status);
"""

_MIGRATION_3_TO_4 = """
ALTER TABLE artifacts RENAME TO artifacts_v3;
CREATE TABLE artifacts (
    artifact_id TEXT PRIMARY KEY,
    artifact_type TEXT NOT NULL,
    media_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE artifact_refs (
    artifact_id TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY(artifact_id, scope_key),
    FOREIGN KEY(artifact_id) REFERENCES artifacts(artifact_id) ON DELETE CASCADE
);
INSERT OR IGNORE INTO artifacts(artifact_id, artifact_type, media_type, size_bytes, created_at)
    SELECT artifact_id, artifact_type, media_type, size_bytes, created_at FROM artifacts_v3;
INSERT OR IGNORE INTO artifact_refs(artifact_id, scope_key, metadata_json, created_at)
    SELECT artifact_id, scope_key, metadata_json, created_at FROM artifacts_v3;
DROP TABLE artifacts_v3;
CREATE INDEX IF NOT EXISTS idx_artifact_refs_scope ON artifact_refs(scope_key, created_at DESC);
"""

_MIGRATION_4_TO_5 = """
UPDATE computations
SET namespace='http.response'
WHERE namespace='http.response.exact';

CREATE TABLE IF NOT EXISTS computation_features (
    computation_id TEXT NOT NULL,
    feature_kind TEXT NOT NULL,
    feature_hash TEXT NOT NULL,
    PRIMARY KEY(computation_id, feature_kind, feature_hash),
    FOREIGN KEY(computation_id) REFERENCES computations(computation_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_computation_features_lookup
    ON computation_features(feature_kind, feature_hash, computation_id);
CREATE TABLE IF NOT EXISTS feature_stats (
    feature_kind TEXT NOT NULL,
    feature_hash TEXT NOT NULL,
    document_count INTEGER NOT NULL,
    PRIMARY KEY(feature_kind, feature_hash)
);
CREATE INDEX IF NOT EXISTS idx_computations_reuse_scope
    ON computations(namespace, scope_key, config_hash, status, expires_at);
"""

_MIGRATION_5_TO_6 = """
CREATE TABLE IF NOT EXISTS continuity_records (
    record_id TEXT PRIMARY KEY,
    record_kind TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    project_id TEXT,
    task_id TEXT,
    parent_id TEXT,
    title TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    salience REAL NOT NULL DEFAULT 0.5,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    features_json TEXT NOT NULL DEFAULT '{}',
    source_event_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(source_event_id) REFERENCES events(event_id)
);
CREATE INDEX IF NOT EXISTS idx_continuity_scope_kind_time
    ON continuity_records(scope_key, record_kind, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_continuity_project_time
    ON continuity_records(scope_key, project_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_continuity_task_time
    ON continuity_records(scope_key, task_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS continuity_features (
    record_id TEXT NOT NULL,
    feature_kind TEXT NOT NULL,
    feature_hash TEXT NOT NULL,
    PRIMARY KEY(record_id, feature_kind, feature_hash),
    FOREIGN KEY(record_id) REFERENCES continuity_records(record_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_continuity_features_lookup
    ON continuity_features(feature_kind, feature_hash, record_id);

CREATE TABLE IF NOT EXISTS continuity_event_refs (
    event_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'record',
    PRIMARY KEY(event_id, record_id, relation),
    FOREIGN KEY(event_id) REFERENCES events(event_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_continuity_event_refs_record
    ON continuity_event_refs(record_id, event_id);

CREATE TABLE IF NOT EXISTS continuity_heads (
    scope_key TEXT NOT NULL,
    head_kind TEXT NOT NULL,
    record_id TEXT NOT NULL,
    source_event_id TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(scope_key, head_kind),
    FOREIGN KEY(record_id) REFERENCES continuity_records(record_id),
    FOREIGN KEY(source_event_id) REFERENCES events(event_id)
);
"""


_MIGRATION_6_TO_7 = """
CREATE TABLE IF NOT EXISTS continuity_revisions (
    scope_key TEXT PRIMARY KEY,
    revision INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
INSERT OR IGNORE INTO continuity_revisions(scope_key, revision, updated_at)
SELECT scope_key, 1, MAX(updated_at)
FROM (
    SELECT scope_key, updated_at FROM continuity_records
    UNION ALL
    SELECT scope_key, updated_at FROM continuity_heads
)
GROUP BY scope_key;
"""

_MIGRATION_7_TO_8 = """
CREATE INDEX IF NOT EXISTS idx_continuity_features_scope_lookup
    ON continuity_features(scope_key, feature_kind, feature_hash, record_id);
CREATE INDEX IF NOT EXISTS idx_continuity_project_kind_status_time
    ON continuity_records(scope_key, project_id, record_kind, status, updated_at DESC);

CREATE TABLE IF NOT EXISTS continuity_feature_stats (
    scope_key TEXT NOT NULL,
    feature_kind TEXT NOT NULL,
    feature_hash TEXT NOT NULL,
    document_count INTEGER NOT NULL,
    PRIMARY KEY(scope_key, feature_kind, feature_hash)
);
INSERT OR REPLACE INTO continuity_feature_stats(scope_key, feature_kind, feature_hash, document_count)
SELECT f.scope_key, f.feature_kind, f.feature_hash, COUNT(*)
FROM continuity_features AS f
GROUP BY f.scope_key, f.feature_kind, f.feature_hash;
"""

class Database:
    def __init__(self, path: Path):
        self.path = Path(path)

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.session() as connection:
            connection.executescript(_SCHEMA_V1)
            row = connection.execute(
                "SELECT value FROM schema_meta WHERE key='schema_version'"
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO schema_meta(key, value) VALUES('schema_version', '1')"
                )
                current = 1
            else:
                current = int(row["value"])

            if current > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema {current} is newer than supported {SCHEMA_VERSION}"
                )
            while current < SCHEMA_VERSION:
                current = self._migrate(connection, current)

    def _migrate(self, connection: sqlite3.Connection, current: int) -> int:
        if current == 1:
            connection.executescript(_MIGRATION_1_TO_2)
            connection.execute(
                "UPDATE schema_meta SET value='2' WHERE key='schema_version'"
            )
            return 2
        if current == 2:
            connection.executescript(_MIGRATION_2_TO_3)
            connection.execute(
                "UPDATE schema_meta SET value='3' WHERE key='schema_version'"
            )
            return 3
        if current == 3:
            connection.executescript(_MIGRATION_3_TO_4)
            connection.execute(
                "UPDATE schema_meta SET value='4' WHERE key='schema_version'"
            )
            return 4
        if current == 4:
            connection.executescript(_MIGRATION_4_TO_5)
            connection.execute(
                "UPDATE schema_meta SET value='5' WHERE key='schema_version'"
            )
            return 5
        if current == 5:
            connection.executescript(_MIGRATION_5_TO_6)
            connection.execute(
                "UPDATE schema_meta SET value='6' WHERE key='schema_version'"
            )
            return 6
        if current == 6:
            connection.executescript(_MIGRATION_6_TO_7)
            connection.execute(
                "UPDATE schema_meta SET value='7' WHERE key='schema_version'"
            )
            return 7
        if current == 7:
            columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(continuity_features)")}
            if "scope_key" not in columns:
                connection.execute(
                    "ALTER TABLE continuity_features ADD COLUMN scope_key TEXT NOT NULL DEFAULT ''"
                )
            connection.execute(
                """
                UPDATE continuity_features
                SET scope_key=(
                    SELECT r.scope_key FROM continuity_records AS r
                    WHERE r.record_id=continuity_features.record_id
                )
                WHERE scope_key=''
                """
            )
            connection.executescript(_MIGRATION_7_TO_8)
            connection.execute(
                "UPDATE schema_meta SET value='8' WHERE key='schema_version'"
            )
            return 8
        raise RuntimeError(f"no migration path from schema {current}")

    def schema_version(self) -> int:
        with self.session() as connection:
            row = connection.execute(
                "SELECT value FROM schema_meta WHERE key='schema_version'"
            ).fetchone()
        if row is None:
            raise RuntimeError("database is not initialized")
        return int(row["value"])

    def save_backend_receipt(
        self,
        *,
        receipt_id: str,
        endpoint: str,
        model_id: str | None,
        backend_family: str,
        backend_variant: str | None,
        profile: dict[str, Any],
        observed_at: str,
    ) -> None:
        payload = json.dumps(profile, sort_keys=True, separators=(",", ":"))
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO backend_receipts(
                    receipt_id, endpoint, model_id, backend_family,
                    backend_variant, profile_json, observed_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    endpoint,
                    model_id,
                    backend_family,
                    backend_variant,
                    payload,
                    observed_at,
                ),
            )


    def save_trace(self, trace: "RequestTrace", *, created_at: str) -> None:
        from ..contracts import RequestTrace

        if not isinstance(trace, RequestTrace):
            raise TypeError("trace must be a RequestTrace")
        payload = json.dumps(trace.to_dict(), sort_keys=True, separators=(",", ":"))
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO traces(request_id, trace_json, created_at)
                VALUES(?, ?, ?)
                ON CONFLICT(request_id) DO UPDATE SET
                    trace_json=excluded.trace_json,
                    created_at=excluded.created_at
                """,
                (trace.request_id, payload, created_at),
            )

    def get_trace(self, request_id: str) -> dict[str, Any] | None:
        with self.session() as connection:
            row = connection.execute(
                "SELECT request_id, trace_json, created_at FROM traces WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "request_id": row["request_id"],
            "created_at": row["created_at"],
            "trace": json.loads(row["trace_json"]),
        }

    def list_traces(self, *, limit: int = 20) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        with self.session() as connection:
            rows = connection.execute(
                """
                SELECT request_id, trace_json, created_at
                FROM traces
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "request_id": row["request_id"],
                "created_at": row["created_at"],
                "trace": json.loads(row["trace_json"]),
            }
            for row in rows
        ]

    def save_computation(
        self,
        *,
        computation_id: str,
        namespace: str,
        identity_hash: str,
        scope_key: str,
        config_hash: str,
        result: dict[str, Any] | None,
        status: str,
        metadata: dict[str, Any] | None,
        expires_at: str | None,
        observed_at: str,
    ) -> str:
        result_json = None if result is None else json.dumps(result, sort_keys=True, separators=(",", ":"))
        metadata_json = json.dumps(metadata or {}, sort_keys=True, separators=(",", ":"))
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO computations(
                    computation_id, namespace, identity_hash, scope_key, config_hash,
                    result_json, status, hits, successes, failures, created_at, updated_at,
                    expires_at, last_hit_at, metadata_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?, NULL, ?)
                ON CONFLICT(namespace, identity_hash, scope_key, config_hash) DO UPDATE SET
                    result_json=excluded.result_json,
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    computation_id, namespace, identity_hash, scope_key, config_hash,
                    result_json, status, observed_at, observed_at, expires_at, metadata_json,
                ),
            )
            row = connection.execute(
                """
                SELECT computation_id FROM computations
                WHERE namespace=? AND identity_hash=? AND scope_key=? AND config_hash=?
                LIMIT 1
                """,
                (namespace, identity_hash, scope_key, config_hash),
            ).fetchone()
            if row is None:
                raise RuntimeError("computation upsert did not produce a record")
            return str(row["computation_id"])

    def save_computation_features(
        self,
        *,
        computation_id: str,
        features: dict[str, set[str] | frozenset[str]],
    ) -> None:
        rows = [
            (computation_id, kind, feature_hash)
            for kind, values in features.items()
            for feature_hash in values
        ]
        with self.session() as connection:
            old_rows = connection.execute(
                """
                SELECT feature_kind, feature_hash
                FROM computation_features
                WHERE computation_id=?
                """,
                (computation_id,),
            ).fetchall()
            if old_rows:
                connection.executemany(
                    """
                    UPDATE feature_stats
                    SET document_count=document_count-1
                    WHERE feature_kind=? AND feature_hash=?
                    """,
                    [(row["feature_kind"], row["feature_hash"]) for row in old_rows],
                )
                connection.execute("DELETE FROM feature_stats WHERE document_count<=0")
            connection.execute(
                "DELETE FROM computation_features WHERE computation_id=?",
                (computation_id,),
            )
            if rows:
                connection.executemany(
                    """
                    INSERT INTO computation_features(computation_id, feature_kind, feature_hash)
                    VALUES(?, ?, ?)
                    """,
                    rows,
                )
                connection.executemany(
                    """
                    INSERT INTO feature_stats(feature_kind, feature_hash, document_count)
                    VALUES(?, ?, 1)
                    ON CONFLICT(feature_kind, feature_hash) DO UPDATE SET
                        document_count=document_count+1
                    """,
                    [(kind, feature_hash) for _, kind, feature_hash in rows],
                )

    def find_feature_candidates(
        self,
        *,
        namespace: str,
        scope_key: str,
        config_hash: str,
        query_features: dict[str, set[str] | frozenset[str]],
        now: str,
        limit: int = 64,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        flattened = [
            (kind, feature_hash)
            for kind, values in query_features.items()
            for feature_hash in values
        ]
        if not flattened:
            return []

        values = ",".join("(?, ?)" for _ in flattened)
        rarity_params: list[Any] = []
        for kind, feature_hash in flattened:
            rarity_params.extend((kind, feature_hash))

        rarity_sql = f"""
            WITH query_features(feature_kind, feature_hash) AS (
                VALUES {values}
            )
            SELECT q.feature_kind, q.feature_hash, s.document_count
            FROM query_features AS q
            JOIN feature_stats AS s
              ON s.feature_kind=q.feature_kind AND s.feature_hash=q.feature_hash
            ORDER BY s.document_count ASC, q.feature_kind, q.feature_hash
            LIMIT 6
        """
        with self.session() as connection:
            anchors = connection.execute(rarity_sql, rarity_params).fetchall()
            if not anchors:
                return []

            anchor_values = ",".join("(?, ?)" for _ in anchors)
            params: list[Any] = []
            for anchor in anchors:
                params.extend((anchor["feature_kind"], anchor["feature_hash"]))
            params.extend((namespace, scope_key, config_hash, now, limit))

            # Force the selective feature index to drive the join. SQLite may
            # otherwise start from idx_computations_reuse_scope and scan every
            # computation in the privacy scope before probing the feature table.
            # Rare lexical anchors should make retrieval proportional to actual
            # matches, not total cache size.
            sql = f"""
            WITH query_features(feature_kind, feature_hash) AS (
                VALUES {anchor_values}
            )
            SELECT c.computation_id, c.identity_hash, c.result_json, c.metadata_json,
                   c.created_at, c.expires_at, c.hits, c.updated_at,
                   COUNT(*) AS overlap_count
            FROM query_features AS q
            CROSS JOIN computation_features AS f
            CROSS JOIN computations AS c
            WHERE f.feature_kind=q.feature_kind
              AND f.feature_hash=q.feature_hash
              AND c.computation_id=f.computation_id
              AND c.namespace=?
              AND c.scope_key=?
              AND c.config_hash=?
              AND c.status='ready'
              AND (c.expires_at IS NULL OR c.expires_at>?)
            GROUP BY c.computation_id
            ORDER BY overlap_count DESC, c.updated_at DESC
            LIMIT ?
            """
            rows = connection.execute(sql, params).fetchall()

        return [
            {
                "computation_id": str(row["computation_id"]),
                "identity_hash": str(row["identity_hash"]),
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "created_at": str(row["created_at"]),
                "expires_at": row["expires_at"],
                "hits": int(row["hits"]),
            }
            for row in rows
        ]

    def get_computation(
        self,
        *,
        namespace: str,
        identity_hash: str,
        scope_key: str,
        config_hash: str,
        now: str,
    ) -> dict[str, Any] | None:
        with self.session() as connection:
            row = connection.execute(
                """
                SELECT * FROM computations
                WHERE namespace=? AND identity_hash=? AND scope_key=? AND config_hash=?
                LIMIT 1
                """,
                (namespace, identity_hash, scope_key, config_hash),
            ).fetchone()
            if row is None or row["status"] != "ready":
                return None
            expires_at = row["expires_at"]
            if expires_at is not None and expires_at <= now:
                connection.execute(
                    "UPDATE computations SET status='expired', updated_at=? WHERE computation_id=?",
                    (now, row["computation_id"]),
                )
                return None
            connection.execute(
                """
                UPDATE computations
                SET hits=hits+1, successes=successes+1, last_hit_at=?, updated_at=?
                WHERE computation_id=?
                """,
                (now, now, row["computation_id"]),
            )
            return {
                "computation_id": row["computation_id"],
                "namespace": row["namespace"],
                "identity_hash": row["identity_hash"],
                "scope_key": row["scope_key"],
                "config_hash": row["config_hash"],
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
                "status": row["status"],
                "hits": row["hits"] + 1,
                "created_at": row["created_at"],
                "updated_at": now,
                "expires_at": expires_at,
                "last_hit_at": now,
                "metadata": json.loads(row["metadata_json"] or "{}"),
            }

    def invalidate_computations(self, *, namespace: str, scope_key: str | None = None) -> int:
        with self.session() as connection:
            if scope_key is None:
                cursor = connection.execute(
                    "UPDATE computations SET status='invalidated' WHERE namespace=? AND status='ready'",
                    (namespace,),
                )
            else:
                cursor = connection.execute(
                    """
                    UPDATE computations SET status='invalidated'
                    WHERE namespace=? AND scope_key=? AND status='ready'
                    """,
                    (namespace, scope_key),
                )
            return cursor.rowcount

    def computation_stats(self, *, namespace: str) -> dict[str, int]:
        with self.session() as connection:
            rows = connection.execute(
                """
                SELECT status, COUNT(*) AS count, COALESCE(SUM(hits), 0) AS hits
                FROM computations
                WHERE namespace=?
                GROUP BY status
                """,
                (namespace,),
            ).fetchall()
        stats = {"entries": 0, "ready": 0, "expired": 0, "invalidated": 0, "hits": 0}
        for row in rows:
            count = int(row["count"])
            stats["entries"] += count
            stats["hits"] += int(row["hits"])
            status = str(row["status"])
            if status in stats:
                stats[status] += count
        return stats

    def save_artifact(
        self,
        *,
        artifact_id: str,
        artifact_type: str,
        media_type: str,
        scope_key: str,
        size_bytes: int,
        metadata: dict[str, Any],
        created_at: str,
    ) -> None:
        payload = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO artifacts(
                    artifact_id, artifact_type, media_type, size_bytes, created_at
                ) VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(artifact_id) DO UPDATE SET
                    artifact_type=excluded.artifact_type,
                    media_type=excluded.media_type,
                    size_bytes=excluded.size_bytes
                """,
                (artifact_id, artifact_type, media_type, size_bytes, created_at),
            )
            connection.execute(
                """
                INSERT INTO artifact_refs(artifact_id, scope_key, metadata_json, created_at)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(artifact_id, scope_key) DO UPDATE SET
                    metadata_json=excluded.metadata_json
                """,
                (artifact_id, scope_key, payload, created_at),
            )

    def get_artifact(self, artifact_id: str, *, scope_key: str | None = None) -> dict[str, Any] | None:
        with self.session() as connection:
            row = connection.execute(
                "SELECT * FROM artifacts WHERE artifact_id=?", (artifact_id,)
            ).fetchone()
            if row is None:
                return None
            if scope_key is None:
                refs = connection.execute(
                    "SELECT scope_key, metadata_json, created_at FROM artifact_refs WHERE artifact_id=? ORDER BY created_at",
                    (artifact_id,),
                ).fetchall()
            else:
                refs = connection.execute(
                    """
                    SELECT scope_key, metadata_json, created_at FROM artifact_refs
                    WHERE artifact_id=? AND scope_key=?
                    """,
                    (artifact_id, scope_key),
                ).fetchall()
        return {
            "artifact_id": row["artifact_id"],
            "artifact_type": row["artifact_type"],
            "media_type": row["media_type"],
            "size_bytes": row["size_bytes"],
            "created_at": row["created_at"],
            "references": [
                {
                    "scope_key": ref["scope_key"],
                    "metadata": json.loads(ref["metadata_json"]),
                    "created_at": ref["created_at"],
                }
                for ref in refs
            ],
        }

    def latest_backend_receipt(self, endpoint: str | None = None) -> dict[str, Any] | None:
        sql = "SELECT * FROM backend_receipts"
        params: tuple[Any, ...] = ()
        if endpoint is not None:
            sql += " WHERE endpoint = ?"
            params = (endpoint,)
        sql += " ORDER BY observed_at DESC LIMIT 1"
        with self.session() as connection:
            row = connection.execute(sql, params).fetchone()
        if row is None:
            return None
        return {
            "receipt_id": row["receipt_id"],
            "endpoint": row["endpoint"],
            "model_id": row["model_id"],
            "backend_family": row["backend_family"],
            "backend_variant": row["backend_variant"],
            "observed_at": row["observed_at"],
            "profile": json.loads(row["profile_json"]),
        }
