from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Iterable

from ..contracts import ContinuityEvent, ContinuityMatch, ContinuityRecord
from ..reuse.lexical import build_lexical_signature, lexical_similarity, retrieval_features
from ..storage import Database

_KINDS = {"project", "task", "episode", "memory", "checkpoint"}


class ContinuityStore:
    """Event-backed continuity store with deterministic lexical retrieval.

    Events are append-only evidence. ``continuity_records`` is a rebuildable
    projection for fast reads. Mutations write the event and projection in one
    SQLite transaction, so there is never a projected state without provenance.
    """

    def __init__(self, database: Database):
        self.database = database

    def revision(self, *, scope_key: str) -> int:
        """Return the cheap durable revision for a continuity scope.

        Revision is a conservative invalidation token. Any continuity mutation
        in the scope bumps it, allowing exact-response cache identity to be
        checked before full memory retrieval.
        """
        with self.database.session() as connection:
            row = connection.execute(
                "SELECT revision FROM continuity_revisions WHERE scope_key=?",
                (scope_key,),
            ).fetchone()
        return 0 if row is None else int(row["revision"])

    def put(self, record: ContinuityRecord, *, source: str | None = None) -> ContinuityRecord:
        if record.kind not in _KINDS:
            raise ValueError(f"unsupported continuity record kind: {record.kind}")
        self._validate_relationships(record)
        now = _now()
        existing = self.get(record.record_id)
        created_at = existing.created_at if existing is not None else (record.created_at or now)
        event_id = f"evt_{uuid.uuid4().hex}"
        event_type = f"continuity.{record.kind}.{'updated' if existing else 'created'}"
        materialized = ContinuityRecord(
            record_id=record.record_id,
            kind=record.kind,
            scope_key=record.scope_key,
            title=record.title.strip(),
            content=record.content,
            project_id=record.record_id if record.kind == "project" else record.project_id,
            task_id=record.task_id,
            parent_id=record.parent_id,
            status=record.status,
            salience=record.salience,
            metadata=dict(record.metadata),
            source_event_id=event_id,
            created_at=created_at,
            updated_at=now,
        )
        search_signature = build_lexical_signature(_search_text(materialized))
        payload_json = json.dumps(materialized.to_dict(), sort_keys=True, separators=(",", ":"))
        metadata_json = json.dumps(materialized.metadata, sort_keys=True, separators=(",", ":"))
        scope_json = json.dumps({"scope_key": materialized.scope_key}, separators=(",", ":"))

        with self.database.session() as connection:
            connection.execute(
                """
                INSERT INTO events(event_id, event_type, scope_json, payload_json, source, created_at)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (event_id, event_type, scope_json, payload_json, source, now),
            )
            connection.execute(
                "INSERT INTO continuity_event_refs(event_id,record_id,relation) VALUES(?,?,?)",
                (event_id, materialized.record_id, "record"),
            )
            connection.execute(
                """
                INSERT INTO continuity_records(
                    record_id, record_kind, scope_key, project_id, task_id, parent_id,
                    title, content, status, salience, metadata_json, source_event_id,
                    created_at, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(record_id) DO UPDATE SET
                    record_kind=excluded.record_kind,
                    scope_key=excluded.scope_key,
                    project_id=excluded.project_id,
                    task_id=excluded.task_id,
                    parent_id=excluded.parent_id,
                    title=excluded.title,
                    content=excluded.content,
                    status=excluded.status,
                    salience=excluded.salience,
                    metadata_json=excluded.metadata_json,
                    source_event_id=excluded.source_event_id,
                    updated_at=excluded.updated_at
                """,
                (
                    materialized.record_id,
                    materialized.kind,
                    materialized.scope_key,
                    materialized.project_id,
                    materialized.task_id,
                    materialized.parent_id,
                    materialized.title,
                    materialized.content,
                    materialized.status,
                    materialized.salience,
                    metadata_json,
                    event_id,
                    created_at,
                    now,
                ),
            )
            self._replace_features(
                connection,
                materialized.record_id,
                search_signature,
                scope_key=materialized.scope_key,
                previous_scope_key=existing.scope_key if existing is not None else None,
            )
            self._bump_revision(connection, materialized.scope_key, now)
        return materialized

    def get(self, record_id: str) -> ContinuityRecord | None:
        with self.database.session() as connection:
            row = connection.execute(
                "SELECT * FROM continuity_records WHERE record_id=?",
                (record_id,),
            ).fetchone()
        return None if row is None else _record_from_row(row)

    def list_records(
        self,
        *,
        scope_key: str,
        kinds: Iterable[str] | None = None,
        project_id: str | None = None,
        task_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[ContinuityRecord]:
        if limit < 1:
            raise ValueError("limit must be positive")
        clauses = ["scope_key=?"]
        params: list[object] = [scope_key]
        kind_values = tuple(kinds or ())
        if kind_values:
            unknown = set(kind_values) - _KINDS
            if unknown:
                raise ValueError(f"unsupported continuity kinds: {sorted(unknown)}")
            clauses.append("record_kind IN (%s)" % ",".join("?" for _ in kind_values))
            params.extend(kind_values)
        if project_id is not None:
            clauses.append("project_id=?")
            params.append(project_id)
        if task_id is not None:
            clauses.append("task_id=?")
            params.append(task_id)
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        params.append(limit)
        sql = (
            "SELECT * FROM continuity_records WHERE "
            + " AND ".join(clauses)
            + " ORDER BY updated_at DESC LIMIT ?"
        )
        with self.database.session() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [_record_from_row(row) for row in rows]

    def search(
        self,
        query: str,
        *,
        scope_key: str,
        kinds: Iterable[str] | None = None,
        project_id: str | None = None,
        limit: int = 10,
        threshold: float = 0.10,
    ) -> list[ContinuityMatch]:
        if limit < 1:
            raise ValueError("limit must be positive")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be within [0, 1]")
        signature = build_lexical_signature(query)
        if signature is None:
            return []
        kind_values = tuple(kinds or ())
        if set(kind_values) - _KINDS:
            raise ValueError("unsupported continuity kind")

        rows = self._candidate_rows(
            signature=signature,
            scope_key=scope_key,
            kinds=kind_values,
            project_id=project_id,
            limit=max(32, limit * 8),
        )
        matches: list[ContinuityMatch] = []
        for row in rows:
            raw = json.loads(row["features_json"] or "{}")
            features = {str(k): set(v) for k, v in raw.items() if isinstance(v, list)}
            lexical = lexical_similarity(signature, features)
            if lexical < threshold:
                continue
            salience = float(row["salience"])
            project_bonus = 0.05 if project_id is not None and row["project_id"] == project_id else 0.0
            score = min(1.0, lexical + (0.05 * salience) + project_bonus)
            reasons = ["lexical"]
            if project_bonus:
                reasons.append("project")
            if salience >= 0.8:
                reasons.append("salient")
            matches.append(
                ContinuityMatch(
                    record=_record_from_row(row),
                    lexical_score=lexical,
                    score=score,
                    reasons=tuple(reasons),
                )
            )
        matches.sort(key=lambda item: (item.score, item.record.updated_at or ""), reverse=True)
        return matches[:limit]

    def set_active_project(self, *, scope_key: str, project_id: str, source: str | None = None) -> None:
        project = self.get(project_id)
        if project is None or project.kind != "project" or project.scope_key != scope_key:
            raise ValueError("active project must reference a project in the same scope")
        self._set_head(scope_key=scope_key, head_kind="project", record_id=project_id, source=source)
        task = self.active_task(scope_key=scope_key)
        if task is not None and task.project_id != project_id:
            self._clear_head(scope_key=scope_key, head_kind="task", source=source)

    def active_project(self, *, scope_key: str) -> ContinuityRecord | None:
        record_id = self._head(scope_key, "project")
        return None if record_id is None else self.get(record_id)

    def set_active_task(self, *, scope_key: str, task_id: str, source: str | None = None) -> None:
        task = self.get(task_id)
        if task is None or task.kind != "task" or task.scope_key != scope_key:
            raise ValueError("active task must reference a task in the same scope")
        if task.project_id is not None:
            project = self.active_project(scope_key=scope_key)
            if project is None or project.record_id != task.project_id:
                self.set_active_project(scope_key=scope_key, project_id=task.project_id, source=source)
        self._set_head(scope_key=scope_key, head_kind="task", record_id=task_id, source=source)

    def active_task(self, *, scope_key: str) -> ContinuityRecord | None:
        record_id = self._head(scope_key, "task")
        return None if record_id is None else self.get(record_id)

    def checkpoint_for_project(self, project_id: str, *, scope_key: str) -> ContinuityRecord | None:
        records = self.list_records(
            scope_key=scope_key,
            kinds=("checkpoint",),
            project_id=project_id,
            status="active",
            limit=1,
        )
        return records[0] if records else None

    def events_for_record(self, record_id: str, *, limit: int = 50) -> list[ContinuityEvent]:
        if limit < 1:
            raise ValueError("limit must be positive")
        with self.database.session() as connection:
            rows = connection.execute(
                """
                SELECT e.event_id, e.event_type, e.scope_json, e.payload_json, e.source, e.created_at
                FROM continuity_event_refs AS r
                JOIN events AS e ON e.event_id=r.event_id
                WHERE r.record_id=?
                ORDER BY e.created_at DESC LIMIT ?
                """,
                (record_id, limit),
            ).fetchall()
        result: list[ContinuityEvent] = []
        for row in rows:
            scope = json.loads(row["scope_json"])
            result.append(
                ContinuityEvent(
                    event_id=row["event_id"],
                    event_type=row["event_type"],
                    scope_key=str(scope.get("scope_key", "")),
                    payload=json.loads(row["payload_json"]),
                    source=row["source"],
                    created_at=row["created_at"],
                )
            )
        return result

    def _validate_relationships(self, record: ContinuityRecord) -> None:
        if record.kind == "project":
            if record.project_id not in {None, record.record_id}:
                raise ValueError("project records may only reference themselves as project_id")
            return
        if record.project_id is not None:
            project = self.get(record.project_id)
            if project is None or project.kind != "project":
                raise ValueError("project_id must reference an existing project")
            if project.scope_key != record.scope_key:
                raise ValueError("project scope must match record scope")
        if record.task_id is not None:
            task = self.get(record.task_id)
            if task is None or task.kind != "task":
                raise ValueError("task_id must reference an existing task")
            if task.scope_key != record.scope_key:
                raise ValueError("task scope must match record scope")
            if record.project_id is not None and task.project_id != record.project_id:
                raise ValueError("task must belong to record project")

    def _set_head(self, *, scope_key: str, head_kind: str, record_id: str, source: str | None) -> None:
        now = _now()
        event_id = f"evt_{uuid.uuid4().hex}"
        payload = {"head_kind": head_kind, "record_id": record_id, "scope_key": scope_key}
        with self.database.session() as connection:
            connection.execute(
                "INSERT INTO events(event_id,event_type,scope_json,payload_json,source,created_at) VALUES(?,?,?,?,?,?)",
                (
                    event_id,
                    "continuity.head.changed",
                    json.dumps({"scope_key": scope_key}, separators=(",", ":")),
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                    source,
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO continuity_event_refs(event_id,record_id,relation) VALUES(?,?,?)",
                (event_id, record_id, "head"),
            )
            connection.execute(
                """
                INSERT INTO continuity_heads(scope_key, head_kind, record_id, source_event_id, updated_at)
                VALUES(?,?,?,?,?)
                ON CONFLICT(scope_key, head_kind) DO UPDATE SET
                    record_id=excluded.record_id,
                    source_event_id=excluded.source_event_id,
                    updated_at=excluded.updated_at
                """,
                (scope_key, head_kind, record_id, event_id, now),
            )
            self._bump_revision(connection, scope_key, now)

    def _clear_head(self, *, scope_key: str, head_kind: str, source: str | None) -> None:
        now = _now()
        event_id = f"evt_{uuid.uuid4().hex}"
        payload = {"head_kind": head_kind, "record_id": None, "scope_key": scope_key}
        with self.database.session() as connection:
            connection.execute(
                "INSERT INTO events(event_id,event_type,scope_json,payload_json,source,created_at) VALUES(?,?,?,?,?,?)",
                (
                    event_id,
                    "continuity.head.cleared",
                    json.dumps({"scope_key": scope_key}, separators=(",", ":")),
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                    source,
                    now,
                ),
            )
            connection.execute(
                "DELETE FROM continuity_heads WHERE scope_key=? AND head_kind=?",
                (scope_key, head_kind),
            )
            self._bump_revision(connection, scope_key, now)

    def _head(self, scope_key: str, head_kind: str) -> str | None:
        with self.database.session() as connection:
            row = connection.execute(
                "SELECT record_id FROM continuity_heads WHERE scope_key=? AND head_kind=?",
                (scope_key, head_kind),
            ).fetchone()
        return None if row is None else str(row["record_id"])

    def _bump_revision(self, connection, scope_key: str, now: str) -> None:
        connection.execute(
            """
            INSERT INTO continuity_revisions(scope_key, revision, updated_at)
            VALUES(?, 1, ?)
            ON CONFLICT(scope_key) DO UPDATE SET
                revision=continuity_revisions.revision + 1,
                updated_at=excluded.updated_at
            """,
            (scope_key, now),
        )

    def _replace_features(
        self,
        connection,
        record_id: str,
        signature,
        *,
        scope_key: str,
        previous_scope_key: str | None,
    ) -> None:
        old_rows = connection.execute(
            "SELECT feature_kind, feature_hash, scope_key FROM continuity_features WHERE record_id=?",
            (record_id,),
        ).fetchall()
        if old_rows:
            decrement_rows = [
                (row["scope_key"] or previous_scope_key or scope_key, row["feature_kind"], row["feature_hash"])
                for row in old_rows
            ]
            connection.executemany(
                """
                UPDATE continuity_feature_stats
                SET document_count=document_count-1
                WHERE scope_key=? AND feature_kind=? AND feature_hash=?
                """,
                decrement_rows,
            )
            connection.execute("DELETE FROM continuity_feature_stats WHERE document_count<=0")

        connection.execute("DELETE FROM continuity_features WHERE record_id=?", (record_id,))
        if signature is None:
            connection.execute(
                "UPDATE continuity_records SET features_json='{}' WHERE record_id=?",
                (record_id,),
            )
            return

        features = retrieval_features(signature)
        rows = [
            (record_id, scope_key, kind, value)
            for kind, values in features.items()
            for value in values
        ]
        if rows:
            connection.executemany(
                """
                INSERT INTO continuity_features(record_id,scope_key,feature_kind,feature_hash)
                VALUES(?,?,?,?)
                """,
                rows,
            )
            connection.executemany(
                """
                INSERT INTO continuity_feature_stats(scope_key,feature_kind,feature_hash,document_count)
                VALUES(?,?,?,1)
                ON CONFLICT(scope_key,feature_kind,feature_hash) DO UPDATE SET
                    document_count=document_count+1
                """,
                [(scope_key, kind, value) for _, _, kind, value in rows],
            )
        connection.execute(
            "UPDATE continuity_records SET features_json=? WHERE record_id=?",
            (
                json.dumps(
                    {kind: sorted(values) for kind, values in features.items()},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                record_id,
            ),
        )

    def _candidate_rows(
        self,
        *,
        signature,
        scope_key: str,
        kinds: tuple[str, ...],
        project_id: str | None,
        limit: int,
    ):
        flattened = [
            (kind, value)
            for kind, values in retrieval_features(signature).items()
            for value in values
        ]
        if not flattened:
            return []

        values_sql = ",".join("(?, ?)" for _ in flattened)
        params: list[object] = []
        for kind, value in flattened:
            params.extend((kind, value))
        params.append(scope_key)

        # Use the per-scope projection rather than recounting every matching
        # continuity feature on every read. This keeps rarity private to the
        # user/tenant scope and makes lookup cost independent of total memory
        # history size.
        rarity_sql = f"""
            WITH query_features(feature_kind, feature_hash) AS (VALUES {values_sql})
            SELECT q.feature_kind, q.feature_hash, s.document_count
            FROM query_features AS q
            CROSS JOIN continuity_feature_stats AS s
            WHERE s.scope_key=?
              AND s.feature_kind=q.feature_kind
              AND s.feature_hash=q.feature_hash
            ORDER BY s.document_count ASC, q.feature_kind, q.feature_hash
            LIMIT 8
        """
        with self.database.session() as connection:
            anchors = connection.execute(rarity_sql, params).fetchall()
            if not anchors:
                return []

            anchor_sql = ",".join("(?, ?)" for _ in anchors)
            query_params: list[object] = []
            for row in anchors:
                query_params.extend((row["feature_kind"], row["feature_hash"]))
            clauses = ["f.scope_key=?", "r.scope_key=?"]
            query_params.extend((scope_key, scope_key))
            if kinds:
                clauses.append("r.record_kind IN (%s)" % ",".join("?" for _ in kinds))
                query_params.extend(kinds)
            if project_id is not None:
                clauses.append("r.project_id=?")
                query_params.append(project_id)
            query_params.append(limit)

            # Force rare scoped features to drive the join. Without CROSS JOIN
            # SQLite may start from all project memories and probe features one
            # record at a time, turning retrieval into an O(history) scan.
            sql = f"""
                WITH query_features(feature_kind, feature_hash) AS (VALUES {anchor_sql})
                SELECT r.*, COUNT(*) AS overlap_count
                FROM query_features AS q
                CROSS JOIN continuity_features AS f
                CROSS JOIN continuity_records AS r
                WHERE f.feature_kind=q.feature_kind
                  AND f.feature_hash=q.feature_hash
                  AND {' AND '.join(clauses)}
                  AND r.record_id=f.record_id
                GROUP BY r.record_id
                ORDER BY overlap_count DESC, r.updated_at DESC
                LIMIT ?
            """
            return connection.execute(sql, query_params).fetchall()


def _record_from_row(row) -> ContinuityRecord:
    return ContinuityRecord(
        record_id=str(row["record_id"]),
        kind=str(row["record_kind"]),
        scope_key=str(row["scope_key"]),
        project_id=row["project_id"],
        task_id=row["task_id"],
        parent_id=row["parent_id"],
        title=str(row["title"]),
        content=str(row["content"]),
        status=str(row["status"]),
        salience=float(row["salience"]),
        metadata=json.loads(row["metadata_json"] or "{}"),
        source_event_id=str(row["source_event_id"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _search_text(record: ContinuityRecord) -> str:
    parts = [record.title, record.content]
    for key, value in sorted(record.metadata.items()):
        if isinstance(value, (str, int, float)):
            parts.append(f"{key} {value}")
    return "\n".join(part for part in parts if part)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
