from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from ..continuity import ContinuityStore
from ..contracts import ContinuityRecord


@dataclass(frozen=True, slots=True)
class ContinuityContext:
    scope_key: str
    project: ContinuityRecord | None = None
    task: ContinuityRecord | None = None
    checkpoint: ContinuityRecord | None = None
    records: tuple[ContinuityRecord, ...] = ()
    reason: str = "none"

    @property
    def source_ids(self) -> tuple[str, ...]:
        values: list[str] = []
        for record in (self.project, self.task, self.checkpoint, *self.records):
            if record is not None and record.record_id not in values:
                values.append(record.record_id)
        return tuple(values)


class ContinuityContextProvider:
    """Resolve bounded user/project continuity without mutating continuity state."""

    def __init__(
        self,
        store: ContinuityStore,
        *,
        limit: int = 6,
        project_threshold: float = 0.22,
        project_switch_threshold: float = 0.34,
        project_margin: float = 0.08,
    ):
        if limit < 0:
            raise ValueError("limit cannot be negative")
        if not 0.0 <= project_threshold <= 1.0:
            raise ValueError("project_threshold must be within [0, 1]")
        if not 0.0 <= project_switch_threshold <= 1.0:
            raise ValueError("project_switch_threshold must be within [0, 1]")
        if not 0.0 <= project_margin <= 1.0:
            raise ValueError("project_margin must be within [0, 1]")
        self.store = store
        self.limit = limit
        self.project_threshold = project_threshold
        self.project_switch_threshold = project_switch_threshold
        self.project_margin = project_margin

    def retrieve(
        self,
        query: str | None,
        *,
        scope_key: str,
        project_id: str | None = None,
        task_id: str | None = None,
    ) -> ContinuityContext:
        project = self._resolve_project(query, scope_key=scope_key, explicit_id=project_id)
        task = self._resolve_task(scope_key=scope_key, project=project, explicit_id=task_id)
        checkpoint = None
        if project is not None:
            checkpoint = self.store.checkpoint_for_project(project.record_id, scope_key=scope_key)

        records: list[ContinuityRecord] = []
        if query and self.limit:
            matches = self.store.search(
                query,
                scope_key=scope_key,
                kinds=("memory", "episode"),
                project_id=project.record_id if project else None,
                threshold=0.08,
                limit=self.limit,
            )
            seen = {r.record_id for r in (project, task, checkpoint) if r is not None}
            records = [match.record for match in matches if match.record.record_id not in seen]

        reason = "explicit" if project_id or task_id else "active"
        if project is None and task is None and checkpoint is None and not records:
            reason = "none"
        elif project is not None and project_id is None:
            active = self.store.active_project(scope_key=scope_key)
            if active is None or active.record_id != project.record_id:
                reason = "resolved"
        return ContinuityContext(
            scope_key=scope_key,
            project=project,
            task=task,
            checkpoint=checkpoint,
            records=tuple(records),
            reason=reason,
        )

    def _resolve_project(self, query: str | None, *, scope_key: str, explicit_id: str | None) -> ContinuityRecord | None:
        if explicit_id:
            record = self.store.get(explicit_id)
            if record is None or record.kind != "project" or record.scope_key != scope_key:
                return None
            return record

        active = self.store.active_project(scope_key=scope_key)
        if not query:
            return active

        matches = self.store.search(
            query,
            scope_key=scope_key,
            kinds=("project",),
            threshold=self.project_threshold,
            limit=3,
        )
        if not matches:
            return active

        best = matches[0]
        runner_up = matches[1] if len(matches) > 1 else None
        unambiguous = runner_up is None or best.score - runner_up.score >= self.project_margin

        if active is None:
            return best.record if unambiguous else None
        if best.record.record_id == active.record_id:
            return active

        # An active project is a useful default, not a prison. A strongly named
        # different project may supply context for this request without mutating
        # the durable active head. Vague requests still remain on the active work.
        if best.score >= self.project_switch_threshold and unambiguous:
            return best.record
        return active

    def _resolve_task(
        self,
        *,
        scope_key: str,
        project: ContinuityRecord | None,
        explicit_id: str | None,
    ) -> ContinuityRecord | None:
        if explicit_id:
            record = self.store.get(explicit_id)
            if record is None or record.kind != "task" or record.scope_key != scope_key:
                return None
            if project is not None and record.project_id != project.record_id:
                return None
            return record
        active = self.store.active_task(scope_key=scope_key)
        if active is None:
            return None
        if project is not None and active.project_id != project.record_id:
            return None
        return active


def continuity_scope_key(headers: Mapping[str, str]) -> str:
    lowered = {str(key).lower(): str(value) for key, value in headers.items()}
    tenant = lowered.get("x-inference-fabric-tenant", "local").strip() or "local"
    user = lowered.get("x-inference-fabric-user", "default").strip() or "default"
    return f"user:{tenant}:{user}"


def continuity_selector(headers: Mapping[str, str], name: str) -> str | None:
    value = headers.get(name) or headers.get(name.lower())
    if value is None:
        for key, candidate in headers.items():
            if str(key).lower() == name.lower():
                value = candidate
                break
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def continuity_fingerprint(context: ContinuityContext | None) -> str:
    import hashlib
    import json

    if context is None or not context.source_ids:
        return "none"
    records = []
    for record in (context.project, context.task, context.checkpoint, *context.records):
        if record is None:
            continue
        records.append({
            "id": record.record_id,
            "updated_at": record.updated_at,
            "source_event_id": record.source_event_id,
        })
    payload = json.dumps(
        {"scope": context.scope_key, "records": records},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def continuity_revision_fingerprint(scope_key: str, revision: int) -> str:
    """Cheap conservative continuity identity for request-cache lookup.

    Revision zero means the scope has no known continuity state and deliberately
    collapses to ``none`` across users. Any mutation in a populated scope bumps
    the revision, invalidating exact responses without retrieving full memory.
    """
    if revision <= 0:
        return "none"
    import hashlib
    import json

    payload = json.dumps(
        {"scope": scope_key, "revision": int(revision)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
