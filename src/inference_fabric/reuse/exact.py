from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Mapping

from ..storage import Database
from .lexical import LexicalSignature, NearCandidate, lexical_similarity, retrieval_features

NAMESPACE = "http.response"


@dataclass(frozen=True, slots=True)
class CachedHTTPResponse:
    computation_id: str
    status: int
    reason: str | None
    headers: tuple[tuple[str, str], ...]
    body: bytes
    stream: bool
    created_at: str
    expires_at: str | None


class ResponseReuseStore:
    """Single durable response store with exact and lexical indexes.

    Exact reuse and near-request retrieval are two views over the same stored
    computation. Near matches are candidates only; this class never decides to
    return them directly.
    """

    def __init__(self, database: Database, *, ttl_seconds: int = 3600):
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds cannot be negative")
        self.database = database
        self.ttl_seconds = ttl_seconds

    def lookup(
        self,
        *,
        identity_hash: str,
        scope_key: str,
        config_hash: str,
        now: datetime | None = None,
    ) -> CachedHTTPResponse | None:
        now = now or datetime.now(timezone.utc)
        record = self.database.get_computation(
            namespace=NAMESPACE,
            identity_hash=identity_hash,
            scope_key=scope_key,
            config_hash=config_hash,
            now=now.isoformat(),
        )
        if record is None:
            return None
        return _decode_response(record)

    def store(
        self,
        *,
        computation_id: str,
        identity_hash: str,
        scope_key: str,
        config_hash: str,
        status: int,
        reason: str | None,
        headers: tuple[tuple[str, str], ...],
        body: bytes,
        stream: bool,
        metadata: Mapping[str, object] | None = None,
        lexical_signature: LexicalSignature | None = None,
        now: datetime | None = None,
    ) -> str:
        now = now or datetime.now(timezone.utc)
        expires_at = None
        if self.ttl_seconds > 0:
            expires_at = (now + timedelta(seconds=self.ttl_seconds)).isoformat()
        stored_metadata = dict(metadata or {})
        if lexical_signature is not None:
            stored_metadata["_lexical_features"] = {
                kind: sorted(values)
                for kind, values in lexical_signature.features.items()
                if kind in {"norm", "word", "char3"}
            }
        actual_id = self.database.save_computation(
            computation_id=computation_id,
            namespace=NAMESPACE,
            identity_hash=identity_hash,
            scope_key=scope_key,
            config_hash=config_hash,
            result={
                "status": status,
                "reason": reason,
                "headers": list(headers),
                "body_b64": base64.b64encode(body).decode("ascii"),
                "stream": stream,
            },
            status="ready",
            metadata=stored_metadata,
            expires_at=expires_at,
            observed_at=now.isoformat(),
        )
        if lexical_signature is not None:
            self.database.save_computation_features(
                computation_id=actual_id,
                features=retrieval_features(lexical_signature),
            )
        return actual_id

    def find_near(
        self,
        *,
        signature: LexicalSignature,
        scope_key: str,
        config_hash: str,
        threshold: float = 0.30,
        limit: int = 5,
        scan_limit: int = 16,
        exclude_identity_hash: str | None = None,
        now: datetime | None = None,
    ) -> list[NearCandidate]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be within [0, 1]")
        if limit < 1 or scan_limit < 1:
            raise ValueError("limits must be positive")
        now = now or datetime.now(timezone.utc)
        rows = self.database.find_feature_candidates(
            namespace=NAMESPACE,
            scope_key=scope_key,
            config_hash=config_hash,
            query_features=retrieval_features(signature),
            now=now.isoformat(),
            limit=scan_limit,
        )
        candidates: list[NearCandidate] = []
        for row in rows:
            if exclude_identity_hash and row["identity_hash"] == exclude_identity_hash:
                continue
            raw_features = row["metadata"].get("_lexical_features")
            if not isinstance(raw_features, dict):
                continue
            candidate_features = {
                str(kind): set(values)
                for kind, values in raw_features.items()
                if isinstance(values, list)
            }
            score = lexical_similarity(signature, candidate_features)
            if score < threshold:
                continue
            candidates.append(
                NearCandidate(
                    computation_id=row["computation_id"],
                    identity_hash=row["identity_hash"],
                    score=score,
                    created_at=row["created_at"],
                    hits=row["hits"],
                    result=row["result"],
                    metadata=row["metadata"],
                )
            )
        candidates.sort(key=lambda item: (item.score, item.created_at), reverse=True)
        return candidates[:limit]

    def clear(self, *, scope_key: str | None = None) -> int:
        return self.database.invalidate_computations(namespace=NAMESPACE, scope_key=scope_key)

    def stats(self) -> dict[str, int]:
        return self.database.computation_stats(namespace=NAMESPACE)


# Compatibility name retained for callers from Turn 4. The implementation is
# now the generic response store rather than a second exact-only source of truth.
ExactResponseCache = ResponseReuseStore


def _decode_response(record: dict[str, object]) -> CachedHTTPResponse | None:
    result = record.get("result")
    if not isinstance(result, dict):
        return None
    try:
        headers = tuple((str(k), str(v)) for k, v in result.get("headers", []))
        body = base64.b64decode(result["body_b64"], validate=True)
        return CachedHTTPResponse(
            computation_id=str(record["computation_id"]),
            status=int(result["status"]),
            reason=str(result["reason"]) if result.get("reason") is not None else None,
            headers=headers,
            body=body,
            stream=bool(result.get("stream", False)),
            created_at=str(record["created_at"]),
            expires_at=str(record["expires_at"]) if record.get("expires_at") is not None else None,
        )
    except (KeyError, TypeError, ValueError):
        return None
