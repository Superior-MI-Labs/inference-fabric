from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping

CACHEABLE_PATHS = frozenset({"/v1/chat/completions", "/v1/completions"})
VALID_SCOPES = frozenset({"local", "tenant", "user", "conversation", "ephemeral"})


@dataclass(frozen=True, slots=True)
class ReuseContext:
    scope_key: str
    scope_kind: str
    mode: str

    @property
    def lookup_enabled(self) -> bool:
        return self.mode in {"normal", "force"}

    @property
    def store_enabled(self) -> bool:
        return self.mode in {"normal", "refresh", "force"}


def resolve_reuse_context(headers: Mapping[str, str], *, request_id: str) -> ReuseContext:
    lowered = {key.lower(): value for key, value in headers.items()}
    tenant = _clean(lowered.get("x-inference-fabric-tenant")) or "local"
    user = _clean(lowered.get("x-inference-fabric-user")) or "default"
    conversation = _clean(lowered.get("x-inference-fabric-conversation"))
    reuse_scope = (_clean(lowered.get("x-inference-fabric-reuse-scope")) or "user").lower()
    if reuse_scope not in VALID_SCOPES:
        reuse_scope = "user"

    if reuse_scope == "local":
        scope_key = "local"
    elif reuse_scope == "tenant":
        scope_key = f"tenant:{tenant}"
    elif reuse_scope == "user":
        scope_key = f"user:{tenant}:{user}"
    elif reuse_scope == "conversation":
        scope_key = f"conversation:{tenant}:{user}:{conversation or 'default'}"
    else:
        scope_key = f"ephemeral:{request_id}"

    fabric_control = (_clean(lowered.get("x-inference-fabric-cache")) or "").lower()
    cache_control = (lowered.get("cache-control") or "").lower()
    if fabric_control in {"off", "bypass"} or "no-store" in cache_control:
        mode = "off"
    elif fabric_control == "force":
        mode = "force"
    elif fabric_control == "refresh" or "no-cache" in cache_control:
        mode = "refresh"
    else:
        mode = "normal"
    return ReuseContext(scope_key=scope_key, scope_kind=reuse_scope, mode=mode)


def direct_reuse_allowed(canonical_body: bytes, *, policy: str, force: bool = False) -> bool:
    if force or policy == "aggressive":
        return True
    if policy != "safe":
        raise ValueError(f"unknown exact cache policy: {policy}")
    try:
        payload = json.loads(canonical_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    seed = payload.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        return True
    temperature = payload.get("temperature")
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and float(temperature) == 0.0:
        return True
    top_k = payload.get("top_k")
    if isinstance(top_k, int) and not isinstance(top_k, bool) and top_k == 1:
        return True
    return False


def request_cacheable(*, method: str, path: str, content_type: str | None, canonical_body: bytes | None) -> bool:
    return (
        method.upper() == "POST"
        and path in CACHEABLE_PATHS
        and content_type is not None
        and "application/json" in content_type.lower()
        and canonical_body is not None
    )


def response_cacheable(*, status: int, response_bytes: int, max_response_bytes: int, error: str | None) -> bool:
    return error is None and 200 <= status < 300 and response_bytes <= max_response_bytes


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None
