from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

KEY_VERSION = "exact-http-v1"
CONTEXT_KEY_VERSION = "request-context-v1"

_GENERATION_FIELDS = {
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "n",
    "stop",
    "presence_penalty",
    "frequency_penalty",
}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def artifact_id_from_bytes(data: bytes) -> str:
    return f"sha256:{sha256_hex(data)}"


def artifact_id_from_file(path: Path, *, chunk_size: int = 1024 * 1024) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}", size


def canonical_json_bytes(body: bytes) -> bytes | None:
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return None


def exact_request_hash(
    *,
    method: str,
    path: str,
    canonical_body: bytes,
    semantic_headers: Mapping[str, str],
) -> str:
    envelope = {
        "version": KEY_VERSION,
        "method": method.upper(),
        "path": path,
        "headers": sorted((key.lower(), value) for key, value in semantic_headers.items()),
        "body_sha256": sha256_hex(canonical_body),
    }
    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_hex(encoded)


def backend_config_hash(*, backend_url: str, model: str | None) -> str:
    encoded = json.dumps(
        {
            "version": KEY_VERSION,
            "backend_url": backend_url,
            "model": model,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_hex(encoded)


def request_context_hash(canonical_body: bytes) -> str | None:
    """Fingerprint the request context without persisting the current query.

    The hash preserves system/history/tool context while removing common
    generation controls and replacing the current user query with a marker.
    It is used only as compatibility evidence for near-request candidates.
    """
    try:
        payload = json.loads(canonical_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None

    context = {key: value for key, value in payload.items() if key not in _GENERATION_FIELDS}
    messages = context.get("messages")
    if isinstance(messages, list):
        copied = [dict(message) if isinstance(message, dict) else message for message in messages]
        for index in range(len(copied) - 1, -1, -1):
            message = copied[index]
            if isinstance(message, dict) and message.get("role") == "user":
                message["content"] = "<current-query>"
                break
        context["messages"] = copied
    elif "prompt" in context:
        context["prompt"] = "<current-query>"

    encoded = json.dumps(
        {"version": CONTEXT_KEY_VERSION, "context": context},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256_hex(encoded)
