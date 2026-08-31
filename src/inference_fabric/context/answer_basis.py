from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

from ..reuse import NearCandidate

_MAX_STREAM_EVENTS = 4096


@dataclass(frozen=True, slots=True)
class AnswerBasis:
    source_computation_id: str
    score: float
    text: str
    context_hash: str
    created_at: str


def answer_basis_from_candidate(
    candidate: NearCandidate,
    *,
    required_context_hash: str | None,
    minimum_score: float,
    max_chars: int,
) -> AnswerBasis | None:
    """Derive a reusable answer basis from one stored response computation.

    A basis is a read-only view over the response store. It is not persisted as
    a second source of truth. Context compatibility is mandatory: a near match
    from a different conversation/system/tool context is retrieval evidence, but
    not safe enough to inject into another model request.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if candidate.score < minimum_score:
        return None

    candidate_context = candidate.metadata.get("context_hash")
    if not required_context_hash or not isinstance(candidate_context, str):
        return None
    if not candidate_context or candidate_context != required_context_hash:
        return None

    text = _extract_response_text(candidate.result)
    if not text:
        return None
    text = text.strip()
    if not text:
        return None
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"

    return AnswerBasis(
        source_computation_id=candidate.computation_id,
        score=candidate.score,
        text=text,
        context_hash=candidate_context,
        created_at=candidate.created_at,
    )


def _extract_response_text(result: dict[str, Any] | None) -> str | None:
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    if not isinstance(status, int) or not (200 <= status < 300):
        return None
    encoded = result.get("body_b64")
    if not isinstance(encoded, str):
        return None
    try:
        body = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError):
        return None
    if not body:
        return None
    if bool(result.get("stream", False)):
        return _extract_stream_text(body)
    return _extract_json_text(body)


def _extract_json_text(body: bytes) -> str | None:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return None
    parts: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict):
            value = _message_content_text(message.get("content"))
            if value:
                parts.append(value)
                continue
        text = choice.get("text")
        if isinstance(text, str) and text:
            parts.append(text)
    return "\n".join(parts) if parts else None


def _extract_stream_text(body: bytes) -> str | None:
    parts: list[str] = []
    events = 0
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            continue
        events += 1
        if events > _MAX_STREAM_EVENTS:
            break
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        choices = payload.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                value = _message_content_text(delta.get("content"))
                if value:
                    parts.append(value)
                    continue
            text = choice.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    return "".join(parts) if parts else None


def _message_content_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") not in {None, "text", "output_text"}:
            continue
        text = item.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts) if parts else None
