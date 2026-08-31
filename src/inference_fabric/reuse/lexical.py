from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_WORD_RE = re.compile(r"[\w']+", re.UNICODE)
_MAX_QUERY_CHARS = 4096
_MAX_WORD_FEATURES = 96
_MAX_CHAR3_FEATURES = 192


@dataclass(frozen=True, slots=True)
class LexicalSignature:
    normalized_hash: str
    features: dict[str, frozenset[str]]


@dataclass(frozen=True, slots=True)
class NearCandidate:
    computation_id: str
    identity_hash: str
    score: float
    created_at: str
    hits: int
    result: dict[str, Any] | None
    metadata: dict[str, Any]


def extract_query_text(canonical_body: bytes) -> str | None:
    """Extract the user-facing query from common local LM request shapes.

    This is intentionally narrow. Unsupported shapes simply receive no lexical
    acceleration rather than being guessed at.
    """
    try:
        payload = json.loads(canonical_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None

    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            text = _content_text(message.get("content"))
            if text:
                return text[:_MAX_QUERY_CHARS]
        return None

    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt[:_MAX_QUERY_CHARS]
    return None


def build_lexical_signature(text: str) -> LexicalSignature | None:
    normalized = normalize_text(text)
    if not normalized:
        return None

    words = _WORD_RE.findall(normalized)
    char_source = normalized.replace(" ", "_")
    char3 = {
        char_source[index : index + 3]
        for index in range(max(0, len(char_source) - 2))
    }

    features = {
        "norm": frozenset({_feature_hash(normalized)}),
        "word": _bounded_hashes(set(words), _MAX_WORD_FEATURES),
        "char3": _bounded_hashes(char3, _MAX_CHAR3_FEATURES),
    }
    return LexicalSignature(
        normalized_hash=_feature_hash(normalized),
        features=features,
    )


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = re.sub(r"[^\w']+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def lexical_similarity(
    query: LexicalSignature,
    candidate_features: dict[str, set[str] | frozenset[str]],
) -> float:
    candidate_norm = candidate_features.get("norm", set())
    if query.normalized_hash in candidate_norm:
        return 1.0

    word_score = _jaccard(query.features.get("word", frozenset()), candidate_features.get("word", set()))
    char_score = _jaccard(query.features.get("char3", frozenset()), candidate_features.get("char3", set()))

    # Character trigrams carry slightly more weight because they remain useful
    # under misspellings. Word overlap prevents short accidental substrings from
    # dominating the result.
    return (0.45 * word_score) + (0.55 * char_score)


def retrieval_features(signature: LexicalSignature) -> dict[str, frozenset[str]]:
    """Features eligible for rarity-ranked candidate retrieval."""
    return dict(signature.features)


def _content_text(content: Any) -> str | None:
    if isinstance(content, str):
        value = content.strip()
        return value or None
    if not isinstance(content, list):
        return None

    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") not in {None, "text", "input_text"}:
            continue
        value = item.get("text")
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "\n".join(parts) if parts else None


def _feature_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


def _bounded_hashes(values: set[str], limit: int) -> frozenset[str]:
    if not values:
        return frozenset()
    hashed = sorted(_feature_hash(value) for value in values)
    return frozenset(hashed[:limit])


def _jaccard(left: set[str] | frozenset[str], right: set[str] | frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)
