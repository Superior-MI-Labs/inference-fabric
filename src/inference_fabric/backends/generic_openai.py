from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from ..contracts import CapabilityEvidence, CapabilityProfile
from .base import BackendProbeError, EndpointObservation, ProbeResult, QualificationResult
from .http import HttpResult, request
from .llamacpp import normalize_server_url


class GenericOpenAIProbe:
    """Conservative fallback for OpenAI-shaped inference servers.

    The adapter assumes only model discovery and chat-completions when live
    evidence supports them. Unknown capabilities remain unknown.
    """

    family = "openai-compatible"

    def __init__(self, endpoint: str, *, model: str | None = None, timeout: float = 2.0):
        self.endpoint = normalize_server_url(endpoint)
        self.model = model
        self.timeout = timeout

    def probe(self, *, qualify: bool = False) -> ProbeResult:
        observations: list[EndpointObservation] = []
        models_result = self._observe("/v1/models", observations)
        if models_result is None or models_result.status != 200:
            models_result = self._observe("/models", observations)
        if models_result is None or models_result.status != 200:
            status = None if models_result is None else models_result.status
            raise BackendProbeError(
                f"no compatible model-list endpoint found ({status}) at {self.endpoint}"
            )
        payload = _safe_json(models_result)
        model_id = self.model or _select_model_id(payload)
        capabilities: dict[str, bool | int | float | str | None] = {
            "health": None,
            "chat_completions": None,
            "streaming": None,
            "vision": None,
            "context_length": None,
            "native_prompt_cache": None,
            "slots": None,
            "metrics": None,
            "speculative": None,
        }
        evidence = {
            "backend_family": CapabilityEvidence(
                kind="live_probe",
                source="/v1/models",
                confidence=0.80,
                detail=self.family,
            )
        }
        qualification = QualificationResult(attempted=False, passed=None)
        if qualify:
            qualification = self._qualify_chat(model_id)
            capabilities["chat_completions"] = bool(qualification.passed)
            capabilities["streaming"] = None
            evidence["chat_completions"] = CapabilityEvidence(
                kind="qualification_test",
                source="/v1/chat/completions",
                confidence=1.0,
                detail="pass" if qualification.passed else "fail",
            )
        profile = CapabilityProfile(
            backend_family=self.family,
            endpoint=self.endpoint,
            model_id=model_id,
            capabilities=capabilities,
            evidence=evidence,
            metadata={"models": payload},
        )
        return ProbeResult(
            profile=profile,
            observations=tuple(observations),
            qualification=qualification,
        )

    def _observe(self, path: str, observations: list[EndpointObservation]) -> HttpResult | None:
        try:
            result = request(f"{self.endpoint}{path}", timeout=self.timeout)
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            observations.append(EndpointObservation(path, None, None, None, str(exc)))
            return None
        observations.append(
            EndpointObservation(path, result.status, result.elapsed_ms, result.status == 200)
        )
        return result

    def _qualify_chat(self, model_id: str | None) -> QualificationResult:
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": "Reply with exactly FABRIC_OK"}],
            "temperature": 0,
            "max_tokens": 8,
            "stream": False,
        }
        if model_id:
            payload["model"] = model_id
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        status: int | None = None
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout, 5.0)) as response:
                status = response.status
                raw = response.read()
                first_data = time.perf_counter()
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            return QualificationResult(
                attempted=True,
                passed=False,
                status=status,
                total_ms=(time.perf_counter() - started) * 1000.0,
                error=str(exc),
            )
        finished = time.perf_counter()
        content = ""
        try:
            response_payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            response_payload = None
        if isinstance(response_payload, dict):
            choices = response_payload.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    message = choice.get("message")
                    if isinstance(message, dict) and isinstance(message.get("content"), str):
                        content += message["content"]
                    elif isinstance(choice.get("text"), str):
                        content += choice["text"]
        content = content.strip()
        return QualificationResult(
            attempted=True,
            passed=status == 200 and content == "FABRIC_OK",
            status=status,
            ttft_ms=(first_data - started) * 1000.0,
            total_ms=(finished - started) * 1000.0,
            content=content,
        )


def _safe_json(result: HttpResult) -> Any:
    try:
        return result.json()
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _select_model_id(payload: Any) -> str | None:
    if isinstance(payload, dict):
        values = payload.get("data") or payload.get("models")
        if isinstance(values, list):
            for item in values:
                if not isinstance(item, dict):
                    continue
                value = item.get("id") or item.get("model") or item.get("name")
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return None


def _extract_stream_content(event: Any) -> str:
    if not isinstance(event, dict):
        return ""
    choices = event.get("choices")
    if not isinstance(choices, list):
        return ""
    parts: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            parts.append(delta["content"])
        elif isinstance(choice.get("text"), str):
            parts.append(choice["text"])
    return "".join(parts)
