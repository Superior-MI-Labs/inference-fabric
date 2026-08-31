from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterable

from ..contracts import CapabilityEvidence, CapabilityProfile
from .base import BackendProbeError, EndpointObservation, ProbeResult, QualificationResult
from .http import HttpResult, request

DEFAULT_DISCOVERY_URLS = (
    "http://127.0.0.1:8080",
    "http://localhost:8080",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
)


def normalize_server_url(url: str) -> str:
    value = url.strip().rstrip("/")
    if not value:
        raise ValueError("backend URL is empty")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("backend URL must be an http(s) URL")
    path = parsed.path.rstrip("/")
    if path == "/v1":
        path = ""
    elif path:
        raise ValueError("backend URL must point to the server root or /v1")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def discover_llamacpp(
    urls: Iterable[str] = DEFAULT_DISCOVERY_URLS,
    *,
    timeout: float = 0.45,
) -> str | None:
    seen: set[str] = set()
    for raw_url in urls:
        try:
            url = normalize_server_url(raw_url)
        except ValueError:
            continue
        if url in seen:
            continue
        seen.add(url)
        try:
            health = request(f"{url}/health", timeout=timeout)
        except (OSError, urllib.error.URLError, TimeoutError):
            continue
        if health.status == 200:
            return url
    return None


class LlamaCppProbe:
    family = "llama.cpp"

    def __init__(
        self,
        endpoint: str,
        *,
        model: str | None = None,
        backend_hint: str | None = None,
        timeout: float = 2.0,
    ):
        self.endpoint = normalize_server_url(endpoint)
        self.model = model
        self.backend_hint = backend_hint.strip().lower() if backend_hint else None
        self.timeout = timeout

    def probe(self, *, qualify: bool = False) -> ProbeResult:
        observations: list[EndpointObservation] = []

        health = self._observe_json("/health", observations)
        if health is None or health.status != 200:
            status = None if health is None else health.status
            raise BackendProbeError(f"backend health check failed ({status}) at {self.endpoint}")

        models_result = self._observe_json("/v1/models", observations)
        if models_result is None or models_result.status != 200:
            models_result = self._observe_json("/models", observations)

        models_payload = _safe_json(models_result) if models_result else None
        model_id = self.model or _select_model_id(models_payload)

        query = ""
        if model_id:
            query = "?" + urllib.parse.urlencode({"model": model_id, "autoload": "false"})

        props_result = self._observe_json(f"/props{query}", observations)
        props = _safe_json(props_result) if props_result and props_result.status == 200 else {}
        if not isinstance(props, dict):
            props = {}

        slots_result = self._observe_json(f"/slots{query}", observations)
        slots = _safe_json(slots_result) if slots_result and slots_result.status == 200 else None

        metrics_result = self._observe_raw(f"/metrics{query}", observations)

        backend_family = "llama.cpp-compatible"
        fingerprint_strength = 0.70
        if props_result and props_result.status == 200 and (
            "default_generation_settings" in props or "build_info" in props
        ):
            backend_family = "llama.cpp"
            fingerprint_strength = 0.98

        variant = self.backend_hint
        if variant is None:
            fingerprint_text = json.dumps(
                {
                    "build_info": props.get("build_info"),
                    "model_path": props.get("model_path"),
                    "models": models_payload,
                },
                sort_keys=True,
                default=str,
            ).lower()
            if "tq3" in fingerprint_text or "turboquant" in fingerprint_text:
                variant = "tq3"

        capabilities: dict[str, bool | int | float | str | None] = {
            "health": True,
            "chat_completions": None,
            "props": props_result is not None and props_result.status == 200,
            "slots": slots_result is not None and slots_result.status == 200,
            "metrics": metrics_result is not None and metrics_result.status == 200,
            "streaming": None,
            "vision": _extract_vision(props),
            "context_length": _extract_context_length(props, slots),
            "speculative": _extract_speculative(props, slots),
            # Prompt caching is a known llama.cpp feature, but whether this running
            # process has it enabled is intentionally left unknown until a later
            # cache qualification phase can observe it rather than guess.
            "native_prompt_cache": None,
        }

        evidence: dict[str, CapabilityEvidence] = {
            "backend_family": CapabilityEvidence(
                kind="backend_introspection",
                source="/props",
                confidence=fingerprint_strength,
                detail=backend_family,
            ),
            "health": CapabilityEvidence(
                kind="live_probe", source="/health", confidence=1.0, detail="HTTP 200"
            ),
        }
        if variant:
            evidence["backend_variant"] = CapabilityEvidence(
                kind="explicit" if self.backend_hint else "backend_introspection",
                source="--backend-hint" if self.backend_hint else "/props+/models",
                confidence=1.0 if self.backend_hint else 0.90,
                detail=variant,
            )
        if props_result and props_result.status == 200:
            evidence["context_length"] = CapabilityEvidence(
                kind="backend_introspection",
                source="/props",
                confidence=1.0,
                detail=str(capabilities["context_length"]),
            )

        qualification = self._qualify_chat(model_id) if qualify else QualificationResult(
            attempted=False, passed=None
        )
        if qualification.attempted:
            capabilities["chat_completions"] = qualification.passed
            capabilities["streaming"] = qualification.passed
            evidence["streaming"] = CapabilityEvidence(
                kind="qualification_test",
                source="/v1/chat/completions",
                confidence=1.0,
                detail="pass" if qualification.passed else "fail",
            )

        metadata: dict[str, Any] = {
            "backend_variant": variant,
            "model_path": props.get("model_path"),
            "build_info": props.get("build_info"),
            "total_slots": props.get("total_slots"),
            "chat_template_caps": props.get("chat_template_caps"),
            "modalities": props.get("modalities"),
            "models": models_payload,
        }

        profile = CapabilityProfile(
            backend_family=backend_family,
            endpoint=self.endpoint,
            model_id=model_id,
            capabilities=capabilities,
            evidence=evidence,
            metadata=metadata,
        )
        return ProbeResult(
            profile=profile,
            observations=tuple(observations),
            qualification=qualification,
        )

    def _observe_json(
        self, path: str, observations: list[EndpointObservation]
    ) -> HttpResult | None:
        try:
            result = request(f"{self.endpoint}{path}", timeout=self.timeout)
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            observations.append(
                EndpointObservation(path=path, status=None, elapsed_ms=None, supported=None, error=str(exc))
            )
            return None
        observations.append(
            EndpointObservation(
                path=path,
                status=result.status,
                elapsed_ms=result.elapsed_ms,
                supported=True if result.status == 200 else False if result.status in {404, 405, 501} else None,
            )
        )
        return result

    def _observe_raw(
        self, path: str, observations: list[EndpointObservation]
    ) -> HttpResult | None:
        return self._observe_json(path, observations)

    def _qualify_chat(self, model_id: str | None) -> QualificationResult:
        payload: dict[str, Any] = {
            "messages": [
                {"role": "user", "content": "Reply with exactly FABRIC_OK"}
            ],
            "temperature": 0,
            "max_tokens": 16,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if model_id:
            payload["model"] = model_id

        url = f"{self.endpoint}/v1/chat/completions"
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        started = time.perf_counter()
        first_data_at: float | None = None
        chunks: list[str] = []
        timings: dict[str, Any] = {}
        status: int | None = None
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout, 30.0)) as response:
                status = response.status
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    if first_data_at is None:
                        first_data_at = time.perf_counter()
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    content = _extract_stream_content(event)
                    if content:
                        chunks.append(content)
                    event_timings = event.get("timings") if isinstance(event, dict) else None
                    if isinstance(event_timings, dict):
                        timings = event_timings
        except urllib.error.HTTPError as exc:
            error = exc.read().decode("utf-8", errors="replace")
            return QualificationResult(
                attempted=True,
                passed=False,
                status=exc.code,
                total_ms=(time.perf_counter() - started) * 1000.0,
                error=error[:500],
            )
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            return QualificationResult(
                attempted=True,
                passed=False,
                status=status,
                total_ms=(time.perf_counter() - started) * 1000.0,
                error=str(exc),
            )

        finished = time.perf_counter()
        content = "".join(chunks).strip()
        passed = status == 200 and "FABRIC_OK" in content.upper()
        return QualificationResult(
            attempted=True,
            passed=passed,
            status=status,
            ttft_ms=((first_data_at - started) * 1000.0) if first_data_at else None,
            total_ms=(finished - started) * 1000.0,
            prompt_ms=_number(timings.get("prompt_ms")),
            prompt_tokens=_integer(timings.get("prompt_n")),
            cache_tokens=_integer(timings.get("cache_n")),
            predicted_ms=_number(timings.get("predicted_ms")),
            predicted_tokens=_integer(timings.get("predicted_n")),
            content=content,
            error=None if passed else "qualification response did not contain FABRIC_OK",
        )


def _safe_json(result: HttpResult | None) -> Any:
    if result is None:
        return None
    try:
        return result.json()
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _select_model_id(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return None
    loaded: list[str] = []
    any_ids: list[str] = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        model_id = item["id"]
        any_ids.append(model_id)
        status = item.get("status")
        if isinstance(status, dict) and status.get("value") in {"loaded", "sleeping"}:
            loaded.append(model_id)
    if len(loaded) == 1:
        return loaded[0]
    if len(any_ids) == 1:
        return any_ids[0]
    return None


def _extract_context_length(props: dict[str, Any], slots: Any) -> int | None:
    settings = props.get("default_generation_settings")
    if isinstance(settings, dict) and isinstance(settings.get("n_ctx"), int):
        return settings["n_ctx"]
    if isinstance(slots, list) and slots:
        values = [item.get("n_ctx") for item in slots if isinstance(item, dict)]
        values = [value for value in values if isinstance(value, int)]
        if values:
            return min(values)
    return None


def _extract_vision(props: dict[str, Any]) -> bool | None:
    modalities = props.get("modalities")
    if isinstance(modalities, dict) and isinstance(modalities.get("vision"), bool):
        return modalities["vision"]
    return None


def _extract_speculative(props: dict[str, Any], slots: Any) -> bool | None:
    settings = props.get("default_generation_settings")
    if isinstance(settings, dict) and isinstance(settings.get("speculative"), bool):
        return settings["speculative"]
    if isinstance(slots, list) and slots:
        value = slots[0].get("speculative") if isinstance(slots[0], dict) else None
        if isinstance(value, bool):
            return value
    return None


def _extract_stream_content(event: Any) -> str:
    if not isinstance(event, dict):
        return ""
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    delta = choice.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return delta["content"]
    if isinstance(choice.get("text"), str):
        return choice["text"]
    return ""


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None
