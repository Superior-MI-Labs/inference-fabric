from __future__ import annotations

import urllib.error
from dataclasses import dataclass
from typing import Iterable

from .base import BackendAdapter, BackendProbeError, ProbeResult
from .generic_openai import GenericOpenAIProbe
from .http import request
from .llamacpp import LlamaCppProbe, normalize_server_url

DEFAULT_DISCOVERY_URLS = tuple(
    f"http://127.0.0.1:{port}" for port in (8080, 8000, 11434, 1234, 1920, 5000, 5001)
)


@dataclass(frozen=True, slots=True)
class BackendSelection:
    adapter: str
    result: ProbeResult


def adapter_for(
    endpoint: str,
    *,
    model: str | None = None,
    backend_hint: str | None = None,
    timeout: float = 2.0,
) -> BackendAdapter:
    endpoint = normalize_server_url(endpoint)
    hint = (backend_hint or "").strip().lower()
    if hint in {"llama.cpp", "llamacpp", "tq3", "turboquant"}:
        return LlamaCppProbe(endpoint, model=model, backend_hint=backend_hint, timeout=timeout)
    # Rich llama.cpp introspection is a strong fingerprint. Probe it cheaply;
    # if absent, fall back to the generic wire contract rather than guessing.
    try:
        props = request(f"{endpoint}/props", timeout=min(timeout, 0.8))
    except (OSError, urllib.error.URLError, TimeoutError):
        props = None
    if props is not None and props.status == 200:
        return LlamaCppProbe(endpoint, model=model, backend_hint=backend_hint, timeout=timeout)
    return GenericOpenAIProbe(endpoint, model=model, timeout=timeout)


def probe_backend(
    endpoint: str,
    *,
    model: str | None = None,
    backend_hint: str | None = None,
    timeout: float = 2.0,
    qualify: bool = False,
) -> BackendSelection:
    adapter = adapter_for(
        endpoint,
        model=model,
        backend_hint=backend_hint,
        timeout=timeout,
    )
    result = adapter.probe(qualify=qualify)
    return BackendSelection(adapter=adapter.family, result=result)


def discover_backend(
    urls: Iterable[str] = DEFAULT_DISCOVERY_URLS,
    *,
    model: str | None = None,
    backend_hint: str | None = None,
    timeout: float = 0.6,
    qualify: bool = False,
) -> tuple[str, BackendSelection] | None:
    seen: set[str] = set()
    for raw in urls:
        try:
            endpoint = normalize_server_url(raw)
        except ValueError:
            continue
        if endpoint in seen:
            continue
        seen.add(endpoint)
        try:
            selection = probe_backend(
                endpoint,
                model=model,
                backend_hint=backend_hint,
                timeout=timeout,
                qualify=qualify,
            )
        except (BackendProbeError, OSError, ValueError):
            continue
        return endpoint, selection
    return None
