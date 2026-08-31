from __future__ import annotations

import json
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..backends import LlamaCppProbe, normalize_server_url


@dataclass(frozen=True, slots=True)
class GenerationSample:
    label: str
    status: int | None
    passed: bool
    ttft_ms: float | None
    total_ms: float
    prompt_ms: float | None
    prompt_tokens: int | None
    cache_tokens: int | None
    decode_ms: float | None
    decode_tokens: int | None
    content: str
    error: str | None = None

    @property
    def prompt_tokens_per_second(self) -> float | None:
        if not self.prompt_ms or not self.prompt_tokens:
            return None
        return self.prompt_tokens / (self.prompt_ms / 1000.0)

    @property
    def decode_tokens_per_second(self) -> float | None:
        if not self.decode_ms or not self.decode_tokens:
            return None
        return self.decode_tokens / (self.decode_ms / 1000.0)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["prompt_tokens_per_second"] = self.prompt_tokens_per_second
        payload["decode_tokens_per_second"] = self.decode_tokens_per_second
        return payload


@dataclass(frozen=True, slots=True)
class BackendQualificationReport:
    endpoint: str
    model_id: str | None
    backend_family: str
    backend_variant: str | None
    observed_at: str
    profile: dict[str, Any]
    warmup: GenerationSample
    prefix_first: GenerationSample
    prefix_second: GenerationSample
    baseline: tuple[GenerationSample, ...]
    native_prefix_reuse_observed: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "model_id": self.model_id,
            "backend_family": self.backend_family,
            "backend_variant": self.backend_variant,
            "observed_at": self.observed_at,
            "profile": self.profile,
            "warmup": self.warmup.to_dict(),
            "prefix_first": self.prefix_first.to_dict(),
            "prefix_second": self.prefix_second.to_dict(),
            "baseline": [item.to_dict() for item in self.baseline],
            "native_prefix_reuse_observed": self.native_prefix_reuse_observed,
            "summary": summarize_qualification(self),
        }


DEFAULT_BASELINE_PROMPTS = (
    "In one sentence, define mitosis.",
    "In one sentence, explain why the sky appears blue.",
    "Return only the number: 17 * 19.",
    "In one sentence, state the purpose of a computer cache.",
)


def qualify_backend(
    endpoint: str,
    *,
    model: str | None = None,
    backend_hint: str | None = None,
    timeout: float = 120.0,
    baseline_prompts: Iterable[str] = DEFAULT_BASELINE_PROMPTS,
) -> BackendQualificationReport:
    endpoint = normalize_server_url(endpoint)
    probe = LlamaCppProbe(
        endpoint,
        model=model,
        backend_hint=backend_hint,
        timeout=min(timeout, 5.0),
    ).probe(qualify=False)
    model_id = probe.profile.model_id or model

    warmup = run_generation(
        endpoint,
        model=model_id,
        label="warmup",
        prompt="Reply with exactly WARM_OK",
        max_tokens=12,
        timeout=timeout,
        cache_prompt=True,
    )

    # Long enough to make a reused prefix visible in llama.cpp timing counters,
    # while still being cheap on the user's primary 30B model.
    prefix_prompt = (
        "You are measuring deterministic prompt-prefix reuse. "
        "The following stable reference is intentionally repeated verbatim: "
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. "
        "Reply with exactly PREFIX_OK."
    )
    prefix_first = run_generation(
        endpoint,
        model=model_id,
        label="prefix-first",
        prompt=prefix_prompt,
        max_tokens=12,
        timeout=timeout,
        cache_prompt=True,
    )
    prefix_second = run_generation(
        endpoint,
        model=model_id,
        label="prefix-second",
        prompt=prefix_prompt,
        max_tokens=12,
        timeout=timeout,
        cache_prompt=True,
    )

    baseline: list[GenerationSample] = []
    for index, prompt in enumerate(baseline_prompts, 1):
        baseline.append(
            run_generation(
                endpoint,
                model=model_id,
                label=f"baseline-{index}",
                prompt=prompt,
                max_tokens=64,
                timeout=timeout,
                cache_prompt=True,
            )
        )

    native_prefix = _observed_prefix_reuse(prefix_first, prefix_second)
    variant = probe.profile.metadata.get("backend_variant")
    return BackendQualificationReport(
        endpoint=endpoint,
        model_id=model_id,
        backend_family=probe.profile.backend_family,
        backend_variant=variant if isinstance(variant, str) else None,
        observed_at=datetime.now(timezone.utc).isoformat(),
        profile=probe.to_dict(),
        warmup=warmup,
        prefix_first=prefix_first,
        prefix_second=prefix_second,
        baseline=tuple(baseline),
        native_prefix_reuse_observed=native_prefix,
    )


def run_generation(
    endpoint: str,
    *,
    model: str | None,
    label: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    cache_prompt: bool | None = None,
) -> GenerationSample:
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if model:
        payload["model"] = model
    if cache_prompt is not None:
        payload["cache_prompt"] = cache_prompt

    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        f"{normalize_server_url(endpoint)}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    start = time.perf_counter()
    first_data: float | None = None
    status: int | None = None
    content: list[str] = []
    timings: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                if first_data is None:
                    first_data = time.perf_counter()
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                part = _stream_content(event)
                if part:
                    content.append(part)
                candidate = event.get("timings") if isinstance(event, dict) else None
                if isinstance(candidate, dict):
                    timings = candidate
    except urllib.error.HTTPError as exc:
        error = exc.read().decode("utf-8", errors="replace")
        return GenerationSample(
            label=label,
            status=exc.code,
            passed=False,
            ttft_ms=None,
            total_ms=(time.perf_counter() - start) * 1000.0,
            prompt_ms=None,
            prompt_tokens=None,
            cache_tokens=None,
            decode_ms=None,
            decode_tokens=None,
            content="",
            error=error[:500],
        )
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        return GenerationSample(
            label=label,
            status=status,
            passed=False,
            ttft_ms=None,
            total_ms=(time.perf_counter() - start) * 1000.0,
            prompt_ms=None,
            prompt_tokens=None,
            cache_tokens=None,
            decode_ms=None,
            decode_tokens=None,
            content="",
            error=str(exc)[:500],
        )

    end = time.perf_counter()
    joined = "".join(content).strip()
    return GenerationSample(
        label=label,
        status=status,
        passed=status == 200,
        ttft_ms=((first_data - start) * 1000.0) if first_data else None,
        total_ms=(end - start) * 1000.0,
        prompt_ms=_number(timings.get("prompt_ms")),
        prompt_tokens=_integer(timings.get("prompt_n")),
        cache_tokens=_integer(timings.get("cache_n")),
        decode_ms=_number(timings.get("predicted_ms")),
        decode_tokens=_integer(timings.get("predicted_n")),
        content=joined,
        error=None,
    )


def summarize_qualification(report: BackendQualificationReport) -> dict[str, Any]:
    baseline = [sample for sample in report.baseline if sample.passed]
    ttfts = [sample.ttft_ms for sample in baseline if sample.ttft_ms is not None]
    totals = [sample.total_ms for sample in baseline]
    prompt_rates = [
        sample.prompt_tokens_per_second
        for sample in baseline
        if sample.prompt_tokens_per_second is not None
    ]
    decode_rates = [
        sample.decode_tokens_per_second
        for sample in baseline
        if sample.decode_tokens_per_second is not None
    ]
    return {
        "baseline_samples": len(report.baseline),
        "baseline_passed": len(baseline),
        "median_ttft_ms": statistics.median(ttfts) if ttfts else None,
        "median_total_ms": statistics.median(totals) if totals else None,
        "median_prompt_tokens_per_second": statistics.median(prompt_rates) if prompt_rates else None,
        "median_decode_tokens_per_second": statistics.median(decode_rates) if decode_rates else None,
        "native_prefix_reuse_observed": report.native_prefix_reuse_observed,
        "prefix_first_cache_tokens": report.prefix_first.cache_tokens,
        "prefix_second_cache_tokens": report.prefix_second.cache_tokens,
        "prefix_first_prompt_tokens": report.prefix_first.prompt_tokens,
        "prefix_second_prompt_tokens": report.prefix_second.prompt_tokens,
    }


def write_qualification(path: Path, report: BackendQualificationReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _observed_prefix_reuse(first: GenerationSample, second: GenerationSample) -> bool | None:
    if not first.passed or not second.passed:
        return None
    if first.cache_tokens is None or second.cache_tokens is None:
        return None
    if second.cache_tokens > first.cache_tokens:
        return True
    # Some llama.cpp builds report cached tokens by reducing prompt_n without
    # increasing cache_n. Only call it observed when there is a clear reduction.
    if (
        first.prompt_tokens is not None
        and second.prompt_tokens is not None
        and second.prompt_tokens + 4 < first.prompt_tokens
    ):
        return True
    return False


def _stream_content(event: Any) -> str:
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
    return value if isinstance(value, int) else None
