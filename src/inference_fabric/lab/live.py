from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..backends import normalize_server_url
from ..paths import FabricPaths
from .ab import ABBenchmarkReport, run_ab_benchmark
from .qualification import DEFAULT_BASELINE_PROMPTS, qualify_backend, summarize_qualification


@dataclass(frozen=True, slots=True)
class LiveBenchmarkReport:
    run_id: str
    backend_url: str
    model: str | None
    mode: str
    backend_cache_mode: str
    qualification: dict[str, Any] | None
    profiles: dict[str, dict[str, Any]]
    totals: dict[str, Any]
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "backend_url": self.backend_url,
            "model": self.model,
            "mode": self.mode,
            "backend_cache_mode": self.backend_cache_mode,
            "qualification": self.qualification,
            "profiles": self.profiles,
            "totals": self.totals,
            "run_dir": self.run_dir,
        }


def run_live_benchmark(
    *,
    backend_url: str,
    paths: FabricPaths,
    model: str | None,
    mode: str = "quick",
    backend_cache_mode: str = "isolated",
    timeout: float = 600.0,
    qualify: bool = True,
    backend_hint: str | None = "tq3",
) -> LiveBenchmarkReport:
    """Run a compact live matrix against one real inference backend.

    isolated: sends cache_prompt=false so direct-vs-Fabric measurements isolate
              Fabric from backend-native cross-arm prompt-cache warming.
    native:   sends cache_prompt=true so both arms may use the backend's native
              prompt cache, measuring the combined production stack.
    """
    if mode not in {"quick", "full"}:
        raise ValueError("mode must be quick or full")
    if backend_cache_mode not in {"isolated", "native"}:
        raise ValueError("backend_cache_mode must be isolated or native")
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    endpoint = normalize_server_url(backend_url)
    paths.ensure()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"live-{timestamp}-{uuid.uuid4().hex[:8]}"
    run_dir = paths.benchmarks_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    qualification: dict[str, Any] | None = None
    if qualify:
        baseline_prompts = DEFAULT_BASELINE_PROMPTS[:2] if mode == "quick" else DEFAULT_BASELINE_PROMPTS
        q = qualify_backend(
            endpoint,
            model=model,
            backend_hint=backend_hint,
            timeout=timeout,
            baseline_prompts=baseline_prompts,
        )
        qualification = {
            "summary": summarize_qualification(q),
            "report": q.to_dict(),
        }
        # Prefer the model the server actually qualified when caller left it open.
        model = model or q.model_id

    cache_prompt = backend_cache_mode == "native"
    if mode == "quick":
        specs = (
            ("exact", dict(users=2, repeats=1, workers=1, max_tokens=48, question_limit=2)),
            ("concurrent", dict(users=4, repeats=1, workers=4, max_tokens=48)),
            ("cold", dict(users=2, repeats=1, workers=1, max_tokens=48)),
            ("paraphrase", dict(users=2, repeats=1, workers=1, max_tokens=64)),
        )
    else:
        specs = (
            ("exact", dict(users=4, repeats=1, workers=1, max_tokens=96, question_limit=4)),
            ("concurrent", dict(users=8, repeats=1, workers=8, max_tokens=64)),
            ("cold", dict(users=4, repeats=1, workers=1, max_tokens=96)),
            ("paraphrase", dict(users=4, repeats=1, workers=1, max_tokens=96)),
        )

    reports: dict[str, ABBenchmarkReport] = {}
    for profile, kwargs in specs:
        reports[profile] = run_ab_benchmark(
            backend_url=endpoint,
            paths=paths,
            model=model,
            timeout=timeout,
            profile=profile,
            cache_prompt=cache_prompt,
            **kwargs,
        )

    profile_payload = {name: report.to_dict() for name, report in reports.items()}
    totals = _summarize_live(reports)
    report = LiveBenchmarkReport(
        run_id=run_id,
        backend_url=endpoint,
        model=model,
        mode=mode,
        backend_cache_mode=backend_cache_mode,
        qualification=qualification,
        profiles=profile_payload,
        totals=totals,
        run_dir=str(run_dir),
    )
    (run_dir / "report.json").write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _summarize_live(reports: dict[str, ABBenchmarkReport]) -> dict[str, Any]:
    direct_calls = sum(int(r.direct_summary.get("backend_calls") or 0) for r in reports.values())
    fabric_calls = sum(int(r.fabric_summary.get("backend_calls") or 0) for r in reports.values())
    prompt_tokens_direct = sum(int(r.direct_summary.get("backend_prompt_tokens") or 0) for r in reports.values())
    prompt_tokens_fabric = sum(int(r.fabric_summary.get("backend_prompt_tokens") or 0) for r in reports.values())
    decode_tokens_direct = sum(int(r.direct_summary.get("backend_decode_tokens") or 0) for r in reports.values())
    decode_tokens_fabric = sum(int(r.fabric_summary.get("backend_decode_tokens") or 0) for r in reports.values())
    observed_direct = sum(float(r.direct_summary.get("backend_observed_ms_sum") or 0.0) for r in reports.values())
    observed_fabric = sum(float(r.fabric_summary.get("backend_observed_ms_sum") or 0.0) for r in reports.values())

    safe_profiles = ("exact", "concurrent", "cold")
    safe_failures: list[str] = []
    for name in safe_profiles:
        report = reports.get(name)
        if report is None:
            continue
        if int(report.direct_summary.get("failed") or 0) or int(report.fabric_summary.get("failed") or 0):
            safe_failures.append(f"{name}:request_failure")
        parity = report.comparison.get("cross_arm_exact_answer_rate")
        if isinstance(parity, (int, float)) and not isinstance(parity, bool) and float(parity) < 1.0:
            safe_failures.append(f"{name}:answer_mismatch")

    paraphrase = reports.get("paraphrase")
    paraphrase_basis = int(paraphrase.fabric_summary.get("answer_basis_requests") or 0) if paraphrase else 0
    paraphrase_near = int(paraphrase.fabric_summary.get("near_candidate_requests") or 0) if paraphrase else 0

    return {
        "direct_backend_calls": direct_calls,
        "fabric_backend_calls": fabric_calls,
        "backend_calls_avoided": max(0, direct_calls - fabric_calls),
        "backend_call_fraction_saved": ((direct_calls - fabric_calls) / direct_calls) if direct_calls else 0.0,
        "direct_backend_prompt_tokens": prompt_tokens_direct,
        "fabric_backend_prompt_tokens": prompt_tokens_fabric,
        "backend_prompt_tokens_avoided": max(0, prompt_tokens_direct - prompt_tokens_fabric),
        "direct_backend_decode_tokens": decode_tokens_direct,
        "fabric_backend_decode_tokens": decode_tokens_fabric,
        "backend_decode_tokens_avoided": max(0, decode_tokens_direct - decode_tokens_fabric),
        "direct_backend_observed_ms": observed_direct,
        "fabric_backend_observed_ms": observed_fabric,
        "backend_observed_ms_saved": observed_direct - observed_fabric,
        "backend_observed_fraction_saved": ((observed_direct - observed_fabric) / observed_direct) if observed_direct > 0 else None,
        "safe_profiles_passed": not safe_failures,
        "safe_profile_failures": safe_failures,
        "paraphrase_near_candidate_requests": paraphrase_near,
        "paraphrase_answer_basis_requests": paraphrase_basis,
    }
