from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..gateway import GatewayConfig, InferenceGateway
from ..paths import FabricPaths
from .replay import (
    BenchmarkResult,
    compare_result_sets,
    enrich_with_fabric_traces,
    generate_study_suite,
    generate_duplicate_burst_suite,
    generate_cold_suite,
    generate_paraphrase_suite,
    replay_cases,
    append_result,
    summarize,
    write_cases,
    write_results,
)


class BenchmarkInterrupted(RuntimeError):
    def __init__(self, run_dir: Path, phase: str, completed: int, total: int):
        super().__init__(f"benchmark interrupted during {phase}: {completed}/{total} complete")
        self.run_dir = run_dir
        self.phase = phase
        self.completed = completed
        self.total = total


@dataclass(frozen=True, slots=True)
class ABBenchmarkReport:
    run_id: str
    backend_url: str
    model: str | None
    profile: str
    users: int
    repeats: int
    workers: int
    max_tokens: int | None
    cache_prompt: bool | None
    direct_summary: dict[str, Any]
    fabric_summary: dict[str, Any]
    comparison: dict[str, Any]
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "backend_url": self.backend_url,
            "model": self.model,
            "profile": self.profile,
            "users": self.users,
            "repeats": self.repeats,
            "workers": self.workers,
            "max_tokens": self.max_tokens,
            "cache_prompt": self.cache_prompt,
            "direct_summary": self.direct_summary,
            "fabric_summary": self.fabric_summary,
            "comparison": self.comparison,
            "run_dir": self.run_dir,
        }


def run_ab_benchmark(
    *,
    backend_url: str,
    paths: FabricPaths,
    model: str | None,
    users: int = 2,
    repeats: int = 2,
    workers: int = 1,
    timeout: float = 600.0,
    max_tokens: int | None = 128,
    profile: str = "exact",
    question_limit: int | None = None,
    cache_prompt: bool | None = None,
    progress: Callable[[str, int, int, BenchmarkResult], None] | None = None,
) -> ABBenchmarkReport:
    if profile not in {"exact", "full", "concurrent", "cold", "paraphrase"}:
        raise ValueError("profile must be exact, full, concurrent, cold or paraphrase")
    if users < 1 or repeats < 1 or workers < 1:
        raise ValueError("users, repeats and workers must be positive")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be positive when provided")
    if question_limit is not None and question_limit < 1:
        raise ValueError("question_limit must be positive when provided")

    paths.ensure()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"ab-{timestamp}-{uuid.uuid4().hex[:8]}"
    run_dir = paths.benchmarks_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    if profile == "concurrent":
        if workers < 2:
            raise ValueError("concurrent profile requires at least 2 workers")
        cases = generate_duplicate_burst_suite(
            clients=users * repeats,
            model=model or "Qwen3-30B-A3B",
            tenant=run_id,
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
    elif profile == "cold":
        cases = generate_cold_suite(
            count=min(8, users * repeats),
            model=model or "Qwen3-30B-A3B",
            tenant=run_id,
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
    elif profile == "paraphrase":
        cases = generate_paraphrase_suite(
            pairs=min(4, users * repeats),
            model=model or "Qwen3-30B-A3B",
            tenant=run_id,
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
    else:
        cases = generate_study_suite(
            users=users,
            repeats=repeats,
            model=model or "Qwen3-30B-A3B",
            tenant=run_id,
            max_tokens=max_tokens,
            question_limit=question_limit,
            cache_prompt=cache_prompt,
        )
    cases_path = run_dir / "cases.jsonl"
    direct_path = run_dir / "direct.jsonl"
    fabric_path = run_dir / "fabric.jsonl"
    report_path = run_dir / "report.json"
    write_cases(cases_path, cases)
    direct_path.write_text("", encoding="utf-8")
    fabric_path.write_text("", encoding="utf-8")

    direct_completed = 0
    fabric_completed = 0
    phase = "direct"

    def on_direct(_index: int, result: BenchmarkResult, completed: int, total: int) -> None:
        nonlocal direct_completed
        direct_completed = completed
        append_result(direct_path, result)
        if progress is not None:
            progress("direct", completed, total, result)

    try:
        direct_results = replay_cases(
            backend_url, cases, workers=workers, timeout=timeout, on_result=on_direct
        )
    except KeyboardInterrupt as exc:
        _write_interrupted(run_dir, run_id, phase, direct_completed, len(cases), 0)
        raise BenchmarkInterrupted(run_dir, phase, direct_completed, len(cases)) from exc
    write_results(direct_path, direct_results)

    state_root = run_dir / "fabric-state"
    bench_paths = FabricPaths(
        config_dir=state_root / "config",
        data_dir=state_root / "data",
        cache_dir=state_root / "cache",
    )
    bench_paths.ensure()

    exact_only = profile in {"exact", "concurrent"}
    gateway = InferenceGateway(
        GatewayConfig(
            backend_url=backend_url,
            host="127.0.0.1",
            port=0,
            timeout=timeout,
            exact_cache_enabled=True,
            exact_cache_policy="safe",
            near_reuse_enabled=not exact_only,
            context_compiler_enabled=not exact_only,
            answer_basis_enabled=profile == "paraphrase",
            continuity_context_enabled=not exact_only,
        ),
        bench_paths,
    )
    server = gateway.make_server()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    phase = "fabric"
    def on_fabric(_index: int, result: BenchmarkResult, completed: int, total: int) -> None:
        nonlocal fabric_completed
        fabric_completed = completed
        append_result(fabric_path, result)
        if progress is not None:
            progress("fabric", completed, total, result)

    try:
        host, port = server.server_address[:2]
        fabric_results = replay_cases(
            f"http://{host}:{port}", cases, workers=workers, timeout=timeout, on_result=on_fabric
        )
    except KeyboardInterrupt as exc:
        _write_interrupted(run_dir, run_id, phase, direct_completed, len(cases), fabric_completed)
        raise BenchmarkInterrupted(run_dir, phase, fabric_completed, len(cases)) from exc
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    from ..storage import Database
    fabric_results = enrich_with_fabric_traces(fabric_results, Database(bench_paths.database))
    write_results(fabric_path, fabric_results)
    direct_summary = summarize(direct_results)
    fabric_summary = summarize(fabric_results)
    comparison = compare_result_sets(direct_results, fabric_results)
    report = ABBenchmarkReport(
        run_id=run_id,
        backend_url=backend_url,
        model=model,
        profile=profile,
        users=users,
        repeats=repeats,
        workers=workers,
        max_tokens=max_tokens,
        cache_prompt=cache_prompt,
        direct_summary=direct_summary,
        fabric_summary=fabric_summary,
        comparison=comparison,
        run_dir=str(run_dir),
    )
    report_path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _write_interrupted(
    run_dir: Path,
    run_id: str,
    phase: str,
    direct_completed: int,
    total: int,
    fabric_completed: int,
) -> None:
    payload = {
        "run_id": run_id,
        "interrupted": True,
        "phase": phase,
        "direct_completed": direct_completed,
        "fabric_completed": fabric_completed,
        "total_per_arm": total,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "partial_results": {
            "direct": str(run_dir / "direct.jsonl"),
            "fabric": str(run_dir / "fabric.jsonl"),
        },
    }
    (run_dir / "interrupted.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_ab_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("A/B report root must be an object")
    return data
