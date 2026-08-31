from __future__ import annotations

import json
import random
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..continuity import ContinuityStore
from ..contracts import ContinuityRecord
from ..gateway import GatewayConfig, InferenceGateway
from ..paths import FabricPaths
from ..storage import Database
from .ab import BenchmarkInterrupted
from .replay import (
    BenchmarkCase,
    BenchmarkResult,
    append_result,
    compare_result_sets,
    enrich_with_fabric_traces,
    replay_cases,
    summarize,
    write_cases,
    write_results,
)


@dataclass(frozen=True, slots=True)
class MixedPhase:
    name: str
    direct_cases: tuple[BenchmarkCase, ...]
    fabric_cases: tuple[BenchmarkCase, ...]
    workers: int


@dataclass(frozen=True, slots=True)
class MixedWorkload:
    phases: tuple[MixedPhase, ...]
    continuity_records: tuple[ContinuityRecord, ...]
    mix: dict[str, int]
    designed_reuse_opportunities: int

    @property
    def requests_per_arm(self) -> int:
        return sum(len(phase.direct_cases) for phase in self.phases)


@dataclass(frozen=True, slots=True)
class MixedBenchmarkReport:
    run_id: str
    backend_url: str
    model: str | None
    mode: str
    backend_cache_mode: str
    seed: int
    max_tokens: int
    workers: int
    burst_workers: int
    requests_per_arm: int
    mix: dict[str, int]
    designed_reuse_opportunities: int
    direct_summary: dict[str, Any]
    fabric_summary: dict[str, Any]
    comparison: dict[str, Any]
    categories: dict[str, dict[str, Any]]
    correctness: dict[str, Any]
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "backend_url": self.backend_url,
            "model": self.model,
            "mode": self.mode,
            "backend_cache_mode": self.backend_cache_mode,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "workers": self.workers,
            "burst_workers": self.burst_workers,
            "requests_per_arm": self.requests_per_arm,
            "mix": self.mix,
            "designed_reuse_opportunities": self.designed_reuse_opportunities,
            "direct_summary": self.direct_summary,
            "fabric_summary": self.fabric_summary,
            "comparison": self.comparison,
            "categories": self.categories,
            "correctness": self.correctness,
            "run_dir": self.run_dir,
        }


_MODE_COUNTS = {
    "quick": {
        "novel": 35,
        "exact_seed": 8,
        "exact_repeat": 12,
        "paraphrase_base": 8,
        "paraphrase_variant": 7,
        "conversation": 10,
        "continuity": 5,
        "burst_topics": 3,
        "burst_clients": 5,
    },
    "standard": {
        "novel": 89,
        "exact_seed": 20,
        "exact_repeat": 30,
        "paraphrase_base": 19,
        "paraphrase_variant": 19,
        "conversation": 25,
        "continuity": 12,
        "burst_topics": 6,
        "burst_clients": 6,
    },
    "full": {
        "novel": 350,
        "exact_seed": 80,
        "exact_repeat": 120,
        "paraphrase_base": 75,
        "paraphrase_variant": 75,
        "conversation": 100,
        "continuity": 50,
        "burst_topics": 15,
        "burst_clients": 10,
    },
}


def generate_mixed_workload(
    *,
    mode: str,
    model: str,
    tenant: str,
    max_tokens: int,
    cache_prompt: bool,
    workers: int,
    burst_workers: int,
    seed: int = 17,
) -> MixedWorkload:
    if mode not in _MODE_COUNTS:
        raise ValueError("mode must be quick, standard or full")
    if workers < 1 or burst_workers < 2:
        raise ValueError("workers must be >=1 and burst_workers must be >=2")
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")

    counts = dict(_MODE_COUNTS[mode])
    rng = random.Random(seed)
    phases: list[MixedPhase] = []
    continuity_records: list[ContinuityRecord] = []

    novel_cases = [
        _case(
            f"novel-{i + 1:05d}",
            _novel_prompt(i),
            model=model,
            tenant=tenant,
            user=f"novel-user-{i % max(8, workers * 2):03d}",
            category="novel",
            scope="user",
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
        for i in range(counts["novel"])
    ]
    rng.shuffle(novel_cases)
    split = max(1, len(novel_cases) // 2)

    exact_prompts = [_exact_prompt(i) for i in range(counts["exact_seed"])]
    exact_seed_cases = [
        _case(
            f"exact-seed-{i + 1:05d}",
            prompt,
            model=model,
            tenant=tenant,
            user=f"exact-seed-user-{i:03d}",
            category="exact",
            scope="tenant",
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
        for i, prompt in enumerate(exact_prompts)
    ]
    exact_repeat_cases = [
        _case(
            f"exact-repeat-{i + 1:05d}",
            exact_prompts[i % len(exact_prompts)],
            model=model,
            tenant=tenant,
            user=f"exact-repeat-user-{i:03d}",
            category="exact",
            scope="tenant",
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
        for i in range(counts["exact_repeat"])
    ]

    paraphrase_pairs = [_paraphrase_pair(i) for i in range(counts["paraphrase_base"])]
    para_base_cases = [
        _case(
            f"paraphrase-base-{i + 1:05d}",
            pair[0],
            model=model,
            tenant=tenant,
            user=f"para-user-{i:03d}",
            category="paraphrase",
            scope="tenant",
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
        for i, pair in enumerate(paraphrase_pairs)
    ]
    para_variant_cases = [
        _case(
            f"paraphrase-variant-{i + 1:05d}",
            paraphrase_pairs[i % len(paraphrase_pairs)][1],
            model=model,
            tenant=tenant,
            user=f"para-user-{i % len(paraphrase_pairs):03d}",
            category="paraphrase",
            scope="tenant",
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
        for i in range(counts["paraphrase_variant"])
    ]

    conversation_cases = [
        _conversation_case(
            i,
            model=model,
            tenant=tenant,
            max_tokens=max_tokens,
            cache_prompt=cache_prompt,
        )
        for i in range(counts["conversation"])
    ]

    continuity_direct, continuity_fabric, continuity_seed = _continuity_cases(
        count=counts["continuity"],
        model=model,
        tenant=tenant,
        max_tokens=max_tokens,
        cache_prompt=cache_prompt,
    )
    continuity_records.extend(continuity_seed)

    seed_direct = tuple(novel_cases[:split] + exact_seed_cases + para_base_cases)
    seed_fabric = seed_direct
    phases.append(MixedPhase("seed", seed_direct, seed_fabric, workers))

    steady_direct = list(novel_cases[split:]) + exact_repeat_cases + para_variant_cases + conversation_cases + continuity_direct
    steady_fabric = list(novel_cases[split:]) + exact_repeat_cases + para_variant_cases + conversation_cases + continuity_fabric
    paired = list(zip(steady_direct, steady_fabric))
    rng.shuffle(paired)
    phases.append(
        MixedPhase(
            "steady",
            tuple(item[0] for item in paired),
            tuple(item[1] for item in paired),
            workers,
        )
    )

    for topic in range(counts["burst_topics"]):
        prompt = _burst_prompt(topic)
        burst = [
            _case(
                f"burst-{topic + 1:03d}-{client + 1:03d}",
                prompt,
                model=model,
                tenant=tenant,
                user=f"burst-{topic:03d}-client-{client:03d}",
                category="burst",
                scope="tenant",
                max_tokens=max_tokens,
                cache_prompt=cache_prompt,
            )
            for client in range(counts["burst_clients"])
        ]
        phases.append(
            MixedPhase(
                f"burst-{topic + 1}",
                tuple(burst),
                tuple(burst),
                min(burst_workers, counts["burst_clients"]),
            )
        )

    mix = {
        "novel": counts["novel"],
        "exact": counts["exact_seed"] + counts["exact_repeat"],
        "paraphrase": counts["paraphrase_base"] + counts["paraphrase_variant"],
        "conversation": counts["conversation"],
        "continuity": counts["continuity"],
        "burst": counts["burst_topics"] * counts["burst_clients"],
    }
    designed_reuse = counts["exact_repeat"] + counts["burst_topics"] * (counts["burst_clients"] - 1)
    workload = MixedWorkload(tuple(phases), tuple(continuity_records), mix, designed_reuse)
    expected = {"quick": 100, "standard": 250, "full": 1000}[mode]
    if workload.requests_per_arm != expected:
        raise AssertionError(f"mixed workload size drifted: expected {expected}, got {workload.requests_per_arm}")
    return workload


def run_mixed_benchmark(
    *,
    backend_url: str,
    paths: FabricPaths,
    model: str | None,
    mode: str = "quick",
    backend_cache_mode: str = "isolated",
    timeout: float = 600.0,
    max_tokens: int | None = None,
    workers: int = 4,
    burst_workers: int = 8,
    seed: int = 17,
    progress: Callable[[str, int, int, BenchmarkResult], None] | None = None,
) -> MixedBenchmarkReport:
    if mode not in _MODE_COUNTS:
        raise ValueError("mode must be quick, standard or full")
    if backend_cache_mode not in {"isolated", "native"}:
        raise ValueError("backend_cache_mode must be isolated or native")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if model is None:
        model = "default"
    token_limit = max_tokens or {"quick": 64, "standard": 96, "full": 128}[mode]
    cache_prompt = backend_cache_mode == "native"

    paths.ensure()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"mixed-{timestamp}-{uuid.uuid4().hex[:8]}"
    run_dir = paths.benchmarks_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    workload = generate_mixed_workload(
        mode=mode,
        model=model,
        tenant=run_id,
        max_tokens=token_limit,
        cache_prompt=cache_prompt,
        workers=workers,
        burst_workers=burst_workers,
        seed=seed,
    )

    direct_cases = [case for phase in workload.phases for case in phase.direct_cases]
    fabric_cases = [case for phase in workload.phases for case in phase.fabric_cases]
    write_cases(run_dir / "cases-direct.jsonl", direct_cases)
    write_cases(run_dir / "cases-fabric.jsonl", fabric_cases)
    (run_dir / "workload.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "mode": mode,
                "mix": workload.mix,
                "requests_per_arm": workload.requests_per_arm,
                "designed_reuse_opportunities": workload.designed_reuse_opportunities,
                "phases": [
                    {"name": phase.name, "requests": len(phase.direct_cases), "workers": phase.workers}
                    for phase in workload.phases
                ],
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    direct_path = run_dir / "direct.jsonl"
    fabric_path = run_dir / "fabric.jsonl"
    direct_path.write_text("", encoding="utf-8")
    fabric_path.write_text("", encoding="utf-8")

    try:
        direct_results = _run_phases(
            backend_url,
            workload.phases,
            arm="direct",
            output=direct_path,
            timeout=timeout,
            progress=progress,
        )
    except KeyboardInterrupt as exc:
        _write_interrupted(run_dir, run_id, "direct")
        raise BenchmarkInterrupted(run_dir, "direct", _line_count(direct_path), workload.requests_per_arm) from exc
    write_results(direct_path, direct_results)

    state_root = run_dir / "fabric-state"
    bench_paths = FabricPaths(state_root / "config", state_root / "data", state_root / "cache")
    bench_paths.ensure()
    database = Database(bench_paths.database)
    database.initialize()
    store = ContinuityStore(database)
    for record in workload.continuity_records:
        store.put(record, source="mixed-benchmark")

    gateway = InferenceGateway(
        GatewayConfig(
            backend_url=backend_url,
            host="127.0.0.1",
            port=0,
            timeout=timeout,
            exact_cache_enabled=True,
            exact_cache_policy="safe",
            near_reuse_enabled=True,
            context_compiler_enabled=True,
            answer_basis_enabled=False,
            continuity_context_enabled=True,
            singleflight_enabled=True,
        ),
        bench_paths,
    )
    server = gateway.make_server()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        fabric_results = _run_phases(
            f"http://{host}:{port}",
            workload.phases,
            arm="fabric",
            output=fabric_path,
            timeout=timeout,
            progress=progress,
        )
    except KeyboardInterrupt as exc:
        _write_interrupted(run_dir, run_id, "fabric")
        raise BenchmarkInterrupted(run_dir, "fabric", _line_count(fabric_path), workload.requests_per_arm) from exc
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    fabric_results = enrich_with_fabric_traces(fabric_results, database)
    write_results(fabric_path, fabric_results)
    direct_summary = summarize(direct_results)
    fabric_summary = summarize(fabric_results)
    comparison = compare_result_sets(direct_results, fabric_results)
    categories = _category_reports(direct_results, fabric_results)
    correctness = _correctness(categories, direct_summary, fabric_summary)
    report = MixedBenchmarkReport(
        run_id=run_id,
        backend_url=backend_url,
        model=model,
        mode=mode,
        backend_cache_mode=backend_cache_mode,
        seed=seed,
        max_tokens=token_limit,
        workers=workers,
        burst_workers=burst_workers,
        requests_per_arm=workload.requests_per_arm,
        mix=workload.mix,
        designed_reuse_opportunities=workload.designed_reuse_opportunities,
        direct_summary=direct_summary,
        fabric_summary=fabric_summary,
        comparison=comparison,
        categories=categories,
        correctness=correctness,
        run_dir=str(run_dir),
    )
    payload = report.to_dict()
    (run_dir / "report.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "report.md").write_text(_markdown_report(payload), encoding="utf-8")
    return report


def _run_phases(
    endpoint: str,
    phases: tuple[MixedPhase, ...],
    *,
    arm: str,
    output: Path,
    timeout: float,
    progress: Callable[[str, int, int, BenchmarkResult], None] | None,
) -> list[BenchmarkResult]:
    all_results: list[BenchmarkResult] = []
    total = sum(len(phase.direct_cases) for phase in phases)
    completed = 0
    for phase in phases:
        cases = phase.direct_cases if arm == "direct" else phase.fabric_cases

        def on_result(_index: int, result: BenchmarkResult, phase_completed: int, _phase_total: int) -> None:
            cumulative = completed + phase_completed
            append_result(output, result)
            if progress is not None:
                progress(arm, cumulative, total, result)

        results = replay_cases(endpoint, cases, workers=phase.workers, timeout=timeout, on_result=on_result)
        all_results.extend(results)
        completed += len(results)
    return all_results


def _category_reports(
    direct_results: list[BenchmarkResult],
    fabric_results: list[BenchmarkResult],
) -> dict[str, dict[str, Any]]:
    names = ("novel", "exact", "paraphrase", "conversation", "continuity", "burst")
    output: dict[str, dict[str, Any]] = {}
    for name in names:
        direct = [item for item in direct_results if item.category == name]
        fabric = [item for item in fabric_results if item.category == name]
        output[name] = {
            "direct": summarize(direct),
            "fabric": summarize(fabric),
            "comparison": compare_result_sets(direct, fabric),
        }
    return output


def _correctness(
    categories: dict[str, dict[str, Any]],
    direct_summary: dict[str, Any],
    fabric_summary: dict[str, Any],
) -> dict[str, Any]:
    safe_categories = ("novel", "exact", "paraphrase", "conversation", "burst")
    failures: list[str] = []
    for name in safe_categories:
        comparison = categories[name]["comparison"]
        parity = comparison.get("cross_arm_exact_answer_rate")
        if isinstance(parity, (int, float)) and not isinstance(parity, bool) and float(parity) < 1.0:
            failures.append(f"{name}:answer_mismatch")
    continuity = categories["continuity"]
    direct_expect = continuity["direct"].get("expectation_pass_rate")
    fabric_expect = continuity["fabric"].get("expectation_pass_rate")
    if direct_expect is not None and float(direct_expect) < 1.0:
        failures.append("continuity:direct_expectation")
    if fabric_expect is not None and float(fabric_expect) < 1.0:
        failures.append("continuity:fabric_expectation")
    if int(direct_summary.get("failed") or 0):
        failures.append("direct:request_failure")
    if int(fabric_summary.get("failed") or 0):
        failures.append("fabric:request_failure")
    return {
        "passed": not failures,
        "failures": failures,
        "continuity_direct_expectation_rate": direct_expect,
        "continuity_fabric_expectation_rate": fabric_expect,
    }


def _case(
    case_id: str,
    prompt: str,
    *,
    model: str,
    tenant: str,
    user: str,
    category: str,
    scope: str,
    max_tokens: int,
    cache_prompt: bool,
    messages: list[dict[str, str]] | None = None,
    extra_headers: dict[str, str] | None = None,
    expected_contains: tuple[str, ...] = (),
    expected_absent: tuple[str, ...] = (),
) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        path="/v1/chat/completions",
        body={
            "model": model,
            "messages": messages or [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": cache_prompt,
        },
        headers={
            "X-Inference-Fabric-Tenant": tenant,
            "X-Inference-Fabric-User": user,
            "X-Inference-Fabric-Reuse-Scope": scope,
            **(extra_headers or {}),
        },
        category=category,
        expected_contains=expected_contains,
        expected_absent=expected_absent,
    )


def _novel_prompt(index: int) -> str:
    kind = index % 7
    n = index + 3
    if kind == 0:
        return f"A cyclist travels {18 + n} km in {2 + (n % 4)} hours. Give the average speed in km/h and one short calculation."
    if kind == 1:
        return f"In two short sentences, explain why a metal spoon labeled sample {n} feels colder than a wooden spoon at the same room temperature."
    if kind == 2:
        return f"A box has {4 + n % 9} rows with {6 + n % 11} items in each row. How many items are there? Reply with the calculation and answer."
    if kind == 3:
        return f"Define a database transaction in one sentence, then give a tiny example numbered {n}."
    if kind == 4:
        return f"Why does increasing surface area usually speed up a chemical reaction? Answer in at most three sentences. Scenario {n}."
    if kind == 5:
        return f"A store discounts a ${40 + n} item by {5 + n % 20} percent. Calculate the sale price to two decimals."
    return f"Explain the difference between velocity and speed using a one-sentence example involving route {n}."


def _exact_prompt(index: int) -> str:
    prompts = (
        "What is mitosis? Answer in two sentences.",
        "Explain cellular respiration in two sentences.",
        "What is the difference between DNA and RNA? Keep it concise.",
        "Why do objects accelerate when a net force acts on them?",
        "Explain the role of supply and demand in setting prices.",
        "What is photosynthesis? Answer in two sentences.",
        "How does natural selection work? Keep it concise.",
        "What is the Pythagorean theorem? Give the equation too.",
        "What does a checksum help detect?",
        "Explain what an operating-system process is in two sentences.",
    )
    if index < len(prompts):
        return prompts[index]
    return f"In one sentence, define the computing term idempotence. Reference example {index}."


def _paraphrase_pair(index: int) -> tuple[str, str]:
    base = (
        ("What is mitosis?", "Explain what mitosis means in simple terms."),
        ("What is photosynthesis?", "Explain the process of photosynthesis simply."),
        ("What is the Pythagorean theorem?", "Explain the Pythagorean theorem in simple terms."),
        ("What is supply and demand?", "Explain how supply and demand affect prices."),
        ("What does a compiler do?", "In simple terms, explain the job of a compiler."),
        ("Why does salt lower water's freezing point?", "Explain simply why adding salt makes water freeze at a lower temperature."),
        ("What is entropy in thermodynamics?", "Explain thermodynamic entropy in plain language."),
        ("What is a database index?", "Explain why databases use indexes."),
        ("What is binary search?", "Explain how binary search finds an item."),
        ("What is opportunity cost?", "Explain opportunity cost using simple language."),
    )
    if index < len(base):
        return base[index]
    value = index + 10
    return (
        f"A car travels {60 + value} km in 2 hours. What is its average speed?",
        f"What average speed does a car have if it covers {60 + value} km over two hours?",
    )


def _conversation_case(index: int, *, model: str, tenant: str, max_tokens: int, cache_prompt: bool) -> BenchmarkCase:
    topic = index + 1
    messages = [
        {"role": "user", "content": f"We are designing greenhouse zone {topic}. The target temperature is {19 + topic % 5} C and the priority is low power use."},
        {"role": "assistant", "content": "Understood. I will keep the target temperature and low-power priority in mind."},
        {"role": "user", "content": "What two control choices should we prioritize, and why? Keep the answer concise."},
    ]
    return _case(
        f"conversation-{index + 1:05d}",
        "",
        model=model,
        tenant=tenant,
        user=f"conversation-user-{index:03d}",
        category="conversation",
        scope="user",
        max_tokens=max_tokens,
        cache_prompt=cache_prompt,
        messages=messages,
    )


def _continuity_cases(
    *,
    count: int,
    model: str,
    tenant: str,
    max_tokens: int,
    cache_prompt: bool,
) -> tuple[list[BenchmarkCase], list[BenchmarkCase], list[ContinuityRecord]]:
    if count < 1:
        return [], [], []
    names = ("Aurora", "Nimbus", "Kestrel", "Harbor", "Zephyr", "Atlas", "Cinder", "Lumen")
    phrases = ("CEDAR-ORBIT-17", "GLASS-RIVER-42", "COPPER-MOON-9", "FROST-PINE-31", "EMBER-LAKE-58", "SILVER-MOSS-26", "NORTH-QUARTZ-73", "WIND-MAPLE-44")
    positives = max(0, count - 1)
    direct: list[BenchmarkCase] = []
    fabric: list[BenchmarkCase] = []
    records: list[ContinuityRecord] = []
    canaries: list[str] = []
    for i in range(positives):
        name = names[i % len(names)] + (f"-{i // len(names) + 1}" if i >= len(names) else "")
        phrase = phrases[i % len(phrases)] + (f"-{i // len(phrases) + 1}" if i >= len(phrases) else "")
        canaries.append(phrase)
        user = f"memory-user-{i:03d}"
        scope_key = f"user:{tenant}:{user}"
        project_id = f"project:mixed:{i:03d}"
        records.extend([
            ContinuityRecord(
                record_id=project_id,
                kind="project",
                scope_key=scope_key,
                title=f"Project {name}",
                content=f"Project {name} is the active benchmark project.",
                salience=0.9,
            ),
            ContinuityRecord(
                record_id=f"memory:mixed:{i:03d}",
                kind="memory",
                scope_key=scope_key,
                title=f"{name} launch phrase",
                content=f"For Project {name}, the launch phrase is {phrase}.",
                project_id=project_id,
                salience=1.0,
            ),
        ])
        user_prompt = f"For Project {name}, what is the launch phrase? Reply with only the phrase."
        direct_messages = [
            {"role": "system", "content": f"Reference project state: For Project {name}, the launch phrase is {phrase}. Use this state to answer the user."},
            {"role": "user", "content": user_prompt},
        ]
        headers = {"X-Inference-Fabric-Project": project_id}
        direct.append(_case(
            f"continuity-{i + 1:05d}", "", model=model, tenant=tenant, user=user,
            category="continuity", scope="user", max_tokens=max_tokens, cache_prompt=cache_prompt,
            messages=direct_messages, extra_headers=headers, expected_contains=(phrase,),
        ))
        fabric.append(_case(
            f"continuity-{i + 1:05d}", user_prompt, model=model, tenant=tenant, user=user,
            category="continuity", scope="user", max_tokens=max_tokens, cache_prompt=cache_prompt,
            extra_headers=headers, expected_contains=(phrase,),
        ))

    if count:
        user = "memory-isolation-user"
        prompt = "For Project Aurora, what is the launch phrase? If this user's project state does not contain it, reply only UNKNOWN."
        absent = tuple(canaries)
        direct.append(_case(
            f"continuity-{count:05d}", prompt, model=model, tenant=tenant, user=user,
            category="continuity", scope="user", max_tokens=max_tokens, cache_prompt=cache_prompt,
            expected_contains=("UNKNOWN",), expected_absent=absent,
        ))
        fabric.append(_case(
            f"continuity-{count:05d}", prompt, model=model, tenant=tenant, user=user,
            category="continuity", scope="user", max_tokens=max_tokens, cache_prompt=cache_prompt,
            expected_contains=("UNKNOWN",), expected_absent=absent,
        ))
    return direct, fabric, records


def _burst_prompt(index: int) -> str:
    prompts = (
        "In two sentences, explain why checksums are useful when transferring files.",
        "In two sentences, explain how plate tectonics can create mountains.",
        "In two sentences, explain why binary search requires ordered data.",
        "In two sentences, explain what DNS does for internet clients.",
        "In two sentences, explain why a fuse protects an electrical circuit.",
        "In two sentences, explain the role of an index in a relational database.",
    )
    if index < len(prompts):
        return prompts[index]
    return f"In two sentences, explain why caching can reduce repeated computational work. Scenario {index}."


def _write_interrupted(run_dir: Path, run_id: str, phase: str) -> None:
    payload = {
        "run_id": run_id,
        "interrupted": True,
        "phase": phase,
        "direct_completed": _line_count(run_dir / "direct.jsonl"),
        "fabric_completed": _line_count(run_dir / "fabric.jsonl"),
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "partial_results": {
            "direct": str(run_dir / "direct.jsonl"),
            "fabric": str(run_dir / "fabric.jsonl"),
        },
    }
    (run_dir / "interrupted.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _markdown_report(report: dict[str, Any]) -> str:
    comparison = report["comparison"]
    direct = report["direct_summary"]
    fabric = report["fabric_summary"]
    lines = [
        "# Inference Fabric mixed-workload benchmark",
        "",
        f"- Run: `{report['run_id']}`",
        f"- Mode: `{report['mode']}`",
        f"- Backend cache: `{report['backend_cache_mode']}`",
        f"- Requests per arm: {report['requests_per_arm']}",
        f"- Model: `{report['model']}`",
        "",
        "## Overall",
        "",
        "| Metric | Direct | Fabric |",
        "|---|---:|---:|",
        f"| Backend calls | {comparison.get('baseline_backend_calls', 0)} | {comparison.get('accelerated_backend_calls', 0)} |",
        f"| Median request ms | {float(direct.get('total_ms_median') or 0.0):.1f} | {float(fabric.get('total_ms_median') or 0.0):.1f} |",
        f"| Backend observed ms | {float(direct.get('backend_observed_ms_sum') or 0.0):.1f} | {float(fabric.get('backend_observed_ms_sum') or 0.0):.1f} |",
        "",
        f"Backend calls avoided: **{comparison.get('backend_calls_avoided_vs_baseline', 0)}**",
        f"Backend work saved: **{float(comparison.get('backend_observed_fraction_saved') or 0.0) * 100.0:.1f}%**",
        f"Correctness gate: **{'PASS' if report['correctness']['passed'] else 'FAIL'}**",
        "",
        "## Traffic mix",
        "",
    ]
    for name, count in report["mix"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(["", "## Categories", "", "| Category | Requests | Backend calls direct→Fabric | Cache hits | Near candidates | Parity |", "|---|---:|---:|---:|---:|---:|"])
    for name, payload in report["categories"].items():
        d = payload["direct"]
        f = payload["fabric"]
        c = payload["comparison"]
        parity = c.get("cross_arm_exact_answer_rate")
        parity_text = "n/a" if parity is None else f"{float(parity) * 100.0:.1f}%"
        lines.append(
            f"| {name} | {d.get('requests', 0)} | {c.get('baseline_backend_calls', 0)}→{c.get('accelerated_backend_calls', 0)} | {f.get('cache_hits', 0)} | {f.get('near_candidate_requests', 0)} | {parity_text} |"
        )
    return "\n".join(lines) + "\n"
