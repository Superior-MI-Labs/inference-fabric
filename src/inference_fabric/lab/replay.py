from __future__ import annotations

import hashlib
import http.client
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    path: str
    body: dict[str, Any]
    headers: dict[str, str]
    category: str | None = None
    expected_contains: tuple[str, ...] = ()
    expected_absent: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    case_id: str
    status: int
    total_ms: float
    ttft_ms: float | None
    response_bytes: int
    cache: str | None
    request_id: str | None
    error: str | None = None
    backend_called: bool | None = None
    backend_prompt_ms: float | None = None
    backend_prompt_tokens: int | None = None
    backend_cache_tokens: int | None = None
    backend_decode_ms: float | None = None
    backend_decode_tokens: int | None = None
    request_digest: str | None = None
    answer_digest: str | None = None
    answer_chars: int | None = None
    coalesced: bool | None = None
    gateway_pre_backend_ms: float | None = None
    fabric_continuity_revision_ms: float | None = None
    fabric_continuity_lookup_ms: float | None = None
    fabric_cache_lookup_ms: float | None = None
    fabric_near_lookup_ms: float | None = None
    fabric_context_compile_ms: float | None = None
    fabric_singleflight_wait_ms: float | None = None
    fabric_near_candidates: int | None = None
    fabric_near_best_score: float | None = None
    fabric_answer_basis_count: int | None = None
    fabric_answer_basis_tokens_est: int | None = None
    fabric_continuity_context_count: int | None = None
    category: str | None = None
    expectation_passed: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_study_suite(
    *,
    users: int = 20,
    repeats: int = 2,
    model: str = "Qwen3-30B-A3B",
    tenant: str = "study-lab",
    max_tokens: int | None = None,
    question_limit: int | None = None,
    cache_prompt: bool | None = None,
) -> list[BenchmarkCase]:
    if users < 1 or repeats < 1:
        raise ValueError("users and repeats must be positive")
    prompts = [
        "What is mitosis?",
        "Explain cellular respiration.",
        "What is the difference between DNA and RNA?",
        "Why do objects accelerate when a net force acts on them?",
        "Explain the role of supply and demand in setting prices.",
        "What is photosynthesis?",
        "How does natural selection work?",
        "What is the Pythagorean theorem?",
    ]
    if question_limit is not None:
        if question_limit < 1:
            raise ValueError("question_limit must be positive when provided")
        prompts = prompts[:question_limit]
    cases: list[BenchmarkCase] = []
    sequence = 0
    for _repeat in range(repeats):
        for user in range(users):
            for prompt in prompts:
                sequence += 1
                cases.append(
                    BenchmarkCase(
                        case_id=f"study-{sequence:06d}",
                        path="/v1/chat/completions",
                        body={
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0,
                            "chat_template_kwargs": {"enable_thinking": False},
                            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                            **({"cache_prompt": cache_prompt} if cache_prompt is not None else {}),
                        },
                        headers={
                            "X-Inference-Fabric-Tenant": tenant,
                            "X-Inference-Fabric-User": f"student-{user:05d}",
                            # The generated questions are deliberately public/common
                            # knowledge, so the benchmark explicitly opts into tenant reuse.
                            "X-Inference-Fabric-Reuse-Scope": "tenant",
                        },
                    )
                )
    return cases


def generate_duplicate_burst_suite(
    *,
    clients: int = 8,
    model: str = "Qwen3-30B-A3B",
    tenant: str = "burst-lab",
    max_tokens: int | None = 64,
    prompt: str = "What is mitosis?",
    cache_prompt: bool | None = None,
) -> list[BenchmarkCase]:
    if clients < 2:
        raise ValueError("clients must be at least 2")
    cases: list[BenchmarkCase] = []
    for index in range(clients):
        cases.append(BenchmarkCase(
            case_id=f"burst-{index + 1:06d}",
            path="/v1/chat/completions",
            body={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                **({"cache_prompt": cache_prompt} if cache_prompt is not None else {}),
            },
            headers={
                "X-Inference-Fabric-Tenant": tenant,
                "X-Inference-Fabric-User": f"client-{index:05d}",
                "X-Inference-Fabric-Reuse-Scope": "tenant",
            },
        ))
    return cases


_COLD_PROMPTS = (
    "In one sentence, define entropy in thermodynamics.",
    "In one sentence, explain what a compiler does.",
    "Why does salt lower the freezing point of water?",
    "In one sentence, define opportunity cost.",
    "What is the purpose of a database index?",
    "Why do metal objects usually conduct electricity?",
    "In one sentence, explain what a checksum is.",
    "What is the difference between mass and weight?",
)

_PARAPHRASE_PAIRS = (
    ("What is mitosis?", "Explain what mitosis means in simple terms."),
    ("What is photosynthesis?", "Explain the process of photosynthesis simply."),
    ("What is the Pythagorean theorem?", "Explain the Pythagorean theorem in simple terms."),
    ("What is supply and demand?", "Explain how supply and demand affect prices."),
)


def generate_cold_suite(
    *,
    count: int = 4,
    model: str = "Qwen3-30B-A3B",
    tenant: str = "cold-lab",
    max_tokens: int | None = 64,
    cache_prompt: bool | None = None,
) -> list[BenchmarkCase]:
    """Generate unrelated one-shot requests to measure Fabric miss overhead."""
    if count < 1 or count > len(_COLD_PROMPTS):
        raise ValueError(f"count must be within 1..{len(_COLD_PROMPTS)}")
    cases: list[BenchmarkCase] = []
    for index, prompt in enumerate(_COLD_PROMPTS[:count], 1):
        cases.append(BenchmarkCase(
            case_id=f"cold-{index:06d}",
            path="/v1/chat/completions",
            body={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                **({"cache_prompt": cache_prompt} if cache_prompt is not None else {}),
            },
            headers={
                "X-Inference-Fabric-Tenant": tenant,
                "X-Inference-Fabric-User": f"cold-user-{index:05d}",
                "X-Inference-Fabric-Reuse-Scope": "tenant",
            },
        ))
    return cases


def generate_paraphrase_suite(
    *,
    pairs: int = 2,
    model: str = "Qwen3-30B-A3B",
    tenant: str = "paraphrase-lab",
    max_tokens: int | None = 64,
    cache_prompt: bool | None = None,
) -> list[BenchmarkCase]:
    """Generate base/paraphrase pairs with no exact duplicate request bodies."""
    if pairs < 1 or pairs > len(_PARAPHRASE_PAIRS):
        raise ValueError(f"pairs must be within 1..{len(_PARAPHRASE_PAIRS)}")
    cases: list[BenchmarkCase] = []
    sequence = 0
    for pair_index, (base, paraphrase) in enumerate(_PARAPHRASE_PAIRS[:pairs], 1):
        for variant, prompt in (("base", base), ("paraphrase", paraphrase)):
            sequence += 1
            cases.append(BenchmarkCase(
                case_id=f"para-{sequence:06d}-{variant}",
                path="/v1/chat/completions",
                body={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                    **({"cache_prompt": cache_prompt} if cache_prompt is not None else {}),
                },
                headers={
                    "X-Inference-Fabric-Tenant": tenant,
                    "X-Inference-Fabric-User": f"paraphrase-user-{pair_index:05d}",
                    "X-Inference-Fabric-Reuse-Scope": "tenant",
                },
            ))
    return cases


def write_cases(path: Path, cases: Iterable[BenchmarkCase]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")


def read_cases(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"line {line_number}: case must be an object")
            cases.append(
                BenchmarkCase(
                    case_id=str(raw["case_id"]),
                    path=str(raw.get("path") or "/v1/chat/completions"),
                    body=dict(raw["body"]),
                    headers={str(k): str(v) for k, v in dict(raw.get("headers") or {}).items()},
                    category=str(raw["category"]) if raw.get("category") is not None else None,
                    expected_contains=tuple(str(v) for v in (raw.get("expected_contains") or ())),
                    expected_absent=tuple(str(v) for v in (raw.get("expected_absent") or ())),
                )
            )
    return cases


def replay_cases(
    endpoint: str,
    cases: Iterable[BenchmarkCase],
    *,
    workers: int = 1,
    timeout: float = 600.0,
    on_result: Callable[[int, BenchmarkResult, int, int], None] | None = None,
) -> list[BenchmarkResult]:
    case_list = list(cases)
    total = len(case_list)
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        results: list[BenchmarkResult] = []
        for index, case in enumerate(case_list):
            result = _run_case(endpoint, case, timeout=timeout)
            results.append(result)
            if on_result is not None:
                on_result(index, result, len(results), total)
        return results
    results_by_index: dict[int, BenchmarkResult] = {}
    completed = 0
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {
        pool.submit(_run_case, endpoint, case, timeout=timeout): index
        for index, case in enumerate(case_list)
    }
    try:
        for future in as_completed(futures):
            index = futures[future]
            result = future.result()
            results_by_index[index] = result
            completed += 1
            if on_result is not None:
                on_result(index, result, completed, total)
    except BaseException:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return [results_by_index[index] for index in range(len(case_list))]


def enrich_with_fabric_traces(results: Iterable[BenchmarkResult], database) -> list[BenchmarkResult]:
    """Attach privacy-safe gateway timing counters from persisted request traces."""
    enriched: list[BenchmarkResult] = []
    for item in results:
        trace_row = database.get_trace(item.request_id) if item.request_id else None
        if trace_row is None:
            enriched.append(item)
            continue
        trace = trace_row.get("trace") if isinstance(trace_row, dict) else None
        counters = trace.get("counters") if isinstance(trace, dict) else None
        counters = counters if isinstance(counters, dict) else {}
        enriched.append(replace(
            item,
            gateway_pre_backend_ms=_number(counters.get("gateway_pre_backend_ms")),
            fabric_continuity_revision_ms=_number(counters.get("continuity_revision_ms")),
            fabric_continuity_lookup_ms=_number(counters.get("continuity_lookup_ms")),
            fabric_cache_lookup_ms=_number(counters.get("cache_lookup_ms")),
            fabric_near_lookup_ms=_number(counters.get("near_lookup_ms")),
            fabric_context_compile_ms=_number(counters.get("context_compile_ms")),
            fabric_singleflight_wait_ms=_number(counters.get("singleflight_wait_ms")),
            fabric_near_candidates=_integer(counters.get("near_candidates")),
            fabric_near_best_score=_number(counters.get("near_best_score")),
            fabric_answer_basis_count=_integer(counters.get("answer_basis_count")),
            fabric_answer_basis_tokens_est=_integer(counters.get("answer_basis_tokens_est")),
            fabric_continuity_context_count=_integer(counters.get("continuity_context_count")),
        ))
    return enriched


def write_results(path: Path, results: Iterable[BenchmarkResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")


def append_result(path: Path, result: BenchmarkResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()


def read_results(path: Path) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    fields = BenchmarkResult.__dataclass_fields__
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                continue
            # Forward/backward compatible with older benchmark JSONL files.
            filtered = {key: value for key, value in raw.items() if key in fields}
            results.append(BenchmarkResult(**filtered))
    return results


def summarize(results: Iterable[BenchmarkResult]) -> dict[str, Any]:
    values = list(results)
    successful = [item for item in values if item.error is None and 200 <= item.status < 300]
    totals = [item.total_ms for item in successful]
    ttfts = [item.ttft_ms for item in successful if item.ttft_ms is not None]
    cache_hits = sum(1 for item in successful if (item.cache or "").upper() == "HIT")
    coalesced_hits = sum(1 for item in successful if item.coalesced is True)
    backend_calls = sum(1 for item in successful if item.backend_called is not False)
    backend_calls_avoided = sum(1 for item in successful if item.backend_called is False)
    prompt_ms = [item.backend_prompt_ms for item in successful if item.backend_called is not False and item.backend_prompt_ms is not None]
    decode_ms = [item.backend_decode_ms for item in successful if item.backend_called is not False and item.backend_decode_ms is not None]
    prompt_tokens = sum(
        item.backend_prompt_tokens or 0
        for item in successful
        if item.backend_called is not False
    )
    cache_tokens = sum(
        item.backend_cache_tokens or 0
        for item in successful
        if item.backend_called is not False
    )
    decode_tokens = sum(
        item.backend_decode_tokens or 0
        for item in successful
        if item.backend_called is not False
    )
    prompt_ms_sum = sum(prompt_ms)
    decode_ms_sum = sum(decode_ms)
    backend_call_totals = [item.total_ms for item in successful if item.backend_called is not False]
    cache_hit_totals = [item.total_ms for item in successful if item.backend_called is False]
    revision_ms = [item.fabric_continuity_revision_ms for item in successful if item.fabric_continuity_revision_ms is not None]
    continuity_ms = [item.fabric_continuity_lookup_ms for item in successful if item.fabric_continuity_lookup_ms is not None]
    cache_lookup_ms = [item.fabric_cache_lookup_ms for item in successful if item.fabric_cache_lookup_ms is not None]
    near_lookup_ms = [item.fabric_near_lookup_ms for item in successful if item.fabric_near_lookup_ms is not None]
    context_compile_ms = [item.fabric_context_compile_ms for item in successful if item.fabric_context_compile_ms is not None]
    cache_hit_continuity_ms = [
        item.fabric_continuity_lookup_ms
        for item in successful
        if item.backend_called is False and item.fabric_continuity_lookup_ms is not None
    ]
    near_scores = [item.fabric_near_best_score for item in successful if item.fabric_near_best_score is not None]
    near_candidate_requests = sum(1 for item in successful if (item.fabric_near_candidates or 0) > 0)
    answer_basis_requests = sum(1 for item in successful if (item.fabric_answer_basis_count or 0) > 0)
    answer_basis_tokens = sum(item.fabric_answer_basis_tokens_est or 0 for item in successful)
    continuity_context_requests = sum(1 for item in successful if (item.fabric_continuity_context_count or 0) > 0)
    expectation_checked = [item for item in successful if item.expectation_passed is not None]
    expectation_passed = sum(1 for item in expectation_checked if item.expectation_passed is True)
    return {
        "requests": len(values),
        "successful": len(successful),
        "failed": len(values) - len(successful),
        "cache_hits": cache_hits,
        "cache_hit_rate": (cache_hits / len(successful)) if successful else 0.0,
        "coalesced_hits": coalesced_hits,
        "unique_requests": len({item.request_digest for item in successful if item.request_digest}),
        "backend_calls": backend_calls,
        "backend_calls_avoided": backend_calls_avoided,
        "backend_call_fraction": (backend_calls / len(successful)) if successful else 0.0,
        "total_ms_sum": sum(totals),
        "total_ms_median": statistics.median(totals) if totals else None,
        "total_ms_p95": _percentile(totals, 0.95),
        "ttft_ms_median": statistics.median(ttfts) if ttfts else None,
        "response_bytes": sum(item.response_bytes for item in successful),
        "backend_prompt_ms_sum": prompt_ms_sum,
        "backend_decode_ms_sum": decode_ms_sum,
        "backend_prompt_tokens": prompt_tokens,
        "backend_cache_tokens": cache_tokens,
        "backend_decode_tokens": decode_tokens,
        "backend_observed_ms_sum": prompt_ms_sum + decode_ms_sum,
        "backend_call_total_ms_median": statistics.median(backend_call_totals) if backend_call_totals else None,
        "cache_hit_total_ms_median": statistics.median(cache_hit_totals) if cache_hit_totals else None,
        "fabric_continuity_revision_ms_median": statistics.median(revision_ms) if revision_ms else None,
        "fabric_continuity_lookup_ms_median": statistics.median(continuity_ms) if continuity_ms else None,
        "cache_hit_continuity_lookup_ms_median": statistics.median(cache_hit_continuity_ms) if cache_hit_continuity_ms else None,
        "fabric_cache_lookup_ms_median": statistics.median(cache_lookup_ms) if cache_lookup_ms else None,
        "fabric_near_lookup_ms_median": statistics.median(near_lookup_ms) if near_lookup_ms else None,
        "fabric_context_compile_ms_median": statistics.median(context_compile_ms) if context_compile_ms else None,
        "near_candidate_requests": near_candidate_requests,
        "near_best_score_median": statistics.median(near_scores) if near_scores else None,
        "answer_basis_requests": answer_basis_requests,
        "answer_basis_tokens_est": answer_basis_tokens,
        "continuity_context_requests": continuity_context_requests,
        "expectation_checked": len(expectation_checked),
        "expectation_passed": expectation_passed,
        "expectation_pass_rate": (expectation_passed / len(expectation_checked)) if expectation_checked else None,
        "backend_prompt_tokens_per_second": (
            prompt_tokens / (prompt_ms_sum / 1000.0) if prompt_ms_sum > 0 and prompt_tokens > 0 else None
        ),
        "backend_decode_tokens_per_second": (
            decode_tokens / (decode_ms_sum / 1000.0) if decode_ms_sum > 0 and decode_tokens > 0 else None
        ),
    }


def compare(baseline: dict[str, Any], accelerated: dict[str, Any]) -> dict[str, Any]:
    baseline_total = float(baseline.get("total_ms_sum") or 0.0)
    accelerated_total = float(accelerated.get("total_ms_sum") or 0.0)
    saved = baseline_total - accelerated_total
    baseline_backend_calls = int(baseline.get("backend_calls") or 0)
    accelerated_backend_calls = int(accelerated.get("backend_calls") or 0)
    baseline_prompt_tokens = int(baseline.get("backend_prompt_tokens") or 0)
    accelerated_prompt_tokens = int(accelerated.get("backend_prompt_tokens") or 0)
    return {
        "baseline_requests": baseline.get("requests", 0),
        "accelerated_requests": accelerated.get("requests", 0),
        "baseline_total_ms": baseline_total,
        "accelerated_total_ms": accelerated_total,
        "wall_request_ms_saved": saved,
        # Legacy key retained for old consumers. This is request-wall time, not GPU time.
        "wall_compute_ms_saved": saved,
        "wall_compute_fraction_saved": (saved / baseline_total) if baseline_total > 0 else 0.0,
        "accelerated_cache_hits": accelerated.get("cache_hits", 0),
        "accelerated_cache_hit_rate": accelerated.get("cache_hit_rate", 0.0),
        "baseline_backend_calls": baseline_backend_calls,
        "accelerated_backend_calls": accelerated_backend_calls,
        "backend_calls_avoided_vs_baseline": max(0, baseline_backend_calls - accelerated_backend_calls),
        "baseline_backend_prompt_tokens": baseline_prompt_tokens,
        "accelerated_backend_prompt_tokens": accelerated_prompt_tokens,
        "backend_prompt_tokens_avoided": max(0, baseline_prompt_tokens - accelerated_prompt_tokens),
    }



def compare_result_sets(
    baseline_results: Iterable[BenchmarkResult],
    accelerated_results: Iterable[BenchmarkResult],
) -> dict[str, Any]:
    baseline_values = list(baseline_results)
    accelerated_values = list(accelerated_results)
    baseline = summarize(baseline_values)
    accelerated = summarize(accelerated_values)
    result = compare(baseline, accelerated)

    baseline_observed = float(baseline.get("backend_observed_ms_sum") or 0.0)
    accelerated_observed = float(accelerated.get("backend_observed_ms_sum") or 0.0)
    observed_saved = baseline_observed - accelerated_observed
    baseline_decode_tokens = int(baseline.get("backend_decode_tokens") or 0)
    accelerated_decode_tokens = int(accelerated.get("backend_decode_tokens") or 0)
    result.update({
        "baseline_backend_observed_ms": baseline_observed,
        "accelerated_backend_observed_ms": accelerated_observed,
        "backend_observed_ms_saved": observed_saved,
        "backend_observed_fraction_saved": (observed_saved / baseline_observed) if baseline_observed > 0 else None,
        "baseline_backend_decode_tokens": baseline_decode_tokens,
        "accelerated_backend_decode_tokens": accelerated_decode_tokens,
        "backend_decode_tokens_avoided": max(0, baseline_decode_tokens - accelerated_decode_tokens),
    })

    baseline_by_request = _answers_by_request(baseline_values)
    accelerated_by_request = _answers_by_request(accelerated_values)
    common = sorted(set(baseline_by_request) & set(accelerated_by_request))
    cross_matches = 0
    cross_comparable = 0
    for key in common:
        left = next((value for value in baseline_by_request[key] if value), None)
        right = next((value for value in accelerated_by_request[key] if value), None)
        if left is None or right is None:
            continue
        cross_comparable += 1
        if left == right:
            cross_matches += 1

    accelerated_consistent = 0
    accelerated_comparable = 0
    for values in accelerated_by_request.values():
        present = [value for value in values if value]
        if len(present) < 2:
            continue
        accelerated_comparable += 1
        if len(set(present)) == 1:
            accelerated_consistent += 1

    result.update({
        "unique_requests_compared": cross_comparable,
        "cross_arm_exact_answer_matches": cross_matches,
        "cross_arm_exact_answer_rate": (cross_matches / cross_comparable) if cross_comparable else None,
        "accelerated_repeated_requests_checked": accelerated_comparable,
        "accelerated_internal_consistent": accelerated_consistent,
        "accelerated_internal_consistency_rate": (
            accelerated_consistent / accelerated_comparable if accelerated_comparable else None
        ),
    })
    return result


def _answers_by_request(results: Iterable[BenchmarkResult]) -> dict[str, list[str | None]]:
    grouped: dict[str, list[str | None]] = {}
    for item in results:
        if item.request_digest is None:
            continue
        grouped.setdefault(item.request_digest, []).append(item.answer_digest)
    return grouped


def _run_case(endpoint: str, case: BenchmarkCase, *, timeout: float) -> BenchmarkResult:
    parsed = urlsplit(endpoint if "://" in endpoint else f"http://{endpoint}")
    connection_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    body = json.dumps(case.body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    request_id = f"bench-{case.case_id}-{time.time_ns()}"
    request_digest = hashlib.sha256(body).hexdigest()
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "X-Request-ID": request_id,
        **case.headers,
    }
    start = time.perf_counter_ns()
    first_ns: int | None = None
    status = 0
    response_bytes = 0
    cache = None
    returned_request_id = None
    connection: http.client.HTTPConnection | None = None
    try:
        connection = connection_cls(parsed.hostname, parsed.port, timeout=timeout)
        base_path = parsed.path.rstrip("/")
        path = f"{base_path}{case.path}" if base_path else case.path
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        status = response.status
        cache = response.getheader("x-inference-fabric-cache")
        returned_request_id = response.getheader("x-inference-fabric-request-id")
        coalesced = (response.getheader("x-inference-fabric-coalesced") or "").lower() == "true"
        first = response.read(1)
        if first:
            first_ns = time.perf_counter_ns()
            response_bytes = 1
        rest = response.read()
        response_bytes += len(rest)
        payload = first + rest
        end = time.perf_counter_ns()
        response_content_type = response.getheader("content-type")
        timings = _extract_timings(payload, response_content_type)
        answer = _extract_answer(payload, response_content_type)
        answer_digest = hashlib.sha256(answer.encode("utf-8")).hexdigest() if answer is not None else None
        expectation_passed = _evaluate_expectation(answer, case)
        backend_called = (cache or "").upper() not in {"HIT", "COALESCED"}
        return BenchmarkResult(
            case_id=case.case_id,
            status=status,
            total_ms=(end - start) / 1_000_000.0,
            ttft_ms=((first_ns - start) / 1_000_000.0) if first_ns else None,
            response_bytes=response_bytes,
            cache=cache,
            request_id=returned_request_id or request_id,
            backend_called=backend_called,
            backend_prompt_ms=_number(timings.get("prompt_ms")) if backend_called else None,
            backend_prompt_tokens=_integer(timings.get("prompt_n")) if backend_called else None,
            backend_cache_tokens=_integer(timings.get("cache_n")) if backend_called else None,
            backend_decode_ms=_number(timings.get("predicted_ms")) if backend_called else None,
            backend_decode_tokens=_integer(timings.get("predicted_n")) if backend_called else None,
            request_digest=request_digest,
            answer_digest=answer_digest,
            answer_chars=len(answer) if answer is not None else None,
            coalesced=coalesced,
            category=case.category,
            expectation_passed=expectation_passed,
        )
    except Exception as exc:
        end = time.perf_counter_ns()
        return BenchmarkResult(
            case_id=case.case_id,
            status=status,
            total_ms=(end - start) / 1_000_000.0,
            ttft_ms=None,
            response_bytes=response_bytes,
            cache=cache,
            request_id=returned_request_id or request_id,
            error=str(exc)[:500],
            backend_called=None,
            request_digest=request_digest,
            category=case.category,
            expectation_passed=False if (case.expected_contains or case.expected_absent) else None,
        )
    finally:
        if connection is not None:
            connection.close()


def _evaluate_expectation(answer: str | None, case: BenchmarkCase) -> bool | None:
    if not case.expected_contains and not case.expected_absent:
        return None
    if answer is None:
        return False
    haystack = answer.casefold()
    if any(term.casefold() not in haystack for term in case.expected_contains):
        return False
    if any(term.casefold() in haystack for term in case.expected_absent):
        return False
    return True


def _extract_timings(payload: bytes, content_type: str | None) -> dict[str, Any]:
    text = payload.decode("utf-8", errors="replace")
    if "text/event-stream" in (content_type or "").lower() or text.lstrip().startswith("data:"):
        last: dict[str, Any] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            timings = event.get("timings") if isinstance(event, dict) else None
            if isinstance(timings, dict):
                last = timings
        return last
    try:
        payload_json = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload_json, dict):
        return {}
    timings = payload_json.get("timings")
    return timings if isinstance(timings, dict) else {}



def _extract_answer(payload: bytes, content_type: str | None) -> str | None:
    text = payload.decode("utf-8", errors="replace")
    if "text/event-stream" in (content_type or "").lower() or text.lstrip().startswith("data:"):
        parts: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            first = choices[0]
            if not isinstance(first, dict):
                continue
            delta = first.get("delta")
            if not isinstance(delta, dict):
                continue
            content = delta.get("content")
            if isinstance(content, str):
                parts.append(content)
        return "".join(parts) if parts else None
    try:
        payload_json = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload_json, dict):
        return None
    choices = payload_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
    content = first.get("text")
    return content if isinstance(content, str) else None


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


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
