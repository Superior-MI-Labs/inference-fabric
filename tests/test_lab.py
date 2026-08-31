from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from inference_fabric.lab import (
    BenchmarkResult,
    compare,
    compare_result_sets,
    generate_study_suite,
    generate_duplicate_burst_suite,
    generate_cold_suite,
    generate_paraphrase_suite,
    generate_mixed_workload,
    diagnose_ab_report,
    enrich_with_fabric_traces,
    read_cases,
    read_results,
    replay_cases,
    run_ab_benchmark,
    run_live_benchmark,
    run_mixed_benchmark,
    summarize,
    write_cases,
    write_results,
)
from inference_fabric.paths import FabricPaths
from inference_fabric.storage import Database
from inference_fabric.contracts import RequestTrace


class _ReplayHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        self.rfile.read(length)
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Inference-Fabric-Cache", "MISS")
        self.end_headers()
        self.wfile.write(body)


class _ABHandler(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, format, *args):
        return

    def do_POST(self):
        type(self).calls += 1
        length = int(self.headers.get("content-length", "0"))
        request = json.loads(self.rfile.read(length))
        prompt = request.get("messages", [{}])[-1].get("content", "")
        payload = {
            "choices": [{"message": {"content": f"answer:{prompt}"}}],
            "timings": {
                "prompt_n": 10,
                "cache_n": 0,
                "prompt_ms": 5.0,
                "predicted_n": 4,
                "predicted_ms": 10.0,
            },
        }
        body = json.dumps(payload, sort_keys=True).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _BurstHandler(BaseHTTPRequestHandler):
    calls = 0
    lock = threading.Lock()

    def log_message(self, format, *args):
        return

    def do_POST(self):
        with type(self).lock:
            type(self).calls += 1
        length = int(self.headers.get("content-length", "0"))
        self.rfile.read(length)
        import time
        time.sleep(0.08)
        payload = {
            "choices": [{"message": {"content": "same-burst-answer"}}],
            "timings": {
                "prompt_n": 12, "cache_n": 0, "prompt_ms": 6.0,
                "predicted_n": 4, "predicted_ms": 12.0,
            },
        }
        body = json.dumps(payload, sort_keys=True).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _MixedHandler(BaseHTTPRequestHandler):
    calls = 0
    lock = threading.Lock()

    def log_message(self, format, *args):
        return

    def do_POST(self):
        import re
        import time
        with type(self).lock:
            type(self).calls += 1
        length = int(self.headers.get("content-length", "0"))
        request = json.loads(self.rfile.read(length))
        messages = request.get("messages") or []
        joined = "\n".join(str(message.get("content", "")) for message in messages if isinstance(message, dict))
        user = next((str(message.get("content", "")) for message in reversed(messages) if isinstance(message, dict) and message.get("role") == "user"), "")
        matches = re.findall(r"[A-Z]+-[A-Z]+-\d+(?:-\d+)?", joined)
        if "launch phrase" in user.lower():
            answer = matches[0] if matches else "UNKNOWN"
        else:
            answer = f"answer:{user}"
        # Make the duplicate-burst phase long enough for single-flight waiters to overlap.
        if user.startswith("In two sentences, explain"):
            time.sleep(0.02)
        payload = {
            "choices": [{"message": {"content": answer}}],
            "timings": {
                "prompt_n": 12,
                "cache_n": 0,
                "prompt_ms": 3.0,
                "predicted_n": 6,
                "predicted_ms": 8.0,
            },
        }
        body = json.dumps(payload, sort_keys=True).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class LabTests(unittest.TestCase):

    def test_mixed_quick_workload_is_exactly_100_and_has_realistic_categories(self):
        workload = generate_mixed_workload(
            mode="quick",
            model="mock-model",
            tenant="mixed-test",
            max_tokens=32,
            cache_prompt=False,
            workers=4,
            burst_workers=8,
            seed=17,
        )
        self.assertEqual(workload.requests_per_arm, 100)
        self.assertEqual(sum(workload.mix.values()), 100)
        self.assertEqual(workload.mix["novel"], 35)
        self.assertEqual(workload.mix["exact"], 20)
        self.assertEqual(workload.mix["paraphrase"], 15)
        self.assertEqual(workload.mix["conversation"], 10)
        self.assertEqual(workload.mix["continuity"], 5)
        self.assertEqual(workload.mix["burst"], 15)
        self.assertEqual(workload.designed_reuse_opportunities, 24)
        self.assertTrue(workload.continuity_records)

    def test_mixed_benchmark_avoids_designed_duplicates_and_passes_continuity_guard(self):
        _MixedHandler.calls = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MixedHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = FabricPaths(root / "config", root / "data", root / "cache")
                report = run_mixed_benchmark(
                    backend_url=f"http://{host}:{port}",
                    paths=paths,
                    model="mock-model",
                    mode="quick",
                    backend_cache_mode="isolated",
                    timeout=5.0,
                    max_tokens=32,
                    workers=4,
                    burst_workers=5,
                    seed=17,
                )
                self.assertEqual(report.requests_per_arm, 100)
                self.assertEqual(report.direct_summary["backend_calls"], 100)
                self.assertEqual(report.fabric_summary["backend_calls"], 76)
                self.assertEqual(report.comparison["backend_calls_avoided_vs_baseline"], 24)
                self.assertEqual(
                    report.fabric_summary["cache_hits"] + report.fabric_summary["coalesced_hits"],
                    24,
                )
                self.assertGreaterEqual(report.fabric_summary["coalesced_hits"], 12)
                self.assertEqual(report.categories["continuity"]["fabric"]["expectation_pass_rate"], 1.0)
                self.assertTrue(report.correctness["passed"])
                self.assertTrue((Path(report.run_dir) / "report.json").exists())
                self.assertTrue((Path(report.run_dir) / "report.md").exists())
                self.assertEqual(_MixedHandler.calls, 176)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cold_suite_has_no_exact_duplicate_requests(self):
        cases = generate_cold_suite(count=4, cache_prompt=False)
        bodies = [json.dumps(case.body, sort_keys=True) for case in cases]
        self.assertEqual(len(bodies), len(set(bodies)))
        self.assertTrue(all(case.body.get("cache_prompt") is False for case in cases))

    def test_paraphrase_suite_has_unique_bodies_and_related_pairs(self):
        cases = generate_paraphrase_suite(pairs=2, cache_prompt=False)
        self.assertEqual(len(cases), 4)
        bodies = [json.dumps(case.body, sort_keys=True) for case in cases]
        self.assertEqual(len(bodies), len(set(bodies)))
        self.assertIn("mitosis", cases[0].body["messages"][-1]["content"].lower())
        self.assertIn("mitosis", cases[1].body["messages"][-1]["content"].lower())

    def test_paraphrase_profile_exposes_near_and_answer_basis_metrics(self):
        _ABHandler.calls = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ABHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = FabricPaths(root / "config", root / "data", root / "cache")
                report = run_ab_benchmark(
                    backend_url=f"http://{host}:{port}",
                    paths=paths,
                    model="Qwen3-30B-A3B",
                    users=2,
                    repeats=1,
                    workers=1,
                    timeout=2.0,
                    max_tokens=16,
                    profile="paraphrase",
                    cache_prompt=False,
                )
                self.assertEqual(report.fabric_summary["cache_hits"], 0)
                self.assertGreaterEqual(report.fabric_summary["near_candidate_requests"], 1)
                self.assertGreaterEqual(report.fabric_summary["answer_basis_requests"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_live_quick_matrix_measures_safe_reuse_and_cold_overhead(self):
        _ABHandler.calls = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ABHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = FabricPaths(root / "config", root / "data", root / "cache")
                report = run_live_benchmark(
                    backend_url=f"http://{host}:{port}",
                    paths=paths,
                    model="Qwen3-30B-A3B",
                    mode="quick",
                    backend_cache_mode="isolated",
                    timeout=3.0,
                    qualify=False,
                )
                self.assertTrue(report.totals["safe_profiles_passed"])
                self.assertEqual(report.totals["backend_calls_avoided"], 5)
                self.assertGreaterEqual(report.totals["paraphrase_answer_basis_requests"], 1)
                self.assertTrue((Path(report.run_dir) / "report.json").exists())
                self.assertTrue(all(
                    profile["cache_prompt"] is False
                    for profile in report.profiles.values()
                ))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_study_suite_is_deterministic_and_explicitly_shared(self):
        cases = generate_study_suite(users=2, repeats=1)
        self.assertEqual(len(cases), 16)
        self.assertEqual(cases[0].headers["X-Inference-Fabric-Reuse-Scope"], "tenant")
        self.assertEqual(cases[0].body["temperature"], 0)

    def test_case_and_result_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases_path = Path(tmp) / "cases.jsonl"
            results_path = Path(tmp) / "results.jsonl"
            cases = generate_study_suite(users=1, repeats=1)
            write_cases(cases_path, cases)
            self.assertEqual(read_cases(cases_path), cases)
            results = [BenchmarkResult("a", 200, 10.0, 2.0, 100, "HIT", "r1")]
            write_results(results_path, results)
            self.assertEqual(read_results(results_path), results)

    def test_replay_executes_cases_against_http_endpoint(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ReplayHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            case = generate_study_suite(users=1, repeats=1)[:1]
            results = replay_cases(f"http://{host}:{port}", case, timeout=2.0)
            self.assertEqual(results[0].status, 200)
            self.assertEqual(results[0].cache, "MISS")
            self.assertIsNone(results[0].error)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_replay_extracts_backend_timings(self):
        class TimedHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return
            def do_POST(self):
                length = int(self.headers.get("content-length", "0"))
                self.rfile.read(length)
                payload = {
                    "choices": [{"message": {"content": "ok"}}],
                    "timings": {
                        "prompt_n": 20, "cache_n": 5, "prompt_ms": 10.0,
                        "predicted_n": 4, "predicted_ms": 20.0,
                    },
                }
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), TimedHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            result = replay_cases(f"http://{host}:{port}", generate_study_suite(users=1, repeats=1)[:1], timeout=2.0)[0]
            self.assertTrue(result.backend_called)
            self.assertEqual(result.backend_prompt_tokens, 20)
            self.assertEqual(result.backend_cache_tokens, 5)
            self.assertEqual(result.backend_decode_tokens, 4)
            summary = summarize([result])
            self.assertEqual(summary["backend_calls"], 1)
            self.assertEqual(summary["backend_prompt_tokens"], 20)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cache_hit_does_not_count_cached_source_timings_as_backend_work(self):
        result = BenchmarkResult(
            "hit", 200, 1.0, 0.5, 100, "HIT", "r1",
            backend_called=False, backend_prompt_ms=None, backend_prompt_tokens=None,
        )
        summary = summarize([result])
        self.assertEqual(summary["backend_calls"], 0)
        self.assertEqual(summary["backend_calls_avoided"], 1)
        self.assertEqual(summary["backend_prompt_tokens"], 0)

    def test_summary_and_compare_measure_saved_work(self):
        baseline = summarize([
            BenchmarkResult("a", 200, 100.0, 20.0, 100, None, "a"),
            BenchmarkResult("b", 200, 100.0, 20.0, 100, None, "b"),
        ])
        accelerated = summarize([
            BenchmarkResult("a", 200, 100.0, 20.0, 100, "MISS", "a"),
            BenchmarkResult("b", 200, 2.0, 1.0, 100, "HIT", "b"),
        ])
        result = compare(baseline, accelerated)
        self.assertEqual(result["wall_compute_ms_saved"], 98.0)
        self.assertEqual(result["accelerated_cache_hits"], 1)


    def test_result_set_comparison_checks_answer_consistency_and_backend_work(self):
        baseline = [
            BenchmarkResult(
                "a", 200, 100.0, 20.0, 100, None, "a",
                backend_called=True, backend_prompt_ms=10.0, backend_prompt_tokens=20,
                backend_decode_ms=20.0, backend_decode_tokens=4,
                request_digest="req", answer_digest="same",
            ),
            BenchmarkResult(
                "b", 200, 100.0, 20.0, 100, None, "b",
                backend_called=True, backend_prompt_ms=10.0, backend_prompt_tokens=20,
                backend_decode_ms=20.0, backend_decode_tokens=4,
                request_digest="req", answer_digest="same",
            ),
        ]
        accelerated = [
            BenchmarkResult(
                "a", 200, 100.0, 20.0, 100, "MISS", "a",
                backend_called=True, backend_prompt_ms=10.0, backend_prompt_tokens=20,
                backend_decode_ms=20.0, backend_decode_tokens=4,
                request_digest="req", answer_digest="same",
            ),
            BenchmarkResult(
                "b", 200, 2.0, 1.0, 100, "HIT", "b",
                backend_called=False, request_digest="req", answer_digest="same",
            ),
        ]
        result = compare_result_sets(baseline, accelerated)
        self.assertEqual(result["backend_calls_avoided_vs_baseline"], 1)
        self.assertEqual(result["backend_decode_tokens_avoided"], 4)
        self.assertEqual(result["cross_arm_exact_answer_rate"], 1.0)
        self.assertEqual(result["accelerated_internal_consistency_rate"], 1.0)

    def test_ab_benchmark_isolated_exact_profile_avoids_repeated_backend_calls(self):
        _ABHandler.calls = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ABHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = FabricPaths(root / "config", root / "data", root / "cache")
                report = run_ab_benchmark(
                    backend_url=f"http://{host}:{port}",
                    paths=paths,
                    model="Qwen3-30B-A3B",
                    users=2,
                    repeats=1,
                    workers=1,
                    timeout=2.0,
                    max_tokens=16,
                    profile="exact",
                )
                self.assertEqual(report.direct_summary["backend_calls"], 16)
                self.assertEqual(report.fabric_summary["backend_calls"], 8)
                self.assertEqual(report.fabric_summary["cache_hits"], 8)
                self.assertEqual(report.comparison["backend_calls_avoided_vs_baseline"], 8)
                self.assertEqual(report.comparison["cross_arm_exact_answer_rate"], 1.0)
                self.assertEqual(report.comparison["accelerated_internal_consistency_rate"], 1.0)
                self.assertTrue((Path(report.run_dir) / "report.json").exists())
                self.assertEqual(_ABHandler.calls, 24)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


    def test_duplicate_burst_suite_is_one_shared_request_shape(self):
        cases = generate_duplicate_burst_suite(clients=8)
        self.assertEqual(len(cases), 8)
        self.assertEqual(len({json.dumps(case.body, sort_keys=True) for case in cases}), 1)
        self.assertTrue(all(case.headers["X-Inference-Fabric-Reuse-Scope"] == "tenant" for case in cases))

    def test_concurrent_ab_profile_collapses_inflight_duplicates(self):
        _BurstHandler.calls = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), _BurstHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = FabricPaths(root / "config", root / "data", root / "cache")
                report = run_ab_benchmark(
                    backend_url=f"http://{host}:{port}",
                    paths=paths,
                    model="Qwen3-30B-A3B",
                    users=8,
                    repeats=1,
                    workers=8,
                    timeout=3.0,
                    max_tokens=16,
                    profile="concurrent",
                )
                self.assertEqual(report.direct_summary["backend_calls"], 8)
                self.assertEqual(report.fabric_summary["backend_calls"], 1)
                self.assertEqual(
                    report.fabric_summary["cache_hits"] + report.fabric_summary["coalesced_hits"],
                    7,
                )
                self.assertGreaterEqual(report.fabric_summary["coalesced_hits"], 1)
                self.assertEqual(report.comparison["backend_calls_avoided_vs_baseline"], 7)
                self.assertEqual(report.comparison["cross_arm_exact_answer_rate"], 1.0)
                self.assertEqual(_BurstHandler.calls, 9)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_diagnosis_prioritizes_correctness_and_marks_concurrency_unmeasured(self):
        report = {
            "profile": "exact",
            "direct_summary": {"failed": 0, "backend_call_total_ms_median": 100.0},
            "fabric_summary": {"failed": 0, "backend_calls": 4, "cache_hits": 4, "backend_call_total_ms_median": 102.0},
            "comparison": {
                "backend_calls_avoided_vs_baseline": 4,
                "cross_arm_exact_answer_rate": 1.0,
            },
        }
        diagnosis = diagnose_ab_report(report)
        self.assertEqual(diagnosis["first_issue"]["kind"], "concurrency")
        self.assertEqual(diagnosis["first_issue"]["status"], "unmeasured")

    def test_diagnosis_flags_answer_mismatch_before_speed(self):
        report = {
            "profile": "concurrent",
            "direct_summary": {"failed": 0},
            "fabric_summary": {"failed": 0, "backend_calls": 1, "unique_requests": 1, "coalesced_hits": 7},
            "comparison": {
                "backend_calls_avoided_vs_baseline": 7,
                "cross_arm_exact_answer_rate": 0.75,
            },
        }
        diagnosis = diagnose_ab_report(report)
        self.assertEqual(diagnosis["first_issue"]["kind"], "correctness")
        self.assertEqual(diagnosis["first_issue"]["status"], "blocker")

    def test_trace_enrichment_and_summary_expose_fabric_prework(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            db.save_trace(
                RequestTrace(
                    request_id="r-trace",
                    events=(),
                    counters={
                        "continuity_revision_ms": 0.2,
                        "continuity_lookup_ms": 0.0,
                        "cache_lookup_ms": 0.5,
                    },
                    labels={"reuse": "exact_hit"},
                ),
                created_at="2026-08-31T00:00:00+00:00",
            )
            values = [BenchmarkResult("a", 200, 1.0, 0.5, 10, "HIT", "r-trace", backend_called=False)]
            enriched = enrich_with_fabric_traces(values, db)
            self.assertEqual(enriched[0].fabric_continuity_lookup_ms, 0.0)
            summary = summarize(enriched)
            self.assertEqual(summary["cache_hit_continuity_lookup_ms_median"], 0.0)
            self.assertEqual(summary["fabric_continuity_revision_ms_median"], 0.2)

    def test_diagnosis_flags_full_continuity_work_on_cache_hits(self):
        report = {
            "profile": "concurrent",
            "direct_summary": {"failed": 0},
            "fabric_summary": {
                "failed": 0, "backend_calls": 1, "unique_requests": 1,
                "coalesced_hits": 7, "cache_hits": 7,
                "cache_hit_continuity_lookup_ms_median": 12.0,
                "fabric_continuity_revision_ms_median": 0.2,
            },
            "comparison": {
                "backend_calls_avoided_vs_baseline": 7,
                "cross_arm_exact_answer_rate": 1.0,
            },
        }
        diagnosis = diagnose_ab_report(report)
        self.assertEqual(diagnosis["first_issue"]["kind"], "cache_hit_prework")
        self.assertEqual(diagnosis["first_issue"]["status"], "bottleneck")

    def test_diagnosis_flags_slow_near_lookup(self):
        report = {
            "profile": "full",
            "direct_summary": {"failed": 0, "backend_call_total_ms_median": 100.0},
            "fabric_summary": {
                "failed": 0,
                "backend_calls": 8,
                "cache_hits": 0,
                "backend_call_total_ms_median": 102.0,
                "fabric_near_lookup_ms_median": 18.0,
            },
            "comparison": {
                "backend_calls_avoided_vs_baseline": 0,
                "cross_arm_exact_answer_rate": 1.0,
            },
        }
        diagnosis = diagnose_ab_report(report)
        kinds = {item["kind"]: item for item in diagnosis["findings"]}
        self.assertEqual(kinds["near_lookup"]["status"], "bottleneck")
        self.assertIn("feature-index-first", kinds["near_lookup"]["action"])


if __name__ == "__main__":
    unittest.main()
