import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from inference_fabric.gateway import GatewayConfig, InferenceGateway
from inference_fabric.contracts import ContinuityRecord
from inference_fabric.paths import get_paths
from inference_fabric.storage import Database


class _BackendHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    last_body = None
    last_headers = None
    post_count = 0

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/v1/models":
            self._json(200, {"data": [{"id": "Qwen3-30B-A3B"}]})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        type(self).post_count += 1
        length = int(self.headers.get("content-length", "0"))
        body = self.rfile.read(length)
        type(self).last_body = body
        type(self).last_headers = dict(self.headers.items())
        payload = json.loads(body)
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        if payload.get("stream") is True:
            chunks = [
                b'data: {"choices":[{"delta":{"content":"HELLO"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":" WORLD"}}]}\n\n',
                b'data: [DONE]\n\n',
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                time.sleep(0.005)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        self._json(
            200,
            {
                "id": "chatcmpl-test",
                "created": 123,
                "choices": [{"message": {"role": "assistant", "content": "HELLO WORLD"}}],
                "timings": {"prompt_n": 10, "prompt_ms": 50.0, "predicted_n": 2, "predicted_ms": 20.0},
            },
        )

    def _json(self, status, payload):
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()


class GatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = ThreadingHTTPServer(("127.0.0.1", 0), _BackendHandler)
        cls.backend.daemon_threads = True
        cls.backend_thread = threading.Thread(target=cls.backend.serve_forever, daemon=True)
        cls.backend_thread.start()
        host, port = cls.backend.server_address
        cls.backend_url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.backend.shutdown()
        cls.backend.server_close()
        cls.backend_thread.join(timeout=2)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"HOME": self.tmp.name}, clear=True)
        self.env.start()
        _BackendHandler.post_count = 0
        self.paths = get_paths()
        self.paths.ensure()
        self.gateway = InferenceGateway(
            GatewayConfig(backend_url=self.backend_url, port=0, timeout=2.0),
            self.paths,
        )
        self.server = self.gateway.make_server()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.gateway_host = host
        self.gateway_port = port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.env.stop()
        self.tmp.cleanup()

    def test_non_streaming_body_passes_through_unchanged(self):
        body = json.dumps(
            {
                "model": "Qwen3-30B-A3B",
                "messages": [{"role": "user", "content": "exact body please"}],
                "temperature": 0.17,
            },
            separators=(",", ":"),
        ).encode()
        response, payload = self._request(body, request_id="req_nonstream")
        self.assertEqual(response.status, 200)
        self.assertEqual(_BackendHandler.last_body, body)
        self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "HELLO WORLD")
        self.assertEqual(response.getheader("x-inference-fabric-request-id"), "req_nonstream")

        trace = self._wait_for_trace("req_nonstream")
        self.assertIsNotNone(trace)
        self.assertEqual(trace["trace"]["labels"]["model"], "Qwen3-30B-A3B")
        self.assertEqual(trace["trace"]["labels"]["stream"], "false")
        self.assertNotIn("exact body please", json.dumps(trace))
        self.assertGreater(trace["trace"]["counters"]["total_ms"], 0)

    def test_streaming_sse_passes_through_and_records_ttft(self):
        body = json.dumps(
            {
                "model": "Qwen3-30B-A3B",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": True,
            },
            separators=(",", ":"),
        ).encode()
        response, payload = self._request(body, request_id="req_stream")
        self.assertEqual(response.status, 200)
        self.assertIn(b'"content":"HELLO"', payload)
        self.assertIn(b'"content":" WORLD"', payload)
        self.assertTrue(payload.endswith(b"data: [DONE]\n\n"))

        trace = self._wait_for_trace("req_stream")
        counters = trace["trace"]["counters"]
        self.assertEqual(trace["trace"]["labels"]["stream"], "true")
        self.assertIn("ttft_ms", counters)
        self.assertGreater(counters["ttft_ms"], 0)
        self.assertGreaterEqual(counters["total_ms"], counters["ttft_ms"])
        self.assertEqual(counters["response_bytes"], len(payload))


    def test_exact_request_reuses_completed_response(self):
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "same question"}],
            "temperature": 0,
        }).encode()
        first, first_payload = self._request(body, request_id="req_cache_1")
        second, second_payload = self._request(body, request_id="req_cache_2")
        self.assertEqual(first.status, 200)
        self.assertEqual(second.status, 200)
        first_json = json.loads(first_payload)
        second_json = json.loads(second_payload)
        self.assertEqual(first_json["choices"], second_json["choices"])
        self.assertNotEqual(first_json["id"], second_json["id"])
        self.assertTrue(second_json["id"].startswith("chatcmpl-fabric-"))
        self.assertNotEqual(second_json["created"], 123)
        self.assertNotIn("timings", second_json)
        self.assertEqual(_BackendHandler.post_count, 1)
        self.assertEqual(first.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "HIT")
        self.assertTrue(second.getheader("x-inference-fabric-source-computation").startswith("exact:"))
        trace = self._wait_for_trace("req_cache_2")
        self.assertEqual(trace["trace"]["labels"]["reuse"], "exact_hit")
        self.assertEqual(trace["trace"]["counters"]["backend_calls_avoided"], 1)

    def test_json_key_order_does_not_change_exact_identity(self):
        first_body = b'{"model":"Qwen3-30B-A3B","messages":[{"role":"user","content":"canonical"}],"temperature":0}'
        second_body = b'{"temperature":0,"messages":[{"content":"canonical","role":"user"}],"model":"Qwen3-30B-A3B"}'
        self._request(first_body, request_id="req_canonical_1")
        response, _ = self._request(second_body, request_id="req_canonical_2")
        self.assertEqual(response.getheader("x-inference-fabric-cache"), "HIT")
        self.assertEqual(_BackendHandler.post_count, 1)

    def test_user_scope_isolated_by_default(self):
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "private exact"}],
            "temperature": 0,
        }).encode()
        self._request(body, request_id="req_user_1", extra_headers={"X-Inference-Fabric-User": "alice"})
        second, _ = self._request(body, request_id="req_user_2", extra_headers={"X-Inference-Fabric-User": "bob"})
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(_BackendHandler.post_count, 2)

    def test_global_scope_can_reuse_across_users_when_explicit(self):
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "public exact"}],
            "temperature": 0,
        }).encode()
        shared = {"X-Inference-Fabric-Reuse-Scope": "local"}
        self._request(body, request_id="req_global_1", extra_headers={**shared, "X-Inference-Fabric-User": "alice"})
        second, _ = self._request(body, request_id="req_global_2", extra_headers={**shared, "X-Inference-Fabric-User": "bob"})
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "HIT")
        self.assertEqual(_BackendHandler.post_count, 1)

    def test_safe_policy_does_not_memoize_sampled_request(self):
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "sample me twice"}],
        }).encode()
        first, _ = self._request(body, request_id="req_sampled_1")
        second, _ = self._request(body, request_id="req_sampled_2")
        self.assertEqual(first.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(_BackendHandler.post_count, 2)
        trace = self._wait_for_trace("req_sampled_2")
        self.assertEqual(trace["trace"]["labels"]["reuse"], "ineligible_sampling")

    def test_sampled_response_can_seed_near_candidate_without_avoiding_backend(self):
        first_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "What is mitosis?"}],
        }).encode()
        second_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "Can you explain what mitosis is?"}],
        }).encode()
        self._request(first_body, request_id="req_near_seed")
        second, _ = self._request(second_body, request_id="req_near_match")
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(_BackendHandler.post_count, 2)
        trace = self._wait_for_trace("req_near_match")
        self.assertGreaterEqual(trace["trace"]["counters"]["near_candidates"], 1)
        self.assertGreater(trace["trace"]["counters"]["near_best_score"], 0.30)
        self.assertEqual(trace["trace"]["counters"].get("backend_calls_avoided", 0), 0)

    def test_near_lookup_tolerates_typo_heavy_request(self):
        first_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "move my mouse to the top left please"}],
        }).encode()
        second_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "maove my mhouse to te thop lhaft please"}],
        }).encode()
        self._request(first_body, request_id="req_typo_seed")
        self._request(second_body, request_id="req_typo_match")
        trace = self._wait_for_trace("req_typo_match")
        self.assertGreaterEqual(trace["trace"]["counters"]["near_candidates"], 1)
        self.assertGreater(trace["trace"]["counters"]["near_best_score"], 0.35)
        self.assertEqual(_BackendHandler.post_count, 2)

    def test_answer_basis_is_off_by_default_but_near_candidate_is_still_observed(self):
        first_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [
                {"role": "system", "content": "biology tutor"},
                {"role": "user", "content": "What is mitosis?"},
            ],
        }).encode()
        second_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [
                {"role": "system", "content": "biology tutor"},
                {"role": "user", "content": "Can you explain what mitosis is?"},
            ],
        }).encode()
        self._request(first_body, request_id="req_basis_default_seed")
        self._request(second_body, request_id="req_basis_default_target")
        trace = self._wait_for_trace("req_basis_default_target")
        self.assertGreaterEqual(trace["trace"]["counters"]["near_candidates"], 1)
        self.assertEqual(trace["trace"]["labels"]["answer_basis"], "disabled")
        self.assertNotEqual(trace["trace"]["labels"].get("context"), "augmented")
        self.assertEqual(_BackendHandler.last_body, second_body)

    def test_context_compatible_near_candidate_becomes_answer_basis(self):
        first_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [
                {"role": "system", "content": "biology tutor"},
                {"role": "user", "content": "What is mitosis?"},
            ],
        }).encode()
        second_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [
                {"role": "system", "content": "biology tutor"},
                {"role": "user", "content": "Can you explain what mitosis is?"},
            ],
        }).encode()
        self._request(first_body, request_id="req_context_seed")
        self._request(
            second_body, request_id="req_context_match",
            extra_headers={"X-Inference-Fabric-Answer-Basis": "on"},
        )
        trace = self._wait_for_trace("req_context_match")
        self.assertEqual(trace["trace"]["labels"]["near_context_match"], "true")
        self.assertEqual(trace["trace"]["labels"]["context"], "augmented")
        self.assertEqual(trace["trace"]["counters"]["answer_basis_count"], 1)
        backend_payload = json.loads(_BackendHandler.last_body)
        self.assertEqual(backend_payload["messages"][0]["content"], "biology tutor")
        self.assertEqual(backend_payload["messages"][-1]["content"], "Can you explain what mitosis is?")
        self.assertIn("Inference Fabric reusable answer basis", backend_payload["messages"][-2]["content"])
        self.assertIn("HELLO WORLD", backend_payload["messages"][-2]["content"])

    def test_context_mismatch_does_not_inject_answer_basis(self):
        first_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [
                {"role": "system", "content": "biology tutor"},
                {"role": "user", "content": "What is mitosis?"},
            ],
        }).encode()
        second_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [
                {"role": "system", "content": "answer only as a pirate"},
                {"role": "user", "content": "Can you explain what mitosis is?"},
            ],
        }).encode()
        self._request(first_body, request_id="req_context_mismatch_seed")
        self._request(
            second_body, request_id="req_context_mismatch",
            extra_headers={"X-Inference-Fabric-Answer-Basis": "on"},
        )
        trace = self._wait_for_trace("req_context_mismatch")
        self.assertEqual(trace["trace"]["labels"]["near_context_match"], "false")
        self.assertNotEqual(trace["trace"]["labels"].get("context"), "augmented")
        self.assertEqual(_BackendHandler.last_body, second_body)


    def test_augmented_request_keeps_original_exact_cache_identity(self):
        seed = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "What is mitosis?"}],
            "temperature": 0,
        }).encode()
        target = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "Can you explain what mitosis is?"}],
            "temperature": 0,
        }).encode()
        self._request(seed, request_id="req_basis_identity_seed")
        opt_in = {"X-Inference-Fabric-Answer-Basis": "on"}
        second, second_payload = self._request(
            target, request_id="req_basis_identity_1", extra_headers=opt_in
        )
        third, third_payload = self._request(
            target, request_id="req_basis_identity_2", extra_headers=opt_in
        )
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(third.getheader("x-inference-fabric-cache"), "HIT")
        self.assertEqual(json.loads(second_payload)["choices"], json.loads(third_payload)["choices"])
        self.assertNotEqual(json.loads(second_payload)["id"], json.loads(third_payload)["id"])
        self.assertEqual(_BackendHandler.post_count, 2)
        trace = self._wait_for_trace("req_basis_identity_1")
        self.assertEqual(trace["trace"]["labels"]["context"], "augmented")
        self.assertNotIn("HELLO WORLD", json.dumps(trace))

    def test_near_lookup_does_not_cross_default_user_scope(self):
        first_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "What is cellular respiration?"}],
        }).encode()
        second_body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "Explain cellular respiration"}],
        }).encode()
        self._request(
            first_body,
            request_id="req_near_alice",
            extra_headers={"X-Inference-Fabric-User": "alice"},
        )
        self._request(
            second_body,
            request_id="req_near_bob",
            extra_headers={"X-Inference-Fabric-User": "bob"},
        )
        trace = self._wait_for_trace("req_near_bob")
        self.assertEqual(trace["trace"]["counters"]["near_candidates"], 0)

    def test_active_continuity_is_injected_into_backend_request(self):
        project = self.gateway.continuity_store.put(ContinuityRecord(
            record_id="project:ctx", kind="project", scope_key="user:local:default",
            title="Inference Accelerator", content="Primary backend is TQ3.",
        ))
        self.gateway.continuity_store.set_active_project(
            scope_key="user:local:default", project_id=project.record_id
        )
        self.gateway.continuity_store.put(ContinuityRecord(
            record_id="memory:ctx", kind="memory", scope_key="user:local:default",
            title="Backend decision", content="Keep Qwen3-30B-A3B on TQ3 for the first benchmark.",
            project_id=project.record_id, salience=0.9,
        ))
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "continue the TQ3 backend benchmark"}],
        }).encode()
        self._request(body, request_id="req_continuity")
        payload = json.loads(_BackendHandler.last_body)
        self.assertIn("project:ctx", payload["messages"][-2]["content"])
        trace = self._wait_for_trace("req_continuity")
        self.assertEqual(trace["trace"]["labels"]["context"], "augmented")
        self.assertEqual(trace["trace"]["labels"]["continuity_project"], "project:ctx")
        self.assertGreater(trace["trace"]["counters"]["continuity_context_count"], 0)

    def test_continuity_change_invalidates_exact_response_identity(self):
        project = self.gateway.continuity_store.put(ContinuityRecord(
            record_id="project:cachectx", kind="project", scope_key="user:local:default",
            title="Cache Context", content="Version one",
        ))
        self.gateway.continuity_store.set_active_project(
            scope_key="user:local:default", project_id=project.record_id
        )
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "what is our current state?"}],
            "temperature": 0,
        }).encode()
        self._request(body, request_id="req_ctx_cache_1")
        self.gateway.continuity_store.put(ContinuityRecord(
            record_id="checkpoint:cachectx", kind="checkpoint", scope_key="user:local:default",
            title="New state", content="Version two", project_id=project.record_id,
        ))
        second, _ = self._request(body, request_id="req_ctx_cache_2")
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(_BackendHandler.post_count, 2)


    def test_exact_hit_uses_revision_without_full_continuity_retrieval(self):
        project = self.gateway.continuity_store.put(ContinuityRecord(
            record_id="project:fast-hit", kind="project", scope_key="user:local:default",
            title="Fast Hit Project", content="Continuity state",
        ))
        self.gateway.continuity_store.set_active_project(
            scope_key="user:local:default", project_id=project.record_id
        )
        self.gateway.continuity_store.put(ContinuityRecord(
            record_id="memory:fast-hit", kind="memory", scope_key="user:local:default",
            title="Fast hit memory", content="A relevant remembered value.",
            project_id=project.record_id,
        ))
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "what is the remembered value?"}],
            "temperature": 0,
        }).encode()
        first, first_payload = self._request(body, request_id="req_fast_hit_1")
        self.assertEqual(first.getheader("x-inference-fabric-cache"), "MISS")

        original_retrieve = self.gateway.continuity_provider.retrieve
        calls = 0
        def counted_retrieve(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_retrieve(*args, **kwargs)
        self.gateway.continuity_provider.retrieve = counted_retrieve
        second, second_payload = self._request(body, request_id="req_fast_hit_2")
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "HIT")
        self.assertEqual(json.loads(first_payload)["choices"], json.loads(second_payload)["choices"])
        self.assertNotEqual(json.loads(first_payload)["id"], json.loads(second_payload)["id"])
        self.assertEqual(calls, 0)
        trace = self._wait_for_trace("req_fast_hit_2")
        self.assertEqual(trace["trace"]["counters"]["continuity_lookup_ms"], 0.0)
        self.assertGreaterEqual(trace["trace"]["counters"]["continuity_revision_ms"], 0.0)
        self.assertEqual(_BackendHandler.post_count, 1)

    def test_force_header_can_memoize_sampled_request_explicitly(self):
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "force sampled cache"}],
        }).encode()
        headers = {"X-Inference-Fabric-Cache": "force"}
        self._request(body, request_id="req_force_1", extra_headers=headers)
        second, _ = self._request(body, request_id="req_force_2", extra_headers=headers)
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "HIT")
        self.assertEqual(_BackendHandler.post_count, 1)

    def test_cache_off_neither_reads_nor_writes(self):
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "never cache"}],
            "temperature": 0,
        }).encode()
        headers = {"X-Inference-Fabric-Cache": "off"}
        first, _ = self._request(body, request_id="req_off_1", extra_headers=headers)
        second, _ = self._request(body, request_id="req_off_2", extra_headers=headers)
        self.assertEqual(first.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "MISS")
        self.assertEqual(_BackendHandler.post_count, 2)

    def test_streaming_response_can_be_replayed_from_exact_cache(self):
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "cached stream"}],
            "stream": True,
            "temperature": 0,
        }).encode()
        _, first_payload = self._request(body, request_id="req_stream_cache_1")
        second, second_payload = self._request(body, request_id="req_stream_cache_2")
        self.assertEqual(first_payload, second_payload)
        self.assertEqual(second.getheader("x-inference-fabric-cache"), "HIT")
        self.assertEqual(_BackendHandler.post_count, 1)


    def test_concurrent_identical_misses_collapse_to_one_backend_call(self):
        class SlowHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            calls = 0
            lock = threading.Lock()

            def log_message(self, format, *args):
                return

            def do_POST(self):
                with type(self).lock:
                    type(self).calls += 1
                length = int(self.headers.get("content-length", "0"))
                self.rfile.read(length)
                time.sleep(0.12)
                payload = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": "ONE COMPUTATION"}}]
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        backend = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
        backend.daemon_threads = True
        backend_thread = threading.Thread(target=backend.serve_forever, daemon=True)
        backend_thread.start()
        bh, bp = backend.server_address
        gateway = InferenceGateway(
            GatewayConfig(backend_url=f"http://{bh}:{bp}", port=0, timeout=2.0),
            self.paths,
        )
        server = gateway.make_server()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        gh, gp = server.server_address
        body = json.dumps({
            "model": "Qwen3-30B-A3B",
            "messages": [{"role": "user", "content": "same simultaneous question"}],
            "temperature": 0,
        }).encode()

        def request(index):
            connection = http.client.HTTPConnection(gh, gp, timeout=3)
            connection.request(
                "POST", "/v1/chat/completions", body=body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                    "X-Request-ID": f"req_burst_{index}",
                    "X-Inference-Fabric-Reuse-Scope": "tenant",
                    "X-Inference-Fabric-Tenant": "burst-test",
                },
            )
            response = connection.getresponse()
            payload = response.read()
            cache = response.getheader("x-inference-fabric-cache")
            coalesced = response.getheader("x-inference-fabric-coalesced")
            connection.close()
            return response.status, payload, cache, coalesced

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(request, range(8)))
            self.assertEqual(SlowHandler.calls, 1)
            self.assertTrue(all(item[0] == 200 for item in results))
            contents = {json.loads(item[1])["choices"][0]["message"]["content"] for item in results}
            self.assertEqual(contents, {"ONE COMPUTATION"})
            self.assertEqual(sum(1 for item in results if item[2] == "MISS"), 1)
            self.assertEqual(sum(1 for item in results if item[2] in {"HIT", "COALESCED"}), 7)
            self.assertGreaterEqual(sum(1 for item in results if item[2] == "COALESCED"), 1)
            traces = [self._wait_for_trace(f"req_burst_{i}") for i in range(8)]
            reuse_labels = [t["trace"]["labels"].get("reuse") for t in traces]
            # Followers may either wait on the in-flight leader or arrive just
            # after it commits and take the normal exact-hit fast path. Both
            # are correct reuse outcomes; the invariant is one backend call.
            self.assertEqual(sum(1 for value in reuse_labels if value in {"exact_coalesced", "exact_hit"}), 7)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            backend.shutdown()
            backend.server_close()
            backend_thread.join(timeout=2)

    def test_get_is_transparently_forwarded(self):
        connection = http.client.HTTPConnection(self.gateway_host, self.gateway_port, timeout=2)
        connection.request("GET", "/v1/models", headers={"X-Request-ID": "req_models"})
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(payload)["data"][0]["id"], "Qwen3-30B-A3B")
        self.assertIsNotNone(self._wait_for_trace("req_models"))

    def test_fabric_health_does_not_hit_backend(self):
        connection = http.client.HTTPConnection(self.gateway_host, self.gateway_port, timeout=2)
        connection.request("GET", "/fabric/health")
        response = connection.getresponse()
        payload = json.loads(response.read())
        connection.close()
        self.assertEqual(response.status, 200)
        self.assertEqual(payload["backend"], self.backend_url)


    def _wait_for_trace(self, request_id, timeout=1.0):
        db = Database(self.paths.database)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            trace = db.get_trace(request_id)
            if trace is not None:
                return trace
            time.sleep(0.005)
        return None

    def _request(self, body, *, request_id, extra_headers=None):
        connection = http.client.HTTPConnection(self.gateway_host, self.gateway_port, timeout=3)
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
            "X-Request-ID": request_id,
        }
        headers.update(extra_headers or {})
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers=headers,
        )
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response, payload


if __name__ == "__main__":
    unittest.main()
