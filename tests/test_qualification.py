from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from inference_fabric.lab import qualify_backend, summarize_qualification


class _QualificationHandler(BaseHTTPRequestHandler):
    requests_seen = 0
    prefix_seen = 0

    def log_message(self, format, *args):
        return

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            return self._json(200, {"status": "ok"})
        if path == "/v1/models":
            return self._json(200, {"data": [{"id": "Qwen3-30B-A3B", "status": {"value": "loaded"}}]})
        if path == "/props":
            return self._json(200, {
                "default_generation_settings": {"n_ctx": 32768, "speculative": False},
                "total_slots": 1,
                "model_path": "/models/Qwen3-30B-A3B.gguf",
                "build_info": "tq3-live-test",
            })
        if path == "/slots":
            return self._json(200, [{"id": 0, "n_ctx": 32768}])
        if path == "/metrics":
            return self._json(501, {"error": "disabled"})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("content-length", "0"))
        request = json.loads(self.rfile.read(length))
        prompt = request["messages"][-1]["content"]
        type(self).requests_seen += 1
        if "prefix reuse" in prompt.lower():
            type(self).prefix_seen += 1
            if type(self).prefix_seen == 1:
                prompt_n, cache_n, prompt_ms = 50, 0, 10.0
            else:
                prompt_n, cache_n, prompt_ms = 2, 48, 1.0
            content = "PREFIX_OK"
        elif "WARM_OK" in prompt:
            prompt_n, cache_n, prompt_ms = 8, 0, 2.0
            content = "WARM_OK"
        else:
            prompt_n, cache_n, prompt_ms = 12, 3, 3.0
            content = "OK"
        timings = {
            "prompt_n": prompt_n,
            "cache_n": cache_n,
            "prompt_ms": prompt_ms,
            "predicted_n": 2,
            "predicted_ms": 4.0,
        }
        body = (
            f'data: {json.dumps({"choices": [{"delta": {"content": content}}]})}\n\n'
            f'data: {json.dumps({"choices": [{"delta": {}}], "timings": timings})}\n\n'
            'data: [DONE]\n\n'
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class QualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _QualificationHandler.requests_seen = 0
        _QualificationHandler.prefix_seen = 0
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _QualificationHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_live_qualification_observes_prefix_reuse_and_baseline(self):
        report = qualify_backend(self.url, backend_hint="tq3", timeout=2.0)
        self.assertEqual(report.model_id, "Qwen3-30B-A3B")
        self.assertEqual(report.backend_variant, "tq3")
        self.assertTrue(report.native_prefix_reuse_observed)
        self.assertEqual(report.prefix_second.cache_tokens, 48)
        summary = summarize_qualification(report)
        self.assertEqual(summary["baseline_passed"], 4)
        self.assertGreater(summary["median_prompt_tokens_per_second"], 0)
        self.assertGreater(summary["median_decode_tokens_per_second"], 0)


if __name__ == "__main__":
    unittest.main()
