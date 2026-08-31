import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from inference_fabric.backends import GenericOpenAIProbe, LlamaCppProbe, adapter_for, normalize_server_url


class _Handler(BaseHTTPRequestHandler):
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
                "total_slots": 2,
                "model_path": "/models/Qwen3-30B-A3B-Q4_K_M.gguf",
                "chat_template_caps": {"supports_tools": True},
                "modalities": {"vision": False},
                "build_info": "tq3-test-build",
            })
        if path == "/slots":
            return self._json(200, [{"id": 0, "n_ctx": 32768, "speculative": False}])
        if path == "/metrics":
            return self._json(501, {"error": {"type": "not_supported_error"}})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            body = (
                'data: {"choices":[{"delta":{"content":"FABRIC"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"_OK"}}],"timings":{"prompt_n":7,"cache_n":12,"prompt_ms":4.5,"predicted_n":2,"predicted_ms":9.0}}\n\n'
                'data: [DONE]\n\n'
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._json(404, {"error": "not found"})

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class BackendProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_url_normalizes_v1(self):
        self.assertEqual(normalize_server_url(self.url + "/v1"), self.url)

    def test_probe_fingerprints_llamacpp_and_tq3(self):
        result = LlamaCppProbe(self.url).probe()
        self.assertEqual(result.profile.backend_family, "llama.cpp")
        self.assertEqual(result.profile.model_id, "Qwen3-30B-A3B")
        self.assertEqual(result.profile.metadata["backend_variant"], "tq3")
        self.assertEqual(result.profile.capabilities["context_length"], 32768)
        self.assertFalse(result.profile.capabilities["vision"])
        self.assertIsNone(result.profile.capabilities["native_prompt_cache"])

    def test_qualification_streams_one_tiny_request(self):
        result = LlamaCppProbe(self.url).probe(qualify=True)
        self.assertTrue(result.qualification.passed)
        self.assertEqual(result.qualification.content, "FABRIC_OK")
        self.assertTrue(result.profile.capabilities["streaming"])
        self.assertIsNotNone(result.qualification.total_ms)
        self.assertEqual(result.qualification.prompt_tokens, 7)
        self.assertEqual(result.qualification.cache_tokens, 12)


class _GenericHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json(200, {"data": [{"id": "FutureModel-42B"}]})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            return self._json(200, {
                "id": "future-test",
                "choices": [{"message": {"role": "assistant", "content": "FABRIC_OK"}}],
            })
        return self._json(404, {"error": "not found"})

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class GenericBackendProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _GenericHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_unknown_server_falls_back_to_generic_adapter(self):
        adapter = adapter_for(self.url)
        self.assertIsInstance(adapter, GenericOpenAIProbe)
        result = adapter.probe(qualify=True)
        self.assertEqual(result.profile.backend_family, "openai-compatible")
        self.assertEqual(result.profile.model_id, "FutureModel-42B")
        self.assertTrue(result.profile.capabilities["chat_completions"])
        self.assertIsNone(result.profile.capabilities["native_prompt_cache"])
        self.assertTrue(result.qualification.passed)


if __name__ == "__main__":
    unittest.main()
