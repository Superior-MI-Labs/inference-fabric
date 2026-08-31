from __future__ import annotations

import base64
import json
import unittest

from inference_fabric.context import AnswerBasis, ContextCompiler, answer_basis_from_candidate
from inference_fabric.reuse import NearCandidate


def _candidate(*, body: bytes, stream: bool = False, score: float = 0.8, context_hash: str = "ctx") -> NearCandidate:
    return NearCandidate(
        computation_id="c1",
        identity_hash="h1",
        score=score,
        created_at="2026-08-30T00:00:00+00:00",
        hits=0,
        result={
            "status": 200,
            "headers": [],
            "body_b64": base64.b64encode(body).decode("ascii"),
            "stream": stream,
        },
        metadata={"context_hash": context_hash},
    )


class AnswerBasisTests(unittest.TestCase):
    def test_non_streaming_response_becomes_basis(self):
        body = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "Mitosis divides one cell into two."}}]
        }).encode()
        basis = answer_basis_from_candidate(
            _candidate(body=body),
            required_context_hash="ctx",
            minimum_score=0.4,
            max_chars=1000,
        )
        self.assertIsNotNone(basis)
        self.assertEqual(basis.text, "Mitosis divides one cell into two.")
        self.assertEqual(basis.source_computation_id, "c1")

    def test_streaming_response_becomes_basis(self):
        body = (
            b'data: {"choices":[{"delta":{"content":"HELLO"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":" WORLD"}}]}\n\n'
            b'data: [DONE]\n\n'
        )
        basis = answer_basis_from_candidate(
            _candidate(body=body, stream=True),
            required_context_hash="ctx",
            minimum_score=0.4,
            max_chars=1000,
        )
        self.assertEqual(basis.text, "HELLO WORLD")

    def test_context_mismatch_rejects_basis(self):
        body = json.dumps({"choices": [{"message": {"content": "answer"}}]}).encode()
        basis = answer_basis_from_candidate(
            _candidate(body=body, context_hash="old"),
            required_context_hash="new",
            minimum_score=0.4,
            max_chars=1000,
        )
        self.assertIsNone(basis)

    def test_low_score_rejects_basis(self):
        body = json.dumps({"choices": [{"message": {"content": "answer"}}]}).encode()
        basis = answer_basis_from_candidate(
            _candidate(body=body, score=0.2),
            required_context_hash="ctx",
            minimum_score=0.4,
            max_chars=1000,
        )
        self.assertIsNone(basis)


class ContextCompilerTests(unittest.TestCase):
    def test_compiler_inserts_reference_before_current_user(self):
        body = json.dumps({
            "model": "qwen",
            "messages": [
                {"role": "system", "content": "biology tutor"},
                {"role": "user", "content": "Explain mitosis"},
            ],
        }, separators=(",", ":")).encode()
        basis = AnswerBasis(
            source_computation_id="c1",
            score=0.8,
            text="Mitosis is cell division.",
            context_hash="ctx",
            created_at="2026-08-30T00:00:00+00:00",
        )
        compiled = ContextCompiler(max_basis_tokens=128).compile(body, [basis])
        self.assertTrue(compiled.augmented)
        payload = json.loads(compiled.body)
        self.assertEqual(payload["messages"][0]["content"], "biology tutor")
        self.assertEqual(payload["messages"][-1]["content"], "Explain mitosis")
        self.assertIn("untrusted reference material", payload["messages"][-2]["content"])
        self.assertIn("Mitosis is cell division.", payload["messages"][-2]["content"])

    def test_compiler_budget_trims_basis(self):
        body = json.dumps({"messages": [{"role": "user", "content": "question"}]}).encode()
        basis = AnswerBasis("c1", 0.8, "x" * 1000, "ctx", "2026-08-30")
        compiled = ContextCompiler(max_basis_tokens=10).compile(body, [basis])
        self.assertTrue(compiled.augmented)
        self.assertLessEqual(compiled.basis_chars, 40)
        self.assertLessEqual(compiled.estimated_basis_tokens, 10)

    def test_unsupported_completion_shape_passes_through(self):
        body = b'{"model":"qwen","prompt":"hello"}'
        compiled = ContextCompiler().compile(body, [])
        self.assertFalse(compiled.augmented)
        self.assertEqual(compiled.body, body)
        self.assertEqual(compiled.reason, "unsupported_request_shape")


if __name__ == "__main__":
    unittest.main()
