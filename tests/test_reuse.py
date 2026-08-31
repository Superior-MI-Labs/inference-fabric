from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from inference_fabric.reuse import (
    ExactResponseCache,
    artifact_id_from_bytes,
    artifact_id_from_file,
    backend_config_hash,
    build_lexical_signature,
    canonical_json_bytes,
    exact_request_hash,
    extract_query_text,
    lexical_similarity,
    normalize_text,
    request_context_hash,
    direct_reuse_allowed,
    resolve_reuse_context,
)
from inference_fabric.storage import Database


class ReuseTests(unittest.TestCase):
    def test_artifact_hash_is_content_addressed(self):
        data = b"same artifact bytes"
        self.assertEqual(artifact_id_from_bytes(data), artifact_id_from_bytes(data))
        self.assertTrue(artifact_id_from_bytes(data).startswith("sha256:"))

    def test_file_artifact_hash_matches_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.bin"
            data = b"artifact file"
            path.write_bytes(data)
            artifact_id, size = artifact_id_from_file(path)
            self.assertEqual(artifact_id, artifact_id_from_bytes(data))
            self.assertEqual(size, len(data))

    def test_canonical_json_ignores_object_key_order(self):
        a = canonical_json_bytes(b'{"b":2,"a":1}')
        b = canonical_json_bytes(b'{"a":1,"b":2}')
        self.assertEqual(a, b)
        self.assertEqual(
            exact_request_hash(method="POST", path="/x", canonical_body=a, semantic_headers={}),
            exact_request_hash(method="POST", path="/x", canonical_body=b, semantic_headers={}),
        )

    def test_safe_policy_requires_deterministic_generation(self):
        sampled = canonical_json_bytes(b'{"model":"qwen","messages":[]}')
        deterministic = canonical_json_bytes(b'{"model":"qwen","messages":[],"temperature":0}')
        self.assertFalse(direct_reuse_allowed(sampled, policy="safe"))
        self.assertTrue(direct_reuse_allowed(deterministic, policy="safe"))
        self.assertTrue(direct_reuse_allowed(sampled, policy="aggressive"))

    def test_scope_defaults_to_user(self):
        reuse = resolve_reuse_context({}, request_id="r1")
        self.assertEqual(reuse.scope_kind, "user")
        self.assertEqual(reuse.scope_key, "user:local:default")

    def test_query_extraction_uses_last_user_message(self):
        body = canonical_json_bytes(
            b'{"messages":[{"role":"user","content":"first"},{"role":"assistant","content":"reply"},{"role":"user","content":"second"}]}'
        )
        self.assertEqual(extract_query_text(body), "second")

    def test_normalization_is_case_and_punctuation_insensitive(self):
        self.assertEqual(normalize_text("  Hello, WORLD!!  "), "hello world")

    def test_lexical_similarity_tolerates_heavy_typos(self):
        clean = build_lexical_signature("move my mouse to the top left please")
        typo = build_lexical_signature("maove my mhouse to te thop lhaft please")
        self.assertIsNotNone(clean)
        self.assertIsNotNone(typo)
        score = lexical_similarity(clean, typo.features)
        self.assertGreater(score, 0.35)

    def test_lexical_similarity_rejects_unrelated_requests(self):
        biology = build_lexical_signature("what is mitosis")
        story = build_lexical_signature("write a story about a dragon")
        self.assertLess(lexical_similarity(biology, story.features), 0.10)

    def test_context_hash_changes_with_system_context_not_current_query(self):
        first = canonical_json_bytes(
            b'{"model":"qwen","messages":[{"role":"system","content":"biology tutor"},{"role":"user","content":"what is mitosis"}],"temperature":0.7}'
        )
        paraphrase = canonical_json_bytes(
            b'{"model":"qwen","messages":[{"role":"system","content":"biology tutor"},{"role":"user","content":"explain mitosis"}],"temperature":0}'
        )
        other_system = canonical_json_bytes(
            b'{"model":"qwen","messages":[{"role":"system","content":"pirate"},{"role":"user","content":"explain mitosis"}],"temperature":0}'
        )
        self.assertEqual(request_context_hash(first), request_context_hash(paraphrase))
        self.assertNotEqual(request_context_hash(first), request_context_hash(other_system))

    def test_exact_response_expires(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            cache = ExactResponseCache(db, ttl_seconds=1)
            now = datetime(2026, 8, 30, tzinfo=timezone.utc)
            config_hash = backend_config_hash(backend_url="http://127.0.0.1:8080", model="qwen")
            cache.store(
                computation_id="c1",
                identity_hash="abc",
                scope_key="user:local:default",
                config_hash=config_hash,
                status=200,
                reason="OK",
                headers=(("Content-Type", "application/json"),),
                body=b"{}",
                stream=False,
                now=now,
            )
            self.assertIsNotNone(cache.lookup(
                identity_hash="abc",
                scope_key="user:local:default",
                config_hash=config_hash,
                now=now,
            ))
            self.assertIsNone(cache.lookup(
                identity_hash="abc",
                scope_key="user:local:default",
                config_hash=config_hash,
                now=now + timedelta(seconds=2),
            ))

    def test_clear_invalidates_ready_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            cache = ExactResponseCache(db, ttl_seconds=0)
            config_hash = backend_config_hash(backend_url="http://127.0.0.1:8080", model="qwen")
            cache.store(
                computation_id="c1",
                identity_hash="abc",
                scope_key="user:local:default",
                config_hash=config_hash,
                status=200,
                reason="OK",
                headers=(),
                body=b"{}",
                stream=False,
            )
            self.assertEqual(cache.clear(), 1)
            self.assertIsNone(cache.lookup(
                identity_hash="abc",
                scope_key="user:local:default",
                config_hash=config_hash,
            ))

    def test_near_candidates_share_response_store_without_direct_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            cache = ExactResponseCache(db, ttl_seconds=0)
            config_hash = backend_config_hash(backend_url="http://127.0.0.1:8080", model="qwen")
            stored = build_lexical_signature("move my mouse to the top left please")
            cache.store(
                computation_id="c1",
                identity_hash="abc",
                scope_key="user:local:default",
                config_hash=config_hash,
                status=200,
                reason="OK",
                headers=(),
                body=b'{"answer":"ok"}',
                stream=False,
                lexical_signature=stored,
            )
            query = build_lexical_signature("maove my mhouse to te thop lhaft please")
            matches = cache.find_near(
                signature=query,
                scope_key="user:local:default",
                config_hash=config_hash,
                threshold=0.30,
            )
            self.assertEqual(matches[0].computation_id, "c1")
            self.assertGreater(matches[0].score, 0.35)

    def test_near_candidates_respect_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            cache = ExactResponseCache(db, ttl_seconds=0)
            config_hash = backend_config_hash(backend_url="http://127.0.0.1:8080", model="qwen")
            signature = build_lexical_signature("what is mitosis")
            cache.store(
                computation_id="c1",
                identity_hash="abc",
                scope_key="user:lab:alice",
                config_hash=config_hash,
                status=200,
                reason="OK",
                headers=(),
                body=b"{}",
                stream=False,
                lexical_signature=signature,
            )
            matches = cache.find_near(
                signature=build_lexical_signature("can you explain mitosis"),
                scope_key="user:lab:bob",
                config_hash=config_hash,
                threshold=0.20,
            )
            self.assertEqual(matches, [])

    def test_near_lookup_is_feature_index_driven_not_scope_scan(self):
        class CountingDatabase(Database):
            def __init__(self, path):
                super().__init__(path)
                self.vm_steps = 0

            def connect(self):
                connection = super().connect()
                def progress():
                    self.vm_steps += 100
                    return 0
                connection.set_progress_handler(progress, 100)
                return connection

        with tempfile.TemporaryDirectory() as tmp:
            db = CountingDatabase(Path(tmp) / "fabric.db")
            db.initialize()
            cache = ExactResponseCache(db)
            now = datetime.now(timezone.utc)
            for index in range(200):
                text = (
                    "move my mouse to the top left please"
                    if index == 100
                    else f"biology question {index} topic {index % 31}"
                )
                cache.store(
                    computation_id=f"c{index}",
                    identity_hash=f"h{index}",
                    scope_key="tenant:bench",
                    config_hash="cfg",
                    status=200,
                    reason="OK",
                    headers=(),
                    body=b"{}",
                    stream=False,
                    lexical_signature=build_lexical_signature(text),
                    now=now,
                )
            db.vm_steps = 0
            matches = cache.find_near(
                signature=build_lexical_signature("maove my mhouse to te thop lhaft please"),
                scope_key="tenant:bench",
                config_hash="cfg",
                threshold=0.10,
            )
            self.assertTrue(matches)
            self.assertEqual(matches[0].computation_id, "c100")
            # A scope-first plan takes ~18k VM steps for this tiny corpus.
            # The feature-index-first plan should stay comfortably below that.
            self.assertLess(db.vm_steps, 5_000)


if __name__ == "__main__":
    unittest.main()
