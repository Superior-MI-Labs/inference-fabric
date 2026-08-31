from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from inference_fabric.context import ContextCompiler, ContinuityContextProvider, continuity_fingerprint
from inference_fabric.continuity import ContinuityStore
from inference_fabric.contracts import ContinuityRecord
from inference_fabric.storage import Database


class ContinuityContextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "fabric.db")
        self.db.initialize()
        self.store = ContinuityStore(self.db)
        self.scope = "user:local:alice"

    def tearDown(self):
        self.tmp.cleanup()

    def test_active_project_checkpoint_and_memory_compile_into_bounded_context(self):
        project = self.store.put(ContinuityRecord(
            record_id="project:accel", kind="project", scope_key=self.scope,
            title="Inference Accelerator", content="Accelerate repeated LM inference.",
        ))
        self.store.set_active_project(scope_key=self.scope, project_id=project.record_id)
        self.store.put(ContinuityRecord(
            record_id="checkpoint:1", kind="checkpoint", scope_key=self.scope,
            title="Current state", content="Exact and lexical reuse are working.", project_id=project.record_id,
        ))
        self.store.put(ContinuityRecord(
            record_id="memory:1", kind="memory", scope_key=self.scope,
            title="Backend decision", content="Keep TQ3 as the primary test backend.", project_id=project.record_id,
            salience=0.9,
        ))
        context = ContinuityContextProvider(self.store).retrieve(
            "continue the TQ3 accelerator backend work", scope_key=self.scope
        )
        self.assertEqual(context.project.record_id, "project:accel")
        self.assertEqual(context.checkpoint.record_id, "checkpoint:1")
        self.assertIn("memory:1", context.source_ids)
        body = json.dumps({"messages": [{"role": "user", "content": "continue"}]}).encode()
        compiled = ContextCompiler(max_continuity_tokens=128).compile(body, [], continuity=context)
        self.assertTrue(compiled.augmented)
        self.assertGreater(compiled.estimated_continuity_tokens, 0)
        self.assertLessEqual(compiled.estimated_continuity_tokens, 128)
        payload = json.loads(compiled.body)
        self.assertIn("project:accel", payload["messages"][-2]["content"])

    def test_empty_continuity_has_stable_none_fingerprint_across_users(self):
        a = ContinuityContextProvider(self.store).retrieve("hello", scope_key="user:local:alice")
        b = ContinuityContextProvider(self.store).retrieve("hello", scope_key="user:local:bob")
        self.assertEqual(continuity_fingerprint(a), "none")
        self.assertEqual(continuity_fingerprint(b), "none")

    def test_resolver_can_select_one_of_twenty_projects_without_mutating_active_head(self):
        for index in range(20):
            title = "Inference Accelerator" if index == 13 else f"Unrelated Project {index}"
            self.store.put(ContinuityRecord(
                record_id=f"project:{index}", kind="project", scope_key=self.scope,
                title=title, content=f"Work for {title}",
            ))
        context = ContinuityContextProvider(self.store, project_threshold=0.1).retrieve(
            "continue inference accelerator benchmark", scope_key=self.scope
        )
        self.assertIsNotNone(context.project)
        self.assertEqual(context.project.record_id, "project:13")
        self.assertEqual(context.reason, "resolved")
        self.assertIsNone(self.store.active_project(scope_key=self.scope))


if __name__ == "__main__":
    unittest.main()
