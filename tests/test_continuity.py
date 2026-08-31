import tempfile
import unittest
from pathlib import Path

from inference_fabric.continuity import ContinuityStore
from inference_fabric.contracts import ContinuityRecord
from inference_fabric.storage import Database


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "fabric.db")
        self.db.initialize()
        self.store = ContinuityStore(self.db)
        self.scope = "user:lab:alice"

    def tearDown(self):
        self.tmp.cleanup()

    def project(self, record_id="project:alpha", title="Alpha Project", content=""):
        return self.store.put(
            ContinuityRecord(
                record_id=record_id,
                kind="project",
                scope_key=self.scope,
                title=title,
                content=content,
                salience=0.8,
            ),
            source="test",
        )

    def test_record_is_event_backed(self):
        project = self.project()
        self.assertIsNotNone(project.source_event_id)
        events = self.store.events_for_record(project.record_id)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_type, "continuity.project.created")
        self.assertEqual(events[0].payload["record_id"], project.record_id)

    def test_update_appends_event_and_keeps_created_at(self):
        first = self.project()
        second = self.store.put(
            ContinuityRecord(
                record_id=first.record_id,
                kind="project",
                scope_key=self.scope,
                title="Alpha Project",
                content="new state",
            ),
            source="test:update",
        )
        self.assertEqual(first.created_at, second.created_at)
        self.assertNotEqual(first.source_event_id, second.source_event_id)
        events = self.store.events_for_record(first.record_id)
        self.assertEqual([e.event_type for e in events], ["continuity.project.updated", "continuity.project.created"])

    def test_task_requires_existing_same_scope_project(self):
        with self.assertRaises(ValueError):
            self.store.put(
                ContinuityRecord(
                    record_id="task:bad",
                    kind="task",
                    scope_key=self.scope,
                    title="Bad task",
                    project_id="project:missing",
                )
            )
        project = self.project()
        task = self.store.put(
            ContinuityRecord(
                record_id="task:ok",
                kind="task",
                scope_key=self.scope,
                title="Benchmark reuse",
                project_id=project.record_id,
                status="open",
            )
        )
        self.assertEqual(task.project_id, project.record_id)

    def test_private_scopes_do_not_cross_search(self):
        self.project(record_id="project:alice", title="Secret Aurora")
        other = ContinuityStore(self.db)
        other.put(
            ContinuityRecord(
                record_id="project:bob",
                kind="project",
                scope_key="user:lab:bob",
                title="Secret Aurora",
            )
        )
        matches = self.store.search("secret aurora", scope_key=self.scope, kinds=("project",))
        self.assertEqual([m.record.record_id for m in matches], ["project:alice"])

    def test_active_project_and_task_are_explicit_heads(self):
        project = self.project()
        task = self.store.put(
            ContinuityRecord(
                record_id="task:bench",
                kind="task",
                scope_key=self.scope,
                title="Run benchmark",
                project_id=project.record_id,
            )
        )
        self.store.set_active_project(scope_key=self.scope, project_id=project.record_id, source="test")
        self.store.set_active_task(scope_key=self.scope, task_id=task.record_id, source="test")
        self.assertEqual(self.store.active_project(scope_key=self.scope).record_id, project.record_id)
        self.assertEqual(self.store.active_task(scope_key=self.scope).record_id, task.record_id)

    def test_switching_projects_clears_incompatible_active_task(self):
        first = self.project(record_id="project:first", title="First")
        second = self.project(record_id="project:second", title="Second")
        task = self.store.put(
            ContinuityRecord(
                record_id="task:first",
                kind="task",
                scope_key=self.scope,
                title="First task",
                project_id=first.record_id,
            )
        )
        self.store.set_active_task(scope_key=self.scope, task_id=task.record_id)
        self.assertEqual(self.store.active_project(scope_key=self.scope).record_id, first.record_id)
        self.store.set_active_project(scope_key=self.scope, project_id=second.record_id)
        self.assertIsNone(self.store.active_task(scope_key=self.scope))

    def test_latest_checkpoint_for_project(self):
        project = self.project()
        self.store.put(
            ContinuityRecord(
                record_id="checkpoint:1",
                kind="checkpoint",
                scope_key=self.scope,
                title="Checkpoint one",
                content="Initial state",
                project_id=project.record_id,
            )
        )
        second = self.store.put(
            ContinuityRecord(
                record_id="checkpoint:2",
                kind="checkpoint",
                scope_key=self.scope,
                title="Checkpoint two",
                content="Current state",
                project_id=project.record_id,
            )
        )
        latest = self.store.checkpoint_for_project(project.record_id, scope_key=self.scope)
        self.assertEqual(latest.record_id, second.record_id)

    def test_20_project_resolution_stays_on_target(self):
        names = [
            "Biology Exam Study",
            "Inference Accelerator",
            "Game Renderer",
            "Music Album",
            "Robot Navigation",
            "Browser Extension",
            "Memory Research",
            "Garden Planner",
            "Finance Dashboard",
            "Recipe Book",
            "Physics Notes",
            "Language Tutor",
            "Home Automation",
            "Photo Organizer",
            "Network Monitor",
            "Writing Project",
            "Travel Planner",
            "Fitness Tracker",
            "Database Migration",
            "Desktop Companion",
        ]
        for index, name in enumerate(names):
            self.project(record_id=f"project:{index}", title=name, content=f"Work for {name}")
        matches = self.store.search(
            "continue the inference accelerator benchmark",
            scope_key=self.scope,
            kinds=("project",),
            threshold=0.05,
            limit=3,
        )
        self.assertTrue(matches)
        self.assertEqual(matches[0].record.title, "Inference Accelerator")

    def test_project_filtered_memory_retrieval(self):
        p1 = self.project(record_id="project:a", title="Project A")
        p2 = self.project(record_id="project:b", title="Project B")
        self.store.put(
            ContinuityRecord(
                record_id="memory:a",
                kind="memory",
                scope_key=self.scope,
                title="Database decision",
                content="Use SQLite for the local project.",
                project_id=p1.record_id,
                salience=0.9,
            )
        )
        self.store.put(
            ContinuityRecord(
                record_id="memory:b",
                kind="memory",
                scope_key=self.scope,
                title="Database decision",
                content="Use PostgreSQL for the hosted project.",
                project_id=p2.record_id,
                salience=0.9,
            )
        )
        matches = self.store.search(
            "database decision sqlite",
            scope_key=self.scope,
            kinds=("memory",),
            project_id=p1.record_id,
            threshold=0.05,
        )
        self.assertEqual([m.record.record_id for m in matches], ["memory:a"])

    def test_scope_revision_is_zero_then_bumps_on_mutations(self):
        self.assertEqual(self.store.revision(scope_key=self.scope), 0)
        project = self.project()
        after_project = self.store.revision(scope_key=self.scope)
        self.assertGreater(after_project, 0)
        self.store.set_active_project(scope_key=self.scope, project_id=project.record_id)
        after_head = self.store.revision(scope_key=self.scope)
        self.assertGreater(after_head, after_project)
        self.store.put(
            ContinuityRecord(
                record_id="memory:revision", kind="memory", scope_key=self.scope,
                title="Revision memory", content="changed state", project_id=project.record_id,
            )
        )
        self.assertGreater(self.store.revision(scope_key=self.scope), after_head)

    def test_active_project_can_be_temporarily_resolved_to_strongly_named_project(self):
        from inference_fabric.context import ContinuityContextProvider

        active = self.project(record_id="project:active", title="Inference Accelerator", content="Qwen benchmark work")
        music = self.project(record_id="project:music", title="Music Album", content="Songwriting and album production")
        self.store.set_active_project(scope_key=self.scope, project_id=active.record_id)

        context = ContinuityContextProvider(self.store).retrieve(
            "go back to the music album songwriting project", scope_key=self.scope
        )
        self.assertEqual(context.project.record_id, music.record_id)
        self.assertEqual(context.reason, "resolved")
        self.assertEqual(self.store.active_project(scope_key=self.scope).record_id, active.record_id)

    def test_vague_request_stays_on_active_project(self):
        from inference_fabric.context import ContinuityContextProvider

        active = self.project(record_id="project:active", title="Inference Accelerator", content="Qwen benchmark work")
        self.project(record_id="project:music", title="Music Album", content="Songwriting and album production")
        self.store.set_active_project(scope_key=self.scope, project_id=active.record_id)

        context = ContinuityContextProvider(self.store).retrieve("continue where we left off", scope_key=self.scope)
        self.assertEqual(context.project.record_id, active.record_id)
        self.assertEqual(context.reason, "active")

    def test_updating_memory_replaces_scoped_feature_projection(self):
        project = self.project(record_id="project:features", title="Feature Project")
        record = self.store.put(ContinuityRecord(
            record_id="memory:features", kind="memory", scope_key=self.scope,
            title="Backend note", content="alphaonlytoken", project_id=project.record_id,
        ))
        self.assertEqual(
            [m.record.record_id for m in self.store.search(
                "alphaonlytoken", scope_key=self.scope, kinds=("memory",), project_id=project.record_id, threshold=0.05
            )],
            [record.record_id],
        )
        self.store.put(ContinuityRecord(
            record_id=record.record_id, kind="memory", scope_key=self.scope,
            title="Backend note", content="betaonlytoken", project_id=project.record_id,
        ))
        from inference_fabric.reuse.lexical import build_lexical_signature

        old_norm = next(iter(build_lexical_signature("Backend note\nalphaonlytoken").features["norm"]))
        new_norm = next(iter(build_lexical_signature("Backend note\nbetaonlytoken").features["norm"]))
        with self.db.session() as connection:
            old_count = connection.execute(
                """
                SELECT document_count FROM continuity_feature_stats
                WHERE scope_key=? AND feature_kind='norm' AND feature_hash=?
                """,
                (self.scope, old_norm),
            ).fetchone()
            new_count = connection.execute(
                """
                SELECT document_count FROM continuity_feature_stats
                WHERE scope_key=? AND feature_kind='norm' AND feature_hash=?
                """,
                (self.scope, new_norm),
            ).fetchone()
        self.assertIsNone(old_count)
        self.assertEqual(new_count["document_count"], 1)
        self.assertEqual(
            [m.record.record_id for m in self.store.search(
                "betaonlytoken", scope_key=self.scope, kinds=("memory",), project_id=project.record_id, threshold=0.05
            )],
            [record.record_id],
        )


if __name__ == "__main__":
    unittest.main()
