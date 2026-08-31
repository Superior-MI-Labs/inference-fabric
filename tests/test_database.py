import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path

from inference_fabric.contracts import ContinuityRecord, RequestTrace, TraceEvent
from inference_fabric.storage import Database, SCHEMA_VERSION
from inference_fabric.continuity import ContinuityStore


class DatabaseTests(unittest.TestCase):
    def test_initialize_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            self.assertEqual(db.schema_version(), SCHEMA_VERSION)

    def test_initialize_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            db.initialize()
            self.assertEqual(db.schema_version(), SCHEMA_VERSION)

    def test_turn1_schema_migrates_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fabric.db"
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                connection.execute("INSERT INTO schema_meta VALUES('schema_version', '1')")
            db = Database(path)
            db.initialize()
            self.assertEqual(db.schema_version(), SCHEMA_VERSION)
            with closing(sqlite3.connect(path)) as connection, connection:
                row = connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='backend_receipts'"
                ).fetchone()
            self.assertIsNotNone(row)

    def test_turn2_schema_migrates_to_turn4(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fabric.db"
            db = Database(path)
            db.initialize()
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("UPDATE schema_meta SET value='2' WHERE key='schema_version'")
                # Rebuild a faithful v2 computations table rather than relying
                # on SQLite DROP COLUMN support.
                connection.execute("ALTER TABLE computations RENAME TO computations_v4")
                connection.execute(
                    """
                    CREATE TABLE computations (
                        computation_id TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL,
                        identity_hash TEXT NOT NULL,
                        scope_key TEXT NOT NULL,
                        config_hash TEXT NOT NULL,
                        result_json TEXT,
                        status TEXT NOT NULL,
                        hits INTEGER NOT NULL DEFAULT 0,
                        successes INTEGER NOT NULL DEFAULT 0,
                        failures INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(namespace, identity_hash, scope_key, config_hash)
                    )
                    """
                )
                connection.execute("DROP TABLE computations_v4")
                connection.execute("DROP TABLE artifact_refs")
                connection.execute("ALTER TABLE artifacts RENAME TO artifacts_v4")
                connection.execute(
                    """
                    CREATE TABLE artifacts (
                        artifact_id TEXT PRIMARY KEY,
                        artifact_type TEXT NOT NULL,
                        media_type TEXT NOT NULL,
                        scope_key TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        metadata_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute("DROP TABLE artifacts_v4")
            db.initialize()
            self.assertEqual(db.schema_version(), SCHEMA_VERSION)
            with closing(sqlite3.connect(path)) as connection:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(computations)")}
            self.assertTrue({"expires_at", "last_hit_at", "metadata_json"}.issubset(columns))

    def test_turn4_response_namespace_migrates_to_shared_reuse_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fabric.db"
            db = Database(path)
            db.initialize()
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("UPDATE schema_meta SET value='4' WHERE key='schema_version'")
                connection.execute("DROP TABLE computation_features")
                connection.execute(
                    "DELETE FROM computations"
                )
                connection.execute(
                    """
                    INSERT INTO computations(
                        computation_id, namespace, identity_hash, scope_key, config_hash,
                        result_json, status, hits, successes, failures, created_at, updated_at,
                        expires_at, last_hit_at, metadata_json
                    ) VALUES('c1','http.response.exact','id','user:local:default','cfg','{}',
                             'ready',0,0,0,'2026-08-30','2026-08-30',NULL,NULL,'{}')
                    """
                )
            db.initialize()
            with closing(sqlite3.connect(path)) as connection:
                namespace = connection.execute(
                    "SELECT namespace FROM computations WHERE computation_id='c1'"
                ).fetchone()[0]
                feature_table = connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='computation_features'"
                ).fetchone()
            self.assertEqual(namespace, "http.response")
            self.assertIsNotNone(feature_table)

    def test_computation_upsert_keeps_stable_primary_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            first = db.save_computation(
                computation_id="first",
                namespace="test",
                identity_hash="id",
                scope_key="scope",
                config_hash="cfg",
                result={"n": 1},
                status="ready",
                metadata={},
                expires_at=None,
                observed_at="2026-08-30T00:00:00+00:00",
            )
            db.save_computation_features(
                computation_id=first,
                features={"word": {"abc"}},
            )
            second = db.save_computation(
                computation_id="second",
                namespace="test",
                identity_hash="id",
                scope_key="scope",
                config_hash="cfg",
                result={"n": 2},
                status="ready",
                metadata={},
                expires_at=None,
                observed_at="2026-08-30T00:01:00+00:00",
            )
            self.assertEqual(first, "first")
            self.assertEqual(second, "first")

    def test_artifact_identity_can_have_multiple_private_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            for scope, filename in (("user:lab:alice", "a.png"), ("user:lab:bob", "b.png")):
                db.save_artifact(
                    artifact_id="sha256:abc",
                    artifact_type="image",
                    media_type="image/png",
                    scope_key=scope,
                    size_bytes=123,
                    metadata={"filename": filename},
                    created_at="2026-08-30T00:00:00+00:00",
                )
            artifact = db.get_artifact("sha256:abc")
            self.assertEqual(len(artifact["references"]), 2)
            self.assertEqual(
                db.get_artifact("sha256:abc", scope_key="user:lab:alice")["references"][0]["metadata"]["filename"],
                "a.png",
            )

    def test_turn6_schema_migrates_to_turn7_continuity_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fabric.db"
            db = Database(path)
            db.initialize()
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("DROP TABLE continuity_heads")
                connection.execute("DROP TABLE continuity_event_refs")
                connection.execute("DROP TABLE continuity_features")
                connection.execute("DROP TABLE continuity_records")
                connection.execute("UPDATE schema_meta SET value='5' WHERE key='schema_version'")
            db.initialize()
            self.assertEqual(db.schema_version(), SCHEMA_VERSION)
            with closing(sqlite3.connect(path)) as connection:
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
            self.assertTrue({
                "continuity_records",
                "continuity_features",
                "continuity_event_refs",
                "continuity_heads",
            }.issubset(tables))


    def test_turn11_continuity_state_migrates_to_revision_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fabric.db"
            db = Database(path)
            db.initialize()
            store = ContinuityStore(db)
            project = store.put(ContinuityRecord(
                record_id="project:migrate", kind="project", scope_key="user:lab:alice",
                title="Migration Project", content="existing state",
            ))
            store.set_active_project(scope_key="user:lab:alice", project_id=project.record_id)
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("DROP TABLE continuity_revisions")
                connection.execute("UPDATE schema_meta SET value='6' WHERE key='schema_version'")
            db.initialize()
            self.assertEqual(db.schema_version(), SCHEMA_VERSION)
            migrated = ContinuityStore(db)
            self.assertEqual(migrated.active_project(scope_key="user:lab:alice").record_id, project.record_id)
            self.assertEqual(migrated.revision(scope_key="user:lab:alice"), 1)

    def test_turn13_schema_migrates_scoped_continuity_feature_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fabric.db"
            db = Database(path)
            db.initialize()
            store = ContinuityStore(db)
            project = store.put(ContinuityRecord(
                record_id="project:v7", kind="project", scope_key="user:lab:alice",
                title="Migration Project", content="continuity migration",
            ))
            store.put(ContinuityRecord(
                record_id="memory:v7", kind="memory", scope_key="user:lab:alice",
                title="TQ3 cache note", content="prefix cache benchmark", project_id=project.record_id,
            ))
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("DROP TABLE continuity_feature_stats")
                connection.execute("DROP INDEX idx_continuity_features_scope_lookup")
                connection.execute("DROP INDEX idx_continuity_project_kind_status_time")
                connection.execute("DROP INDEX idx_continuity_features_lookup")
                connection.execute("ALTER TABLE continuity_features RENAME TO continuity_features_v8")
                connection.execute(
                    """
                    CREATE TABLE continuity_features (
                        record_id TEXT NOT NULL,
                        feature_kind TEXT NOT NULL,
                        feature_hash TEXT NOT NULL,
                        PRIMARY KEY(record_id, feature_kind, feature_hash),
                        FOREIGN KEY(record_id) REFERENCES continuity_records(record_id) ON DELETE CASCADE
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO continuity_features(record_id, feature_kind, feature_hash)
                    SELECT record_id, feature_kind, feature_hash FROM continuity_features_v8
                    """
                )
                connection.execute("DROP TABLE continuity_features_v8")
                connection.execute(
                    """
                    CREATE INDEX idx_continuity_features_lookup
                    ON continuity_features(feature_kind, feature_hash, record_id)
                    """
                )
                connection.execute("UPDATE schema_meta SET value='7' WHERE key='schema_version'")
            db.initialize()
            self.assertEqual(db.schema_version(), SCHEMA_VERSION)
            with closing(sqlite3.connect(path)) as connection:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(continuity_features)")}
                stats = connection.execute(
                    """
                    SELECT COUNT(*) FROM continuity_feature_stats
                    WHERE scope_key='user:lab:alice' AND document_count>0
                    """
                ).fetchone()[0]
            self.assertIn("scope_key", columns)
            self.assertGreater(stats, 0)
            migrated = ContinuityStore(db)
            matches = migrated.search(
                "prefix cache benchmark", scope_key="user:lab:alice", kinds=("memory",),
                project_id=project.record_id, threshold=0.05,
            )
            self.assertEqual([m.record.record_id for m in matches], ["memory:v7"])

    def test_newer_schema_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fabric.db"
            db = Database(path)
            db.initialize()
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute(
                    "UPDATE schema_meta SET value='999' WHERE key='schema_version'"
                )
            with self.assertRaises(RuntimeError):
                db.initialize()

    def test_backend_receipt_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            db.save_backend_receipt(
                receipt_id="r1",
                endpoint="http://127.0.0.1:8080",
                model_id="qwen",
                backend_family="llama.cpp",
                backend_variant="tq3",
                profile={"ok": True},
                observed_at="2026-08-30T00:00:00+00:00",
            )
            receipt = db.latest_backend_receipt("http://127.0.0.1:8080")
            self.assertEqual(receipt["backend_variant"], "tq3")
            self.assertEqual(receipt["profile"], {"ok": True})


    def test_trace_round_trip_and_recent_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "fabric.db")
            db.initialize()
            trace = RequestTrace(
                request_id="req1",
                events=(TraceEvent(name="request.received", at_ns=1),),
                counters={"total_ms": 1.5},
                labels={"path": "/v1/chat/completions"},
            )
            db.save_trace(trace, created_at="2026-08-30T00:00:00+00:00")
            saved = db.get_trace("req1")
            self.assertEqual(saved["trace"]["counters"]["total_ms"], 1.5)
            self.assertEqual(db.list_traces(limit=1)[0]["request_id"], "req1")



if __name__ == "__main__":
    unittest.main()
