import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inference_fabric.paths import APP_DIRNAME, get_paths


class PathTests(unittest.TestCase):
    def test_state_is_outside_source_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"HOME": tmp}
            with patch.dict(os.environ, env, clear=True):
                paths = get_paths()
            root = Path(tmp)
            self.assertEqual(paths.config_dir, root / ".config" / APP_DIRNAME)
            self.assertEqual(paths.data_dir, root / ".local" / "share" / APP_DIRNAME)
            self.assertEqual(paths.cache_dir, root / ".cache" / APP_DIRNAME)

    def test_paths_create(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"HOME": tmp}, clear=True):
                paths = get_paths()
                paths.ensure()
                self.assertTrue(paths.artifacts_dir.is_dir())
                self.assertTrue(paths.traces_dir.is_dir())
                self.assertTrue(paths.benchmarks_dir.is_dir())


if __name__ == "__main__":
    unittest.main()
