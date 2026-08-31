from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from inference_fabric.paths import get_paths
from inference_fabric.tui import render, snapshot


class DashboardTests(unittest.TestCase):
    def test_once_snapshot_renders_without_optional_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HOME": tmp}, clear=True):
            value = snapshot(get_paths())
            text = render(value)
            self.assertIn("Inference Fabric", text)
            self.assertIn("Recent requests", text)
            self.assertIn("Active project", text)


if __name__ == "__main__":
    unittest.main()
