import json
import tempfile
import unittest
from pathlib import Path

from inference_fabric.config import FabricConfig, load_config, save_config


class ConfigTests(unittest.TestCase):
    def test_missing_config_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(Path(tmp) / "config.json")
            self.assertIsNone(config.backend_url)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            expected = FabricConfig(
                backend_url="http://127.0.0.1:8080",
                backend_model="qwen",
                backend_hint="tq3",
            )
            save_config(path, expected)
            self.assertEqual(load_config(path), expected)
            self.assertEqual(json.loads(path.read_text())["backend_hint"], "tq3")


if __name__ == "__main__":
    unittest.main()
