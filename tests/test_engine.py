"""Tests that local inference never launches an external runtime."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from piai.engine import LocalEngine
from piai.config import Settings


class EngineTests(unittest.TestCase):
    def test_local_engine_is_explicitly_not_ready(self):
        engine = LocalEngine(Settings())
        with self.assertRaisesRegex(RuntimeError, "built-in inference engine"):
            engine.chat([{"role": "user", "content": "Hello"}])

    def test_start_validates_model_then_reports_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(b"not a GGUF")
            engine = LocalEngine(Settings())
            with self.assertRaises(ValueError):
                engine.start(path)

    def test_no_subprocess_or_server_runtime_is_used(self):
        engine = LocalEngine(Settings())
        with patch("subprocess.Popen", side_effect=AssertionError("must not launch")):
            self.assertFalse(engine.is_running())
            engine.stop()


if __name__ == "__main__":
    unittest.main()
