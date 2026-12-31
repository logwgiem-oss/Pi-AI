"""Headless CLI tests for a real-model generation smoke test."""
import contextlib
import io
import unittest
from unittest.mock import patch

from piai.__main__ import main


class SmokeTestCliTests(unittest.TestCase):
    @patch("piai.engine.LocalEngine")
    def test_smoke_test_loads_model_and_generates_without_gui(self, engine_class):
        engine = engine_class.return_value
        engine.generate.return_value = "Hello!"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["--smoke-test", "/tmp/tiny.gguf"])
        self.assertEqual(result, 0)
        engine.start.assert_called_once_with("/tmp/tiny.gguf")
        engine.generate.assert_called_once_with(
            "Reply with a short greeting.", max_new_tokens=8
        )
        engine.stop.assert_called_once()
        self.assertIn("Hello!", output.getvalue())

    @patch("piai.engine.LocalEngine")
    def test_smoke_test_reports_model_errors_and_stops_engine(self, engine_class):
        engine = engine_class.return_value
        engine.start.side_effect = ValueError("unsupported tensor type")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            result = main(["--smoke-test", "/tmp/unsupported.gguf"])
        self.assertEqual(result, 2)
        self.assertIn("unsupported tensor type", errors.getvalue())
        engine.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
