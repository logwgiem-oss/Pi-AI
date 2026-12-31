"""Tests for headless PiAI platform diagnostics."""
import contextlib
import io
import json
import struct
import unittest

from piai.__main__ import main
from piai.diagnostics import collect_diagnostics


class DiagnosticsTests(unittest.TestCase):
    def test_reports_process_architecture_and_supported_engine_scope(self):
        result = collect_diagnostics()
        self.assertEqual(result["process_bits"], struct.calcsize("P") * 8)
        self.assertEqual(result["hardware"]["bits"], f'{result["process_bits"]}bit')
        self.assertIn("llama", result["decoder_architectures"])
        self.assertIn(10, result["supported_ggml_tensor_type_ids"])

    def test_cli_diagnostics_is_json_and_does_not_start_gui(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["--diagnose"])
        self.assertEqual(result, 0)
        parsed = json.loads(output.getvalue())
        self.assertEqual(parsed["application"], "PiAI")
        self.assertIn("tkinter_available", parsed)


if __name__ == "__main__":
    unittest.main()
