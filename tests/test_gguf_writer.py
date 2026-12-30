"""Round-trip and validation tests for PiAI's native GGUF writer."""
import struct
import tempfile
import unittest
from pathlib import Path

from piai.gguf import GGUFError, read_header, read_metadata, read_tensor_directory
from piai.gguf_writer import write_gguf


class GGUFWriterTests(unittest.TestCase):
    def test_writes_file_that_native_reader_can_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roundtrip.gguf"
            weights = struct.pack("<4f", 1.0, -2.0, 3.5, 4.0)
            write_gguf(
                path,
                {
                    "general.architecture": "llama",
                    "general.name": "PiAI test fixture",
                    "tokenizer.ggml.tokens": ["a", "b", "c"],
                    "test.enabled": True,
                },
                {"test.weight": {"shape": [2, 2], "type": 0, "data": weights}},
            )
            header = read_header(path)
            self.assertEqual(header["version"], 3)
            self.assertEqual(header["tensor_count"], 1)
            metadata = read_metadata(path)
            self.assertEqual(metadata["general.architecture"], "llama")
            self.assertEqual(metadata["tokenizer.ggml.tokens"], ["a", "b", "c"])
            self.assertTrue(metadata["test.enabled"])
            tensor = read_tensor_directory(path)[0]
            self.assertEqual(tensor["shape"], [2, 2])
            self.assertEqual(tensor["type"], 0)
            with path.open("rb") as stream:
                stream.seek(tensor["file_offset"])
                self.assertEqual(stream.read(len(weights)), weights)

    def test_writes_quantized_payload_without_reencoding_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q2k.gguf"
            payload = bytes(84)
            write_gguf(
                path, {"general.architecture": "llama"},
                {"blk.0.weight": {"shape": [256], "type": 10, "data": payload}},
            )
            tensor = read_tensor_directory(path)[0]
            with path.open("rb") as stream:
                stream.seek(tensor["file_offset"])
                self.assertEqual(stream.read(84), payload)

    def test_rejects_wrong_payload_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(GGUFError, "expected 16"):
                write_gguf(
                    Path(tmp) / "bad.gguf", {"general.architecture": "llama"},
                    {"weight": {"shape": [2, 2], "type": 0, "data": bytes(12)}},
                )

    def test_rejects_mixed_array_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(GGUFError, "consistent scalar type"):
                write_gguf(
                    Path(tmp) / "bad.gguf", {"test.array": [1, "two"]},
                    {"weight": {"shape": [1], "type": 0, "data": bytes(4)}},
                )

    def test_rejects_invalid_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(GGUFError, "power of two"):
                write_gguf(
                    Path(tmp) / "bad.gguf",
                    {"general.architecture": "llama", "general.alignment": 24},
                    {"weight": {"shape": [1], "type": 0, "data": bytes(4)}},
                )


if __name__ == "__main__":
    unittest.main()
