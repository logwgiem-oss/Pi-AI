"""Synthetic GGUF fixtures test header, metadata and tensor offsets."""

import struct
import tempfile
import unittest
from pathlib import Path

from piai.gguf import read_header, read_metadata, read_tensor_directory, inspect_gguf, validate_gguf, GGUFError


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def tiny_gguf():
    data = bytearray(b"GGUF")
    data += struct.pack("<IQQ", 3, 1, 2)
    data += string("general.architecture") + struct.pack("<I", 8) + string("qwen2")
    data += string("general.alignment") + struct.pack("<II", 4, 32)
    # one-dimensional tensor descriptor
    data += string("weight") + struct.pack("<I", 1) + struct.pack("<Q", 2)
    data += struct.pack("<IQ", 0, 0)
    data += b"\0" * ((-len(data)) % 32)
    data += b"\0" * 8  # F32 tensor payload
    return bytes(data)


class GGUFTests(unittest.TestCase):
    def test_reads_header_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            path.write_bytes(tiny_gguf())
            header = read_header(path)
            self.assertEqual(header["version"], 3)
            self.assertEqual(header["tensor_count"], 1)
            metadata = read_metadata(path)
            self.assertEqual(metadata["general.architecture"], "qwen2")
            self.assertEqual(metadata["general.alignment"], 32)
            self.assertEqual(validate_gguf(path), header)
            info = inspect_gguf(path)
            self.assertEqual(info["architecture"], "qwen2")
            self.assertEqual(info["tensor_names"], ["weight"])

    def test_reads_tensor_descriptor_and_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            path.write_bytes(tiny_gguf())
            tensor = read_tensor_directory(path)[0]
            self.assertEqual(tensor["name"], "weight")
            self.assertEqual(tensor["shape"], [2])
            self.assertEqual(tensor["type"], 0)
            self.assertEqual(tensor["file_offset"] % 32, 0)

    def test_rejects_non_gguf_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.gguf"
            path.write_bytes(b"nope")
            with self.assertRaises(GGUFError):
                validate_gguf(path)

    def test_rejects_truncated_tensor_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.gguf"
            path.write_bytes(tiny_gguf()[:-4])
            with self.assertRaises(GGUFError):
                validate_gguf(path)

    def test_rejects_duplicate_metadata_keys(self):
        data = bytearray(b"GGUF")
        data += struct.pack("<IQQ", 3, 1, 2)
        data += string("general.architecture") + struct.pack("<I", 8) + string("qwen2")
        data += string("general.architecture") + struct.pack("<I", 8) + string("qwen2")
        data += string("weight") + struct.pack("<I", 1) + struct.pack("<Q", 2)
        data += struct.pack("<IQ", 0, 0)
        data += b"\\0" * ((-len(data)) % 32) + b"\\0" * 8
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.gguf"
            path.write_bytes(data)
            with self.assertRaises(GGUFError):
                read_metadata(path)


if __name__ == "__main__":
    unittest.main()
