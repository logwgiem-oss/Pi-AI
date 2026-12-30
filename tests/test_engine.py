"""Tests for the native GGUF tensor access layer."""

import math
import struct
import tempfile
import unittest
from pathlib import Path

from piai.native.tensor_store import TensorStore
from piai.native.kernels import KernelError


def make_gguf(path, shape=(32,)):
    def string(value):
        raw = value.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    data = bytearray(b"GGUF")
    data += struct.pack("<IQQ", 3, 1, 2)
    data += string("general.architecture") + struct.pack("<I", 8) + string("qwen2")
    data += string("general.alignment") + struct.pack("<II", 4, 32)
    data += string("weight") + struct.pack("<I", len(shape)) + struct.pack("<" + "Q" * len(shape), *shape)
    data += struct.pack("<IQ", 2, 0)  # Q4_0, data offset 0
    data += b"\0" * ((-len(data)) % 32)
    block = struct.pack("<e", 1.0) + bytes([0x98] * 16)
    elements = math.prod(shape)
    if elements % 32:
        raise ValueError("Q4_0 test tensors must contain complete 32-value blocks.")
    data += block * (elements // 32)
    path.write_bytes(data)


class NativeTensorStoreTests(unittest.TestCase):
    def test_reads_and_decodes_quantized_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            make_gguf(path)
            with TensorStore(path) as store:
                self.assertEqual(store.summary()["architecture"], "qwen2")
                self.assertEqual(store.names(), ("weight",))
                values = store.values("weight")
                self.assertEqual(values[:16], [0.0] * 16)
                self.assertEqual(values[16:], [1.0] * 16)

    def test_linear_uses_gguf_input_output_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            make_gguf(path, shape=(32, 16))
            with TensorStore(path) as store:
                result = store.linear("weight", [2.0] * 32)
                self.assertEqual(len(result), 16)
                self.assertEqual(result, [32.0] * 16)

    def test_linear_rejects_wrong_input_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            make_gguf(path, shape=(32, 16))
            with TensorStore(path) as store:
                with self.assertRaisesRegex(KernelError, "expects 32 inputs"):
                    store.linear("weight", [1.0])

    def test_rejects_missing_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            make_gguf(path)
            with TensorStore(path) as store:
                with self.assertRaisesRegex(KeyError, "not found"):
                    store.values("missing")

    def test_rejects_unsupported_quantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            make_gguf(path)
            with TensorStore(path) as store:
                store.tensors["weight"]["type"] = 99
                with self.assertRaises(KernelError):
                    store.values("weight")


if __name__ == "__main__":
    unittest.main()
