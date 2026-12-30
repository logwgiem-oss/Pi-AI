"""Tests for PiAI's independent reference tensor kernels."""
import struct
import unittest

from piai.native.kernels import KernelError, decode_q4_0, decode_q4_1, decode_q5_0, decode_q5_1, decode_q8_0, decode_q4_k, decode_q2_k, matvec


class KernelTests(unittest.TestCase):
    def test_q4_0(self):
        block = struct.pack("<e", 1.0) + bytes([0x98] * 16)
        values = decode_q4_0(block, 32)
        self.assertEqual(values[:16], [0.0] * 16)
        self.assertEqual(values[16:], [1.0] * 16)

    def test_q4_1(self):
        block = struct.pack("<ee", 2.0, 1.0) + bytes([0x21] * 16)
        values = decode_q4_1(block, 32)
        self.assertEqual(values[:16], [3.0] * 16)
        self.assertEqual(values[16:], [5.0] * 16)

    def test_q5_0(self):
        # All high bits and low nibbles zero encode -16 at unit scale.
        block = struct.pack("<eI", 1.0, 0) + bytes([0] * 16)
        self.assertEqual(decode_q5_0(block, 32), [-16.0] * 32)

    def test_q5_1(self):
        block = struct.pack("<eeI", 2.0, 1.0, 0) + bytes([0] * 16)
        self.assertEqual(decode_q5_1(block, 32), [1.0] * 32)

    def test_q4_k(self):
        # First 32-value subgroup has scale 1; all its low nibbles are 1.
        block = struct.pack("<ee", 1.0, 0.0) + bytes([1] + [0] * 11) + bytes([0x11] * 128)
        values = decode_q4_k(block, 256)
        self.assertEqual(values[:32], [1.0] * 32)
        self.assertEqual(values[32:], [0.0] * 224)

    def test_q2_k(self):
        # One unit scale, zero minimum, and all quantized values equal one.
        block = bytes([1] + [0] * 15) + bytes([0x55] * 64) + struct.pack('<ee', 1.0, 0.0)
        values = decode_q2_k(block, 256)
        self.assertEqual(len(values), 256)
        self.assertTrue(all(value == 1.0 for value in values))

    def test_q8_0(self):
        block = struct.pack("<e", 0.5) + struct.pack("<32b", *([2] * 32))
        self.assertEqual(decode_q8_0(block, 32), [1.0] * 32)

    def test_matvec(self):
        self.assertEqual(matvec([1, 2, 3, 4, 5, 6], [2, 1, 0], 2, 3), [4.0, 13.0])

    def test_bad_payload_rejected(self):
        with self.assertRaises(KernelError):
            decode_q4_0(b"short", 32)


if __name__ == "__main__":
    unittest.main()
