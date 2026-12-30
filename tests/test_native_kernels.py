"""Tests for PiAI's independent reference tensor kernels."""
import struct
import unittest

from piai.native.kernels import KernelError, decode_q4_0, decode_q4_1, decode_q8_0, matvec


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
