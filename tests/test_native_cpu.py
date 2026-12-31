"""Tests for PiAI's optional in-repository native CPU kernels."""
import struct
import unittest

try:
    from piai.native import _cpu
except ImportError:
    _cpu = None


@unittest.skipIf(_cpu is None, "PiAI native extension is not compiled")
class NativeCPUKernelTests(unittest.TestCase):
    def test_f32_matrix_vector(self):
        weights = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        self.assertEqual(_cpu.linear(weights, [2.0, 3.0], 2, 2, 0),
                         [8.0, 18.0])

    def test_f16_matrix_vector(self):
        weights = struct.pack("<4e", 1.0, 2.0, 3.0, 4.0)
        self.assertEqual(_cpu.linear(weights, [2.0, 3.0], 2, 2, 1),
                         [8.0, 18.0])

    def test_q4_0_zero_block(self):
        # Q4_0 nibble value 8 represents zero at any finite scale.
        weights = struct.pack("<e", 1.0) + bytes([0x88] * 16)
        self.assertEqual(_cpu.linear(weights, [1.0] * 32, 1, 32, 2),
                         [0.0])

    def test_q4_1_constant_block(self):
        # d=0, m=2 means every decoded value is exactly two.
        weights = struct.pack("<ee", 0.0, 2.0) + bytes([0x00] * 16)
        self.assertEqual(_cpu.linear(weights, [1.0] * 32, 1, 32, 3),
                         [64.0])

    def test_q8_0_block(self):
        weights = struct.pack("<e", 1.0) + bytes([1] * 32)
        self.assertEqual(_cpu.linear(weights, [2.0] * 32, 1, 32, 8),
                         [64.0])

    def test_q2_k_zero_block(self):
        # Q2_K zero scales and zero quant values produce an all-zero block.
        weights = bytes(80) + struct.pack("<ee", 1.0, 0.0)
        self.assertEqual(_cpu.linear(weights, [1.0] * 256, 1, 256, 10), [0.0])

    def test_q4_k_zero_block(self):
        # Zero super-scales and zero quant values produce an all-zero block.
        weights = struct.pack("<ee", 1.0, 0.0) + bytes(140)
        self.assertEqual(_cpu.linear(weights, [1.0] * 256, 1, 256, 12), [0.0])

    def test_q5_0_block(self):
        weights = struct.pack("<e", 1.0) + bytes(20)
        self.assertEqual(_cpu.linear(weights, [1.0] * 32, 1, 32, 6), [-512.0])

    def test_q5_1_zero_block(self):
        weights = struct.pack("<ee", 0.0, 0.0) + bytes(20)
        self.assertEqual(_cpu.linear(weights, [1.0] * 32, 1, 32, 7), [0.0])

    def test_q5_k_zero_block(self):
        weights = struct.pack("<ee", 1.0, 0.0) + bytes(172)
        self.assertEqual(_cpu.linear(weights, [1.0] * 256, 1, 256, 13), [0.0])

    def test_q6_k_zero_block(self):
        weights = bytes(208) + struct.pack("<e", 1.0)
        self.assertEqual(_cpu.linear(weights, [1.0] * 256, 1, 256, 14), [0.0])

    def test_rejects_bad_dimensions(self):
        with self.assertRaises(ValueError):
            _cpu.linear(struct.pack("<f", 1.0), [1.0, 2.0], 1, 2, 0)


if __name__ == "__main__":
    unittest.main()
