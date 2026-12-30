import math
import unittest

from piai.native.kernels import (
    KernelError, decode_q2_k, decode_q4_0, decode_q4_1, decode_q4_k,
    decode_q5_0, decode_q5_1, decode_q5_k, decode_q6_k, decode_q8_0, matvec,
)


class QuantizedKernelTests(unittest.TestCase):
    def test_rejects_wrong_block_lengths(self):
        cases = (
            (decode_q4_0, 32, 17), (decode_q4_1, 32, 19),
            (decode_q5_0, 32, 21), (decode_q5_1, 32, 23),
            (decode_q8_0, 32, 33), (decode_q2_k, 256, 83),
            (decode_q4_k, 256, 143), (decode_q5_k, 256, 175),
            (decode_q6_k, 256, 209),
        )
        for decoder, count, size in cases:
            with self.subTest(decoder=decoder.__name__):
                with self.assertRaises(KernelError):
                    decoder(bytes(size), count)

    def test_zero_blocks_decode_to_zero(self):
        cases = (
            (decode_q4_0, 32, 18), (decode_q4_1, 32, 20),
            (decode_q5_0, 32, 22), (decode_q5_1, 32, 24),
            (decode_q8_0, 32, 34), (decode_q2_k, 256, 84),
            (decode_q4_k, 256, 144), (decode_q5_k, 256, 176),
            (decode_q6_k, 256, 210),
        )
        for decoder, count, size in cases:
            with self.subTest(decoder=decoder.__name__):
                values = decoder(bytes(size), count)
                self.assertEqual(len(values), count)
                self.assertTrue(all(value == 0.0 for value in values))

    def test_q5_k_preserves_64_value_group_order(self):
        block = bytearray(176)
        block[0:2] = b"\\x00\\x3c"  # d = 1
        block[4:16] = bytes([1] * 12)
        block[48:176] = bytes([0x21] * 128)
        values = decode_q5_k(bytes(block), 256)
        self.assertEqual(values[:32], [1.0] * 32)
        self.assertEqual(values[32:64], [2.0] * 32)
        self.assertEqual(values[64:96], [1.0] * 32)
        self.assertEqual(values[96:128], [2.0] * 32)

    def test_q2_k_maps_packed_planes_to_logical_positions(self):
        block = bytearray(84)
        block[0:16] = bytes([1] * 16)  # scale = 1, minimum = 0
        block[16:80] = bytes([0b11100100] * 64)
        block[80:82] = b"\\x00\\x3c"  # d = 1
        values = decode_q2_k(bytes(block), 256)
        # For each half, a byte's four 2-bit fields map to four
        # separate 32-value planes at the same lane position.
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[32], 1.0)
        self.assertEqual(values[64], 2.0)
        self.assertEqual(values[96], 3.0)
        self.assertEqual(values[128], 0.0)
        self.assertEqual(values[160], 1.0)
        self.assertEqual(values[192], 2.0)
        self.assertEqual(values[224], 3.0)

    def test_dense_matvec(self):
        self.assertEqual(matvec([1, 2, 3, 4, 5, 6], [2, 1, -1], 2, 3),
                         [1.0, 7.0])

    def test_dense_matvec_rejects_shape_mismatch(self):
        with self.assertRaises(KernelError):
            matvec([1.0], [1.0, 2.0], 1, 1)


if __name__ == "__main__":
    unittest.main()
